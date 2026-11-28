"""Training loop (PREREG 6).

  python -m inertnet.train.trainer --model mamba --train /root/dataset/womd/training \
      --steps 2000 --warmup 200 --lr 2e-4 --out runs/pilot_mamba_lr2e-4

Determinism: seed -> weight init (torch), data order and training occlusion
(numpy streams in the dataset). Resuming recomputes the lr from the step
number and restarts the data stream at the right item.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time

import numpy as np
import torch

from .. import constants as C
from ..data import dataset as D
from ..model.inertnet import InertNet, ModelConfig, count_parameters
from . import losses as L

TRAJ_T = torch.arange(C.TRAJ_TRAIN_T0, C.TRAJ_TRAIN_T1 + 1)
MAX_PRED = 8   # WOMD has at most 8 tracks_to_predict; fixed so compiled shapes do not depend on it


def lr_at(step: int, base_lr: float, warmup: int, total: int) -> float:
    """lr of the update with 0-based index ``step``: linear warmup from 0, cosine to 0."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    p = min(1.0, (step - warmup + 1) / max(1, total - warmup))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * p))


def param_groups(model: torch.nn.Module, wd: float):
    """Weight decay on matrices only; none on biases, norms, embeddings' 1-D params, A_log, D."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or getattr(p, "_no_weight_decay", False):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


@dataclasses.dataclass
class TrainConfig:
    model: str = "mamba"
    train: list = dataclasses.field(default_factory=lambda: ["/root/dataset/womd/training"])
    dev: list = dataclasses.field(default_factory=list)
    out: str = "runs/debug"
    steps: int = 2000
    warmup: int = C.WARMUP_STEPS
    lr: float = 2e-4
    seed: int = 0
    batch: int = C.BATCH_SIZE          # effective batch
    accum: int = 1                     # micro-batches per update (batch % accum == 0)
    checkpoint_layers: bool = False
    compile: bool = True
    bf16: bool = True
    workers: int = 8
    log_every: int = 50
    save_every: int = 1000
    num_slots: int = C.MAX_SLOTS_CAP
    slot_bucket: int = 32
    mamba_backend: str = "auto"
    index_cache: str = "cache/offidx"
    dev_max_scenes: int = 0            # 0 = whole dev set
    stop_at: int = 0                   # stop this invocation at this step (resume later); 0 = off
    grad_clip: float | None = None     # required: value fixed in PLAN 3 (PREREG 13); 0 = no clipping
    # small-model overrides for local smoke runs (None = PREREG values)
    d_model: int | None = None
    n_layers: int | None = None


def build_model(tc: TrainConfig, device) -> InertNet:
    mc = ModelConfig(encoder=tc.model, mamba_backend=tc.mamba_backend,
                     checkpoint_layers=tc.checkpoint_layers,
                     attn_backend="efficient" if device.type == "cuda" else "math")
    if tc.d_model:
        mc.d_model = tc.d_model
    if tc.n_layers:
        mc.n_layers = tc.n_layers
    return InertNet(mc).to(device)


def _pad_pred(batch: dict) -> dict:
    Q = batch["pred_slots"].shape[1]
    if Q < MAX_PRED:
        pad = MAX_PRED - Q
        batch["pred_slots"] = torch.nn.functional.pad(batch["pred_slots"], (0, pad))
        batch["pred_mask"] = torch.nn.functional.pad(batch["pred_mask"], (0, pad))
    return batch


def micro_batches(batch: dict, n: int) -> list[dict]:
    B = batch["vis"].shape[0]
    assert B % n == 0
    m = B // n
    out = []
    for i in range(n):
        sl = slice(i * m, (i + 1) * m)
        out.append({k: (v[sl] if torch.is_tensor(v) or isinstance(v, list) else v) for k, v in batch.items()})
    return out


def train_step(model, fwd, opt, batch: dict, accum: int, device, bf16: bool, grad_clip: float):
    """One optimiser update on an effective batch (split into ``accum`` micro-batches).

    Each term is normalised by its count over the whole effective batch (6).
    grad_clip <= 0 disables clipping; the logged grad_norm is always pre-clip.
    """
    traj_t = TRAJ_T.to(device)
    counts = L.count_terms(batch, traj_t)
    logs = {k: 0.0 for k in ("loss", "gt_vis", "gt_occ", "traj", "mode")}
    wins = torch.zeros(C.NUM_MODES, dtype=torch.long, device=device)
    opt.zero_grad(set_to_none=True)
    for mb in micro_batches(batch, accum):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            out = fwd(mb, traj_t)
        terms = L.loss_terms(out, mb)
        wins += L.mode_wins(out, mb)
        loss, parts = L.total_loss(terms, counts)
        loss.backward()
        logs["loss"] += float(loss.detach())
        for k, v in parts.items():
            logs[k] += float(v)
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip if grad_clip > 0 else float("inf"))
    opt.step()
    logs["grad_norm"] = float(gnorm)
    logs["mode_wins"] = wins.tolist()
    return logs


@torch.no_grad()
def dev_loss(model, loader, device, bf16: bool) -> dict:
    """Training loss on the dev set (fixed occlusion seed, no rotation)."""
    model.eval()
    traj_t = TRAJ_T.to(device)
    sums: dict[str, float] = {}
    counts: dict[str, float] = {}
    for batch in loader:
        batch = D.to_device(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            out = model(batch, traj_t)
        for k, (s, c) in L.loss_terms(out, batch).items():
            sums[k] = sums.get(k, 0.0) + float(s)
            counts[k] = counts.get(k, 0.0) + float(c)
    terms = {k: (torch.tensor(sums[k]), torch.tensor(counts[k])) for k in sums}
    loss, parts = L.total_loss(terms)
    model.train()
    return {"dev_loss": float(loss), **{f"dev_{k}": float(v) for k, v in parts.items()},
            "dev_counts": counts}


def make_loader(ds, batch: int, workers: int, collate):
    return torch.utils.data.DataLoader(
        ds, batch_size=batch, shuffle=False, num_workers=workers, collate_fn=collate,
        pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None)


class _Offset(torch.utils.data.Dataset):
    def __init__(self, ds, start: int):
        self.ds, self.start = ds, start

    def __len__(self):
        return len(self.ds) - self.start

    def __getitem__(self, i):
        return self.ds[self.start + i]


def train(tc: TrainConfig) -> dict:
    if tc.grad_clip is None:
        raise ValueError("--grad-clip is required (PREREG 13: fixed in PLAN 3; 0 = no clipping, "
                         "used only for the PLAN 3 measurement run)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(tc.out, exist_ok=True)
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dcfg = D.DataConfig(num_slots=tc.num_slots, slot_bucket=tc.slot_bucket, seed=tc.seed, rotate=True)
    collate = D.make_collate(dcfg)
    src = D.SceneSource(D.list_shards(tc.train), tc.index_cache)
    model = build_model(tc, device)
    opt = torch.optim.AdamW(param_groups(model, C.WEIGHT_DECAY), lr=tc.lr, betas=(0.9, 0.999))

    start = 0
    ck_path = os.path.join(tc.out, "last.pt")
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        print(f"resumed from step {start}")

    info = {"config": dataclasses.asdict(tc), "model_config": dataclasses.asdict(model.cfg),
            "params": count_parameters(model), "num_train_scenes": len(src),
            "torch": torch.__version__, "device": str(device)}
    with open(os.path.join(tc.out, "run.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({k: info[k] for k in ("params", "num_train_scenes", "device")}))

    fwd = model
    if tc.compile:
        torch._dynamo.config.cache_size_limit = 64
        fwd = torch.compile(model)

    micro = tc.batch // tc.accum
    assert micro * tc.accum == tc.batch
    stream = D.TrainStream(src, dcfg, tc.steps * tc.batch)
    loader = make_loader(_Offset(stream, start * tc.batch), tc.batch, tc.workers, collate)

    log_f = open(os.path.join(tc.out, "log.jsonl"), "a")
    diverged = False
    model.train()
    t_last, n_last = time.time(), 0
    wins_acc = np.zeros(C.NUM_MODES, np.int64)
    step = start
    for batch in loader:
        if step >= tc.steps or (tc.stop_at and step >= tc.stop_at):
            break
        lr = lr_at(step, tc.lr, tc.warmup, tc.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        batch = D.to_device(_pad_pred(batch), device)
        logs = train_step(model, fwd, opt, batch, tc.accum, device, tc.bf16, tc.grad_clip)
        wins_acc += np.asarray(logs.pop("mode_wins"))
        step += 1
        n_last += 1
        if not math.isfinite(logs["loss"]):
            print(f"step {step}: non-finite loss, stopping")
            log_f.write(json.dumps({"step": step, "diverged": True, **logs}) + "\n")
            diverged = True
            break
        if step % tc.log_every == 0 or step == tc.steps:
            dt = time.time() - t_last
            rec = {"step": step, "lr": lr, **logs, "sec_per_step": dt / n_last,
                   "slots": int(batch["vis"].shape[1]),
                   "mode_win_share": [round(float(x), 4) for x in wins_acc / max(1, wins_acc.sum())]}
            wins_acc[:] = 0
            if device.type == "cuda":
                rec["max_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(json.dumps(rec))
            t_last, n_last = time.time(), 0
        if step % tc.save_every == 0 or step == tc.steps or step == tc.stop_at:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "torch_rng": torch.get_rng_state(), "config": dataclasses.asdict(tc),
                        "model_config": dataclasses.asdict(model.cfg)}, ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)
    log_f.close()

    result = {"step": step, "diverged": diverged}
    if tc.dev and step >= tc.steps and not diverged:
        dsrc = D.SceneSource(D.list_shards(tc.dev), tc.index_cache)
        idx = np.arange(len(dsrc)) if not tc.dev_max_scenes else np.arange(min(tc.dev_max_scenes, len(dsrc)))
        dds = D.SceneDataset(dsrc, "devloss", dcfg, idx)
        dl = make_loader(dds, tc.batch, tc.workers, collate)
        result.update(dev_loss(model, dl, device, tc.bf16))
        with open(os.path.join(tc.out, "dev_loss.json"), "w") as f:
            json.dump(result, f, indent=1)
        print(json.dumps(result))
    return result


def parse_args(argv=None) -> TrainConfig:
    p = argparse.ArgumentParser()
    tc = TrainConfig()
    for f in dataclasses.fields(TrainConfig):
        v = getattr(tc, f.name)
        if isinstance(v, bool):
            p.add_argument(f"--{f.name.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=v)
        elif isinstance(v, list):
            p.add_argument(f"--{f.name.replace('_', '-')}", nargs="*", default=v)
        else:
            typ = type(v) if v is not None else (float if f.name == "grad_clip" else int)
            p.add_argument(f"--{f.name.replace('_', '-')}", type=typ, default=v)
    return TrainConfig(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    import sys
    res = train(parse_args())
    sys.exit(3 if res.get("diverged") else 0)    # 3: non-finite loss (PREREG 11)
