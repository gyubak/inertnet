"""P1 / P2 evaluation (PREREG 5.3, 7, 9.1, 9.3) -> per-agent records.

  python -m inertnet.eval.evaluate --ckpt runs/main_mamba/last.pt \
      --data /root/dataset/womd/validation --out runs/main_mamba/test

writes p1.jsonl, p2.jsonl (one line per agent: metrics, trajectory type,
constant-velocity errors, G), p2_gates.npz (9.1) and summary.json.
Without --ckpt only the constant-velocity baseline is evaluated.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .. import constants as C
from ..data import dataset as D
from ..data.dataset import POS_SCALE, VEL_SCALE
from ..model.inertnet import InertNet, ModelConfig, local_to_scene
from . import metrics as Mt

P1_HORIZONS = (30, 50, 80)       # 3, 5, 8 s
P2_HORIZONS = (10, 30, 50)       # 1, 3, 5 s
GATE_PRE = 10                    # 9.1: the 10 steps before the gap


def load_model(ckpt_path: str, device, mamba_backend: str | None = None) -> InertNet:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = ModelConfig(**ck["model_config"])
    mc.attn_backend = "efficient" if device.type == "cuda" else "math"
    mc.checkpoint_layers = False
    if mamba_backend:
        mc.mamba_backend = mamba_backend
    m = InertNet(mc)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def _np(x):
    return x.detach().float().cpu().numpy()


def _cv_and_type(b, i, slot, t0, horizon, cls_start):
    """Constant-velocity prediction (input only) and GT trajectory type."""
    vis = _np(b["vis"][i, slot]).astype(bool)
    inp_xy = _np(b["inp_feat"][i, slot, :, :2]) * POS_SCALE
    cv_traj, cv_now = Mt.constant_velocity(inp_xy, vis, t0, horizon)
    gt_xy = _np(b["gt_pos"][i, slot, :, :2])
    gt_valid = _np(b["gt_valid"][i, slot]).astype(bool)
    ttype = Mt.classify_track(cls_start, gt_xy, _np(b["gt_vel"][i, slot]),
                              _np(b["gt_heading"][i, slot]), gt_valid)
    return cv_traj, cv_now, ttype


def _future(b, i, slot, t0, horizon):
    T = b["gt_valid"].shape[2]
    steps = np.arange(t0 + 1, min(T, t0 + 1 + horizon))
    xy = _np(b["gt_pos"][i, slot, steps, :2])
    valid = _np(b["gt_valid"][i, slot, steps]).astype(bool)
    return xy, valid


@torch.no_grad()
def run(model: InertNet | None, loader, mode: str, device, bf16: bool = True,
        frame_mode: str | None = None, max_batches: int = 0):
    """Returns (records, gate arrays or None)."""
    assert mode in ("p1", "p2")
    t0 = C.P1_T if mode == "p1" else C.P2_T
    horizon = C.FUTURE_STEPS if mode == "p1" else C.P2_FUTURE_STEPS
    horizons = P1_HORIZONS if mode == "p1" else P2_HORIZONS
    records, gates_pre, gates_occ = [], [], []
    record_gates = model is not None and mode == "p2" and frame_mode is None
    for bi_, b in enumerate(loader):
        if max_batches and bi_ >= max_batches:
            break
        b = D.to_device(b, device)
        out = None
        if model is not None:
            mb, last, dt_mult = apply_frame_mode(b, frame_mode)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
                out = model(mb, traj_t=None if frame_mode else torch.tensor([last], device=device),
                            return_gates=record_gates, dt_mult=dt_mult)
            if not frame_mode:
                pred = _np(local_to_scene(out["traj_local"][:, :, 0], out["anchor"][:, :, 0]))  # [B,Q,K,F,2]
                probs = _np(torch.softmax(out["mode_logits"][:, :, 0], -1))
            gt_out = _np(out["gt"][:, :, last])                     # [B,S,10]
        B, Q = b["pred_slots"].shape
        for i in range(B):
            for q in range(Q):
                if not bool(b["pred_mask"][i, q]):
                    continue
                slot = int(b["pred_slots"][i, q])
                rec = {"scenario_id": b["scenario_id"][i], "track_id": int(b["track_id"][i, slot]),
                       "slot": slot}
                if mode == "p2":
                    G = int(b["gap_steps"][i, q])
                    rec["G"] = G
                    gap_start = t0 + 1 - G
                else:
                    gap_start = t0
                fut_xy, fut_valid = _future(b, i, slot, t0, horizon)
                cv_traj, cv_now, ttype = _cv_and_type(b, i, slot, t0, horizon, gap_start)
                rec["traj_type"] = ttype
                rec["type_group"] = Mt.TYPE_GROUP.get(ttype) if ttype else None
                cvm = Mt.displacement_metrics(cv_traj[None], fut_xy, fut_valid, horizons)
                rec.update({f"cv_{k.replace('min', '')}": v for k, v in cvm.items()})
                gt_now_xy = _np(b["gt_pos"][i, slot, t0, :2])
                if mode == "p2":
                    rec["cv_pos_err"] = float(np.linalg.norm(cv_now - gt_now_xy))
                if out is not None:
                    g = gt_out[i, slot]
                    if mode == "p2":
                        rec.update(Mt.state_errors(
                            g[:2] * POS_SCALE, g[8:10] * VEL_SCALE, float(np.arctan2(g[3], g[4])),
                            gt_now_xy, _np(b["gt_vel"][i, slot, t0]), float(_np(b["gt_heading"][i, slot, t0]))))
                    if not frame_mode:
                        rec.update(Mt.displacement_metrics(pred[i, q], fut_xy, fut_valid, horizons))
                        rec["anchor_is_est"] = bool(out["anchor_is_est"][i, q, 0])
                        rec["mode_probs"] = [round(float(p), 5) for p in probs[i, q]]
                    if record_gates:
                        gt_ = _np(out["gates"][i, slot])                   # [T, L]
                        pre = gt_[gap_start - GATE_PRE: gap_start].T       # [L, 10]
                        occ = np.full((gt_.shape[1], max(C.P2_GAP_STEPS)), np.nan, np.float32)
                        occ[:, :G] = gt_[gap_start: t0 + 1].T
                        gates_pre.append(pre)
                        gates_occ.append(occ)
                records.append(rec)
    gates = None
    if record_gates and gates_pre:
        gates = {"pre": np.stack(gates_pre), "occ": np.stack(gates_occ),
                 "G": np.array([r["G"] for r in records]),
                 "scenario_id": np.array([r["scenario_id"] for r in records]),
                 "track_id": np.array([r["track_id"] for r in records])}
    return records, gates


def apply_frame_mode(b: dict, frame_mode: str | None):
    """9.3 frame-rate conditions on a P2 batch. Returns (batch, last input index, dt_mult)."""
    T = b["vis"].shape[2]
    if frame_mode is None:
        return b, T - 1, 1.0
    mb = dict(b)
    if frame_mode in ("even", "even_dt2"):
        for k in ("inp_feat", "vis"):
            mb[k] = b[k][:, :, ::2]
        mb["map_signal"] = b["map_signal"][:, ::2]
        return mb, mb["vis"].shape[2] - 1, (2.0 if frame_mode == "even_dt2" else 1.0)
    if frame_mode == "odd_missing":
        odd = torch.zeros(T, dtype=torch.bool, device=b["vis"].device)
        odd[1::2] = True
        mb["vis"] = b["vis"] & ~odd
        mb["inp_feat"] = b["inp_feat"] * mb["vis"][..., None]
        return mb, T - 1, 1.0
    raise ValueError(frame_mode)


def summarize(records: list[dict]) -> dict:
    """Scene-averaged means (7.5) of every numeric metric."""
    from .judge import scene_mean_of
    keys = sorted({k for r in records for k, v in r.items()
                   if isinstance(v, float) and k not in ("slot",)})
    return {k: scene_mean_of(records, k) for k in keys} | {"num_agents": len(records),
                                                           "num_scenes": len({r["scenario_id"] for r in records})}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--modes", nargs="+", default=["p1", "p2"])
    p.add_argument("--frame-modes", nargs="*", default=[], help="9.3: even even_dt2 odd_missing")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--num-slots", type=int, default=C.MAX_SLOTS_CAP)
    p.add_argument("--index-cache", default="cache/offidx")
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--mamba-backend", default=None)
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(a.ckpt, device, a.mamba_backend) if a.ckpt else None
    os.makedirs(a.out, exist_ok=True)
    cfg = D.DataConfig(num_slots=a.num_slots, rotate=False)
    src = D.SceneSource(D.list_shards(a.data), a.index_cache)
    summary = {}
    for mode in a.modes:
        ds = D.SceneDataset(src, mode, cfg)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, num_workers=a.workers,
                                         collate_fn=D.make_collate(cfg))
        recs, gates = run(model, dl, mode, device, max_batches=a.max_batches)
        with open(os.path.join(a.out, f"{mode}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        if gates is not None:
            np.savez(os.path.join(a.out, "p2_gates.npz"), **gates)
        summary[mode] = summarize(recs)
        if mode == "p2" and model is not None:
            for fm in a.frame_modes:
                if fm == "even_dt2" and model.cfg.encoder != "mamba":
                    continue
                r2, _ = run(model, dl, "p2", device, frame_mode=fm, max_batches=a.max_batches)
                with open(os.path.join(a.out, f"p2_frame_{fm}.jsonl"), "w") as f:
                    for r in r2:
                        f.write(json.dumps(r) + "\n")
                summary[f"p2_frame_{fm}"] = summarize(r2)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
