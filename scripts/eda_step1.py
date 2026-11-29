"""EDA step 1 (PREREG 13, 2026-11-29): where does the Mamba advantage come from? No training.

  python scripts/eda_step1.py            # -> runs/eda1/report.json (+ per-agent records, hidden states)

Hypotheses (all exploratory, rule 4):
  A  the advantage comes from future prediction, not from keeping the state through the gap
     (P2 re-scored with the ground-truth anchor at t=40)
  B  trajectory quality rather than mode choice (top-1-probability mode ADE vs minADE6)
  C  the encoder holds the motion state more accurately (ridge probes of velocity, acceleration,
     yaw rate from h at t0; fit on dev, scored on test)
  D  long horizons and acceleration (gap per prediction second, gap per |Δspeed| bin)
  E  agent class (vehicle / pedestrian / cyclist)
Gaps are Mamba − GRU per scene (7.5), with 95% paired bootstrap intervals.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from inertnet import constants as C  # noqa: E402
from inertnet.data import dataset as D  # noqa: E402
from inertnet.eval import judge as J  # noqa: E402
from inertnet.eval.evaluate import load_model  # noqa: E402
from inertnet.eval.metrics import wrap  # noqa: E402
from inertnet.model.inertnet import local_to_scene  # noqa: E402

SPLITS = {"test": "/root/dataset/womd/splits/test", "dev": "/root/dataset/womd/splits/dev"}
CLASS = {C.TYPE_VEHICLE: "vehicle", C.TYPE_PEDESTRIAN: "pedestrian", C.TYPE_CYCLIST: "cyclist"}
DV_BINS = ((0.0, 2.0, "|Δv|<2"), (2.0, 5.0, "2≤|Δv|<5"), (5.0, np.inf, "|Δv|≥5"))
LAG = 5   # 0.5 s finite differences for acceleration / yaw rate


def _np(x):
    return x.detach().float().cpu().numpy()


@torch.no_grad()
def collect(model, split: str, mode: str, device, workers: int, max_batches: int = 0):
    """Per-agent records (metrics) and hidden states + kinematic targets at t0."""
    t0 = C.P1_T if mode == "p1" else C.P2_T
    H = C.FUTURE_STEPS if mode == "p1" else C.P2_FUTURE_STEPS
    cfg = D.DataConfig(rotate=False)
    src = D.SceneSource(D.list_shards(SPLITS[split]), os.path.join(ROOT, "cache", "offidx"))
    dl = torch.utils.data.DataLoader(D.SceneDataset(src, mode, cfg), batch_size=4, num_workers=workers,
                                     collate_fn=D.make_collate(cfg))
    recs, hid, tgt, tgt_ok = [], [], [], []
    for bi, b in enumerate(dl):
        if max_batches and bi >= max_batches:
            break
        b = D.to_device(b, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(b, traj_t=torch.tensor([t0], device=device), return_hidden=True)
        tl = out["traj_local"][:, :, 0]                                    # [B,Q,K,F,2]
        pred_est = _np(local_to_scene(tl, out["anchor"][:, :, 0]))
        slots = b["pred_slots"]
        bidx = torch.arange(slots.shape[0], device=device)[:, None]
        gt_anchor = torch.cat([b["gt_pos"][bidx, slots, t0, :2], b["gt_heading"][bidx, slots, t0][..., None]], -1)
        pred_gt = _np(local_to_scene(tl, gt_anchor))
        logits = _np(out["mode_logits"][:, :, 0])
        h = _np(out["h"][bidx, slots, t0])                                 # [B,Q,D]
        gp, gv, gval, gh = _np(b["gt_pos"]), _np(b["gt_vel"]), _np(b["gt_valid"]).astype(bool), _np(b["gt_heading"])
        for i in range(slots.shape[0]):
            for q in range(slots.shape[1]):
                if not bool(b["pred_mask"][i, q]):
                    continue
                s = int(slots[i, q])
                steps = np.arange(t0 + 1, min(C.NUM_STEPS, t0 + 1 + H))
                fut, fv = gp[i, s, steps, :2], gval[i, s, steps]
                if not fv.any():
                    continue
                F_ = len(steps)
                err_est = np.linalg.norm(pred_est[i, q][:, :F_] - fut[None], axis=-1)    # [K,F]
                err_gt = np.linalg.norm(pred_gt[i, q][:, :F_] - fut[None], axis=-1)
                top = int(np.argmax(logits[i, q]))
                curve = np.where(fv, err_est.min(0), np.nan)                            # min over modes per step
                last = steps[fv][-1]
                dv = abs(np.linalg.norm(gv[i, s, last]) - np.linalg.norm(gv[i, s, t0]))
                r = {"scenario_id": b["scenario_id"][i], "track_id": int(b["track_id"][i, s]),
                     "cls": CLASS.get(int(b["agent_type"][i, s]), "other"), "dv": float(dv),
                     "minADE": float(err_est[:, fv].mean(1).min()),
                     "ADE1": float(err_est[top, fv].mean()),
                     "minADE_gtanchor": float(err_gt[:, fv].mean(1).min()),
                     "curve": [None if np.isnan(x) else round(float(x), 4) for x in curve]}
                if "gap_steps" in b:
                    r["G"] = int(b["gap_steps"][i, q])
                recs.append(r)
                # probe targets at t0 (scene frame): v, a (0.5 s difference), yaw rate
                ok = gval[i, s, t0] and gval[i, s, t0 - LAG]
                a = (gv[i, s, t0] - gv[i, s, t0 - LAG]) / (LAG * C.DT)
                w = wrap(gh[i, s, t0] - gh[i, s, t0 - LAG]) / (LAG * C.DT)
                hid.append(h[i, q])
                tgt.append(np.r_[gv[i, s, t0], a, w])
                tgt_ok.append(ok)
    return recs, np.array(hid, np.float32), np.array(tgt, np.float32), np.array(tgt_ok)


def ridge_r2(Xtr, Ytr, Xte, Yte, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Xtr = np.c_[Xtr, np.ones(len(Xtr))]
    Xte = np.c_[Xte, np.ones(len(Xte))]
    I = np.eye(Xtr.shape[1]); I[-1, -1] = 0
    W = np.linalg.solve(Xtr.T @ Xtr + lam * I, Xtr.T @ Ytr)
    P = Xte @ W
    return 1 - ((P - Yte) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)


def gap(rm, rg, key, keep=None):
    scenes, a, b = J.paired_scene_diff(rm, rg, key, keep)
    if len(scenes) < 2:
        return {"n_scenes": len(scenes)}
    m, lo, hi = J.bootstrap_ci(a - b, level=0.95)
    return {"n_scenes": len(scenes), "mamba": float(a.mean()), "gru": float(b.mean()), "d": m,
            "ci95": [lo, hi], "rel": m / float(b.mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "runs", "eda1"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--max-batches", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = {}
    for m in ("gru", "mamba"):
        model = load_model(os.path.join(ROOT, "runs", "main", m, "last.pt"), device)
        for split in ("test", "dev"):
            for mode in ("p1", "p2"):
                recs, hid, tgt, ok = collect(model, split, mode, device, a.workers, a.max_batches)
                data[(m, split, mode)] = (recs, hid, tgt, ok)
                if split == "test":
                    with open(os.path.join(a.out, f"records_{m}_{mode}.jsonl"), "w") as f:
                        for r in recs:
                            f.write(json.dumps(r) + "\n")
                np.savez(os.path.join(a.out, f"hidden_{m}_{split}_{mode}.npz"), h=hid, y=tgt, ok=ok)
                print(f"{m} {split} {mode}: {len(recs)} agents", flush=True)
        del model
        torch.cuda.empty_cache()

    rep = {}
    for mode in ("p1", "p2"):
        rm, rg = data[("mamba", "test", mode)][0], data[("gru", "test", mode)][0]
        R = {"minADE": gap(rm, rg, "minADE")}
        # A
        if mode == "p2":
            R["A_minADE_gtanchor"] = gap(rm, rg, "minADE_gtanchor")
            R["A_anchor_cost"] = {m: J.scene_mean_of(r, "minADE") - J.scene_mean_of(r, "minADE_gtanchor")
                                  for m, r in (("mamba", rm), ("gru", rg))}
        # B
        R["B_ADE1"] = gap(rm, rg, "ADE1")
        # D: per second (index 10k-1) and |Δv| bins
        F_ = len(rm[0]["curve"])
        for k in range(10, F_ + 1, 10):
            for r in rm + rg:
                r[f"e{k}"] = r["curve"][k - 1]
            R[f"D_err@{k // 10}s"] = gap(rm, rg, f"e{k}")
        for lo, hi, name in DV_BINS:
            keep = (lambda r, lo=lo, hi=hi: lo <= r["dv"] < hi)
            R[f"D_{name}"] = {"share": sum(map(keep, rg)) / len(rg), **gap(rm, rg, "minADE", keep)}
        # E
        for cls in ("vehicle", "pedestrian", "cyclist"):
            keep = (lambda r, cls=cls: r["cls"] == cls)
            R[f"E_{cls}"] = {"share": sum(map(keep, rg)) / len(rg), **gap(rm, rg, "minADE", keep)}
        # C
        names = ("vx", "vy", "ax", "ay", "yaw_rate")
        R["C_probe_r2"] = {}
        for m in ("gru", "mamba"):
            _, Htr, Ytr, oktr = data[(m, "dev", mode)]
            _, Hte, Yte, okte = data[(m, "test", mode)]
            r2 = ridge_r2(Htr[oktr], Ytr[oktr], Hte[okte], Yte[okte])
            R["C_probe_r2"][m] = {n: float(v) for n, v in zip(names, r2)}
        rep[mode] = R
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
