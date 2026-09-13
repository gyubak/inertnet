"""Qualitative trajectory visualizations: mamba vs gru vs attn side-by-side on
the *same* focal agent, for clean / synthetic-occlusion / natural-occlusion
cases (spec 3.4.3's occlusion slice, made visual instead of just a number).

Each output PNG is one focal agent, one scenario, three panels (mamba / gru /
attn) sharing the same map + ground truth so the panels are directly
comparable. Each panel shows:

  - the map (lane centrelines, road edges, crosswalks, stop signs)
  - the true past path (grey line) -- bridges synthetic-occlusion gaps
    (ground truth is known there) but breaks at natural gaps (Waymo gives no
    position GT for those steps, spec 3.1.1)
  - filled dots: the post-occlusion steps the model actually received as input
  - orange x: steps that were hidden from the model by *synthetic* occlusion
    (their true position is known -- this is what L_recon is graded against)
  - a colored line: that arm's own recovered state f_t_updated at every past
    step, including hidden ones -- this is the "did it keep going smoothly
    through the gap" line, the actual visual for this project's thesis
  - a black star at t0, black dashed line for the true future
  - K predicted future modes fanning out from t0, winner mode in bold color

Candidates are drawn from the shared val split (identical occlusion draws
across all three arms -- see ABLATION.md) and ranked per category so the
picture is illustrative rather than a random scenario:
  - synth / natural occlusion: by (attn best-of-K ADE - mamba best-of-K ADE),
    descending -- surfaces cases where the recurrent arms visibly hold their
    line through a gap and attention visibly doesn't (this project's actual
    supported finding -- see ABLATION.md interpretation).
  - clean: by future heading change (curvature), descending -- illustrates the
    curve-following claim from spec 2.1 on gap-free tracks.

Usage:
    python scripts/visualize_trajectories.py --out-dir runs/viz

Caveat carried over from ABLATION.md #1: TrajectoryHead's future rollout is
anchored on the *true* t0 position/heading (leaked), not the model's own
recovered estimate -- so the fanning-out future arcs always start exactly on
the grey/black path, even for an occluded t0. The colored "recovered state"
line is the honest, non-leaked view of what each arm's Mamba/GRU/attn
encoder + correction gate actually reconstructed; watch for it drifting from
the anchor point as the tell.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from torch.utils.data import DataLoader

from mambahybrid.config import Config
from mambahybrid.data import WOMDDataset, collate
from mambahybrid.data.womd_proto import OBJECT_TYPES
from mambahybrid.metrics import occlusion_gap_slices
from mambahybrid.model import MambaHybrid
from mambahybrid.train import move

ARMS = ("mamba", "gru", "attn")
ARM_COLOR = {"mamba": "#d62728", "gru": "#1f77b4", "attn": "#2ca02c"}

# map_layer index -> draw style (see data/womd_proto.py LAYER_*)
LAYER_STYLE = {
    0: dict(color="#b5b5b5", lw=0.6, ls="-"),   # freeway lane centerline
    1: dict(color="#b5b5b5", lw=0.6, ls="-"),   # surface street lane centerline
    2: dict(color="#b5b5b5", lw=0.6, ls=":"),   # bike lane
    3: dict(color="#8a8a8a", lw=0.8, ls="--"),  # road line (divider)
    4: dict(color="#2b2b2b", lw=1.4, ls="-"),   # road edge
    5: dict(color="#6a9fb5", lw=1.2, ls="-"),   # crosswalk
    6: dict(color="#c9a227", lw=0.8, ls="-"),   # speed bump
    7: dict(color="#b5b5b5", lw=0.6, ls="-"),   # driveway
}
STOP_SIGN_LAYER = 8


def wrap_angle(a: np.ndarray | float):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_arm(name: str, ckpt_path: str, config_path: str, device: str):
    cfg = Config.load(config_path)
    cfg.compile = False  # a handful of batches -- not worth the warmup
    model = MambaHybrid(cfg).to(device)
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck["model"])
    model.eval()
    return cfg, model, ck.get("step", "?")


def anchor_outputs(out: dict, batch: dict, cfg, t0: int):
    """traj [B,S,K,N,2] m, probs [B,S,K], gt_fut [B,S,N,2] m, gt_fut_valid
    [B,S,N], and the actual eligible step used (== t0 unless out of range)."""
    elig = out["elig_idx"].tolist()
    e = elig.index(t0) if t0 in elig else len(elig) - 1
    t0e = elig[e]
    scale = cfg.pos_scale
    traj = out["traj"][:, :, e] * scale
    probs = out["mode_logits"][:, :, e].softmax(-1)
    B, S, T = batch["gt_valid"].shape
    N = cfg.horizon
    off = torch.arange(1, N + 1, device=traj.device)
    steps = (t0e + off).clamp(max=T - 1)
    in_rng = (t0e + off) < T
    gt_fut = batch["gt_pos"][:, :, steps, :2] * scale
    gt_fut_v = batch["gt_valid"][:, :, steps] & in_rng[None, None]
    return traj, probs, gt_fut, gt_fut_v, t0e


def draw_map(ax, map_points: np.ndarray, map_layer: np.ndarray, map_mask: np.ndarray):
    for i in range(map_points.shape[0]):
        if not map_mask[i]:
            continue
        layer = int(map_layer[i])
        pts = map_points[i]
        if layer == STOP_SIGN_LAYER:
            ax.plot(pts[0, 0], pts[0, 1], marker="s", ms=4, color="#d62728",
                    mec="none", zorder=2)
        else:
            style = LAYER_STYLE.get(layer, dict(color="#cccccc", lw=0.5, ls="-"))
            ax.plot(pts[:, 0], pts[:, 1], zorder=1, **style)


def build_record(batch: dict, outs: dict, arms: dict, b: int, s: int, t0: int,
                  cat: str, tag: str) -> dict | None:
    scale = arms["mamba"][0].pos_scale
    gt_valid = batch["gt_valid"][b, s, : t0 + 1].cpu().numpy()
    if not gt_valid[-1]:
        return None  # t0 itself has no GT -- TrajectoryHead's leaked anchor
        # would be (0,0); skip this rare edge case rather than plot garbage.
    obj_valid = batch["obj_valid"][b, s, : t0 + 1].cpu().numpy()
    synth_mask = batch["synth_mask"][b, s, : t0 + 1].cpu().numpy()
    gt_pos = (batch["gt_pos"][b, s, : t0 + 1, :2] * scale).cpu().numpy()
    gap_len = int((synth_mask | (~gt_valid)).sum())
    cls = OBJECT_TYPES.get(int(batch["obj_class"][b, s].item()), "?")

    rec = {
        "tag": tag, "cat": cat, "t0": t0, "gap_len": gap_len, "cls": cls,
        "gt_pos": gt_pos, "gt_valid": gt_valid, "obj_valid": obj_valid,
        "synth_mask": synth_mask,
        "map_points": (batch["map_points"][b] * scale).cpu().numpy(),
        "map_layer": batch["map_layer"][b].cpu().numpy(),
        "map_mask": batch["map_mask"][b].cpu().numpy(),
        "arms": {},
    }

    ades = {}
    for name, (cfg, _model, _step) in arms.items():
        traj, probs, gt_fut, gt_fut_v, _ = anchor_outputs(outs[name], batch, cfg, t0)
        traj = traj[b, s].cpu().numpy()            # [K,N,2]
        probs_np = probs[b, s].cpu().numpy()        # [K]
        gt_fut_np = gt_fut[b, s].cpu().numpy()       # [N,2]
        gt_fut_v_np = gt_fut_v[b, s].cpu().numpy()   # [N]
        if not gt_fut_v_np.any():
            return None
        err = np.linalg.norm(traj - gt_fut_np[None], axis=-1)      # [K,N]
        vf = gt_fut_v_np.astype(np.float32)
        ade_k = (err * vf).sum(-1) / max(vf.sum(), 1.0)             # [K]
        best_k = int(ade_k.argmin())
        fupd_pos = (outs[name]["fupd_box"]["pos"][b, s, : t0 + 1, :2] * scale).cpu().numpy()
        rec["arms"][name] = dict(
            traj=traj, probs=probs_np, gt_fut=gt_fut_np, gt_fut_valid=gt_fut_v_np,
            best_k=best_k, ade_best=float(ade_k[best_k]), fupd_pos=fupd_pos,
        )
        ades[name] = float(ade_k[best_k])

    if cat in ("synth", "natural"):
        rec["score"] = ades["attn"] - ades["mamba"]
    else:
        heading = batch["gt_heading"][b, s].cpu().numpy()
        last = int(np.where(rec["arms"]["mamba"]["gt_fut_valid"])[0].max())
        rec["score"] = float(abs(wrap_angle(heading[t0 + 1 + last] - heading[t0])))
    return rec


def zoom_bounds(rec: dict, min_half: float = 12.0, pad_frac: float = 0.35) -> tuple[float, float, float, float]:
    """Bounding box around the agent's actual motion (not the whole map), so
    a few metres of movement isn't lost in a 100+ m BEV. min_half enforces a
    floor so a near-stationary agent still gets enough context around it."""
    pts = [rec["gt_pos"]]
    for a in rec["arms"].values():
        pts.append(a["fupd_pos"])
        pts.append(a["traj"].reshape(-1, 2))
        fv = a["gt_fut_valid"]
        if fv.any():
            pts.append(a["gt_fut"][fv])
    pts = np.concatenate(pts, axis=0)
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    half = max(min_half, 0.5 * max(xmax - xmin, ymax - ymin) * (1 + pad_frac))
    return cx - half, cx + half, cy - half, cy + half


def plot_example(rec: dict, out_path: str, stride: int = 10):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharex=True, sharey=True)
    anchor = rec["gt_pos"][-1]
    gv, ov, sm = rec["gt_valid"], rec["obj_valid"], rec["synth_mask"]
    gt_past = rec["gt_pos"]
    x0, x1, y0, y1 = zoom_bounds(rec)

    for ax, arm in zip(axes, ARMS):
        draw_map(ax, rec["map_points"], rec["map_layer"], rec["map_mask"])
        ax.plot(gt_past[gv, 0], gt_past[gv, 1], "-", color="#aaaaaa", lw=1.2, zorder=2)

        a = rec["arms"][arm]
        ax.plot(a["fupd_pos"][:, 0], a["fupd_pos"][:, 1], "-",
                color=ARM_COLOR[arm], lw=1.8, alpha=0.9, zorder=3)
        ax.plot(gt_past[ov, 0], gt_past[ov, 1], "o", ms=3.5, color="#222222", zorder=4)
        if sm.any():
            ax.plot(gt_past[sm, 0], gt_past[sm, 1], "x", ms=6, mew=1.6,
                    color="#e07b00", zorder=5)
        ax.plot(*anchor, marker="*", ms=13, color="black", zorder=6)

        # Raw output is 10Hz (0.1s/step); plotting all of it makes the future
        # fan look like noisy scribble. Down-sample to 1s waypoints (every
        # `stride` steps) instead -- straight segments between waypoints,
        # markers at each one. This only changes what's drawn; ADE/scoring
        # above still uses the full-resolution prediction.
        N = a["traj"].shape[1]  # traj is [K,N,2]
        wp = np.arange(stride - 1, N, stride)  # 0-indexed steps -> t0+1s, +2s, ...

        gf, gfv = a["gt_fut"], a["gt_fut_valid"]
        gf_wp = wp[gfv[wp]]
        if len(gf_wp):
            line = np.concatenate([anchor[None], gf[gf_wp]], axis=0)
            ax.plot(line[:, 0], line[:, 1], "--", color="black", lw=1.5,
                    marker="o", ms=3.5, zorder=5)

        for k in range(a["traj"].shape[0]):
            is_best = k == a["best_k"]
            path = np.concatenate([anchor[None], a["traj"][k][wp]], axis=0)
            ax.plot(path[:, 0], path[:, 1], "-",
                    color=ARM_COLOR[arm] if is_best else "#444444",
                    lw=2.4 if is_best else 1.0,
                    marker="o" if is_best else None, ms=4.5,
                    alpha=1.0 if is_best else 0.12 + 0.55 * float(a["probs"][k]),
                    zorder=7 if is_best else 6)
        ax.set_title(f"{arm}   ADE$_K$={a['ade_best']:.2f} m", fontsize=11)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", adjustable="box")  # datalim isn't allowed with shared axes
        ax.tick_params(labelsize=8)

    cat_label = {"clean": "clean (no occlusion)", "synth": "synthetic occlusion",
                 "natural": "natural occlusion"}[rec["cat"]]
    fig.suptitle(f"{rec['tag']}  ·  {rec['cls']}  ·  {cat_label}  ·  t0={rec['t0']}"
                 + (f"  ·  {rec['gap_len']} hidden past steps" if rec["gap_len"] else "")
                 + f"  ·  future waypoints every {stride / 10:.1f}s",
                 fontsize=11)

    handles = [
        Line2D([], [], color="#aaaaaa", lw=1.2, label="true past path (10Hz)"),
        Line2D([], [], marker="o", color="#222222", lw=0, label="observed (model input)"),
        Line2D([], [], marker="x", color="#e07b00", lw=0, mew=1.6, label="hidden by synthetic occlusion"),
        Line2D([], [], color="gray", lw=1.8, label="recovered state (f$_{t}^{updated}$, 10Hz)"),
        Line2D([], [], color="black", ls="--", marker="o", ms=3.5, lw=1.5,
               label=f"true future ({stride/10:.1f}s waypoints)"),
        Line2D([], [], color="gray", lw=2.4, marker="o", ms=4.5,
               label=f"predicted future, winner mode ({stride/10:.1f}s waypoints)"),
        Line2D([], [], color="#444444", lw=1.0, alpha=0.4, label="predicted future (other modes)"),
        Line2D([], [], marker="*", color="black", lw=0, ms=11, label="t0"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    for arm in ARMS:
        ap.add_argument(f"--{arm}-ckpt", default=f"runs/ablation_{arm}/best.pt")
        ap.add_argument(f"--{arm}-config", default=f"configs/ablation_{arm}_final.yaml")
    ap.add_argument("--out-dir", default="runs/viz")
    ap.add_argument("--n-clean", type=int, default=3)
    ap.add_argument("--n-synth", type=int, default=3)
    ap.add_argument("--n-natural", type=int, default=3)
    ap.add_argument("--max-scan-batches", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--waypoint-stride", type=int, default=10,
                    help="steps between plotted future waypoints (10 = 1.0s at 10Hz). "
                         "Raw per-step output is jagged; this thins it to clean segments.")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    arms = {}
    for name in ARMS:
        cfg, model, step = load_arm(name, getattr(args, f"{name}_ckpt"),
                                    getattr(args, f"{name}_config"), device)
        arms[name] = (cfg, model, step)
        print(f"loaded {name}: {getattr(args, f'{name}_ckpt')} (step {step})")

    base_cfg = arms["mamba"][0]  # data pipeline is identical across arms (checked
                                 # in ABLATION.md: same n_slots/occlusion/pos_scale/
                                 # val_shards -> same occlusion draws, same batches)
    ds = WOMDDataset(base_cfg.val_shards, base_cfg.preprocess(), "val",
                     base_cfg.cache_dir, base_cfg.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=2, collate_fn=collate)

    candidates = {"clean": [], "synth": [], "natural": []}
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if bi >= args.max_scan_batches:
                break
            batch = move(batch, device)
            t0 = int(batch["current_time_index"][0].item())
            gaps = occlusion_gap_slices(batch, t0)
            sel = batch["is_focal"] & batch["slot_mask"]
            if not sel.any():
                continue

            outs = {name: model(batch) for name, (_cfg, model, _s) in arms.items()}

            B, S = sel.shape
            for b in range(B):
                for s in range(S):
                    if not sel[b, s]:
                        continue
                    cat = ("synth" if gaps["synth"][b, s] else
                           "natural" if gaps["natural"][b, s] else "clean")
                    tag = f"scan{bi:04d}_b{b}_s{s}"
                    rec = build_record(batch, outs, arms, b, s, t0, cat, tag)
                    if rec is not None:
                        candidates[cat].append(rec)
            if bi % 10 == 0:
                print(f"  scanned batch {bi}: "
                      f"clean={len(candidates['clean'])} "
                      f"synth={len(candidates['synth'])} "
                      f"natural={len(candidates['natural'])}")

    manifest = []
    for cat, n_want in (("clean", args.n_clean), ("synth", args.n_synth),
                        ("natural", args.n_natural)):
        pool = candidates[cat]
        if not pool:
            print(f"no {cat} candidates found in {args.max_scan_batches} batches "
                  f"-- try raising --max-scan-batches")
            continue
        pool.sort(key=lambda r: r["score"], reverse=True)
        for rank, rec in enumerate(pool[:n_want]):
            fname = f"{cat}_{rank:02d}_{rec['tag']}.png"
            path = os.path.join(args.out_dir, fname)
            plot_example(rec, path, stride=args.waypoint_stride)
            entry = {
                "file": fname, "cat": cat, "score": float(rec["score"]), "t0": rec["t0"],
                "gap_len": rec["gap_len"], "class": rec["cls"],
                "ade_best": {a: rec["arms"][a]["ade_best"] for a in ARMS},
            }
            manifest.append(entry)
            print(f"wrote {path}  (score={rec['score']:.3f}, "
                  f"ADE mamba/gru/attn = "
                  f"{entry['ade_best']['mamba']:.2f}/"
                  f"{entry['ade_best']['gru']:.2f}/"
                  f"{entry['ade_best']['attn']:.2f})")

    with open(os.path.join(args.out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nwrote {len(manifest)} figures + manifest.json to {args.out_dir}")


if __name__ == "__main__":
    main()
