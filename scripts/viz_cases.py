"""Case figures for the exploratory analysis (EDA). Selection rule is fixed in code (seed 0):

  per task (P1, P2):  random 20 agents; 10 where Mamba leads most (most negative minADE gap);
                      10 where GRU leads most; 5 random vehicle turns; 5 random pedestrians.

  python scripts/viz_cases.py      # -> runs/viz/{p1,p2}/*.png and runs/viz/index.md

Each figure: left Mamba, right GRU. Map, other agents at the prediction time, the target's
observed input (blue), the hidden gap of P2 (red dashed, not seen by the models), ground-truth
future (black), six predicted modes (opacity = mode probability, best mode thicker).
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from inertnet import constants as C  # noqa: E402
from inertnet.data import dataset as D  # noqa: E402
from inertnet.data import process  # noqa: E402
from inertnet.eval.evaluate import load_model  # noqa: E402
from inertnet.model.inertnet import local_to_scene  # noqa: E402

TEST = "/root/dataset/womd/splits/test"
OUT = os.path.join(ROOT, "runs", "viz")
EDA = os.path.join(ROOT, "runs", "eda1")
# mode colours avoid blue (observed input) and red (hidden gap)
MODE_COLORS = ("#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#bcbd22")
CATS = (("random", 20), ("mamba_ahead", 10), ("gru_ahead", 10), ("vehicle_turn", 5), ("pedestrian", 5))
MAP_STYLE = {C.MAP_LANE: ("#c8c8c8", 0.6), C.MAP_ROAD_LINE: ("#9a9a9a", 0.8), C.MAP_ROAD_EDGE: ("#404040", 1.4),
             C.MAP_CROSSWALK: ("#8ab4e8", 1.0), C.MAP_SPEED_BUMP: ("#e8b48a", 1.0),
             C.MAP_DRIVEWAY: ("#d8d8d8", 0.6), C.MAP_STOP_SIGN: ("#d04040", 3.0)}


def load_records(mode):
    def rd(p):
        return {(r["scenario_id"], r["track_id"]): r for r in map(json.loads, open(p))}
    em, eg = rd(f"{EDA}/records_mamba_{mode}.jsonl"), rd(f"{EDA}/records_gru_{mode}.jsonl")
    tg = rd(f"{ROOT}/runs/test/gru/{mode}.jsonl")
    rows = []
    for k, rm in em.items():
        if k in eg and k in tg:
            rows.append({"key": k, "cls": rm["cls"], "type_group": tg[k].get("type_group"),
                         "traj_type": tg[k].get("traj_type"), "G": rm.get("G"),
                         "m": rm["minADE"], "g": eg[k]["minADE"], "d": rm["minADE"] - eg[k]["minADE"]})
    return rows


def select(rows, rng):
    chosen, used = [], set()

    def take(cands, n, cat):
        for r in cands:
            if len([c for c in chosen if c[0] == cat]) >= n:
                break
            if r["key"] not in used:
                used.add(r["key"])
                chosen.append((cat, r))
    perm = [rows[i] for i in rng.permutation(len(rows))]
    take(perm, 20, "random")
    by_d = sorted(rows, key=lambda r: r["d"])
    take(by_d, 10, "mamba_ahead")
    take(by_d[::-1], 10, "gru_ahead")
    take([r for r in perm if r["cls"] == "vehicle" and r["type_group"] == "turn"], 5, "vehicle_turn")
    take([r for r in perm if r["cls"] == "pedestrian"], 5, "pedestrian")
    return chosen


def scene_index(src):
    p = os.path.join(OUT, "scene_index.json")
    if os.path.exists(p):
        return json.load(open(p))
    idx = {src.raw(i).scenario_id: i for i in range(len(src))}
    json.dump(idx, open(p, "w"))
    return idx


@torch.no_grad()
def predict(model, sample, q, t0, device):
    b = D.to_device(D.make_collate(D.DataConfig(slot_bucket=0))([sample]), device)
    out = model(b, traj_t=torch.tensor([t0], device=device))
    pred = local_to_scene(out["traj_local"][:, :, 0], out["anchor"][:, :, 0])[0, q].float().cpu().numpy()
    prob = torch.softmax(out["mode_logits"][0, q, 0].float(), -1).cpu().numpy()
    anchor = out["anchor"][0, q, 0].float().cpu().numpy()
    return pred, prob, anchor


def draw(ax, scene, sample, slot, pred, prob, anchor, t0, H, title):
    for j in range(len(scene.seg_kind)):
        pts = scene.seg_pts[j][scene.seg_pt_mask[j]]
        col, lw = MAP_STYLE.get(int(scene.seg_kind[j]), ("#cccccc", 0.6))
        if len(pts) == 1:
            ax.plot(pts[:, 0], pts[:, 1], "o", color=col, ms=lw)
        else:
            ax.plot(pts[:, 0], pts[:, 1], "-", color=col, lw=lw, zorder=1)
    vis_t0 = sample["vis"][:, t0]
    others = [a for a in range(len(vis_t0)) if vis_t0[a] and a != slot]
    ax.plot(scene.pos[others, t0, 0], scene.pos[others, t0, 1], "s", color="#7a7a7a", ms=3, zorder=2)
    vis = sample["vis"][slot]
    hist = scene.pos[slot, : t0 + 1, :2]
    ax.plot(hist[vis, 0], hist[vis, 1], ".-", color="#1f5fbf", lw=1.6, ms=3, zorder=4, label="observed input")
    occ = sample["occ"][slot, : t0 + 1]
    if occ.any():
        seg = scene.pos[slot, max(0, np.argmax(occ) - 1): t0 + 1, :2]
        ax.plot(seg[:, 0], seg[:, 1], "--", color="#d03030", lw=1.4, zorder=4, label="hidden gap (GT, unseen)")
        ax.plot(*scene.pos[slot, t0, :2], "o", mfc="none", mec="#d03030", ms=8, zorder=6)
        ax.plot(anchor[0], anchor[1], "x", color="#d03030", ms=9, mew=2, zorder=6, label="estimated pose t=40")
    steps = np.arange(t0 + 1, min(C.NUM_STEPS, t0 + 1 + H))
    fv = scene.valid[slot, steps]
    fut = scene.pos[slot, steps, :2]
    ax.plot(fut[fv, 0], fut[fv, 1], "-", color="black", lw=2.0, zorder=5, label="GT future")
    err = np.linalg.norm(pred[:, : len(steps)] - fut[None], axis=-1)
    ade = np.where(fv[None], err, np.nan)
    ade = np.nanmean(ade, 1)
    best = int(np.nanargmin(ade))
    for k in range(pred.shape[0]):
        ax.plot(pred[k, : len(steps), 0], pred[k, : len(steps), 1], "-", color=MODE_COLORS[k % len(MODE_COLORS)],
                alpha=float(np.clip(0.25 + 0.75 * prob[k] / prob.max(), 0, 1)),
                lw=2.6 if k == best else 1.2, zorder=3)
    pts = np.concatenate([hist[vis], fut[fv], pred[:, : len(steps)].reshape(-1, 2)], 0)
    lo, hi = pts.min(0), pts.max(0)
    c, r = (lo + hi) / 2, max(15.0, (hi - lo).max() / 2 + 8.0)
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=7)
    return float(np.nanmin(ade))


def main():
    plt.rcParams["font.family"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {m: load_model(os.path.join(ROOT, "runs", "main", m, "last.pt"), device) for m in ("mamba", "gru")}
    src = D.SceneSource(D.list_shards(TEST), os.path.join(ROOT, "cache", "offidx"))
    sidx = scene_index(src)
    index_lines = ["# 사례 그림 (탐색적 분석)", "",
                   "선택 기준(시드 0, 코드에 고정): 과제마다 무작위 20개, Mamba가 가장 크게 앞선 10개, "
                   "GRU가 가장 크게 앞선 10개, 차량 회전 무작위 5개, 보행자 무작위 5개.",
                   "왼쪽 Mamba, 오른쪽 GRU. 파랑: 관측 입력, 빨간 점선: 가린 구간의 정답(모델은 보지 못함), "
                   "검정: 정답 미래, 색 선: 예측 6개 모드(진할수록 확률이 높음, 굵은 선이 최소 오차 모드).", ""]
    for mode in ("p1", "p2"):
        t0 = C.P1_T if mode == "p1" else C.P2_T
        H = C.FUTURE_STEPS if mode == "p1" else C.P2_FUTURE_STEPS
        rows = load_records(mode)
        chosen = select(rows, np.random.default_rng(0))
        os.makedirs(os.path.join(OUT, mode), exist_ok=True)
        index_lines += [f"## {mode.upper()}", ""]
        for n, (cat, r) in enumerate(chosen):
            sid, tid = r["key"]
            scene = process.process(src.raw(sidx[sid]))
            sample = D.make_eval_sample(scene, mode)
            slots = list(sample["pred_slots"])
            q = next(i for i, s in enumerate(slots) if int(scene.track_id[s]) == tid)
            slot = int(slots[q])
            fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
            for ax, m in zip(axes, ("mamba", "gru")):
                pred, prob, anchor = predict(models[m], sample, q, t0, device)
                name = "Mamba" if m == "mamba" else "GRU"
                v = r["m"] if m == "mamba" else r["g"]
                draw(ax, scene, sample, slot, pred, prob, anchor, t0, H, f"{name}  minADE {v:.2f} m")
            g = f", G={r['G'] / 10:.1f}s" if r.get("G") else ""
            fig.suptitle(f"{mode.upper()} | {cat} | {r['cls']}, {r['traj_type']}{g} | "
                         f"gap (Mamba-GRU) {r['d']:+.2f} m | {sid} / {tid}", fontsize=11)
            axes[0].legend(loc="lower left", fontsize=7, framealpha=0.8)
            fn = f"{cat}_{n:02d}_{sid}_{tid}.png"
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            fig.savefig(os.path.join(OUT, mode, fn), dpi=100)
            plt.close(fig)
            index_lines.append(f"- {cat}: d {r['d']:+.2f} m, {r['cls']}, {r['traj_type']}{g} — ![]({mode}/{fn})")
        index_lines.append("")
        print(f"{mode}: {len(chosen)} figures", flush=True)
    open(os.path.join(OUT, "index.md"), "w").write("\n".join(index_lines))


if __name__ == "__main__":
    main()
