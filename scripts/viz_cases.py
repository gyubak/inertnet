"""Case figures for the exploratory analysis (EDA). Selection rule is fixed in code (seed 0):

  per task (P1, P2):  random 20 agents; 10 where Mamba leads most (most negative minADE gap);
                      10 where GRU leads most; 5 random vehicle turns; 5 random pedestrians.

  python scripts/viz_cases.py      # -> runs/viz/{p1,p2}/*.png and runs/viz/index.md

Korean labels use NanumGothic from cache/fonts (downloaded once, git-ignored).
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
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
FONT_DIR = os.path.join(ROOT, "cache", "fonts")
# mode colours avoid blue (observed input), red (hidden gap) and black (ground truth)
MODE_COLORS = ("#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf")
MAP_STYLE = {C.MAP_LANE: ("#b0b0b0", 0.7), C.MAP_ROAD_LINE: ("#8a8a8a", 0.9), C.MAP_ROAD_EDGE: ("#3a3a3a", 1.5),
             C.MAP_CROSSWALK: ("#7aa6dc", 1.1), C.MAP_SPEED_BUMP: ("#dca67a", 1.1),
             C.MAP_DRIVEWAY: ("#c8c8c8", 0.7), C.MAP_STOP_SIGN: ("#c03030", 4.0)}
CAT_KO = {"random": "무작위", "mamba_ahead": "Mamba가 크게 앞선 사례", "gru_ahead": "GRU가 크게 앞선 사례",
          "vehicle_turn": "차량 회전", "pedestrian": "보행자"}
CLS_KO = {"vehicle": "차량", "pedestrian": "보행자", "cyclist": "자전거", "other": "기타"}
TYPE_KO = {"STATIONARY": "정지", "STRAIGHT": "직진", "STRAIGHT_LEFT": "직진(왼쪽으로 약간)",
           "STRAIGHT_RIGHT": "직진(오른쪽으로 약간)", "LEFT_TURN": "좌회전", "RIGHT_TURN": "우회전",
           "LEFT_U_TURN": "좌 U턴", "RIGHT_U_TURN": "우 U턴", None: "분류 불가"}

READ_ME = """# 사례 그림 (탐색적 분석)

## 그림 읽는 법

- 한 그림에 같은 장면을 두 번 그렸다. 왼쪽은 Mamba, 오른쪽은 GRU의 예측이다.
- **파란 선**: 모델이 입력으로 본 과거 궤적이다.
- **빨간 점선**(P2만): 가린 구간의 실제 궤적이다. 모델은 이 구간을 보지 못하였다. 빨간 ○는 예측 시점의 실제 위치, 빨간 ×는 모델이 추정한 위치이다.
- **검은 선**: 실제 미래 궤적(정답)이다.
- **색 선 6개**: 모델이 예측한 미래 궤적 후보 6개(모드)이다. 범례에 각 모드의 확률을 적었다. 선이 진할수록 확률이 높다. ★ 표시가 붙은 모드가 정답에 가장 가까운 모드이며, minADE는 이 모드의 평균 오차이다. 각 선 끝의 점이 예측 마지막 시점의 위치이다.
- **지도**: 진한 선은 모델이 입력으로 받은 지도 조각(최대 512개)이고, 옅은 선은 받지 못한 지도이다. 모델은 과거(t≤10)에 관측된 에이전트 근처의 지도만 받으므로, 빠르게 멀리 가는 차량의 앞쪽 도로는 입력에 없을 수 있다.
- **회색 네모**: 예측 시점에 보이는 주변 에이전트이다.
- **축**: 단위는 m이다. 원점은 t=10 시점의 자율주행차 위치이고 x축은 그 진행 방향이다.

## 선택 기준

시드 0으로 코드에 고정하였다. 과제마다 무작위 20개, Mamba가 가장 크게 앞선 10개, GRU가 가장 크게 앞선 10개,
차량 회전 무작위 5개, 보행자 무작위 5개이다. 앞선 정도는 에이전트별 minADE의 차이(Mamba − GRU)로 정하였다.
"""


def setup_font():
    for f in ("NanumGothic-Regular.ttf", "NanumGothic-Bold.ttf"):
        p = os.path.join(FONT_DIR, f)
        if os.path.exists(p):
            fm.fontManager.addfont(p)
    plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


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
            if sum(c[0] == cat for c in chosen) >= n:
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


def view_box(scene, sample, slot, t0, steps, preds):
    vis = sample["vis"][slot]
    hist = scene.pos[slot, : t0 + 1, :2][vis[: t0 + 1]]
    fut = scene.pos[slot, steps, :2][scene.valid[slot, steps]]
    pts = np.concatenate([hist, fut] + [p[:, : len(steps)].reshape(-1, 2) for p in preds], 0)
    lo, hi = pts.min(0) - 12.0, pts.max(0) + 12.0
    span = np.maximum(hi - lo, 30.0)
    c = (lo + hi) / 2
    return c - span / 2, c + span / 2


def draw(ax, raw, scene, sample, slot, pred, prob, anchor, t0, steps, box, title):
    lo, hi = box
    # map the model did not receive (light), then the segments it did receive (dark)
    for el in raw.map_elements:
        p = process.to_scene_frame(el.points, scene.origin[:2], scene.yaw)
        if len(p) > 1:
            ax.plot(p[:, 0], p[:, 1], "-", color="#e6e6e6", lw=0.6, zorder=0)
    for j in range(len(scene.seg_kind)):
        pts = scene.seg_pts[j][scene.seg_pt_mask[j]]
        col, lw = MAP_STYLE.get(int(scene.seg_kind[j]), ("#bbbbbb", 0.7))
        if len(pts) == 1:
            ax.plot(pts[:, 0], pts[:, 1], "o", color=col, ms=lw, zorder=1)
        else:
            ax.plot(pts[:, 0], pts[:, 1], "-", color=col, lw=lw, zorder=1)
    vis_t0 = sample["vis"][:, t0]
    others = [a for a in range(len(vis_t0)) if vis_t0[a] and a != slot]
    ax.plot(scene.pos[others, t0, 0], scene.pos[others, t0, 1], "s", color="#808080", ms=3.5, zorder=2)
    vis = sample["vis"][slot]
    hist = scene.pos[slot, : t0 + 1, :2]
    ax.plot(hist[vis[: t0 + 1], 0], hist[vis[: t0 + 1], 1], ".-", color="#1f5fbf", lw=2.0, ms=3, zorder=5)
    occ = sample["occ"][slot, : t0 + 1]
    if occ.any():
        seg = scene.pos[slot, max(0, int(np.argmax(occ)) - 1): t0 + 1, :2]
        ax.plot(seg[:, 0], seg[:, 1], "--", color="#d03030", lw=1.6, zorder=5)
        ax.plot(*scene.pos[slot, t0, :2], "o", mfc="none", mec="#d03030", ms=9, mew=1.5, zorder=7)
        ax.plot(anchor[0], anchor[1], "x", color="#d03030", ms=10, mew=2.2, zorder=7)
    fv = scene.valid[slot, steps]
    fut = scene.pos[slot, steps, :2]
    ax.plot(fut[fv, 0], fut[fv, 1], "-", color="black", lw=2.4, zorder=6)
    err = np.linalg.norm(pred[:, : len(steps)] - fut[None], axis=-1)
    ade = np.nanmean(np.where(fv[None], err, np.nan), 1)
    best = int(np.nanargmin(ade))
    order = np.argsort(-prob)
    handles = []
    for rank, k in enumerate(order):
        col = MODE_COLORS[rank]
        alpha = float(np.clip(0.3 + 0.7 * prob[k] / prob.max(), 0, 1))
        lw = 3.0 if k == best else 1.4
        tr = pred[k, : len(steps)]
        ax.plot(tr[:, 0], tr[:, 1], "-", color=col, alpha=alpha, lw=lw, zorder=4)
        ax.plot(tr[-1, 0], tr[-1, 1], "o", color=col, alpha=alpha, ms=4, zorder=4)
        star = " ★" if k == best else ""
        handles.append(Line2D([], [], color=col, alpha=alpha, lw=lw,
                              label=f"예측 모드 {rank + 1} (확률 {prob[k]:.0%}){star}"))
    ax.legend(handles=handles, loc="upper left", fontsize=8, framealpha=0.85, title="예측 궤적", title_fontsize=8)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m)", fontsize=9)
    ax.set_ylabel("y (m)", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_title(title, fontsize=11)
    ax.grid(color="#f0f0f0", lw=0.5, zorder=-1)


def common_legend(fig, p2: bool):
    items = [Line2D([], [], color="#1f5fbf", lw=2, marker=".", label="모델이 본 과거 궤적 (입력)")]
    if p2:
        items += [Line2D([], [], color="#d03030", lw=1.6, ls="--", label="가린 구간의 실제 궤적 (모델은 보지 못함)"),
                  Line2D([], [], color="#d03030", lw=0, marker="o", mfc="none", ms=8, label="예측 시점의 실제 위치"),
                  Line2D([], [], color="#d03030", lw=0, marker="x", ms=8, mew=2, label="모델이 추정한 위치")]
    items += [Line2D([], [], color="black", lw=2.4, label="실제 미래 궤적 (정답)"),
              Line2D([], [], color="#808080", lw=0, marker="s", ms=4, label="주변 에이전트"),
              Line2D([], [], color="#3a3a3a", lw=1.5, label="모델이 받은 지도"),
              Line2D([], [], color="#e6e6e6", lw=2, label="모델이 받지 못한 지도")]
    fig.legend(handles=items, loc="lower center", ncol=4, fontsize=9, frameon=False)


def main():
    setup_font()
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {m: load_model(os.path.join(ROOT, "runs", "main", m, "last.pt"), device) for m in ("mamba", "gru")}
    src = D.SceneSource(D.list_shards(TEST), os.path.join(ROOT, "cache", "offidx"))
    sidx = scene_index(src)
    lines = [READ_ME]
    for mode in ("p1", "p2"):
        t0 = C.P1_T if mode == "p1" else C.P2_T
        H = C.FUTURE_STEPS if mode == "p1" else C.P2_FUTURE_STEPS
        steps = np.arange(t0 + 1, min(C.NUM_STEPS, t0 + 1 + H))
        chosen = select(load_records(mode), np.random.default_rng(0))
        os.makedirs(os.path.join(OUT, mode), exist_ok=True)
        task = "P1 표준 예측 (1.1초 관측 → 8초 예측)" if mode == "p1" else "P2 가림 예측 (가린 뒤 t=40에서 5초 예측)"
        lines += [f"## {task}", ""]
        for n, (cat, r) in enumerate(chosen):
            sid, tid = r["key"]
            raw = src.raw(sidx[sid])
            scene = process.process(raw)
            sample = D.make_eval_sample(scene, mode)
            slots = list(sample["pred_slots"])
            q = next(i for i, s in enumerate(slots) if int(scene.track_id[s]) == tid)
            slot = int(slots[q])
            outs = {m: predict(models[m], sample, q, t0, device) for m in ("mamba", "gru")}
            box = view_box(scene, sample, slot, t0, steps, [outs[m][0] for m in outs])
            fig, axes = plt.subplots(1, 2, figsize=(15, 7.6))
            for ax, m in zip(axes, ("mamba", "gru")):
                pred, prob, anchor = outs[m]
                name = "Mamba" if m == "mamba" else "GRU"
                v = r["m"] if m == "mamba" else r["g"]
                draw(ax, raw, scene, sample, slot, pred, prob, anchor, t0, steps, box,
                     f"{name} 예측 — minADE {v:.2f} m")
            g = f", 가림 {r['G'] / 10:.1f}초" if r.get("G") else ""
            fig.suptitle(f"{task}  |  {CAT_KO[cat]}  |  {CLS_KO.get(r['cls'], r['cls'])}, "
                         f"{TYPE_KO.get(r['traj_type'], r['traj_type'])}{g}  |  "
                         f"차이(Mamba − GRU) {r['d']:+.2f} m", fontsize=12)
            common_legend(fig, mode == "p2")
            fig.tight_layout(rect=(0, 0.07, 1, 0.95))
            fn = f"{cat}_{n:02d}_{sid}_{tid}.png"
            fig.savefig(os.path.join(OUT, mode, fn), dpi=100, bbox_inches="tight")
            plt.close(fig)
            lines.append(f"### {CAT_KO[cat]} — {CLS_KO.get(r['cls'], r['cls'])}, "
                         f"{TYPE_KO.get(r['traj_type'], r['traj_type'])}{g}, 차이 {r['d']:+.2f} m\n\n![]({mode}/{fn})\n")
        print(f"{mode}: {len(chosen)} figures", flush=True)
    open(os.path.join(OUT, "index.md"), "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
