"""Figures for the blog report (docs: 1-inertnet.md).

  python scripts/report_figures.py --out /root/assets/img/inertnet

Reads runs/test/judgement.json, runs/test/*/p2_gates.npz, runs/eda1/report.json and copies
two case figures from runs/viz.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COL = {"mamba": "#d9622b", "gru": "#3b6fb6"}
NAME = {"mamba": "Mamba", "gru": "GRU"}
CASES = {"fig4_case_p1.png": "runs/viz/p1/mamba_ahead_20_6191273ded998ed3_646.png",
         "fig5_case_p2.png": "runs/viz/p2/vehicle_turn_40_f9241913835b2933_692.png"}


def font():
    for f in ("NanumGothic-Regular.ttf", "NanumGothic-Bold.ttf"):
        p = os.path.join(ROOT, "cache", "fonts", f)
        if os.path.exists(p):
            fm.fontManager.addfont(p)
    plt.rcParams["font.family"] = ["NanumGothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def fig_main(j, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
    ax = axes[0]
    x = np.arange(2)
    w = 0.36
    for i, m in enumerate(("mamba", "gru")):
        vals = [j["p1"]["primary"][m], j["p2"]["primary"][m]]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, color=COL[m], label=NAME[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    for k, mode in enumerate(("p1", "p2")):
        p = j[mode]["primary"]
        ax.text(k, max(p["mamba"], p["gru"]) + 0.17, f"{p['d_mean'] / p['gru']:+.1%}", ha="center", fontsize=10,
                fontweight="bold")
    ax.set_xticks(x, ["P1 표준 예측\n(8초)", "P2 가림 예측\n(5초)"])
    ax.set_ylabel("minADE₆ (m)")
    ax.set_ylim(0, 1.95)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("(a) 주 지표", fontsize=11)
    ax = axes[1]
    G = sorted(int(g) for g in j["p2"]["by_G"])
    for m in ("mamba", "gru"):
        ax.plot([g / 10 for g in G], [j["p2"]["by_G"][str(g)]["minADE"][m] for g in G], "o-", color=COL[m],
                label=NAME[m], lw=2)
    ax.set_xticks([g / 10 for g in G])
    ax.set_xlabel("가림 길이 G (초)")
    ax.set_ylabel("P2 minADE₆ (m)")
    ax.legend(frameon=False)
    ax.set_title("(b) P2 가림 길이별", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_main.png"), dpi=150)
    plt.close(fig)


def fig_gates(out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, m in zip(axes, ("mamba", "gru")):
        g = np.load(os.path.join(ROOT, "runs", "test", m, "p2_gates.npz"))
        pre, occ = g["pre"], g["occ"]                  # [N, L, 10], [N, L, 20]
        L = pre.shape[1]
        xs = np.r_[np.arange(-10, 0), np.arange(1, 21)]
        for l in range(L):
            prof = np.r_[np.nanmean(pre[:, l], 0), np.nanmean(occ[:, l], 0)]
            ax.plot(xs, prof, "-", color=cmap(l / (L - 1)), lw=2 if l else 1.2, ls="-" if l else "--",
                    label=f"{l + 1}층")
        ax.axvspan(0.5, 20.5, color="#f2f2f2", zorder=-1)
        ax.axvline(0.5, color="#999999", lw=0.8)
        ax.set_xlabel("가림 시작 기준 스텝 (음수: 가림 직전, 양수: 가림 중)")
        ax.set_title(f"{NAME[m]}", fontsize=11)
        ax.set_xlim(-10, 20.5)
    axes[0].set_ylabel("유지율 (채널 평균)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_gates.png"), dpi=150)
    plt.close(fig)


def fig_eda(r, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for mode, col, lab in (("p1", "#555555", "P1"), ("p2", "#b03a2e", "P2")):
        ks = sorted(int(k[6:-1]) for k in r[mode] if k.startswith("D_err@"))
        rel = [-r[mode][f"D_err@{k}s"]["rel"] * 100 for k in ks]
        gru = [r[mode][f"D_err@{k}s"]["gru"] for k in ks]
        lo = [-r[mode][f"D_err@{k}s"]["ci95"][1] / g * 100 for k, g in zip(ks, gru)]
        hi = [-r[mode][f"D_err@{k}s"]["ci95"][0] / g * 100 for k, g in zip(ks, gru)]
        ax.fill_between(ks, lo, hi, color=col, alpha=0.15)
        ax.plot(ks, rel, "o-", color=col, label=lab, lw=2)
    ax.set_xlabel("예측 시점 (초)")
    ax.set_ylabel("Mamba의 오차 감소 (%, GRU 대비)")
    ax.set_ylim(0, 14)
    ax.legend(frameon=False)
    ax.set_title("(a) 예측 시점별 상대 격차 (95% 구간)", fontsize=11)
    ax = axes[1]
    p2 = r["p2"]
    total = -p2["minADE"]["d"]
    pred = -p2["A_minADE_gtanchor"]["d"]
    anc = total - pred
    ax.bar([0], [pred], color="#7f8c8d", label=f"미래 예측 ({pred:.3f} m)")
    ax.bar([0], [anc], bottom=[pred], color="#e0a96d", label=f"가린 동안의 위치 추정 ({anc:.3f} m)")
    ax.text(0, total + 0.004, f"전체 {total:.3f} m", ha="center", fontsize=10)
    ax.set_xlim(-1, 1)
    ax.set_xticks([])
    ax.set_ylabel("P2 minADE₆ 격차 (m)")
    ax.set_ylim(0, 0.16)
    ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    ax.set_title("(b) P2 격차의 분해", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_eda.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/root/assets/img/inertnet")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    font()
    j = json.load(open(os.path.join(ROOT, "runs", "test", "judgement.json")))
    r = json.load(open(os.path.join(ROOT, "runs", "eda1", "report.json")))
    fig_main(j, a.out)
    fig_gates(a.out)
    fig_eda(r, a.out)
    for dst, src in CASES.items():
        shutil.copy(os.path.join(ROOT, src), os.path.join(a.out, dst))
    shutil.copy(os.path.join(ROOT, CASES["fig5_case_p2.png"]), os.path.join(a.out, "thumb.png"))
    print(sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
