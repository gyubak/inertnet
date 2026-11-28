"""Aggregation (7.5), pre-check (8.1), paired bootstrap verdict (8.2),
breakdowns (7.2, 7.4) and gate summary (9.1).

  python -m inertnet.eval.judge --mamba runs/main_mamba/test --gru runs/main_gru/test \
      --seed-metrics pilot_seed_metrics.json --out judgement.json

``--seed-metrics`` holds the dev-set primary metrics of the three pilot seeds
(6, δ measurement): {"mamba": {"p1": [..3], "p2": [..3]}, "gru": {...}}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np

from .metrics import GROUPS

PRIMARY = {"p1": "minADE", "p2": "minADE"}
CV_KEY = "cv_ADE"
N_BOOT = 10_000
CI_LEVEL = 0.975          # Bonferroni over the two primary metrics
BOOT_SEED = 0


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))


def scene_values(records: list[dict], key: str, keep=None) -> dict[str, float]:
    """Per-scene mean of ``key`` over agents with a finite value (7.5)."""
    acc = defaultdict(list)
    for r in records:
        if keep is not None and not keep(r):
            continue
        v = r.get(key)
        if _finite(v):
            acc[r["scenario_id"]].append(float(v))
    return {s: float(np.mean(v)) for s, v in acc.items()}


def scene_mean_of(records: list[dict], key: str, keep=None) -> float:
    v = scene_values(records, key, keep)
    return float(np.mean(list(v.values()))) if v else float("nan")


def paired_scene_diff(rec_a: list[dict], rec_b: list[dict], key: str, keep=None):
    """Per-scene d = mean_a - mean_b over agents valid in both (matched by scene, track)."""
    ib = {(r["scenario_id"], r["track_id"]): r for r in rec_b}
    acc_a, acc_b = defaultdict(list), defaultdict(list)
    for r in rec_a:
        o = ib.get((r["scenario_id"], r["track_id"]))
        if o is None or (keep is not None and not keep(r)):
            continue
        if _finite(r.get(key)) and _finite(o.get(key)):
            acc_a[r["scenario_id"]].append(r[key])
            acc_b[r["scenario_id"]].append(o[key])
    scenes = sorted(acc_a)
    a = np.array([np.mean(acc_a[s]) for s in scenes])
    b = np.array([np.mean(acc_b[s]) for s in scenes])
    return scenes, a, b


def bootstrap_ci(d: np.ndarray, n_boot: int = N_BOOT, level: float = CI_LEVEL, seed: int = BOOT_SEED):
    """Paired scene bootstrap of mean(d): (mean, lo, hi) percentile interval."""
    rng = np.random.default_rng(seed)
    n = len(d)
    means = np.empty(n_boot)
    for i in range(0, n_boot, 1000):
        idx = rng.integers(0, n, size=(min(1000, n_boot - i), n))
        means[i:i + idx.shape[0]] = d[idx].mean(1)
    a = (1.0 - level) / 2.0
    return float(d.mean()), float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def equivalence_delta(dev_mamba: list[float], dev_gru: list[float], test_gru_mean: float) -> float:
    """δ = 1.96 sqrt(σ_M² + σ_G²) x test GRU mean, σ = sample std / mean of the 3 seeds (8.2)."""
    def rel(v):
        v = np.asarray(v, float)
        return float(v.std(ddof=1) / v.mean())
    return 1.96 * math.sqrt(rel(dev_mamba) ** 2 + rel(dev_gru) ** 2) * test_gru_mean


def verdict(lo: float, hi: float, delta: float | None) -> str:
    inside = delta is not None and -delta <= lo and hi <= delta
    if lo > 0 or hi < 0:
        direction = "GRU lower" if lo > 0 else "Mamba lower"
        return f"{direction}; difference confirmed but smaller than delta" if inside else direction
    if inside:
        return "no practical difference"
    return "undetermined"


def judge_metric(rec_m, rec_g, key, delta=None, keep=None) -> dict:
    scenes, a, b = paired_scene_diff(rec_m, rec_g, key, keep)
    if len(scenes) == 0:
        return {"n_scenes": 0}
    mean, lo, hi = bootstrap_ci(a - b)
    return {"n_scenes": len(scenes), "mamba": float(a.mean()), "gru": float(b.mean()),
            "d_mean": mean, "ci_lo": lo, "ci_hi": hi, "delta": delta,
            "verdict": verdict(lo, hi, delta)}


def tertile_edges(records: list[dict], key: str = CV_KEY):
    v = np.array([r[key] for r in records if _finite(r.get(key))])
    return [float(x) for x in np.quantile(v, [1 / 3, 2 / 3])]


def gate_summary(npz_path: str) -> dict:
    """9.1: per layer, agent-level mean retention before / during the gap."""
    g = np.load(npz_path)
    pre = np.nanmean(g["pre"], -1)                 # [N, L]
    occ = np.nanmean(g["occ"], -1)                 # [N, L]
    out = {}
    for l in range(pre.shape[1]):
        def q(x):
            return [float(v) for v in np.nanquantile(x, [0.25, 0.5, 0.75])]
        out[f"layer{l + 1}"] = {"pre_q25_med_q75": q(pre[:, l]), "occ_q25_med_q75": q(occ[:, l]),
                                "diff_q25_med_q75": q(occ[:, l] - pre[:, l])}
    return out


def report(dir_m: str, dir_g: str, seed_metrics: dict | None) -> dict:
    out: dict = {}
    for mode in ("p1", "p2"):
        rm, rg = load_jsonl(os.path.join(dir_m, f"{mode}.jsonl")), load_jsonl(os.path.join(dir_g, f"{mode}.jsonl"))
        key = PRIMARY[mode]
        res: dict = {}
        cv = scene_mean_of(rg, CV_KEY)
        res["cv_baseline"] = cv
        res["precheck_8_1"] = {"mamba": scene_mean_of(rm, key) < cv, "gru": scene_mean_of(rg, key) < cv}
        gru_mean = scene_mean_of(rg, key)
        delta = None
        if seed_metrics:
            delta = equivalence_delta(seed_metrics["mamba"][mode], seed_metrics["gru"][mode], gru_mean)
        res["primary"] = judge_metric(rm, rg, key, delta)
        # secondary metrics: means only
        sec = [k for k in rg[0] if k.startswith("err@") or k in ("minFDE", "pos_err", "vel_err", "heading_err")]
        cv_of = {"minFDE": "cv_FDE", "pos_err": "cv_pos_err"}
        res["secondary"] = {}
        for k in sec:
            ck = cv_of.get(k, "cv_" + k if k.startswith("err@") else None)
            res["secondary"][k] = {"mamba": scene_mean_of(rm, k), "gru": scene_mean_of(rg, k),
                                   "cv": scene_mean_of(rg, ck) if ck else None}
        if mode == "p2":
            res["by_G"] = {}
            for G in sorted({r["G"] for r in rg}):
                keep = (lambda r, G=G: r["G"] == G)
                res["by_G"][G] = {k: {"mamba": scene_mean_of(rm, k, keep), "gru": scene_mean_of(rg, k, keep)}
                                  for k in ["minADE", "minFDE", "pos_err", "vel_err", "heading_err"] + sec}
        # 7.4 trajectory-type groups
        n = len(rg)
        res["by_type"] = {}
        for grp in GROUPS:
            keep = (lambda r, grp=grp: r.get("type_group") == grp)
            res["by_type"][grp] = {"share": sum(keep(r) for r in rg) / max(1, n),
                                   "mamba": scene_mean_of(rm, key, keep), "gru": scene_mean_of(rg, key, keep),
                                   "cv": scene_mean_of(rg, CV_KEY, keep)}
        # 7.4 constant-velocity tertiles (hardest tertile gets the 8.2 rule as secondary)
        e1, e2 = tertile_edges(rg)
        bins = {"easy": lambda r: r.get(CV_KEY, np.nan) <= e1,
                "mid": lambda r: e1 < r.get(CV_KEY, np.nan) <= e2,
                "hard": lambda r: r.get(CV_KEY, np.nan) > e2}
        res["cv_tertiles"] = {"edges": [e1, e2]}
        for name, keep in bins.items():
            k2 = (lambda r, keep=keep: _finite(r.get(CV_KEY)) and keep(r))
            res["cv_tertiles"][name] = {"mamba": scene_mean_of(rm, key, k2), "gru": scene_mean_of(rg, key, k2)}
            if name == "hard":
                res["cv_tertiles"][name]["judgement"] = judge_metric(rm, rg, key, delta, k2)
        out[mode] = res
    for name, d in (("mamba", dir_m), ("gru", dir_g)):
        gp = os.path.join(d, "p2_gates.npz")
        if os.path.exists(gp):
            out.setdefault("gates_9_1", {})[name] = gate_summary(gp)
    out["h1_judged"] = all(all(out[m]["precheck_8_1"].values()) for m in ("p1", "p2"))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mamba", required=True)
    p.add_argument("--gru", required=True)
    p.add_argument("--seed-metrics", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    sm = json.load(open(a.seed_metrics)) if a.seed_metrics else None
    r = report(a.mamba, a.gru, sm)
    with open(a.out, "w") as f:
        json.dump(r, f, indent=1)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
