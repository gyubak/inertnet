"""Collect the dev-set primary metrics of the three pilot seeds (PREREG 6, 8.2).

  python scripts/collect_seed_metrics.py \
      --mamba runs/pilot_mamba_s0/dev runs/pilot_mamba_s1/dev runs/pilot_mamba_s2/dev \
      --gru   runs/pilot_gru_s0/dev   runs/pilot_gru_s1/dev   runs/pilot_gru_s2/dev \
      --out seed_metrics.json

Each directory is an ``inertnet.eval.evaluate`` output on the dev set.
"""
import argparse
import json
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mamba", nargs=3, required=True)
    p.add_argument("--gru", nargs=3, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    res = {}
    for name, dirs in (("mamba", a.mamba), ("gru", a.gru)):
        res[name] = {"p1": [], "p2": [], "dirs": dirs}
        for d in dirs:
            s = json.load(open(os.path.join(d, "summary.json")))
            res[name]["p1"].append(s["p1"]["minADE"])
            res[name]["p2"].append(s["p2"]["minADE"])
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
