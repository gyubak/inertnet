"""PLAN 3: fix the grad-clip threshold (PREREG 13).

Run both models once without clipping and with per-step logging, e.g.

  python -m inertnet.train.trainer --model gru   --grad-clip 0 --log-every 1 \
      --steps 1000 --warmup 200 --lr 2e-4 --seed 0 --out runs/clipmeasure_gru   ...
  python -m inertnet.train.trainer --model mamba --grad-clip 0 --log-every 1 \
      --steps 1000 --warmup 200 --lr 2e-4 --seed 0 --out runs/clipmeasure_mamba ...

then

  python scripts/grad_clip_from_logs.py runs/clipmeasure_gru runs/clipmeasure_mamba

clip = GRAD_CLIP_MULTIPLE (5) x max over the two models of the median
pre-clip gradient norm over the steps after warmup. Both models use this value.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from inertnet import constants as C  # noqa: E402


def median_after_warmup(run_dir: str) -> tuple[float, int]:
    cfg = json.load(open(os.path.join(run_dir, "run.json")))["config"]
    assert cfg["grad_clip"] == 0, f"{run_dir}: measurement run must have --grad-clip 0"
    assert cfg["log_every"] == 1, f"{run_dir}: measurement run must log every step"
    g = [r["grad_norm"] for r in map(json.loads, open(os.path.join(run_dir, "log.jsonl")))
         if "grad_norm" in r and r["step"] > cfg["warmup"]]
    return float(np.median(g)), len(g)


def main():
    meds = {d: median_after_warmup(d) for d in sys.argv[1:]}
    for d, (m, n) in meds.items():
        print(f"{d}: median pre-clip grad norm {m:.3f} over {n} steps")
    clip = C.GRAD_CLIP_MULTIPLE * max(m for m, _ in meds.values())
    print(json.dumps({"grad_clip": clip, "medians": {d: m for d, (m, _) in meds.items()}}))


if __name__ == "__main__":
    main()
