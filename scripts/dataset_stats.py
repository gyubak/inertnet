"""Dataset statistics needed before training.

  python scripts/dataset_stats.py --split train=/root/dataset/womd/training \
      --split dev=/root/dataset/womd/dev --split test=/root/dataset/womd/validation \
      --out stats.json

* 4.3 slot count: max number of tracks per scene in the *train* split (cap 300),
  and how many scenes of each split exceed the cap.
* 7.4 per-set trajectory-type shares of tracks_to_predict over t=10..90.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from inertnet import constants as C  # noqa: E402
from inertnet.data import dataset as D, scenario, tfrecord  # noqa: E402
from inertnet.data.scenario import HEADING, VX, VY, X, Y  # noqa: E402
from inertnet.eval import metrics as M  # noqa: E402


def shard_stats(path: str) -> dict:
    n_agents, types = [], Counter()
    for rec in tfrecord.iter_records(path):
        r = scenario.parse_scenario(rec)
        n_agents.append(r.num_agents)
        for i in r.tracks_to_predict:
            t = M.classify_track(C.CURRENT_T, r.states[i][:, [X, Y]], r.states[i][:, [VX, VY]],
                                 r.states[i][:, HEADING], r.valid[i])
            types[M.TYPE_GROUP[t] if t else "unclassified"] += 1
    return {"n_agents": n_agents, "types": dict(types)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", action="append", required=True, help="name=dir_or_glob")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    res = {}
    for spec in a.split:
        name, where = spec.split("=", 1)
        shards = D.list_shards(where)
        with ProcessPoolExecutor(a.workers) as ex:
            parts = list(ex.map(shard_stats, shards))
        n = np.concatenate([q["n_agents"] for q in parts])
        types = Counter()
        for q in parts:
            types.update(q["types"])
        tot = sum(types.values())
        res[name] = {
            "shards": len(shards), "scenes": int(len(n)),
            "agents_per_scene": {"mean": float(n.mean()), "p99": float(np.percentile(n, 99)), "max": int(n.max())},
            "scenes_over_cap": int((n > C.MAX_SLOTS_CAP).sum()),
            "ttp_type_counts": dict(types),
            "ttp_type_share": {k: v / tot for k, v in types.items()},
        }
        print(name, json.dumps(res[name]))
    if "train" in res:
        res["num_slots_4_3"] = min(C.MAX_SLOTS_CAP, res["train"]["agents_per_scene"]["max"])
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k == "num_slots_4_3"}))


if __name__ == "__main__":
    main()
