"""PLAN 5: the single test-set evaluation (PREREG rule 6) and the 8.2 verdict.

  python scripts/run_test.py

Refuses to run unless
  * both main runs finished their step count (runs/orchestrator/state.json),
  * the test set has not been evaluated before (runs/test/DONE),
  * local main has no commits missing from origin/main (the pilot record must be
    public before the test set is seen; override with --allow-unpushed).

Writes runs/test/{gru,mamba}/ (p1.jsonl, p2.jsonl, p2_gates.npz, 9.3 frame
conditions, summary.json), runs/test/judgement.json and runs/test/DONE.

--dry-run evaluates the given checkpoints on another split (e.g. dev) into
another directory, skipping every guard; it never writes runs/test.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST = "/root/dataset/womd/splits/test"
FRAME_MODES = ["even", "even_dt2", "odd_missing"]     # 9.3 (even_dt2 is skipped for GRU)


def log(path, msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


def git(*args) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def check_guards(a, out):
    if os.path.exists(os.path.join(out, "DONE")):
        sys.exit(f"test set already evaluated ({out}/DONE). PREREG rule 6: evaluate once.")
    state = json.load(open(os.path.join(ROOT, "runs", "orchestrator", "state.json")))["done"]
    steps = state["summary"]["main_steps"]
    for m in ("gru", "mamba"):
        if f"main:{m}" not in state:
            sys.exit(f"main training of {m} has not finished")
        last = None
        with open(os.path.join(ROOT, "runs", "main", m, "log.jsonl")) as f:
            for line in f:
                if line.strip():
                    last = json.loads(line)
        if not last or last.get("step") != steps:
            sys.exit(f"main run {m} ended at step {last and last.get('step')}, expected {steps}")
    if not a.allow_unpushed:
        try:
            git("fetch", "-q", "origin")
            ahead = int(git("rev-list", "--count", "origin/main..main"))
        except subprocess.CalledProcessError as e:
            sys.exit(f"could not compare with origin/main ({e}); use --allow-unpushed to skip")
        if ahead:
            sys.exit(f"main has {ahead} commit(s) not on origin/main. Push first (git push origin main) "
                     "so the pre-test records are public, or pass --allow-unpushed.")
    return steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=TEST)
    p.add_argument("--out", default=os.path.join(ROOT, "runs", "test"))
    p.add_argument("--gru-ckpt", default=os.path.join(ROOT, "runs", "main", "gru", "last.pt"))
    p.add_argument("--mamba-ckpt", default=os.path.join(ROOT, "runs", "main", "mamba", "last.pt"))
    p.add_argument("--seed-metrics", default=os.path.join(ROOT, "runs", "pilot", "seed_metrics.json"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--allow-unpushed", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--max-batches", type=int, default=0, help="dry run only")
    a = p.parse_args()

    if a.dry_run:
        if os.path.abspath(a.out) == os.path.join(ROOT, "runs", "test") or os.path.abspath(a.data) == TEST:
            sys.exit("--dry-run must use another --data split and another --out directory")
        steps = None
    else:
        if a.max_batches:
            sys.exit("--max-batches is for --dry-run only")
        steps = check_guards(a, a.out)
    os.makedirs(a.out, exist_ok=True)
    lp = os.path.join(a.out, "run.log")
    head = git("rev-parse", "HEAD")
    log(lp, f"start: data {a.data}, commit {head}, main steps {steps}, dry_run {a.dry_run}")

    for m, ck in (("gru", a.gru_ckpt), ("mamba", a.mamba_ckpt)):
        out = os.path.join(a.out, m)
        cmd = [sys.executable, "-m", "inertnet.eval.evaluate", "--ckpt", ck, "--data", a.data, "--out", out,
               "--modes", "p1", "p2", "--frame-modes", *FRAME_MODES, "--workers", str(a.workers),
               "--index-cache", os.path.join(ROOT, "cache", "offidx")]
        if a.max_batches:
            cmd += ["--max-batches", str(a.max_batches)]
        log(lp, f"evaluate {m}: {ck}")
        with open(os.path.join(a.out, f"evaluate_{m}.log"), "w") as f:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if rc != 0:
            log(lp, f"evaluate {m} FAILED (exit {rc}); see evaluate_{m}.log")
            sys.exit(1)
        s = json.load(open(os.path.join(out, "summary.json")))
        log(lp, f"evaluate {m} done: P1 {s['p1']['num_scenes']} scenes / {s['p1']['num_agents']} agents, "
                f"P2 {s['p2']['num_scenes']} scenes / {s['p2']['num_agents']} agents")

    jp = os.path.join(a.out, "judgement.json")
    cmd = [sys.executable, "-m", "inertnet.eval.judge", "--mamba", os.path.join(a.out, "mamba"),
           "--gru", os.path.join(a.out, "gru"), "--seed-metrics", a.seed_metrics, "--out", jp]
    with open(os.path.join(a.out, "judge.log"), "w") as f:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        log(lp, f"judge FAILED (exit {rc}); see judge.log")
        sys.exit(1)
    log(lp, f"judgement written: {jp}")
    if not a.dry_run:
        with open(os.path.join(a.out, "DONE"), "w") as f:
            json.dump({"at": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}", "commit": head,
                       "gru_ckpt": a.gru_ckpt, "mamba_ckpt": a.mamba_ckpt}, f, indent=1)
    log(lp, "done")


if __name__ == "__main__":
    main()
