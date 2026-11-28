"""Unattended run of PLAN 4 (pilot) and PLAN 5 main training. Stops before the test set.

  nohup setsid python scripts/orchestrate.py --grad-clip 850.95 > runs/orchestrator/stdout.log 2>&1 &

Stages (each skipped when already done, so re-running resumes):
  1. pilot lr runs   : {gru, mamba} x lr {1e-4, 2e-4, 4e-4}, seed 0, 2,000 steps, warmup 200, dev loss
  2. lr selection    : lowest dev loss, ties -> smaller lr (PREREG 6)
  3. pilot seed runs : chosen lr, seeds 1 and 2
  4. dev evaluation  : P1/P2 on the dev set for seeds 0, 1, 2 (δ measurement, 8.2)
  5. summary         : seed metrics, throughput, main-training step count (10 h of the slower model)
  6. record          : PREREG 13 row + PLAN 4 ticks, git commit (before main training)
  7. main training   : each model once, seed 0, chosen lr, warmup 1,000
The test set is never touched here.

Progress: runs/STATUS.md (refreshed every minute), runs/orchestrator/events.log.
Exit codes: 0 done, 3 a run diverged (PREREG 11 needs a decision), 4 disk low, 1 other error.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from inertnet import constants as C  # noqa: E402

MODELS = ("gru", "mamba")
PILOT_LRS = (1e-4, 2e-4, 4e-4)
PILOT_STEPS, PILOT_WARMUP = 2000, 200
MAIN_HOURS = 10
MIN_FREE_GB = 3.0
MAX_RETRIES = 2
GIT_ID = ["-c", "user.name=acrodrive", "-c", "user.email=bgh10511@naver.com"]


def now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Orchestrator:
    def __init__(self, a):
        self.a = a
        self.out = os.path.join(ROOT, a.out)
        self.odir = os.path.join(self.out, "orchestrator")
        os.makedirs(self.odir, exist_ok=True)
        self.state_path = os.path.join(self.odir, "state.json")
        self.state = json.load(open(self.state_path)) if os.path.exists(self.state_path) else {"done": {}}
        self.current: dict | None = None
        self.lock = threading.Lock()

    # ------------------------------------------------------------ logging
    def event(self, kind: str, msg: str):
        line = f"{now()} [{kind}] {msg}"
        with open(os.path.join(self.odir, "events.log"), "a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def save_state(self):
        tmp = self.state_path + ".tmp"
        json.dump(self.state, open(tmp, "w"), indent=1)
        os.replace(tmp, self.state_path)

    def mark(self, key: str, info: dict):
        self.state["done"][key] = {"at": now(), **info}
        self.save_state()

    def free_gb(self) -> float:
        return shutil.disk_usage(ROOT).free / 2**30

    def check_disk(self):
        if self.free_gb() < MIN_FREE_GB:
            self.event("ERROR", f"disk free {self.free_gb():.1f} GB < {MIN_FREE_GB} GB, stopping")
            sys.exit(4)

    # ------------------------------------------------------------ training
    def run_dir(self, kind, model, lr, seed):
        return os.path.join(self.out, kind, f"{model}_lr{lr:g}_s{seed}" if kind == "pilot" else model)

    def train(self, key, model, lr, seed, steps, warmup, out, dev: bool, save_every: int):
        if key in self.state["done"]:
            return
        self.check_disk()
        a = self.a
        cmd = [sys.executable, "-m", "inertnet.train.trainer", "--model", model,
               "--train", a.train, "--out", out, "--steps", str(steps), "--warmup", str(warmup),
               "--lr", str(lr), "--seed", str(seed), "--grad-clip", str(a.grad_clip),
               "--workers", str(a.workers), "--log-every", "50", "--save-every", str(save_every),
               "--index-cache", os.path.join(ROOT, "cache", "offidx")]
        cmd += ["--compile"] if a.compile else ["--no-compile"]
        if dev:
            cmd += ["--dev", a.dev]
            if a.dev_max_scenes:
                cmd += ["--dev-max-scenes", str(a.dev_max_scenes)]
        if a.d_model:
            cmd += ["--d-model", str(a.d_model), "--n-layers", "2"]
        for attempt in range(MAX_RETRIES + 1):
            self.event("STAGE_START", f"{key} (attempt {attempt + 1}) -> {os.path.relpath(out, ROOT)}")
            with self.lock:
                self.current = {"key": key, "out": out, "steps": steps, "started": time.time()}
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "stdout.log"), "a") as lf:
                rc = subprocess.call(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
            last = self.last_log(out)
            if rc == 0 and last and last.get("step") == steps:
                info = {"out": os.path.relpath(out, ROOT), "final": {k: last.get(k) for k in
                        ("loss", "gt_vis", "gt_occ", "traj", "mode", "grad_norm", "mode_win_share")}}
                dl = os.path.join(out, "dev_loss.json")
                if dev:
                    if not os.path.exists(dl):
                        self.event("ERROR", f"{key}: dev_loss.json missing")
                        sys.exit(1)
                    info["dev_loss"] = json.load(open(dl))["dev_loss"]
                self.mark(key, info)
                extra = f", dev_loss {info['dev_loss']:.4f}" if dev else ""
                self.event("STAGE_DONE", f"{key}: step {steps}, loss {last.get('loss'):.3f}{extra}")
                return
            if rc == 3:
                self.event("DIVERGED", f"{key}: non-finite loss at step {last.get('step') if last else '?'}; "
                                       "PREREG 11 needs a decision (halve lr for both models)")
                sys.exit(3)
            self.event("RETRY" if attempt < MAX_RETRIES else "ERROR",
                       f"{key}: exit code {rc}, last step {last.get('step') if last else None}; "
                       f"see {os.path.relpath(out, ROOT)}/stdout.log")
            time.sleep(30)
        sys.exit(1)

    @staticmethod
    def last_log(out):
        p = os.path.join(out, "log.jsonl")
        if not os.path.exists(p):
            return None
        last = None
        with open(p) as f:
            for line in f:
                if line.strip():
                    try:
                        last = json.loads(line)
                    except json.JSONDecodeError:
                        pass
        return last

    # ------------------------------------------------------------ eval
    def dev_eval(self, key, run_dir):
        if key in self.state["done"]:
            return
        self.check_disk()
        a = self.a
        out = os.path.join(run_dir, "dev_eval")
        cmd = [sys.executable, "-m", "inertnet.eval.evaluate", "--ckpt", os.path.join(run_dir, "last.pt"),
               "--data", a.dev, "--out", out, "--modes", "p1", "p2", "--workers", str(a.workers),
               "--index-cache", os.path.join(ROOT, "cache", "offidx")]
        if a.eval_max_batches:
            cmd += ["--max-batches", str(a.eval_max_batches)]
        self.event("STAGE_START", f"{key}")
        with self.lock:
            self.current = {"key": key, "out": out, "steps": None, "started": time.time()}
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "stdout.log"), "w") as lf:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
        sp = os.path.join(out, "summary.json")
        if rc != 0 or not os.path.exists(sp):
            self.event("ERROR", f"{key}: evaluation failed (exit {rc}); see {os.path.relpath(out, ROOT)}/stdout.log")
            sys.exit(1)
        s = json.load(open(sp))
        self.mark(key, {"p1_minADE": s["p1"]["minADE"], "p2_minADE": s["p2"]["minADE"]})
        self.event("STAGE_DONE", f"{key}: P1 minADE {s['p1']['minADE']:.3f}, P2 minADE {s['p2']['minADE']:.3f}")

    # ------------------------------------------------------------ main flow
    def run(self):
        a = self.a
        self.event("START", f"orchestrator pid {os.getpid()}, grad clip {a.grad_clip}, out {a.out}")
        # 1. lr runs
        for m in MODELS:
            for lr in PILOT_LRS:
                self.train(f"pilot:{m}:lr{lr:g}:s0", m, lr, 0, a.pilot_steps, a.pilot_warmup,
                           self.run_dir("pilot", m, lr, 0), dev=True, save_every=a.pilot_steps)
        # 2. lr selection
        if "select_lr" not in self.state["done"]:
            sel = {}
            for m in MODELS:
                losses = {lr: self.state["done"][f"pilot:{m}:lr{lr:g}:s0"]["dev_loss"] for lr in PILOT_LRS}
                best = min(PILOT_LRS, key=lambda lr: (losses[lr], lr))      # ties -> smaller lr
                sel[m] = {"lr": best, "dev_loss": {f"{lr:g}": v for lr, v in losses.items()}}
            json.dump(sel, open(os.path.join(self.out, "pilot", "selection.json"), "w"), indent=1)
            self.mark("select_lr", sel)
            self.event("STAGE_DONE", "select_lr: " + ", ".join(f"{m} lr {sel[m]['lr']:g}" for m in MODELS))
        sel = self.state["done"]["select_lr"]
        # 3. seed runs
        for m in MODELS:
            lr = sel[m]["lr"]
            for seed in (1, 2):
                self.train(f"pilot:{m}:lr{lr:g}:s{seed}", m, lr, seed, a.pilot_steps, a.pilot_warmup,
                           self.run_dir("pilot", m, lr, seed), dev=False, save_every=a.pilot_steps)
        # 4. dev evaluation
        for m in MODELS:
            lr = sel[m]["lr"]
            for seed in (0, 1, 2):
                self.dev_eval(f"deveval:{m}:s{seed}", self.run_dir("pilot", m, lr, seed))
        # 5. summary
        if "summary" not in self.state["done"]:
            summ = self.summarize(sel)
            self.mark("summary", summ)
            self.event("STAGE_DONE", f"summary: main steps {summ['main_steps']} "
                                     f"(sec/step gru {summ['sec_per_step']['gru']:.4f}, "
                                     f"mamba {summ['sec_per_step']['mamba']:.4f})")
        summ = self.state["done"]["summary"]
        # 6. record + commit
        if "record" not in self.state["done"]:
            self.record(sel, summ)
        # 7. main training
        main_steps = a.main_steps_override or summ["main_steps"]
        for m in MODELS:
            self.train(f"main:{m}", m, sel[m]["lr"], 0, main_steps, a.main_warmup,
                       self.run_dir("main", m, None, 0), dev=False, save_every=a.main_save_every)
        self.event("ALL_DONE", "pilot and main training finished; test-set evaluation waits for the user")
        with self.lock:
            self.current = None

    def summarize(self, sel) -> dict:
        seed_metrics, sec = {}, {}
        for m in MODELS:
            seed_metrics[m] = {"p1": [self.state["done"][f"deveval:{m}:s{s}"]["p1_minADE"] for s in (0, 1, 2)],
                               "p2": [self.state["done"][f"deveval:{m}:s{s}"]["p2_minADE"] for s in (0, 1, 2)]}
            vals = []
            for k, v in self.state["done"].items():
                if k.startswith(f"pilot:{m}:"):
                    with open(os.path.join(ROOT, v["out"], "log.jsonl")) as f:
                        vals += [r["sec_per_step"] for r in map(json.loads, f)
                                 if "sec_per_step" in r and r["step"] > 200]
            sec[m] = float(np.median(vals))
        rel = {m: {p: float(np.std(v, ddof=1) / np.mean(v)) for p, v in seed_metrics[m].items()} for m in MODELS}
        slow = max(sec.values())
        main_steps = int(math.floor(MAIN_HOURS * 3600 / slow / 1000) * 1000)
        json.dump(seed_metrics, open(os.path.join(self.out, "pilot", "seed_metrics.json"), "w"), indent=1)
        return {"seed_metrics": seed_metrics, "rel_std": rel, "sec_per_step": sec, "main_steps": main_steps}

    def record(self, sel, summ):
        def f3(v):
            return ", ".join(f"{x:.3f}" for x in v)
        sm, rel, sec = summ["seed_metrics"], summ["rel_std"], summ["sec_per_step"]
        date = dt.date.today().isoformat()
        name = {"gru": "GRU", "mamba": "Mamba"}

        def lrs(v):
            return f"{v:.0e}".replace("e-0", "e-")                    # 0.0004 -> 4e-4
        losses = ", ".join(f"{name[m]} " + " / ".join(f"{sel[m]['dev_loss'][f'{lr:g}']:.4f}" for lr in PILOT_LRS)
                           for m in MODELS)
        mets = ", ".join(f"{name[m]} P1 [{f3(sm[m]['p1'])}], P2 [{f3(sm[m]['p2'])}]" for m in MODELS)
        sig = ", ".join(f"{name[m]} P1 {rel[m]['p1']:.4f}, P2 {rel[m]['p2']:.4f}" for m in MODELS)
        row = (f"| {date} | pilot 결과를 기록한다(6절). 개발 집합 손실이 가장 낮은 lr로 GRU는 {lrs(sel['gru']['lr'])}, "
               f"Mamba는 {lrs(sel['mamba']['lr'])}를 선택하였다. "
               f"lr {' / '.join(lrs(x) for x in PILOT_LRS)}의 개발 집합 손실은 {losses}이다. "
               f"선택한 lr로 시드 0, 1, 2를 학습한 개발 집합 주 지표(minADE, m)는 {mets}이다. "
               f"8.2절의 상대 표준편차 σ는 {sig}이다. "
               f"처리 속도의 중앙값은 GRU {sec['gru']:.4f} s/스텝, Mamba {sec['mamba']:.4f} s/스텝이다. "
               f"따라서 본 학습 스텝 수는 {summ['main_steps']:,}이다(느린 모델이 {MAIN_HOURS}시간에 마치는 스텝 수를 1,000 단위로 내림). "
               f"| 6절과 8.2절의 절차에 따라 정한 값이다. | 예 (본 학습 전) |\n")
        if self.a.no_commit:
            open(os.path.join(self.odir, "prereg_row.md"), "w").write(row)
            self.mark("record", {"committed": False})
            self.event("RECORDED", "PREREG row written to orchestrator/prereg_row.md (no commit, dry run)")
            return
        pp = os.path.join(ROOT, "PREREG.md")
        s = open(pp).read()
        open(pp, "w").write(s.rstrip("\n") + "\n" + row)
        lp = os.path.join(ROOT, "PLAN.md")
        s = open(lp).read()
        a_, b_ = s.index("## 4. pilot"), s.index("## 5. 본 학습")
        sec4 = s[a_:b_].replace("- [ ] ", "- [x] ")
        s = s[:a_] + sec4 + s[b_:]
        open(lp, "w").write(s)
        try:
            subprocess.check_call(["git", "add", "PREREG.md", "PLAN.md"], cwd=ROOT)
            subprocess.check_call(["git", *GIT_ID, "commit", "-q", "-m",
                                   "PREREG 13: record pilot results (lr, seed metrics, main steps)\n\n"
                                   "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], cwd=ROOT)
        except subprocess.CalledProcessError as e:
            self.event("ERROR", f"git commit of the pilot record failed: {e}")
            sys.exit(1)
        self.mark("record", {"committed": True})
        self.event("RECORDED", f"PREREG 13 pilot row committed; main steps {summ['main_steps']}")

    # ------------------------------------------------------------ status
    def status_loop(self):
        while True:
            try:
                self.write_status()
            except Exception as e:  # never let the status thread kill the run
                print(f"status error: {e}", flush=True)
            time.sleep(60)

    def write_status(self):
        lines = [f"# 학습 진행 상황", "", f"갱신: {now()}", ""]
        with self.lock:
            cur = dict(self.current) if self.current else None
        if cur:
            lines.append(f"## 현재 단계: `{cur['key']}`")
            last = self.last_log(cur["out"]) if cur.get("steps") else None
            if last and "step" in last and "sec_per_step" in last:
                left = (cur["steps"] - last["step"]) * last["sec_per_step"]
                eta = (dt.datetime.now() + dt.timedelta(seconds=left)).strftime("%m-%d %H:%M")
                lines += ["", f"- 진행: {last['step']:,} / {cur['steps']:,} 스텝 ({100 * last['step'] / cur['steps']:.1f}%)",
                          f"- 손실: {last.get('loss', float('nan')):.3f} (L_traj {last.get('traj', float('nan')):.3f}, "
                          f"L_mode {last.get('mode', float('nan')):.3f}, L_gt 보임 {last.get('gt_vis', float('nan')):.3f} / "
                          f"가림 {last.get('gt_occ', float('nan')):.3f})",
                          f"- 속도: {last['sec_per_step']:.3f} s/스텝, 이 단계 예상 종료: {eta}"]
            else:
                mins = (time.time() - cur["started"]) / 60
                lines += ["", f"- 시작 후 {mins:.0f}분 경과 (컴파일 또는 평가 중)"]
        else:
            lines.append("## 현재 단계: 없음 (종료 또는 대기)")
        done = self.state["done"]
        lines += ["", "## 완료한 단계", ""]
        for k, v in done.items():
            extra = ""
            if "dev_loss" in v:
                extra = f" — 개발 집합 손실 {v['dev_loss']:.4f}"
            elif "p1_minADE" in v:
                extra = f" — P1 minADE {v['p1_minADE']:.3f}, P2 minADE {v['p2_minADE']:.3f}"
            elif k == "select_lr":
                extra = " — " + ", ".join(f"{m} lr {v[m]['lr']:g}" for m in MODELS)
            elif k == "summary":
                extra = f" — 본 학습 {v['main_steps']:,} 스텝"
            lines.append(f"- {v['at']} `{k}`{extra}")
        gpu = ""
        try:
            gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                           "--format=csv,noheader"], text=True).strip()
        except Exception:
            pass
        lines += ["", "## 장비", "", f"- 디스크 여유: {self.free_gb():.1f} GB (최소 {MIN_FREE_GB} GB 아래면 중단)",
                  f"- GPU 사용률, 메모리: {gpu}", "", "## 최근 사건 (events.log)", "", "```"]
        ev = os.path.join(self.odir, "events.log")
        if os.path.exists(ev):
            lines += open(ev).read().splitlines()[-12:]
        lines += ["```", ""]
        tmp = os.path.join(self.out, "STATUS.md.tmp")
        open(tmp, "w").write("\n".join(lines))
        os.replace(tmp, os.path.join(self.out, "STATUS.md"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grad-clip", type=float, required=True)
    p.add_argument("--train", default="/root/dataset/womd/splits/train")
    p.add_argument("--dev", default="/root/dataset/womd/splits/dev")
    p.add_argument("--out", default="runs")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--pilot-steps", type=int, default=PILOT_STEPS)
    p.add_argument("--pilot-warmup", type=int, default=PILOT_WARMUP)
    p.add_argument("--main-warmup", type=int, default=C.WARMUP_STEPS)
    p.add_argument("--main-save-every", type=int, default=5000)
    # dry-run knobs
    p.add_argument("--main-steps-override", type=int, default=0)
    p.add_argument("--dev-max-scenes", type=int, default=0)
    p.add_argument("--eval-max-batches", type=int, default=0)
    p.add_argument("--d-model", type=int, default=0)
    p.add_argument("--no-commit", action="store_true")
    a = p.parse_args()
    o = Orchestrator(a)
    threading.Thread(target=o.status_loop, daemon=True).start()
    try:
        o.run()
    except SystemExit as e:
        o.write_status()
        raise
    except Exception as e:
        o.event("ERROR", f"orchestrator crashed: {type(e).__name__}: {e}")
        o.write_status()
        raise
    o.write_status()


if __name__ == "__main__":
    main()
