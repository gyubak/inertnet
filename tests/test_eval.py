"""Evaluation: CV baseline sees only visible input (PLAN 3), metrics, trajectory
types, aggregation, bootstrap verdict, end-to-end P1/P2 run."""
import math

import numpy as np
import pytest
import torch

from inertnet import constants as C
from inertnet.data import dataset as D
from inertnet.eval import evaluate as EV
from inertnet.eval import judge as J
from inertnet.eval import metrics as M

from conftest import TEST_SLOTS, collate, scene_of, tiny_model


# ---------------------------------------------------------------- PLAN 3 ---

def test_cv_baseline_uses_only_visible_input():
    rng = np.random.default_rng(0)
    T = 41
    xy = np.cumsum(rng.normal(0, 1, (T, 2)), 0)
    vis = np.ones(T, bool)
    vis[21:41] = False                                        # P2 gap G=20
    pred, now = M.constant_velocity(xy, vis, t0=40, horizon=50)
    xy2 = xy.copy()
    xy2[~vis] = rng.normal(0, 1e3, xy2[~vis].shape)          # hidden steps are garbage
    pred2, now2 = M.constant_velocity(xy2, vis, t0=40, horizon=50)
    np.testing.assert_array_equal(pred, pred2)
    np.testing.assert_array_equal(now, now2)
    v = (xy[20] - xy[19]) / C.DT                                # last two steps before the gap
    np.testing.assert_allclose(now, xy[20] + v * 20 * C.DT)
    np.testing.assert_allclose(pred[-1], xy[20] + v * 70 * C.DT)


def test_cv_baseline_p1_uses_t9_t10():
    xy = np.zeros((11, 2))
    xy[:, 0] = np.arange(11) * 0.1 * 5.0                         # 5 m/s
    xy[:9] += 100.0                                             # earlier steps must not matter
    pred, now = M.constant_velocity(xy, np.ones(11, bool), t0=10, horizon=80)
    np.testing.assert_allclose(now, xy[10])
    np.testing.assert_allclose(pred[:, 0], xy[10, 0] + 0.5 * np.arange(1, 81))


@pytest.mark.parametrize("mode", ["p1", "p2"])
def test_cv_in_pipeline_ignores_hidden_and_future(raws, mode):
    """Through the evaluation code: changing GT at hidden/future steps changes
    nothing in the CV prediction (records' cv_* change only via the GT target)."""
    from inertnet.data import occlusion
    from test_model import _perturb_hidden_gt
    rng = np.random.default_rng(5)
    for raw in raws[:6]:
        sc = scene_of(raw)
        s1 = D.make_eval_sample(sc, mode)
        if len(s1["pred_slots"]) == 0:
            continue
        occ = s1["occ"] | False
        t_in = s1["vis"].shape[1]
        hidden = np.zeros_like(sc.valid)
        hidden[:, t_in:] = True
        hidden |= occ
        sc2 = scene_of(_perturb_hidden_gt(raw, sc, hidden, rng))
        s2 = D.make_eval_sample(sc2, mode)
        b1, b2 = collate([s1]), collate([s2])
        t0 = C.P1_T if mode == "p1" else C.P2_T
        for q in range(len(s1["pred_slots"])):
            slot = int(b1["pred_slots"][0, q])
            a = EV._cv_and_type(b1, 0, slot, t0, 50, t0)
            b = EV._cv_and_type(b2, 0, slot, t0, 50, t0)
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(a[1], b[1])


# ----------------------------------------------------------------- metrics ---

def test_displacement_metrics():
    gt = np.zeros((5, 2))
    pred = np.stack([np.ones((5, 2)), np.zeros((5, 2))])
    pred[1, :, 0] = np.arange(1, 6)
    valid = np.array([True, True, True, True, False])
    m = M.displacement_metrics(pred, gt, valid, (2, 5))
    assert m["minADE"] == pytest.approx(min(math.sqrt(2), np.mean([1, 2, 3, 4])))
    assert math.isnan(m["minFDE"]) and math.isnan(m["err@5"])
    assert m["err@2"] == pytest.approx(math.sqrt(2))


def _track(kind):
    T = 91
    t = np.arange(T) * 0.1
    xy, h = np.zeros((T, 2)), np.zeros(T)
    if kind == "straight":
        xy[:, 0] = 10 * t
    elif kind == "stationary":
        xy[:, 0] = 0.01 * t
    elif kind == "left":
        ang = np.clip((t - 1) / 8, 0, 1) * np.pi / 2
        h = ang
        xy[:, 0] = 20 * np.sin(ang)
        xy[:, 1] = 20 * (1 - np.cos(ang))
    elif kind == "right":
        ang = np.clip((t - 1) / 8, 0, 1) * np.pi / 2
        h = -ang
        xy[:, 0] = 20 * np.sin(ang)
        xy[:, 1] = -20 * (1 - np.cos(ang))
    elif kind == "uturn_left":
        ang = np.clip((t - 1) / 8, 0, 1) * np.pi
        h = ang
        xy[:, 0] = 8 * np.sin(ang) - 3 * np.clip(t - 1, 0, None)
        xy[:, 1] = 8 * (1 - np.cos(ang))
    elif kind == "straight_left":
        xy[:, 0] = 10 * t
        xy[:, 1] = np.clip(t - 1, 0, None) * 0.6
    vel = np.gradient(xy, 0.1, axis=0)
    return xy, vel, h, np.ones(T, bool)


@pytest.mark.parametrize("kind,expected", [
    ("straight", "STRAIGHT"), ("stationary", "STATIONARY"), ("left", "LEFT_TURN"),
    ("right", "RIGHT_TURN"), ("uturn_left", "LEFT_U_TURN"), ("straight_left", "STRAIGHT_LEFT")])
def test_classify_track(kind, expected):
    xy, vel, h, v = _track(kind)
    assert M.classify_track(10, xy, vel, h, v) == expected


def test_classify_track_rotation_invariant():
    xy, vel, h, v = _track("left")
    th = 1.3
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    assert M.classify_track(10, xy @ R.T, vel @ R.T, h + th, v) == "LEFT_TURN"
    v2 = v.copy()
    v2[11:] = False
    assert M.classify_track(10, xy, vel, h, v2) is None


# ------------------------------------------------------------- aggregation ---

def test_scene_mean_aggregation():
    recs = [{"scenario_id": "a", "track_id": 1, "minADE": 1.0},
            {"scenario_id": "a", "track_id": 2, "minADE": 3.0},
            {"scenario_id": "b", "track_id": 1, "minADE": 10.0},
            {"scenario_id": "b", "track_id": 2, "minADE": float("nan")}]
    assert J.scene_mean_of(recs, "minADE") == pytest.approx((2.0 + 10.0) / 2)


def test_paired_diff_and_bootstrap():
    rng = np.random.default_rng(0)
    rm, rg = [], []
    for s in range(300):
        for a in range(3):
            base = rng.gamma(2.0, 1.0)
            rm.append({"scenario_id": str(s), "track_id": a, "minADE": base - 0.2})
            rg.append({"scenario_id": str(s), "track_id": a, "minADE": base + rng.normal(0, 0.1)})
    res = J.judge_metric(rm, rg, "minADE", delta=1.0)
    assert res["n_scenes"] == 300
    assert res["ci_lo"] < res["d_mean"] < res["ci_hi"] < 0
    assert res["verdict"].startswith("Mamba lower") and "smaller than delta" in res["verdict"]
    assert J.judge_metric(rm, rg, "minADE", delta=1.0) == res          # fixed bootstrap seed


@pytest.mark.parametrize("lo,hi,delta,expected", [
    (0.1, 0.3, 1.0, "GRU lower; difference confirmed but smaller than delta"),
    (0.1, 0.3, 0.2, "GRU lower"),
    (-0.3, -0.1, 0.05, "Mamba lower"),
    (-0.1, 0.1, 0.2, "no practical difference"),
    (-0.1, 0.3, 0.2, "undetermined"),
    (-0.1, 0.1, None, "undetermined"),
])
def test_verdict_table(lo, hi, delta, expected):
    assert J.verdict(lo, hi, delta) == expected


def test_equivalence_delta():
    m, g = [1.0, 1.1, 0.9], [2.0, 2.2, 1.8]
    sm = np.std(m, ddof=1) / np.mean(m)
    sg = np.std(g, ddof=1) / np.mean(g)
    assert J.equivalence_delta(m, g, 1.5) == pytest.approx(1.96 * math.sqrt(sm ** 2 + sg ** 2) * 1.5)


# --------------------------------------------------------------- end-to-end ---

@pytest.mark.parametrize("enc", ["gru", "mamba"])
def test_evaluate_end_to_end(source, enc, tmp_path):
    cfg = D.DataConfig(num_slots=TEST_SLOTS, slot_bucket=0, rotate=False)
    model = tiny_model(enc)
    out = {}
    for mode in ("p1", "p2"):
        ds = D.SceneDataset(source, mode, cfg, indices=np.arange(8))
        dl = torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=D.make_collate(cfg))
        recs, gates = EV.run(model, dl, mode, torch.device("cpu"))
        assert recs
        out[mode] = recs
        r = recs[0]
        for k in ("minADE", "minFDE", "cv_ADE", "traj_type"):
            assert k in r
        assert all(np.isfinite(x["minADE"]) for x in recs)
        if mode == "p2":
            assert gates["pre"].shape[1:] == (2, EV.GATE_PRE)
            assert gates["occ"].shape[0] == len(recs)
            for rr, occ in zip(recs, gates["occ"]):
                assert np.isfinite(occ[:, : rr["G"]]).all() and np.isnan(occ[:, rr["G"]:]).all()
            assert all(x["anchor_is_est"] for x in recs)
            assert all("pos_err" in x for x in recs)
            for fm in ["even", "odd_missing"] + (["even_dt2"] if enc == "mamba" else []):
                r2, _ = EV.run(model, dl, "p2", torch.device("cpu"), frame_mode=fm)
                assert len(r2) == len(recs) and all(np.isfinite(x["pos_err"]) for x in r2)
    # CV-only run gives identical CV numbers
    ds = D.SceneDataset(source, "p1", cfg, indices=np.arange(8))
    dl = torch.utils.data.DataLoader(ds, batch_size=4, collate_fn=D.make_collate(cfg))
    cv_only, _ = EV.run(None, dl, "p1", torch.device("cpu"))
    assert [r["cv_ADE"] for r in cv_only] == [r["cv_ADE"] for r in out["p1"]]
    # judge runs on these records
    import json, os
    for name in ("m", "g"):
        d = tmp_path / name
        d.mkdir()
        for mode in ("p1", "p2"):
            with open(d / f"{mode}.jsonl", "w") as f:
                for r in out[mode]:
                    f.write(json.dumps(r) + "\n")
    rep = J.report(str(tmp_path / "m"), str(tmp_path / "g"),
                   {"mamba": {"p1": [1, 1.1, 0.9], "p2": [1, 1.2, 0.8]},
                    "gru": {"p1": [1, 1.1, 0.9], "p2": [1, 1.2, 0.8]}})
    assert rep["p1"]["primary"]["d_mean"] == 0.0
    assert rep["p1"]["primary"]["verdict"] == "no practical difference"
