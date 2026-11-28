"""Data pipeline: parser, slots (4.3), map (4.4), occlusion (5.2, 5.3)."""
import dataclasses

import numpy as np
import pytest

from inertnet import constants as C
from inertnet.data import dataset as D
from inertnet.data import occlusion, process
from inertnet.data.scenario import HEADING, VX, VY, X, Y, MapElement, RawScenario

from conftest import TEST_SLOTS, scene_of


# ------------------------------------------------------------------ parser ---

def test_parser_real_shard(raws):
    for r in raws:
        A = r.num_agents
        assert r.states.shape == (A, C.NUM_STEPS, 9) and r.valid.shape == (A, C.NUM_STEPS)
        assert r.valid[r.sdc_index, C.CURRENT_T]
        assert len(r.tracks_to_predict) >= 1 and r.valid[r.tracks_to_predict, C.CURRENT_T].all()
        assert len(r.signal_lane_ids) == C.NUM_STEPS
        kinds = {m.kind for m in r.map_elements}
        assert kinds <= set(range(C.NUM_MAP_KINDS)) and C.MAP_LANE in kinds
        assert all(0 <= m.subtype < C.NUM_MAP_SUBTYPES for m in r.map_elements)
        assert all(s.min(initial=0) >= 0 and s.max(initial=0) <= 8 for s in r.signal_states)
        assert np.all(r.states[~r.valid] == 0)
        # ego speed matches the velocity field to within sensor noise
        v = r.states[r.sdc_index, C.CURRENT_T, [VX, VY]]
        d = (r.states[r.sdc_index, C.CURRENT_T + 1, [X, Y]] - r.states[r.sdc_index, C.CURRENT_T - 1, [X, Y]]) / 0.2
        assert np.linalg.norm(v - d) < 1.5


def test_scene_frame(raws):
    for r in raws:
        s = process.process(r)
        sdc = np.nonzero(s.is_sdc)[0][0]
        np.testing.assert_allclose(s.pos[sdc, C.CURRENT_T], 0, atol=1e-4)
        assert abs(s.heading[sdc, C.CURRENT_T]) < 1e-5
        # rotation preserves speeds and distances
        sp_world = np.linalg.norm(r.states[s.track_index][..., [VX, VY]], axis=-1)
        np.testing.assert_allclose(np.linalg.norm(s.vel, axis=-1), sp_world, rtol=1e-4, atol=1e-4)
        assert np.all(s.pos[~s.valid] == 0)


# ------------------------------------------------------------------- slots ---

def test_slots_ttp_first_then_distance(raws):
    for r in raws:
        order = process.assign_slots(r, cap=C.MAX_SLOTS_CAP)
        P = len(r.tracks_to_predict)
        assert list(order[:P]) == list(r.tracks_to_predict)
        assert len(set(order.tolist())) == len(order) == min(r.num_agents, C.MAX_SLOTS_CAP)
        ego = r.states[r.sdc_index, C.CURRENT_T, [X, Y]]
        d = []
        for i in order[P:]:
            past = np.nonzero(r.valid[i, : C.CURRENT_T + 1])[0]
            d.append(np.inf if len(past) == 0 else np.linalg.norm(r.states[i, past[-1], [X, Y]] - ego))
        assert all(a <= b for a, b in zip(d, d[1:]))


def test_slots_ignore_future(raws):
    r = raws[0]
    cap = 10
    base = process.assign_slots(r, cap)
    r2 = r.copy()
    rng = np.random.default_rng(1)
    r2.states[:, C.CURRENT_T + 1:, [X, Y]] = rng.normal(0, 1e4, r2.states[:, C.CURRENT_T + 1:, [X, Y]].shape)
    r2.valid[:, C.CURRENT_T + 1:] = rng.random(r2.valid[:, C.CURRENT_T + 1:].shape) < 0.5
    np.testing.assert_array_equal(process.assign_slots(r2, cap), base)


# --------------------------------------------------------------------- map ---

def test_segmentation_shapes_and_directions():
    pts = np.stack([np.arange(45, dtype=float), np.zeros(45)], 1)
    segs = process.segment_element(pts, closed=False)
    assert [len(p) for p, _ in segs] == [20, 20, 5]
    for _, d in segs:
        np.testing.assert_allclose(d, [[1.0, 0.0]] * len(d))
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    (p, d), = process.segment_element(sq, closed=True)
    np.testing.assert_allclose(d[-1], [0, -1])                    # last vertex points back to the first
    (p, d), = process.segment_element(np.array([[3.0, 4.0]]), closed=False)
    np.testing.assert_allclose(d, 0)


def test_map_tokens_and_signals(raws):
    for r in raws:
        s = process.process(r)
        M = len(s.seg_kind)
        assert 0 < M <= C.MAX_MAP_TOKENS
        assert s.seg_pts.shape == (M, C.SEG_POINTS, 2) and s.seg_signal.shape == (C.NUM_STEPS, M)
        n = np.linalg.norm(s.seg_dir, axis=-1)[s.seg_pt_mask]
        assert np.all((np.abs(n - 1) < 1e-4) | (n == 0))
        # signal states only on lane segments, and only for lanes listed at that step
        assert np.all(s.seg_signal[:, s.seg_kind != C.MAP_LANE] == C.NO_SIGNAL)
        lane_fids = {}
        for el in r.map_elements:
            if el.kind == C.MAP_LANE:
                lane_fids[el.feature_id] = el
        for t in (0, 10, 90):
            listed = dict(zip(r.signal_lane_ids[t].tolist(), r.signal_states[t].tolist()))
            got = set(np.unique(s.seg_signal[t][s.seg_kind == C.MAP_LANE]).tolist())
            assert got <= set(listed.values()) | {C.NO_SIGNAL}


def _many_segment_scene(raw, n_extra=700):
    """Add far-away and near segments so that selection (>512) is exercised."""
    r = raw.copy()
    ego = r.states[r.sdc_index, C.CURRENT_T, [X, Y]]
    rng = np.random.default_rng(0)
    for k in range(n_extra):
        c = ego + rng.normal(0, 300, 2)
        pts = c + np.cumsum(rng.normal(0, 0.5, (20, 2)), 0)
        r.map_elements.append(MapElement(C.MAP_ROAD_LINE, C.SUBTYPE_OFFSET[C.MAP_ROAD_LINE] + 1,
                                         10_000_000 + k, pts, False))
    return r


def test_map_selection_ignores_future(raws):
    """PLAN test 6: map-segment selection must not use t>=11 information."""
    r = _many_segment_scene(raws[0])
    base = process.process(r)
    assert sum(len(process.segment_element(m.points, m.closed)) for m in r.map_elements) > C.MAX_MAP_TOKENS
    r2 = r.copy()
    rng = np.random.default_rng(2)
    fut = (slice(None), slice(C.CURRENT_T + 1, None))
    r2.states[fut[0], fut[1], X] += rng.normal(0, 500, r2.states[fut[0], fut[1], X].shape)
    r2.states[fut[0], fut[1], Y] += rng.normal(0, 500, r2.states[fut[0], fut[1], Y].shape)
    r2.valid[:, C.CURRENT_T + 1:] = True
    s2 = process.process(r2)
    for f in ("seg_pts", "seg_dir", "seg_pt_mask", "seg_kind", "seg_subtype"):
        np.testing.assert_array_equal(getattr(s2, f), getattr(base, f))
    # sensitivity: moving the t<=10 positions does change the selection
    r3 = r.copy()
    r3.states[:, : C.CURRENT_T + 1, X] += 400.0
    r3.states[:, : C.CURRENT_T + 1, Y] += 400.0
    keep_a = process.select_segments(*_seg_inputs(r))
    keep_b = process.select_segments(*_seg_inputs(r3))
    assert not np.array_equal(keep_a, keep_b)


def _seg_inputs(r):
    pts = []
    for m in r.map_elements:
        pts += [p for p, _ in process.segment_element(m.points, m.closed)]
    xy = r.states[:, : C.CURRENT_T + 1, :2][r.valid[:, : C.CURRENT_T + 1]]
    return pts, xy


# --------------------------------------------------------------- occlusion ---

def test_train_occlusion_rules(raws):
    rng = np.random.default_rng(0)
    n_elig = n_occ = 0
    lengths = []
    for r in raws:
        s = process.process(r)
        for _ in range(20):
            occ = occlusion.sample_train_occlusion(s.valid, s.is_sdc, rng)
            assert not occ[s.is_sdc].any()
            for a in range(s.num_agents):
                idx = np.nonzero(occ[a])[0]
                feas = occlusion.feasible_start_range(s.valid[a]) is not None and not s.is_sdc[a]
                n_elig += feas
                if len(idx) == 0:
                    continue
                assert feas
                n_occ += 1
                st, en = idx[0], idx[-1]
                assert len(idx) == en - st + 1                     # one contiguous gap
                L = len(idx)
                lengths.append(L)
                assert C.TRAIN_OCC_MIN_LEN <= L <= C.TRAIN_OCC_MAX_LEN
                assert st >= C.TRAIN_OCC_MIN_START
                assert s.valid[a, :st].sum() >= C.TRAIN_OCC_MIN_OBS_BEFORE
                vi = np.nonzero(s.valid[a])[0]
                assert vi[0] <= st and en <= vi[-1]
    assert abs(n_occ / n_elig - 0.5) < 0.05
    assert min(lengths) == 5 and max(lengths) >= 45


def test_p2_occlusion(raws):
    gs = []
    for r in raws:
        s = process.process(r)
        t1, g1, o1 = occlusion.p2_occlusion(s.scenario_id, s.valid, s.is_ttp, s.is_sdc, s.ttp_slots)
        t2, g2, o2 = occlusion.p2_occlusion(s.scenario_id, s.valid, s.is_ttp, s.is_sdc, s.ttp_slots)
        np.testing.assert_array_equal(o1, o2)
        np.testing.assert_array_equal(g1, g2)
        for slot, G in zip(t1, g1):
            assert s.is_ttp[slot] and not s.is_sdc[slot] and s.valid[slot, :41].all()
            assert G in C.P2_GAP_STEPS
            np.testing.assert_array_equal(np.nonzero(o1[slot])[0], np.arange(41 - G, 41))
        non_targets = np.setdiff1d(np.arange(s.num_agents), t1)
        assert not o1[non_targets].any()
        gs += list(g1)
    assert set(gs) <= set(C.P2_GAP_STEPS)


def test_p2_gap_distribution():
    """G is uniform over the 4 lengths across many (synthetic) scenes."""
    valid = np.ones((4, 91), bool)
    ttp = np.array([True] * 4)
    sdc = np.zeros(4, bool)
    counts = np.zeros(4)
    for k in range(2000):
        _, g, _ = occlusion.p2_occlusion(f"{k:016x}", valid, ttp, sdc, np.arange(4))
        for x in g:
            counts[C.P2_GAP_STEPS.index(x)] += 1
    assert np.all(np.abs(counts / counts.sum() - 0.25) < 0.02)


# ----------------------------------------------------------------- dataset ---

def test_inputs_only_visible(source):
    cfg = D.DataConfig(num_slots=TEST_SLOTS)
    st = D.TrainStream(source, cfg, 10)
    for k in range(3):
        s = st[k]
        vis = s["vis"]
        np.testing.assert_array_equal(vis, s["gt_valid"] & ~s["occ"])
        assert np.all(s["inp_feat"][~vis] == 0)
        assert s["occ"].any()


def test_train_stream_deterministic(source):
    cfg = D.DataConfig(num_slots=TEST_SLOTS)
    a = D.TrainStream(source, cfg, 10)[3]
    b = D.TrainStream(source, cfg, 10)[3]
    for k in ("inp_feat", "vis", "occ", "map_feat", "gt_pos"):
        np.testing.assert_array_equal(a[k], b[k])
    c = D.TrainStream(source, dataclasses.replace(cfg, seed=1), 10)[3]
    assert not np.array_equal(a["occ"], c["occ"]) or a["scenario_id"] != c["scenario_id"]


def test_rotation_consistent(raws):
    s = process.process(raws[1])
    th = 0.7
    sr = D.rotate_scene(s, th)
    c, sn = np.cos(th), np.sin(th)
    R = np.array([[c, -sn], [sn, c]])
    np.testing.assert_allclose(sr.pos[..., :2][s.valid], (s.pos[..., :2] @ R.T)[s.valid], atol=1e-3)
    # agent-frame relations are invariant: velocity expressed in the agent heading frame
    def body(scene):
        h = scene.heading
        v = scene.vel
        return np.stack([np.cos(h) * v[..., 0] + np.sin(h) * v[..., 1],
                         -np.sin(h) * v[..., 0] + np.cos(h) * v[..., 1]], -1)[scene.valid]
    np.testing.assert_allclose(body(sr), body(s), atol=1e-3)
