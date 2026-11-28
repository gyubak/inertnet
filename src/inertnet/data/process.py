"""RawScenario -> per-scene arrays in the scene frame (PREREG 4.3, 4.4).

Everything here is deterministic and uses no randomness. Training-time random
rotation and occlusion are applied later (``dataset.py``, ``occlusion.py``).

Leakage rules implemented here:
  * slot ordering beyond the cap uses only t<=10 positions (4.3)
  * map-segment selection uses only t=0..10 agent positions (4.4)
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.spatial import cKDTree

from .. import constants as C
from .scenario import HEADING, RawScenario, X, Y, Z


@dataclasses.dataclass
class Scene:
    scenario_id: str
    # agents, slot order (A_s <= cap)
    track_index: np.ndarray    # [A] index into RawScenario tracks
    track_id: np.ndarray       # [A]
    agent_type: np.ndarray     # [A] int64
    is_sdc: np.ndarray         # [A] bool
    is_ttp: np.ndarray         # [A] bool (tracks_to_predict)
    ttp_slots: np.ndarray      # [P] slot indices of tracks_to_predict, in proto order
    pos: np.ndarray            # [A, T, 3] float32 scene frame (m)
    heading: np.ndarray        # [A, T] float32 scene frame (rad, wrapped)
    size: np.ndarray           # [A, T, 3] float32 (length, width, height)
    vel: np.ndarray            # [A, T, 2] float32 scene frame (m/s)
    valid: np.ndarray          # [A, T] bool (original WOMD validity)
    # map segments (M <= 512)
    seg_pts: np.ndarray        # [M, 20, 2] float32 scene frame
    seg_dir: np.ndarray        # [M, 20, 2] float32 unit direction to the next point
    seg_pt_mask: np.ndarray    # [M, 20] bool
    seg_kind: np.ndarray       # [M] int64
    seg_subtype: np.ndarray    # [M] int64
    seg_signal: np.ndarray     # [T, M] int64 in 0..9 (9 = no signal)
    # frame
    origin: np.ndarray         # [3] world position of the scene origin
    yaw: float                 # world heading of the scene x-axis

    @property
    def num_agents(self) -> int:
        return len(self.track_index)


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# --------------------------------------------------------------------- 4.3 ---

def assign_slots(raw: RawScenario, cap: int = C.MAX_SLOTS_CAP) -> np.ndarray:
    """Track indices in slot order.

    tracks_to_predict first (proto order), then the remaining tracks by distance
    to the ego at t=10. The distance uses each track's latest valid position at
    t<=10; tracks never observed at t<=10 go last (original order). Only the
    order matters when the scene has more than ``cap`` tracks.
    """
    A = raw.num_agents
    ttp = [int(i) for i in raw.tracks_to_predict]
    ttp_set = set(ttp)
    ego = raw.states[raw.sdc_index, C.CURRENT_T, [X, Y]]
    past_valid = raw.valid[:, : C.CURRENT_T + 1]
    has_past = past_valid.any(1)
    last_t = np.where(has_past, C.CURRENT_T - np.argmax(past_valid[:, ::-1], axis=1), 0)
    last_xy = raw.states[np.arange(A), last_t][:, [X, Y]]
    dist = np.where(has_past, np.linalg.norm(last_xy - ego, axis=1), np.inf)
    rest = [i for i in np.argsort(dist, kind="stable") if int(i) not in ttp_set]
    order = ttp + [int(i) for i in rest]
    return np.asarray(order[:cap], np.int64)


# --------------------------------------------------------------------- 4.4 ---

def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-6, v / np.maximum(n, 1e-6), 0.0)


def segment_element(points: np.ndarray, closed: bool, seg_len: int = C.SEG_POINTS):
    """Cut a polyline / polygon into chunks of ``seg_len`` points.

    Direction of point i is the unit vector to point i+1 of the *whole* element
    (for a polygon the last vertex points back to the first; the last point of
    an open polyline reuses the previous direction; a single point has zero
    direction). Returns lists of (pts [n,2], dir [n,2]) with n <= seg_len.
    """
    n = len(points)
    if n == 1:
        return [(points.copy(), np.zeros_like(points))]
    if closed:
        nxt = np.roll(points, -1, axis=0)
        d = _unit(nxt - points)
    else:
        d = np.empty_like(points)
        d[:-1] = _unit(points[1:] - points[:-1])
        d[-1] = d[-2]
    return [(points[s:s + seg_len], d[s:s + seg_len]) for s in range(0, n, seg_len)]


def select_segments(seg_pts: list[np.ndarray], agent_xy: np.ndarray,
                    max_tokens: int = C.MAX_MAP_TOKENS) -> np.ndarray:
    """Indices of kept segments (sorted ascending).

    If there are more than ``max_tokens`` segments, keep those whose minimum
    point distance to ``agent_xy`` (t=0..10 observed positions) is smallest.
    """
    n = len(seg_pts)
    if n <= max_tokens:
        return np.arange(n)
    lens = np.array([len(p) for p in seg_pts])
    allp = np.concatenate(seg_pts, 0)
    best, _ = cKDTree(np.unique(agent_xy, axis=0)).query(allp, k=1)   # exact NN distance
    seg_id = np.repeat(np.arange(n), lens)
    seg_best = np.full(n, np.inf, np.float64)
    np.minimum.at(seg_best, seg_id, best)
    keep = np.argsort(seg_best, kind="stable")[:max_tokens]
    return np.sort(keep)


def to_scene_frame(xy: np.ndarray, origin_xy: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    d = xy - origin_xy
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)


def process(raw: RawScenario, cap: int = C.MAX_SLOTS_CAP,
            max_map_tokens: int = C.MAX_MAP_TOKENS) -> Scene:
    T = C.NUM_STEPS
    sdc = raw.sdc_index
    if not raw.valid[sdc, C.CURRENT_T]:
        raise ValueError(f"{raw.scenario_id}: SDC invalid at t=10")
    origin = raw.states[sdc, C.CURRENT_T, [X, Y, Z]].copy()
    yaw = float(raw.states[sdc, C.CURRENT_T, HEADING])

    slots = assign_slots(raw, cap)
    st = raw.states[slots]
    valid = raw.valid[slots].copy()
    pos = np.zeros((len(slots), T, 3), np.float64)
    pos[..., :2] = to_scene_frame(st[..., [X, Y]], origin[:2], yaw)
    pos[..., 2] = st[..., Z] - origin[2]
    heading = wrap_angle(st[..., HEADING] - yaw)
    c, s = np.cos(yaw), np.sin(yaw)
    vx, vy = st[..., 7], st[..., 8]
    vel = np.stack([c * vx + s * vy, -s * vx + c * vy], -1)
    size = st[..., 3:6]
    for a in (pos, heading, vel, size):
        a[~valid] = 0.0

    ttp_set = {int(i): k for k, i in enumerate(raw.tracks_to_predict)}
    is_ttp = np.array([int(i) in ttp_set for i in slots])
    slot_of = {int(t): k for k, t in enumerate(slots)}
    ttp_slots = np.array([slot_of[int(i)] for i in raw.tracks_to_predict if int(i) in slot_of], np.int64)

    # ---- map
    pts_l, dir_l, kind_l, sub_l, fid_l = [], [], [], [], []
    for el in raw.map_elements:
        p = to_scene_frame(el.points, origin[:2], yaw)
        for sp, sd in segment_element(p, el.closed):
            pts_l.append(sp); dir_l.append(sd)
            kind_l.append(el.kind); sub_l.append(el.subtype)
            fid_l.append(el.feature_id if el.kind == C.MAP_LANE else -1)
    obs = valid[:, : C.CURRENT_T + 1]
    agent_xy = pos[:, : C.CURRENT_T + 1, :2][obs]
    keep = select_segments(pts_l, agent_xy, max_map_tokens) if pts_l else np.zeros(0, np.int64)
    M = len(keep)
    seg_pts = np.zeros((M, C.SEG_POINTS, 2), np.float32)
    seg_dir = np.zeros((M, C.SEG_POINTS, 2), np.float32)
    seg_mask = np.zeros((M, C.SEG_POINTS), bool)
    for j, k in enumerate(keep):
        n = len(pts_l[k])
        seg_pts[j, :n] = pts_l[k]; seg_dir[j, :n] = dir_l[k]; seg_mask[j, :n] = True
    seg_kind = np.array([kind_l[k] for k in keep], np.int64)
    seg_sub = np.array([sub_l[k] for k in keep], np.int64)
    seg_fid = np.array([fid_l[k] for k in keep], np.int64)

    # ---- signals: per step, state of the lane each lane segment belongs to
    seg_signal = np.full((T, M), C.NO_SIGNAL, np.int64)
    lane_cols = np.nonzero(seg_fid >= 0)[0]
    for t in range(T):
        ids, sts = raw.signal_lane_ids[t], raw.signal_states[t]
        if len(ids) == 0 or len(lane_cols) == 0:
            continue
        lut = dict(zip(ids.tolist(), sts.tolist()))
        for j in lane_cols:
            v = lut.get(int(seg_fid[j]))
            if v is not None:
                seg_signal[t, j] = v if 0 <= v < C.NUM_SIGNAL_STATES else 0

    return Scene(
        scenario_id=raw.scenario_id,
        track_index=slots,
        track_id=raw.track_id[slots],
        agent_type=raw.object_type[slots],
        is_sdc=(slots == sdc),
        is_ttp=is_ttp,
        ttp_slots=ttp_slots,
        pos=pos.astype(np.float32),
        heading=heading.astype(np.float32),
        size=size.astype(np.float32),
        vel=vel.astype(np.float32),
        valid=valid,
        seg_pts=seg_pts, seg_dir=seg_dir, seg_pt_mask=seg_mask,
        seg_kind=seg_kind, seg_subtype=seg_sub, seg_signal=seg_signal,
        origin=origin, yaw=yaw,
    )
