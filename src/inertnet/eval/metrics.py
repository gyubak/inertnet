"""Metrics (PREREG 7.1, 7.2), constant-velocity baseline (7.3), trajectory types (7.4).

All functions are numpy, per agent, metres. A metric with no valid ground-truth
step is NaN and is dropped from aggregation.
"""
from __future__ import annotations

import numpy as np

from .. import constants as C

# ----------------------------------------------------------------- 7.1/7.2 ---


def displacement_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray,
                         horizons_steps: tuple[int, ...]) -> dict:
    """pred [K, F, 2], gt [F, 2], valid [F] (step i = t0 + 1 + i).

    minADE: min over modes of the mean L2 over valid steps.
    minFDE: min over modes of the L2 at the last horizon step (NaN if invalid).
    min_err@h: min over modes of the L2 at step h (1-based, NaN if invalid).
    """
    F_ = gt.shape[0]
    pred = pred[:, :F_]
    err = np.linalg.norm(pred - gt[None], axis=-1)                 # [K, F]
    out = {}
    if valid.any():
        out["minADE"] = float(err[:, valid].mean(1).min())
    else:
        out["minADE"] = float("nan")
    out["minFDE"] = float(err[:, F_ - 1].min()) if valid[F_ - 1] else float("nan")
    for h in horizons_steps:
        out[f"err@{h}"] = float(err[:, h - 1].min()) if valid[h - 1] else float("nan")
    return out


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def state_errors(pred_xy, pred_vel, pred_heading, gt_xy, gt_vel, gt_heading) -> dict:
    return {"pos_err": float(np.linalg.norm(pred_xy - gt_xy)),
            "vel_err": float(np.linalg.norm(pred_vel - gt_vel)),
            "heading_err": float(abs(wrap(pred_heading - gt_heading)))}


# --------------------------------------------------------------------- 7.3 ---

def constant_velocity(inp_xy: np.ndarray, vis: np.ndarray, t0: int, horizon: int):
    """Constant-velocity extrapolation from the input only.

    inp_xy [T_in, 2] observed positions (anything at hidden steps is ignored),
    vis [T_in] visibility. Velocity from the last two visible steps at t<=t0
    (P1: t=9,10; P2: the two steps before the gap). Returns positions for
    t = t0+1 .. t0+horizon [horizon, 2] and the position at t0 [2].
    With a single visible step the velocity is zero.
    """
    idx = np.nonzero(vis[: t0 + 1])[0]
    if len(idx) == 0:
        raise ValueError("no visible step")
    t1 = int(idx[-1])
    p1 = inp_xy[t1].astype(np.float64)
    if len(idx) >= 2:
        t_a = int(idx[-2])
        v = (p1 - inp_xy[t_a]) / ((t1 - t_a) * C.DT)
    else:
        v = np.zeros(2)
    steps = np.arange(t0 - t1, t0 - t1 + horizon + 1)                 # t0..t0+horizon, relative to t1
    traj = p1[None] + v[None] * steps[:, None] * C.DT
    return traj[1:], traj[0]


# --------------------------------------------------------------------- 7.4 ---
# Port of ClassifyTrack, waymo_open_dataset/metrics/motion_metrics_utils.cc
# (waymo-research/waymo-open-dataset master, fetched 2026-11-28).

TRAJ_TYPES = ("STATIONARY", "STRAIGHT", "STRAIGHT_LEFT", "STRAIGHT_RIGHT", "LEFT_U_TURN",
              "LEFT_TURN", "RIGHT_U_TURN", "RIGHT_TURN")
TYPE_GROUP = {"STATIONARY": "stationary", "STRAIGHT": "straight",
              "STRAIGHT_LEFT": "gentle", "STRAIGHT_RIGHT": "gentle",
              "LEFT_TURN": "turn", "RIGHT_TURN": "turn", "LEFT_U_TURN": "turn", "RIGHT_U_TURN": "turn"}
GROUPS = ("stationary", "straight", "gentle", "turn")

_MAX_SPEED_STATIONARY = 2.0
_MAX_DISP_STATIONARY = 3.0
_MAX_LAT_STRAIGHT = 2.5
_MIN_LON_UTURN = 0.0
_MAX_HEADING_STRAIGHT = np.pi / 6.0


def classify_track(start_step: int, xy: np.ndarray, vel: np.ndarray, heading: np.ndarray,
                   valid: np.ndarray, end_step: int = C.NUM_STEPS - 1) -> str | None:
    """xy [T,2], vel [T,2], heading [T], valid [T]. Start = start_step, end = last
    valid step in (start_step, end_step]. None if either is missing (as upstream)."""
    after = np.nonzero(valid[start_step + 1: end_step + 1])[0]
    if len(after) == 0 or not valid[start_step]:
        return None
    e = start_step + 1 + int(after[-1])
    d = xy[e].astype(np.float64) - xy[start_step]
    disp = float(np.hypot(d[0], d[1]))
    hd = float(wrap(heading[e] - heading[start_step]))
    c, s = np.cos(-heading[start_step]), np.sin(-heading[start_step])
    dx, dy = c * d[0] - s * d[1], s * d[0] + c * d[1]
    max_speed = max(float(np.hypot(*vel[start_step])), float(np.hypot(*vel[e])))
    if max_speed < _MAX_SPEED_STATIONARY and disp < _MAX_DISP_STATIONARY:
        return "STATIONARY"
    if abs(hd) < _MAX_HEADING_STRAIGHT:
        if abs(dy) < _MAX_LAT_STRAIGHT:
            return "STRAIGHT"
        return "STRAIGHT_RIGHT" if dy < 0 else "STRAIGHT_LEFT"
    if dy < 0:
        return "RIGHT_U_TURN" if dx < _MIN_LON_UTURN else "RIGHT_TURN"
    if dx < _MIN_LON_UTURN:
        return "LEFT_U_TURN"
    return "LEFT_TURN"
