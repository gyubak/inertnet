"""Artificial occlusion (PREREG 5.2 training, 5.3 P2 evaluation).

Masks are boolean [A, T]; True = hidden from the input. Ground truth is never
modified; the dataset builds the model input from ``valid & ~occ`` only.
"""
from __future__ import annotations

import zlib

import numpy as np

from .. import constants as C


def feasible_start_range(valid_row: np.ndarray) -> tuple[int, int] | None:
    """(s_min, last_valid) for a training gap, or None if no 5-step gap fits.

    Constraints (5.2): start after t=10, at least 10 observed steps before the
    start, and the gap lies inside [first_valid, last_valid].
    """
    idx = np.nonzero(valid_row)[0]
    if len(idx) == 0:
        return None
    first, last = int(idx[0]), int(idx[-1])
    if len(idx) < C.TRAIN_OCC_MIN_OBS_BEFORE:
        return None
    # smallest s with >=10 valid steps in [0, s-1]
    s_obs = int(idx[C.TRAIN_OCC_MIN_OBS_BEFORE - 1]) + 1
    s_min = max(C.TRAIN_OCC_MIN_START, first, s_obs)
    if last - s_min + 1 < C.TRAIN_OCC_MIN_LEN:
        return None
    return s_min, last


def sample_train_occlusion(valid: np.ndarray, is_sdc: np.ndarray, rng: np.random.Generator,
                           p: float = C.TRAIN_OCC_P) -> np.ndarray:
    """One gap per selected agent.

    Every non-SDC agent is selected with probability p. A selected agent gets a
    gap whose length is uniform over the feasible lengths in 5..50 and whose start
    is uniform over the feasible starts for that length. Agents for which no
    5-step gap fits get none.
    """
    A, T = valid.shape
    occ = np.zeros((A, T), bool)
    for a in range(A):
        if is_sdc[a]:
            continue
        u = rng.random()          # drawn for every non-SDC agent: fixed stream layout
        if u >= p:
            continue
        rngs = feasible_start_range(valid[a])
        if rngs is None:
            continue
        s_min, last = rngs
        L_max = min(C.TRAIN_OCC_MAX_LEN, last - s_min + 1)
        L = int(rng.integers(C.TRAIN_OCC_MIN_LEN, L_max + 1))
        s = int(rng.integers(s_min, last - L + 2))
        occ[a, s:s + L] = True
    return occ


def scene_seed(scenario_id: str) -> int:
    return zlib.crc32(scenario_id.encode())


def p2_targets(valid: np.ndarray, is_ttp: np.ndarray, is_sdc: np.ndarray,
               ttp_slots: np.ndarray) -> np.ndarray:
    """Slots of P2 targets (5.3): tracks_to_predict, not SDC, valid at all t=0..40."""
    full = valid[:, : C.P2_T + 1].all(1)
    return np.array([s for s in ttp_slots if full[s] and not is_sdc[s]], np.int64)


def p2_occlusion(scenario_id: str, valid: np.ndarray, is_ttp: np.ndarray, is_sdc: np.ndarray,
                 ttp_slots: np.ndarray, seed: int = C.P2_SEED):
    """Fixed-seed P2 gaps. Returns (targets [Q], gap_steps [Q], occ [A, T]).

    G is drawn per target from {5,10,15,20} steps; the gap is t=41-G..40.
    The draw depends only on (seed, scenario_id, target order), so both models
    and every run see the same gaps.
    """
    targets = p2_targets(valid, is_ttp, is_sdc, ttp_slots)
    rng = np.random.default_rng([seed, scene_seed(scenario_id)])
    g_idx = rng.integers(0, len(C.P2_GAP_STEPS), size=len(targets))
    gaps = np.asarray(C.P2_GAP_STEPS, np.int64)[g_idx]
    occ = np.zeros(valid.shape, bool)
    for s, g in zip(targets, gaps):
        occ[s, C.P2_T + 1 - g: C.P2_T + 1] = True
    return targets, gaps, occ
