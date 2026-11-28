"""Losses (PREREG 6): L = λ_gt L_gt + λ_traj L_traj + λ_mode L_mode.

Each term is returned as (sum, count) so gradient accumulation can normalise
by the whole effective batch (6, memory rule). ``total(terms, counts)`` turns
them into the loss; for a single micro-batch counts are its own.

Regression losses are computed in physical units: metres (position, size,
trajectory), m/s (velocity), unitless (sin, cos of heading), with smooth L1
beta = 1 (PREREG 13). The networks emit normalised values (``POS_SCALE`` etc.,
numerical conditioning only); they are converted back before the loss.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .. import constants as C
from ..data.dataset import POS_SCALE, SIZE_SCALE, VEL_SCALE
from ..model.inertnet import scene_to_local

SMOOTH_L1_BETA = 1.0


def gt_targets(b: dict) -> torch.Tensor:
    """[.., 10] physical GT state: pos (m), sin, cos, size (m), vel (m/s)."""
    h = b["gt_heading"]
    return torch.cat([b["gt_pos"], torch.sin(h)[..., None], torch.cos(h)[..., None],
                      b["gt_size"], b["gt_vel"]], -1)


def gt_physical(pred: torch.Tensor) -> torch.Tensor:
    """GT Head output (normalised) -> physical units, layout as gt_targets."""
    return torch.cat([pred[..., 0:3] * POS_SCALE, pred[..., 3:5], pred[..., 5:8] * SIZE_SCALE,
                      pred[..., 8:10] * VEL_SCALE], -1)


def _sl1(a, b):
    return F.smooth_l1_loss(a, b, reduction="none", beta=SMOOTH_L1_BETA)


def gt_step_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Per-step L_gt (physical units): sum over (pos, heading, size, vel) of the
    per-component mean of smooth L1."""
    e = _sl1(pred, tgt)
    return (e[..., 0:3].mean(-1) + e[..., 3:5].mean(-1) + e[..., 5:8].mean(-1) + e[..., 8:10].mean(-1))


def future_targets(b: dict, slots: torch.Tensor, traj_t: torch.Tensor, F_: int):
    """GT future of pred slots for each start t: xy [B,Q,E,F,2] (m), valid [B,Q,E,F]."""
    B, Q = slots.shape
    T = b["gt_valid"].shape[2]
    steps = traj_t[:, None] + torch.arange(1, F_ + 1, device=slots.device)[None]   # [E,F]
    in_range = steps < T
    steps = steps.clamp(max=T - 1)
    bi = torch.arange(B, device=slots.device)[:, None, None, None]
    si = slots[:, :, None, None]
    xy = b["gt_pos"][..., :2][bi, si, steps[None, None]]
    valid = b["gt_valid"][bi, si, steps[None, None]] & in_range[None, None]
    return xy, valid


def _traj_errors(out: dict, b: dict):
    """Trajectory in metres (anchor frame), target, future validity, per-mode ADE, selection."""
    traj = out["traj_local"] * POS_SCALE                             # [B,Q,E,K,F,2] m, anchor frame
    Fh = traj.shape[-2]
    xy, fv = future_targets(b, b["pred_slots"], out["traj_t"], Fh)
    tgt = scene_to_local(xy, out["anchor"]) * POS_SCALE              # [B,Q,E,F,2] m; anchor detached
    sel = b["pred_mask"][..., None] & fv.any(-1)                     # [B,Q,E]
    fvf = fv[..., None, :].float()                                    # [B,Q,E,1,F]
    dist = torch.linalg.vector_norm(traj - tgt[:, :, :, None], dim=-1)   # [B,Q,E,K,F]
    ade = (dist * fvf).sum(-1) / fvf.sum(-1).clamp_min(1.0)           # [B,Q,E,K]
    return traj, tgt, fvf, ade, sel


@torch.no_grad()
def mode_wins(out: dict, b: dict) -> torch.Tensor:
    """[K] number of predictions each mode wins (lowest ADE): dead-mode check."""
    _, _, _, ade, sel = _traj_errors(out, b)
    best = ade.argmin(-1)[sel]
    return torch.bincount(best, minlength=ade.shape[-1])


def loss_terms(out: dict, b: dict, k_modes: int = C.WTA_K) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{name: (sum, count)} for gt_vis, gt_occ, traj, mode.

    L_traj: smooth L1 of the k_modes lowest-ADE modes (k=1: winner-takes-all).
    """
    valid = b["gt_valid"] & b["slot_mask"][..., None]
    T_out = out["gt"].shape[2]
    valid = valid[:, :, :T_out]
    occ = b["occ"][:, :, :T_out] & valid
    vis = valid & ~occ
    step = gt_step_loss(gt_physical(out["gt"]), gt_targets(b)[:, :, :T_out])
    terms = {
        "gt_vis": ((step * vis).sum(), vis.sum()),
        "gt_occ": ((step * occ).sum(), occ.sum()),
    }
    if "traj_local" in out:
        traj, tgt, fvf, ade, sel = _traj_errors(out, b)
        per_mode = (_sl1(traj, tgt[:, :, :, None].expand_as(traj)).mean(-1) * fvf).sum(-1) \
            / fvf.sum(-1).clamp_min(1.0)                              # [B,Q,E,K]
        topk = ade.detach().topk(k_modes, dim=-1, largest=False).indices
        l_traj = torch.gather(per_mode, -1, topk).mean(-1)            # [B,Q,E]
        best = ade.detach().argmin(-1)
        ce = F.cross_entropy(out["mode_logits"].flatten(0, 2), best.flatten(),
                             reduction="none").view_as(best)
        terms["traj"] = ((l_traj * sel).sum(), sel.sum())
        terms["mode"] = ((ce * sel).sum(), sel.sum())
    return terms


LAMBDA = {"gt": C.LAMBDA_GT, "traj": C.LAMBDA_TRAJ, "mode": C.LAMBDA_MODE}


def total_loss(terms: dict, counts: dict | None = None) -> tuple[torch.Tensor, dict]:
    """L = λ_gt (mean_vis + mean_occ) + λ_traj L_traj + λ_mode L_mode.

    counts: per-term normaliser over the effective batch (defaults to this
    micro-batch's own counts).
    """
    counts = counts or {k: v[1] for k, v in terms.items()}
    mean = {k: terms[k][0] / counts[k].clamp_min(1) for k in terms}
    loss = LAMBDA["gt"] * (mean["gt_vis"] + mean["gt_occ"])
    if "traj" in terms:
        loss = loss + LAMBDA["traj"] * mean["traj"] + LAMBDA["mode"] * mean["mode"]
    return loss, {k: v.detach() for k, v in mean.items()}


def count_terms(b: dict, traj_t: torch.Tensor, future_steps: int = C.FUTURE_STEPS) -> dict:
    """The counts loss_terms() will produce, from the batch alone (no forward)."""
    valid = b["gt_valid"] & b["slot_mask"][..., None]
    occ = b["occ"] & valid
    _, fv = future_targets(b, b["pred_slots"], traj_t, future_steps)
    sel = b["pred_mask"][..., None] & fv.any(-1)
    return {"gt_vis": (valid & ~occ).sum(), "gt_occ": occ.sum(), "traj": sel.sum(), "mode": sel.sum()}
