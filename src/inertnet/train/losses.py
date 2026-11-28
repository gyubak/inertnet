"""Losses (PREREG 6): L = 1.0 L_gt + 5.0 L_traj + 1.0 L_mode.

Each term is returned as (sum, count) so gradient accumulation can normalise
by the whole effective batch (6, memory rule). ``total(terms, counts)`` turns
them into the loss; for a single micro-batch counts are its own.

Targets are in the normalised units of the input features (pos/50 m,
vel/10 m/s, size/10 m); smooth L1 uses beta = SMOOTH_L1_BETA in those units.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .. import constants as C
from ..data.dataset import POS_SCALE, SIZE_SCALE, VEL_SCALE
from ..model.inertnet import scene_to_local

SMOOTH_L1_BETA = 0.1


def ewta_k(progress: float, num_modes: int = C.NUM_MODES) -> int:
    """Evolving WTA: modes updated = 6 / 3 / 2 / 1 over 0-20 / 20-40 / 40-60 / 60-100 % (6)."""
    if progress < 0.2:
        return num_modes
    if progress < 0.4:
        return 3
    if progress < 0.6:
        return 2
    return 1


def gt_targets(b: dict) -> torch.Tensor:
    h = b["gt_heading"]
    return torch.cat([b["gt_pos"] / POS_SCALE, torch.sin(h)[..., None], torch.cos(h)[..., None],
                      b["gt_size"] / SIZE_SCALE, b["gt_vel"] / VEL_SCALE], -1)


def _sl1(a, b):
    return F.smooth_l1_loss(a, b, reduction="none", beta=SMOOTH_L1_BETA)


def gt_step_loss(pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Per-step L_gt: sum over (pos, heading, size, vel) of the per-component mean."""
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


def loss_terms(out: dict, b: dict, k_modes: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{name: (sum, count)} for gt_vis, gt_occ, traj, mode."""
    valid = b["gt_valid"] & b["slot_mask"][..., None]
    T_out = out["gt"].shape[2]
    valid = valid[:, :, :T_out]
    occ = b["occ"][:, :, :T_out] & valid
    vis = valid & ~occ
    step = gt_step_loss(out["gt"], gt_targets(b)[:, :, :T_out])
    terms = {
        "gt_vis": ((step * vis).sum(), vis.sum()),
        "gt_occ": ((step * occ).sum(), occ.sum()),
    }
    if "traj_local" in out:
        traj = out["traj_local"]                                     # [B,Q,E,K,F,2]
        Fh = traj.shape[-2]
        xy, fv = future_targets(b, b["pred_slots"], out["traj_t"], Fh)
        tgt = scene_to_local(xy, out["anchor"])                      # [B,Q,E,F,2]; anchor detached
        sel = b["pred_mask"][..., None] & fv.any(-1)                 # [B,Q,E]
        fvf = fv[..., None, :].float()                                # [B,Q,E,1,F]
        dist = torch.linalg.vector_norm(traj - tgt[:, :, :, None], dim=-1)   # [B,Q,E,K,F]
        ade = (dist * fvf).sum(-1) / fvf.sum(-1).clamp_min(1.0)       # [B,Q,E,K]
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
