"""INERTNET v2 model (PREREG 4.1, 4.2).

Per step t (all steps computed in parallel; nothing feeds back from h_t):
  visible slot : agent token -> Cross-Attn(key/value = map tokens(+signal_t) + other
                 visible agent tokens at t)
  hidden slot  : missing token + class embedding (Cross-Attn skipped)
then the temporal encoder runs causally over t for every slot, GT Head reads
every step and Traj Head reads the requested start steps.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .. import constants as C
from ..data.dataset import AGENT_FEAT_DIM, POS_SCALE
from .encoders import TemporalEncoder

GT_DIM = 10   # pos(3) sin cos size(3) vel(2), normalised like the input features


@dataclass
class ModelConfig:
    encoder: str = "mamba"            # "mamba" | "gru"
    d_model: int = C.D_MODEL
    n_layers: int = C.N_LAYERS
    n_heads: int = 8
    d_state: int = C.MAMBA_D_STATE
    d_conv: int = C.MAMBA_D_CONV
    expand: int = C.MAMBA_EXPAND
    mamba_backend: str = "auto"       # auto | fast | ref
    num_modes: int = C.NUM_MODES
    future_steps: int = C.FUTURE_STEPS
    checkpoint_layers: bool = False   # PREREG 6 memory rule 1
    detach_anchor: bool = True        # PREREG 4.2 (only a test switches this off)
    attn_backend: str = "efficient"   # "efficient" (PREREG 6) | "math" (CPU tests)


def mlp(d_in, d_hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.ReLU(),
                         nn.Linear(d_hidden, d_out))


class MapEncoder(nn.Module):
    """Segment tokens: shared point MLP on (x, y, dx, dy), channel max-pool, + kind/sub-type emb."""

    def __init__(self, d: int):
        super().__init__()
        self.point_mlp = mlp(4, d, d)
        self.kind_emb = nn.Embedding(C.NUM_MAP_KINDS, d)
        self.subtype_emb = nn.Embedding(C.NUM_MAP_SUBTYPES, d)
        self.signal_emb = nn.Embedding(C.NUM_SIGNAL_STATES + 1, d)   # 9 states + "no signal"

    def forward(self, feat, pt_mask, kind, subtype):
        f = self.point_mlp(feat)                                    # [B, M, P, D]
        # max(dim).values, not amax: under torch.compile + bf16 the amax backward
        # (equal-to-max counting) produced NaN gradients; max() routes by index.
        f = f.masked_fill(~pt_mask[..., None], torch.finfo(f.dtype).min).max(2).values
        f = torch.where(pt_mask.any(-1, keepdim=True), f, torch.zeros_like(f))
        return f + self.kind_emb(kind) + self.subtype_emb(subtype)  # [B, M, D]


class CrossAttnBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, backend: str):
        super().__init__()
        self.h = n_heads
        self.norm_q, self.norm_kv, self.norm_ff = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.backend = SDPBackend.EFFICIENT_ATTENTION if backend == "efficient" else SDPBackend.MATH

    def forward(self, q_tok, kv_tok, allow):
        """q_tok [G, S, D], kv_tok [G, K, D], allow [G, S, K] bool -> [G, S, D]."""
        G, S, D = q_tok.shape
        K = kv_tok.shape[1]
        hd = D // self.h
        q = self.q(self.norm_q(q_tok)).view(G, S, self.h, hd).transpose(1, 2)
        k, v = self.kv(self.norm_kv(kv_tok)).view(G, K, 2, self.h, hd).permute(2, 0, 3, 1, 4)
        has_key = allow.any(-1, keepdim=True)                       # rows with no key -> zero output
        allow = allow | ~has_key
        bias = torch.zeros(allow.shape, dtype=q.dtype, device=q.device).masked_fill(
            ~allow, torch.finfo(q.dtype).min)
        with sdpa_kernel(self.backend):
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[:, None])
        a = a.transpose(1, 2).reshape(G, S, D) * has_key
        x = q_tok + self.o(a)
        return x + self.ff(self.norm_ff(x))


class InertNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.agent_mlp = mlp(AGENT_FEAT_DIM, d, d)
        self.class_emb = nn.Embedding(C.NUM_AGENT_CLASSES, d)
        self.missing_token = nn.Parameter(torch.randn(d) * 0.02)
        self.map_enc = MapEncoder(d)
        self.cross = CrossAttnBlock(d, cfg.n_heads, cfg.attn_backend)
        self.encoder = TemporalEncoder(cfg.encoder, d, cfg.n_layers, cfg.d_state, cfg.d_conv,
                                       cfg.expand, cfg.mamba_backend, cfg.checkpoint_layers)
        self.gt_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, GT_DIM))
        K, F_ = cfg.num_modes, cfg.future_steps
        self.traj_head = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d),
                                       nn.GELU(), nn.Linear(2 * d, K * (2 * F_ + 1)))

    # ------------------------------------------------------------------
    def step_inputs(self, b: dict) -> torch.Tensor:
        """Encoder inputs x [B, S, T, D] (Cross-Attn for visible slots, missing token otherwise)."""
        feat, vis = b["inp_feat"], b["vis"]                         # [B,S,T,F], [B,S,T]
        B, S, T, _ = feat.shape
        cls = self.class_emb(b["agent_type"])[:, :, None]           # [B,S,1,D]
        tok = self.agent_mlp(feat) + cls                            # [B,S,T,D]
        map_tok = self.map_enc(b["map_feat"], b["map_pt_mask"], b["map_kind"], b["map_subtype"])
        M = map_tok.shape[1]
        kv_map = map_tok[:, None] + self.map_enc.signal_emb(b["map_signal"])     # [B,T,M,D]
        q = tok.transpose(1, 2)                                     # [B,T,S,D]
        kv = torch.cat([kv_map, q], 2)                              # [B,T,M+S,D]
        vis_t = vis.transpose(1, 2)                                 # [B,T,S]
        map_ok = b["map_mask"][:, None, None, :].expand(B, T, S, M)
        eye = torch.eye(S, dtype=torch.bool, device=feat.device)
        agent_ok = vis_t[:, :, None, :] & ~eye                      # other visible agents
        allow = torch.cat([map_ok, agent_ok], -1)                   # [B,T,S,M+S]
        x = self.cross(q.reshape(B * T, S, -1), kv.reshape(B * T, M + S, -1),
                       allow.reshape(B * T, S, M + S)).view(B, T, S, -1).transpose(1, 2)
        missing = (self.missing_token + cls).expand(B, S, T, -1)
        return torch.where(vis[..., None], x, missing.to(x.dtype))

    def forward(self, b: dict, traj_t: torch.Tensor | None = None, return_gates: bool = False,
                dt_mult: float = 1.0, return_hidden: bool = False) -> dict:
        """traj_t: [E] long start steps for Traj Head (None: skip Traj Head).
        return_hidden: also return the encoder output h [B,S,T,D] (analysis only)."""
        x = self.step_inputs(b)
        B, S, T, D = x.shape
        enc = self.encoder(x.reshape(B * S, T, D), return_gates=return_gates, dt_mult=dt_mult)
        h, gates = enc if return_gates else (enc, None)
        h = h.view(B, S, T, D)
        out = {"gt": self.gt_head(h).float()}                       # [B,S,T,10]
        if gates is not None:
            out["gates"] = gates.view(B, S, T, -1)
        if return_hidden:
            out["h"] = h
        if traj_t is not None:
            out.update(self.predict(b, h, out["gt"], traj_t))
        return out

    def predict(self, b, h, gt, traj_t):
        cfg = self.cfg
        slots = b["pred_slots"]                                     # [B,Q]
        B, Q = slots.shape
        bi = torch.arange(B, device=h.device)[:, None, None]
        si = slots[:, :, None]
        ti = traj_t[None, None, :]
        hq = h[bi, si, ti]                                          # [B,Q,E,D]
        E = traj_t.shape[0]
        raw = self.traj_head(hq).float().view(B, Q, E, cfg.num_modes, 2 * cfg.future_steps + 1)
        traj = raw[..., :-1].reshape(B, Q, E, cfg.num_modes, cfg.future_steps, 2)
        logits = raw[..., -1]
        # anchors (4.2): observed pose if visible at t, else GT Head estimate (detached)
        f = b["inp_feat"][bi, si, ti]                               # [B,Q,E,10]
        obs = torch.stack([f[..., 0] * POS_SCALE, f[..., 1] * POS_SCALE,
                           torch.atan2(f[..., 3], f[..., 4])], -1)
        g = gt[bi, si, ti]
        if cfg.detach_anchor:
            g = g.detach()
        est = torch.stack([g[..., 0] * POS_SCALE, g[..., 1] * POS_SCALE,
                           torch.atan2(g[..., 3], g[..., 4])], -1)
        visible = b["vis"][bi, si, ti]                              # [B,Q,E]
        anchor = torch.where(visible[..., None], obs.float(), est)
        return {"traj_local": traj, "mode_logits": logits, "anchor": anchor,
                "anchor_is_est": ~visible, "traj_t": traj_t}


def local_to_scene(traj_local: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """traj_local [..., K, F, 2] (normalised, anchor frame) -> scene frame metres."""
    c, s = torch.cos(anchor[..., 2]), torch.sin(anchor[..., 2])
    xl, yl = traj_local[..., 0] * POS_SCALE, traj_local[..., 1] * POS_SCALE
    c, s = c[..., None, None], s[..., None, None]
    x = anchor[..., 0, None, None] + c * xl - s * yl
    y = anchor[..., 1, None, None] + s * xl + c * yl
    return torch.stack([x, y], -1)


def scene_to_local(xy: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
    """xy [..., F, 2] metres scene frame -> normalised anchor frame (anchor [..., 3])."""
    c, s = torch.cos(anchor[..., 2])[..., None], torch.sin(anchor[..., 2])[..., None]
    dx = xy[..., 0] - anchor[..., 0, None]
    dy = xy[..., 1] - anchor[..., 1, None]
    return torch.stack([c * dx + s * dy, -s * dx + c * dy], -1) / POS_SCALE


def count_parameters(model: nn.Module) -> dict:
    tot = sum(p.numel() for p in model.parameters())
    enc = sum(p.numel() for p in model.encoder.parameters())
    return {"total": tot, "encoder": enc, "non_encoder": tot - enc}
