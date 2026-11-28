"""Temporal encoders (PREREG 4.2): Mamba or cell-level GRU in one shared wrapper.

Wrapper, identical for both: n_layers x [x = x + Layer(RMSNorm(x))], then a
final RMSNorm. Layers map [N, T, D] -> [N, T, D] causally over T.

Recurrent state is kept in fp32 under bf16 autocast (6): the GRU recurrence
runs with autocast disabled; the Mamba scan runs in fp32 (mamba-ssm kernels do
this internally, the reference path does it explicitly).

Gate recording (9.1) returns the per-step *retention* (coefficient on the
previous state, 0..1), averaged over channels:
  GRU:   z_t  (h_t = z_t * h_{t-1} + (1 - z_t) * n_t, nn.GRU convention)
  Mamba: mean over d_state of exp(delta_t * A), delta after softplus
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:  # fused kernels (pod)
    from mamba_ssm.ops.selective_scan_interface import mamba_inner_fn  # type: ignore
    from causal_conv1d import causal_conv1d_fn  # type: ignore  # noqa: F401
    HAS_MAMBA_SSM = True
except Exception:  # pragma: no cover - depends on environment
    mamba_inner_fn = None
    HAS_MAMBA_SSM = False


def _no_autocast(device_type: str):
    return torch.autocast(device_type=device_type, enabled=False)


# ------------------------------------------------------------------- GRU ---

class GRULayer(nn.Module):
    """Single-layer GRU written cell by cell. Parameter names/layout match
    ``nn.GRU`` (gate order r, z, n), so ``load_state_dict`` from a 1-layer
    nn.GRU (with the ``_l0`` suffix stripped) reproduces its outputs."""

    def __init__(self, d_in: int, d_hidden: int):
        super().__init__()
        self.d_hidden = d_hidden
        self.weight_ih = nn.Parameter(torch.empty(3 * d_hidden, d_in))
        self.weight_hh = nn.Parameter(torch.empty(3 * d_hidden, d_hidden))
        self.bias_ih = nn.Parameter(torch.empty(3 * d_hidden))
        self.bias_hh = nn.Parameter(torch.empty(3 * d_hidden))
        k = 1.0 / math.sqrt(d_hidden)
        for p in self.parameters():
            nn.init.uniform_(p, -k, k)

    def load_from_nn_gru(self, gru: nn.GRU):
        with torch.no_grad():
            self.weight_ih.copy_(gru.weight_ih_l0)
            self.weight_hh.copy_(gru.weight_hh_l0)
            self.bias_ih.copy_(gru.bias_ih_l0)
            self.bias_hh.copy_(gru.bias_hh_l0)

    def forward(self, x: torch.Tensor, h0: torch.Tensor | None = None, return_gate: bool = False,
                return_state: bool = False):
        N, T, _ = x.shape
        H = self.d_hidden
        gi = F.linear(x, self.weight_ih, self.bias_ih)            # [N, T, 3H], may be bf16
        with _no_autocast(x.device.type):
            gi = gi.float()
            w_hh, b_hh = self.weight_hh.float(), self.bias_hh.float()
            h = torch.zeros(N, H, device=x.device, dtype=torch.float32) if h0 is None else h0.float()
            outs, gates = [], []
            for t in range(T):
                gh = F.linear(h, w_hh, b_hh)
                i_r, i_z, i_n = gi[:, t].chunk(3, -1)
                h_r, h_z, h_n = gh.chunk(3, -1)
                r = torch.sigmoid(i_r + h_r)
                z = torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n)
                h = (1.0 - z) * n + z * h
                outs.append(h)
                if return_gate:
                    gates.append(z.mean(-1))
            y = torch.stack(outs, 1)
        out = (y.to(x.dtype) if x.dtype != torch.float32 else y,)
        if return_gate:
            out += (torch.stack(gates, 1),)                       # [N, T]
        if return_state:
            out += (h,)
        return out if len(out) > 1 else out[0]


# ----------------------------------------------------------------- Mamba ---

class MambaLayer(nn.Module):
    """Mamba (S6) mixer. Parameter names, shapes and init follow
    ``mamba_ssm.modules.mamba_simple.Mamba`` so state dicts are interchangeable.

    backend: "fast" (mamba_ssm.mamba_inner_fn), "ref" (pure PyTorch), "auto"
    (fast on CUDA when available, else ref).
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 dt_rank: int | str = "auto", dt_min: float = 0.001, dt_max: float = 0.1,
                 dt_init_floor: float = 1e-4, dt_scale: float = 1.0, backend: str = "auto"):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
        self.backend = backend
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv, groups=self.d_inner,
                                padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
                       + math.log(dt_min)).clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))   # inverse softplus
        self.dt_proj.bias._no_reinit = True
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    # -- pieces shared by both paths
    def _conv_x(self, x_in: torch.Tensor) -> torch.Tensor:
        """x_in [N, E, T] -> silu(causal depthwise conv) [N, E, T]."""
        T = x_in.shape[-1]
        return F.silu(self.conv1d(x_in)[..., :T])

    def _delta_BC(self, xc: torch.Tensor):
        """xc [N, E, T] -> delta [N, E, T] (fp32, after softplus), B, C [N, S, T]."""
        dbl = self.x_proj(xc.transpose(1, 2))                       # [N, T, R+2S]
        dt, Bm, Cm = torch.split(dbl, [self.dt_rank, self.d_state, self.d_state], -1)
        dt = F.linear(dt, self.dt_proj.weight)                       # bias added in fp32 below
        with _no_autocast(xc.device.type):
            delta = F.softplus(dt.float().transpose(1, 2) + self.dt_proj.bias.float()[None, :, None])
        return delta, Bm.transpose(1, 2), Cm.transpose(1, 2)

    def _use_fast(self, x: torch.Tensor) -> bool:
        if self.backend == "ref":
            return False
        if self.backend == "fast":
            if not HAS_MAMBA_SSM:
                raise RuntimeError("mamba_ssm not installed")
            return True
        return HAS_MAMBA_SSM and x.is_cuda

    def retention(self, x: torch.Tensor, dt_mult: float = 1.0) -> torch.Tensor:
        """Channel-mean retention [N, T] for input x [N, T, D] (no scan needed)."""
        xz = self.in_proj(x).transpose(1, 2)
        xi, _ = xz.chunk(2, 1)
        delta, _, _ = self._delta_BC(self._conv_x(xi))
        delta = delta * dt_mult
        A = -torch.exp(self.A_log.float())                           # [E, S]
        with _no_autocast(x.device.type):
            ret = torch.exp(delta[:, :, :, None] * A[None, :, None, :]).mean(-1)   # [N, E, T]
        return ret.mean(1)

    def forward(self, x: torch.Tensor, return_gate: bool = False, dt_mult: float = 1.0):
        N, T, _ = x.shape
        A = -torch.exp(self.A_log.float())
        if self._use_fast(x) and dt_mult == 1.0:
            xz = self.in_proj(x).transpose(1, 2)                     # [N, 2E, T]
            y = mamba_inner_fn(xz, self.conv1d.weight, self.conv1d.bias, self.x_proj.weight,
                               self.dt_proj.weight, self.out_proj.weight, self.out_proj.bias, A,
                               None, None, self.D.float(), delta_bias=self.dt_proj.bias.float(),
                               delta_softplus=True)
            if return_gate:
                return y, self.retention(x)
            return y
        y, ret = self._forward_ref(x, A, dt_mult, return_gate)
        return (y, ret) if return_gate else y

    def _forward_ref(self, x, A, dt_mult, return_gate):
        xz = self.in_proj(x).transpose(1, 2)                         # [N, 2E, T]
        xi, z = xz.chunk(2, 1)
        xc = self._conv_x(xi)
        delta, Bm, Cm = self._delta_BC(xc)
        delta = delta * dt_mult
        with _no_autocast(x.device.type):
            u, Bm, Cm, z = xc.float(), Bm.float(), Cm.float(), z.float()
            dA = torch.exp(delta[:, :, :, None] * A[None, :, None, :])          # [N, E, T, S]
            dBu = (delta * u)[:, :, :, None] * Bm.transpose(1, 2)[:, None]      # [N, E, T, S]
            h = torch.zeros(x.shape[0], self.d_inner, self.d_state, device=x.device, dtype=torch.float32)
            ys = []
            for t in range(x.shape[1]):
                h = dA[:, :, t] * h + dBu[:, :, t]
                ys.append(torch.einsum("nes,ns->ne", h, Cm[:, :, t]))
            y = torch.stack(ys, -1) + u * self.D.float()[None, :, None]          # [N, E, T]
            y = y * F.silu(z)
            ret = dA.mean(-1).mean(1) if return_gate else None                  # [N, T]
        y = self.out_proj(y.transpose(1, 2).to(x.dtype))
        return y, ret


# --------------------------------------------------------------- wrapper ---

class TemporalEncoder(nn.Module):
    def __init__(self, kind: str, d_model: int, n_layers: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, mamba_backend: str = "auto", checkpoint_layers: bool = False):
        super().__init__()
        assert kind in ("mamba", "gru")
        self.kind = kind
        self.checkpoint_layers = checkpoint_layers
        self.norms = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(n_layers)])
        if kind == "mamba":
            self.layers = nn.ModuleList([
                MambaLayer(d_model, d_state, d_conv, expand, backend=mamba_backend)
                for _ in range(n_layers)])
        else:
            self.layers = nn.ModuleList([GRULayer(d_model, d_model) for _ in range(n_layers)])
        self.norm_f = nn.RMSNorm(d_model)

    def _block(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers[i](self.norms[i](x))

    def forward(self, x: torch.Tensor, return_gates: bool = False, dt_mult: float = 1.0):
        """x [N, T, D] -> h [N, T, D] (and gates [N, T, L] if requested)."""
        gates = []
        for i, layer in enumerate(self.layers):
            if return_gates or dt_mult != 1.0:
                kw = {"return_gate": True}
                if self.kind == "mamba":
                    kw["dt_mult"] = dt_mult
                y, g = layer(self.norms[i](x), **kw)
                x = x + y
                gates.append(g)
            elif self.checkpoint_layers and self.training and torch.is_grad_enabled():
                x = checkpoint(self._block, i, x, use_reentrant=False)
            else:
                x = self._block(i, x)
        h = self.norm_f(x)
        if return_gates:
            return h, torch.stack(gates, -1)
        return h
