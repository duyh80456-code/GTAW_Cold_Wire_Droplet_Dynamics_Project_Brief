"""Physics-SSM (proposed) and the LSTM / PINN reference models (Section 6.3).

Physics-SSM = selective state-space (Mamba) blocks from alxndrTL/mamba.py (pure PyTorch, runs on
CPU; switches to the official CUDA kernel via MambaConfig.use_cuda when mamba_ssm is installed),
extended so the control input u(t) = (I, H, vw, vt) -- each value with its availability flag,
dataset.control_features -- enters
  (1) the input projection: x_t = W [y_t, mask_t, u_t]
  (2) the step size of every block: Delta_t = softplus(W_dt x_t + W_u u_t + b)
so the discretised transition exp(Delta(u) A) -- i.e. the latent time constants -- depend on
the operating condition (h' = A(u) h + B(u) u in the brief's notation).

All models return per-step outputs with shapes
  q      (B, L, H, D, Q)  standardised descriptor quantiles for every horizon
  ttt    (B, L)           log(1 + frames to next transfer)
  det    (B, L, H)        logits: transfer (detachment) within h
"""
from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..thirdparty import add as _add_third_party

_add_third_party("mamba.py")
from mambapy.mamba import MambaBlock, MambaConfig, RMSNorm  # noqa: E402  (third-party)


# ----------------------------------------------------------------------------------- heads
class Heads(nn.Module):
    def __init__(self, d: int, n_desc: int, horizons: Sequence[int], quantiles: Sequence[float]):
        super().__init__()
        self.D, self.H, self.Q = n_desc, len(horizons), len(quantiles)
        assert self.Q % 2 == 1, "use an odd number of quantiles (median in the middle)"
        self.q = nn.Linear(d, self.H * self.D * self.Q)
        self.ttt = nn.Linear(d, 1)
        self.det = nn.Linear(d, self.H)

    def forward(self, h) -> Dict[str, torch.Tensor]:
        B, L, _ = h.shape
        raw = self.q(h).view(B, L, self.H, self.D, self.Q)
        # monotone quantiles: median + cumulative softplus offsets on either side
        mid = self.Q // 2
        med = raw[..., mid:mid + 1]
        up = torch.cumsum(F.softplus(raw[..., mid + 1:]), -1)
        lo = torch.flip(torch.cumsum(F.softplus(torch.flip(raw[..., :mid], [-1])), -1), [-1])
        q = torch.cat([med - lo, med, med + up], -1)
        return {"q": q, "ttt": F.softplus(self.ttt(h)).squeeze(-1), "det": self.det(h)}


# -------------------------------------------------------------------- control-conditioned SSM
class ControlMambaBlock(MambaBlock):
    """mambapy MambaBlock whose step size Delta also depends on the control input u."""

    def __init__(self, config: MambaConfig, d_u: int):
        super().__init__(config)
        self.u_dt = nn.Linear(d_u, config.d_inner, bias=False)
        nn.init.zeros_(self.u_dt.weight)  # start from the unconditioned Mamba initialisation

    def forward(self, x, u):
        _, L, _ = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = self.conv1d(x.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x = F.silu(x)
        y = self.ssm(x, z, self.u_dt(u))
        return self.out_proj(y * F.silu(z))

    def ssm(self, x, z, u_dt=None):
        A = -torch.exp(self.A_log.float())
        D = self.D.float()
        deltaBC = self.x_proj(x)
        delta, B, C = torch.split(
            deltaBC, [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1)
        delta, B, C = self._apply_layernorms(delta, B, C)
        delta = self.dt_proj.weight @ delta.transpose(1, 2)            # (B, ED, L)
        delta = delta.transpose(1, 2) + self.dt_proj.bias
        if u_dt is not None:
            delta = delta + u_dt                                        # control -> step size
        delta = F.softplus(delta)
        if self.config.pscan:
            return self.selective_scan(x, delta, A, B, C, D)
        return self.selective_scan_seq(x, delta, A, B, C, D)

    # ---- recurrent O(1)-per-frame inference (mirrors mambapy MambaBlock.step / ssm_step) ----
    def step(self, x, u, cache):
        h, inputs = cache
        x, z = self.in_proj(x).chunk(2, dim=1)
        x_cache = x.unsqueeze(2)
        x = self.conv1d(torch.cat([inputs, x_cache], dim=2))[:, :, self.config.d_conv - 1]
        x = F.silu(x)
        y, h = self.ssm_step(x, h, self.u_dt(u))
        out = self.out_proj(y * F.silu(z))
        return out, (h, torch.cat([inputs[:, :, 1:], x_cache], dim=2))

    def ssm_step(self, x, h, u_dt=None):
        A = -torch.exp(self.A_log.float())
        D = self.D.float()
        delta, B, C = torch.split(
            self.x_proj(x), [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1)
        delta, B, C = self._apply_layernorms(delta, B, C)
        delta = self.dt_proj(delta)
        if u_dt is not None:
            delta = delta + u_dt
        delta = F.softplus(delta)
        dA = torch.exp(delta.unsqueeze(-1) * A)
        BX = delta.unsqueeze(-1) * B.unsqueeze(1) * x.unsqueeze(-1)
        if h is None:
            h = torch.zeros(x.size(0), self.config.d_inner, self.config.d_state, device=x.device)
        h = dA * h + BX
        y = (h @ C.unsqueeze(-1)).squeeze(2) + D * x
        return y, h


class ControlResidualBlock(nn.Module):
    def __init__(self, config: MambaConfig, d_u: int):
        super().__init__()
        self.mixer = ControlMambaBlock(config, d_u)
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps, config.mup)

    def forward(self, x, u):
        return x + self.mixer(self.norm(x), u)

    def step(self, x, u, cache):
        out, cache = self.mixer.step(self.norm(x), u, cache)
        return x + out, cache


class PhysicsSSM(nn.Module):
    def __init__(self, n_desc: int, n_ctrl: int, horizons, quantiles, d_model: int = 128,
                 n_layers: int = 4, d_state: int = 16, use_cuda: bool = False):
        super().__init__()
        cfg = MambaConfig(d_model=d_model, n_layers=n_layers, d_state=d_state, use_cuda=False)
        self.inp = nn.Linear(2 * n_desc + n_ctrl, d_model)
        self.blocks = nn.ModuleList([ControlResidualBlock(cfg, n_ctrl) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.heads = Heads(d_model, n_desc, horizons, quantiles)

    def forward(self, x, xmask, u):
        h = self.inp(torch.cat([x, xmask, u], -1))
        for blk in self.blocks:
            h = blk(h, u)
        return self.heads(self.norm(h))

    def init_cache(self, batch: int):
        cfg = self.blocks[0].mixer.config
        return [(None, torch.zeros(batch, cfg.d_inner, cfg.d_conv - 1)) for _ in self.blocks]

    def step(self, x_t, xmask_t, u_t, caches):
        """One frame: x_t, xmask_t (B, D), u_t (B, U) -> outputs with L = 1, new caches.
        Constant cost per frame (the deployment mode)."""
        h = self.inp(torch.cat([x_t, xmask_t, u_t], -1))
        new = []
        for blk, c in zip(self.blocks, caches):
            h, c = blk.step(h, u_t, c)
            new.append(c)
        return self.heads(self.norm(h)[:, None]), new


# -------------------------------------------------------------------------- reference models
class LSTMModel(nn.Module):
    """LSTM reference (Liang et al. [2]) with the same inputs, heads and losses."""

    def __init__(self, n_desc, n_ctrl, horizons, quantiles, d_model: int = 128, n_layers: int = 2):
        super().__init__()
        self.inp = nn.Linear(2 * n_desc + n_ctrl, d_model)
        self.rnn = nn.LSTM(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.heads = Heads(d_model, n_desc, horizons, quantiles)

    def forward(self, x, xmask, u):
        h, _ = self.rnn(self.inp(torch.cat([x, xmask, u], -1)))
        return self.heads(h)


class PINNMLP(nn.Module):
    """PINN reference in the spirit of Liang et al. [2]: a plain tanh MLP trained with the same
    data + physics loss. Applied causally at every step to the last `context` frames + u."""

    def __init__(self, n_desc, n_ctrl, horizons, quantiles, context: int = 30,
                 hidden: int = 128, depth: int = 4):
        super().__init__()
        self.k = context
        layers, d_in = [], context * 2 * n_desc + n_ctrl
        for _ in range(depth):
            layers += [nn.Linear(d_in, hidden), nn.Tanh()]
            d_in = hidden
        self.mlp = nn.Sequential(*layers)
        self.heads = Heads(hidden, n_desc, horizons, quantiles)

    def forward(self, x, xmask, u):
        z = torch.cat([x, xmask], -1)                                   # (B, L, 2D)
        z = F.pad(z, (0, 0, self.k - 1, 0))                             # causal left padding
        win = z.unfold(1, self.k, 1)                                    # (B, L, 2D, k)
        win = win.permute(0, 1, 3, 2).reshape(z.shape[0], x.shape[1], -1)
        return self.heads(self.mlp(torch.cat([win, u], -1)))


def build_model(kind: str, n_desc: int, n_ctrl: int, mcfg: Dict) -> nn.Module:
    hz, qs = mcfg["horizons_frames"], mcfg["quantiles"]
    if kind == "ssm":
        return PhysicsSSM(n_desc, n_ctrl, hz, qs, mcfg.get("d_model", 128),
                          mcfg.get("n_layers", 4), mcfg.get("d_state", 16))
    if kind == "lstm":
        return LSTMModel(n_desc, n_ctrl, hz, qs, mcfg.get("d_model", 128))
    if kind == "pinn":
        return PINNMLP(n_desc, n_ctrl, hz, qs)
    raise ValueError(kind)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
