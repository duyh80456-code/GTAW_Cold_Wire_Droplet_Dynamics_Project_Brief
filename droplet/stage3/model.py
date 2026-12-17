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

import math
from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..thirdparty import add as _add_third_party

_add_third_party("mamba.py")
from mambapy.mamba import MambaBlock, MambaConfig, RMSNorm  # noqa: E402  (third-party)
from mambapy.pscan import pscan  # noqa: E402  (third-party)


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
    """mambapy MambaBlock whose step size Delta also depends on the control input u.

    osc = True (model.osc_states): complex state matrix A = -exp(A_log) + i omega, complex state
    h, output y = Re(h C) + D x. A state with Delta omega != 0 rotates while it decays, so a
    block can hold an oscillation of the droplet. omega is initialised so that, with the initial
    step size Delta_0 of the channel, the periods 2 pi / (Delta_0 omega) are spread
    log-uniformly over `periods` frames. The complex scan is sequential (selective_scan_seq);
    the complex numbers are carried as (real, imaginary) pairs."""

    def __init__(self, config: MambaConfig, d_u: int, osc: bool = False,
                 periods=(20.0, 100.0), selective: str = "full", control_in_delta: bool = True):
        super().__init__(config)
        self.u_dt = nn.Linear(d_u, config.d_inner, bias=False)
        nn.init.zeros_(self.u_dt.weight)  # start from the unconditioned Mamba initialisation
        # model.selective: "full" = Mamba (delta, B, C functions of the input);
        # "fixdelta" = delta a learned constant per channel (B, C stay selective);
        # "lti" = delta, B and C learned constants (S4D-like time-invariant SSM).
        # The control term U c_t (model.control_in_delta) is added to delta in every variant.
        self.selective = str(selective)
        self.control_in_delta = bool(control_in_delta)
        if self.selective not in ("full", "lti", "fixdelta"):
            raise ValueError(f"selective = {selective!r}")
        if self.selective != "full":
            self.delta_c = nn.Parameter(self.dt_proj.bias.detach().clone())   # pre-softplus
        if self.selective == "lti":
            g = torch.Generator().manual_seed(0)
            self.B_c = nn.Parameter(torch.randn(config.d_state, generator=g))
            self.C_c = nn.Parameter(torch.randn(config.d_state, generator=g) / config.d_state ** 0.5)
        self.osc = bool(osc)
        if self.osc:
            with torch.no_grad():
                dt0 = F.softplus(self.dt_proj.bias.float())                       # (ED,)
                P = torch.logspace(math.log10(periods[0]), math.log10(periods[1]), config.d_state)
                omega = 2 * math.pi / (dt0[:, None] * P[None, :])                 # (ED, N)
            self.omega_log = nn.Parameter(torch.log(omega))
            self.omega_log._no_weight_decay = True

    def _udt(self, u):
        return self.u_dt(u) if self.control_in_delta else None

    def _sel(self, x, u_dt):
        """delta (after softplus), B, C for x (..., ED) under model.selective."""
        delta, B, C = torch.split(
            self.x_proj(x), [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1)
        delta, B, C = self._apply_layernorms(delta, B, C)
        if self.selective == "full":
            delta = self.dt_proj(delta)
        else:
            delta = self.delta_c.expand(*x.shape[:-1], -1)
        if self.selective == "lti":
            B = self.B_c.expand(*x.shape[:-1], -1)
            C = self.C_c.expand(*x.shape[:-1], -1)
        if u_dt is not None:
            delta = delta + u_dt
        return F.softplus(delta), B, C

    def forward(self, x, u, return_states: bool = False):
        _, L, _ = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x_pre = x
        x = self.conv1d(x.transpose(1, 2))[:, :, :L].transpose(1, 2)
        x = F.silu(x)
        if return_states or self.osc:
            y, hs = self.ssm_states(x, self._udt(u))
            out = self.out_proj(y * F.silu(z))
            return (out, (hs, x_pre)) if return_states else out
        y = self.ssm(x, z, self._udt(u))
        return self.out_proj(y * F.silu(z))

    def _delta_BC(self, x, u_dt):
        if self.selective != "full":
            return self._sel(x, u_dt)
        deltaBC = self.x_proj(x)
        delta, B, C = torch.split(
            deltaBC, [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1)
        delta, B, C = self._apply_layernorms(delta, B, C)
        delta = self.dt_proj(delta)
        if u_dt is not None:
            delta = delta + u_dt                                        # control -> step size
        return F.softplus(delta), B, C

    def ssm(self, x, z, u_dt=None):
        A = -torch.exp(self.A_log.float())
        D = self.D.float()
        if self.selective != "full":
            delta, B, C = self._sel(x, u_dt)
            if self.config.pscan:
                return self.selective_scan(x, delta, A, B, C, D)
            return self.selective_scan_seq(x, delta, A, B, C, D)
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

    def ssm_states(self, x, u_dt=None):
        """Selective scan that also returns the state of every step:
        hs (B, L, ED, N) -- or (B, L, ED, N, 2) = (real, imaginary) with osc."""
        delta, B, C = self._delta_BC(x, u_dt)
        D = self.D.float()
        A = -torch.exp(self.A_log.float())
        BX = delta.unsqueeze(-1) * B.unsqueeze(2) * x.unsqueeze(-1)     # (B, L, ED, N)
        if not self.osc:
            dA = torch.exp(delta.unsqueeze(-1) * A)
            if self.config.pscan:
                hs = pscan(dA, BX)
            else:
                h, hl = torch.zeros_like(BX[:, 0]), []
                for t in range(x.shape[1]):
                    h = dA[:, t] * h + BX[:, t]
                    hl.append(h)
                hs = torch.stack(hl, 1)
            y = (hs @ C.unsqueeze(-1)).squeeze(3) + D * x
            return y, hs
        # complex A: sequential scan on (real, imaginary) pairs
        mag = torch.exp(delta.unsqueeze(-1) * A)                        # |exp(Delta A)|
        ang = delta.unsqueeze(-1) * torch.exp(self.omega_log.float())   # Delta omega
        ar, ai = mag * torch.cos(ang), mag * torch.sin(ang)
        hr, hi = torch.zeros_like(BX[:, 0]), torch.zeros_like(BX[:, 0])
        hrs, his = [], []
        for t in range(x.shape[1]):
            hr, hi = ar[:, t] * hr - ai[:, t] * hi + BX[:, t], ar[:, t] * hi + ai[:, t] * hr
            hrs.append(hr)
            his.append(hi)
        hr, hi = torch.stack(hrs, 1), torch.stack(his, 1)
        y = (hr @ C.unsqueeze(-1)).squeeze(3) + D * x                   # Re(h C), C real
        return y, torch.stack([hr, hi], -1)

    # ---- recurrent O(1)-per-frame inference (mirrors mambapy MambaBlock.step / ssm_step) ----
    def step(self, x, u, cache):
        h, inputs = cache
        x, z = self.in_proj(x).chunk(2, dim=1)
        x_cache = x.unsqueeze(2)
        x = self.conv1d(torch.cat([inputs, x_cache], dim=2))[:, :, self.config.d_conv - 1]
        x = F.silu(x)
        y, h = self.ssm_step(x, h, self._udt(u))
        out = self.out_proj(y * F.silu(z))
        return out, (h, torch.cat([inputs[:, :, 1:], x_cache], dim=2))

    def ssm_step(self, x, h, u_dt=None):
        A = -torch.exp(self.A_log.float())
        D = self.D.float()
        delta, B, C = self._sel(x, u_dt)
        BX = delta.unsqueeze(-1) * B.unsqueeze(1) * x.unsqueeze(-1)
        if self.osc:
            if h is None:
                h = torch.zeros(x.size(0), self.config.d_inner, self.config.d_state, 2, device=x.device)
            mag = torch.exp(delta.unsqueeze(-1) * A)
            ang = delta.unsqueeze(-1) * torch.exp(self.omega_log.float())
            ar, ai = mag * torch.cos(ang), mag * torch.sin(ang)
            hr = ar * h[..., 0] - ai * h[..., 1] + BX
            hi = ar * h[..., 1] + ai * h[..., 0]
            y = (hr @ C.unsqueeze(-1)).squeeze(2) + D * x
            return y, torch.stack([hr, hi], -1)
        dA = torch.exp(delta.unsqueeze(-1) * A)
        if h is None:
            h = torch.zeros(x.size(0), self.config.d_inner, self.config.d_state, device=x.device)
        h = dA * h + BX
        y = (h @ C.unsqueeze(-1)).squeeze(2) + D * x
        return y, h


class ControlResidualBlock(nn.Module):
    def __init__(self, config: MambaConfig, d_u: int, osc: bool = False, periods=(20.0, 100.0),
                 selective: str = "full", control_in_delta: bool = True):
        super().__init__()
        self.mixer = ControlMambaBlock(config, d_u, osc, periods, selective, control_in_delta)
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps, config.mup)

    def forward(self, x, u, return_states: bool = False):
        if return_states:
            out, st = self.mixer(self.norm(x), u, return_states=True)
            return x + out, st
        return x + self.mixer(self.norm(x), u)

    def step(self, x, u, cache):
        out, cache = self.mixer.step(self.norm(x), u, cache)
        return x + out, cache


class LinearBranch(nn.Module):
    """model.linear_branch = N: for every column d and head h, a linear map of the last N
    standardised inputs of that column (DLinear "individual"): off[b, t, h, d] =
    sum_k W[d, k, h] x[b, t - k, d] + c[h, d]. Causal (frames before the window start count as 0,
    as missing inputs do). Zero-initialised: the model starts as the plain SSM."""

    def __init__(self, n_desc: int, n_heads: int, N: int):
        super().__init__()
        self.N = int(N)
        self.W = nn.Parameter(torch.zeros(n_desc, self.N, n_heads))
        self.c = nn.Parameter(torch.zeros(n_heads, n_desc))

    def forward(self, x):                                              # x (B, L, D)
        z = F.pad(x, (0, 0, self.N - 1, 0))                             # (B, L + N - 1, D)
        win = z.unfold(1, self.N, 1)                                    # (B, L, D, N), oldest first
        win = torch.flip(win, [-1])                                     # k = 0 is frame t
        return torch.einsum("bldk,dkh->blhd", win, self.W) + self.c


class PhysicsSSM(nn.Module):
    def __init__(self, n_desc: int, n_ctrl: int, horizons, quantiles, d_model: int = 128,
                 n_layers: int = 4, d_state: int = 16, use_cuda: bool = False,
                 dropout: float = 0.0, osc: bool = False, osc_periods=(20.0, 100.0),
                 linear_branch: int = 0, selective: str = "full", control_in_delta: bool = True):
        super().__init__()
        cfg = MambaConfig(d_model=d_model, n_layers=n_layers, d_state=d_state, use_cuda=False)
        self.inp = nn.Linear(2 * n_desc + n_ctrl, d_model)
        self.blocks = nn.ModuleList([ControlResidualBlock(cfg, n_ctrl, osc, osc_periods,
                                                          selective, control_in_delta)
                                     for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.heads = Heads(d_model, n_desc, horizons, quantiles)
        # model.dropout: after every block (no module at all when 0 -> unchanged default model)
        self.drop = nn.Dropout(dropout) if dropout > 0 else None
        # model.linear_branch: no module at all when 0 -> unchanged default model
        self.lin = LinearBranch(n_desc, len(horizons), linear_branch) if linear_branch else None

    def _after_block(self, h):
        return self.drop(h) if self.drop is not None else h

    def forward(self, x, xmask, u, return_states: bool = False):
        h = self.inp(torch.cat([x, xmask, u], -1))
        states = []
        for blk in self.blocks:
            if return_states:
                h, st = blk(h, u, return_states=True)
                states.append(st)
            else:
                h = blk(h, u)
            h = self._after_block(h)
        out = self.heads(self.norm(h))
        if self.lin is not None:
            out["q"] = out["q"] + self.lin(x * xmask).unsqueeze(-1)       # shifts every quantile
        if return_states:
            out["states"] = states
        return out

    def init_cache(self, batch: int, device=None):
        """One (state, conv inputs) pair per block; with the linear branch one more entry:
        the ring buffer of the last N masked standardised inputs (B, N, D), oldest first."""
        cfg = self.blocks[0].mixer.config
        c = [(None, torch.zeros(batch, cfg.d_inner, cfg.d_conv - 1, device=device))
             for _ in self.blocks]
        if self.lin is not None:
            c.append(torch.zeros(batch, self.lin.N, self.lin.W.shape[0], device=device))
        return c

    def caches_at(self, states, b_idx, t_idx):
        """Recurrent caches after frame t_idx[i] of sequence b_idx[i], from the states of a
        forward(..., return_states=True) pass -- the same caches step() would hold there."""
        cfg = self.blocks[0].mixer.config
        k = cfg.d_conv - 1
        out = []
        for hs, x_pre in states:
            h = hs[b_idx, t_idx]
            pad = F.pad(x_pre, (0, 0, k - 1, 0))                        # frames < 0 are zero
            idx = t_idx[:, None] + torch.arange(k, device=t_idx.device)[None, :]   # (M, k)
            inputs = pad[b_idx[:, None], idx]                            # (M, k, ED)
            out.append((h, inputs.transpose(1, 2)))
        return out

    def step(self, x_t, xmask_t, u_t, caches):
        """One frame: x_t, xmask_t (B, D), u_t (B, U) -> outputs with L = 1, new caches.
        Constant cost per frame (the deployment mode)."""
        h = self.inp(torch.cat([x_t, xmask_t, u_t], -1))
        new = []
        for blk, c in zip(self.blocks, caches[:len(self.blocks)]):
            h, c = blk.step(h, u_t, c)
            h = self._after_block(h)
            new.append(c)
        out = self.heads(self.norm(h)[:, None])
        if self.lin is not None:
            if len(caches) <= len(self.blocks):
                raise ValueError("linear_branch: build the caches with init_cache()")
            buf = torch.cat([caches[-1][:, 1:], (x_t * xmask_t)[:, None]], 1)   # ring buffer
            win = torch.flip(buf, [1])                                         # k = 0 is frame t
            off = torch.einsum("bkd,dkh->bhd", win, self.lin.W) + self.lin.c   # (B, H, D)
            out["q"] = out["q"] + off[:, None, :, :, None]
            new.append(buf)
        return out, new


# -------------------------------------------------------------------------- reference models
class LSTMModel(nn.Module):
    """LSTM reference (Liang et al. [2]) with the same inputs, heads and losses.
    cell="gru": the same model with a GRU (kind "gru")."""

    def __init__(self, n_desc, n_ctrl, horizons, quantiles, d_model: int = 128, n_layers: int = 2,
                 dropout: float = 0.0, cell: str = "lstm"):
        super().__init__()
        self.inp = nn.Linear(2 * n_desc + n_ctrl, d_model)
        # model.dropout: between the LSTM layers and after the last one (none when 0)
        self.rnn = (nn.GRU if cell == "gru" else nn.LSTM)(d_model, d_model, num_layers=n_layers, batch_first=True,
                           dropout=dropout if n_layers > 1 else 0.0)
        self.heads = Heads(d_model, n_desc, horizons, quantiles)
        self.drop = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x, xmask, u):
        h, _ = self.rnn(self.inp(torch.cat([x, xmask, u], -1)))
        return self.heads(self.drop(h) if self.drop is not None else h)


class TransformerModel(nn.Module):
    """Small causal transformer reference: per-frame tokens, sinusoidal positions, causal mask,
    pre-norm encoder layers, the same inputs, heads and losses as the SSM."""

    def __init__(self, n_desc, n_ctrl, horizons, quantiles, d_model: int = 128, n_layers: int = 2,
                 n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.d = d_model
        self.inp = nn.Linear(2 * n_desc + n_ctrl, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.heads = Heads(d_model, n_desc, horizons, quantiles)

    def _pos(self, L, device):
        pos = torch.arange(L, device=device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.d, 2, device=device, dtype=torch.float32)
                        * (-math.log(10000.0) / self.d))
        pe = torch.zeros(L, self.d, device=device)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        return pe

    def forward(self, x, xmask, u):
        L = x.shape[1]
        h = self.inp(torch.cat([x, xmask, u], -1)) + self._pos(L, x.device)
        causal = torch.triu(torch.full((L, L), float("-inf"), device=x.device), 1)
        return self.heads(self.norm(self.enc(h, mask=causal)))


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
    """n_desc = number of state columns (12 descriptors + optional shape coefficients).
    The LSTM keeps its 2 layers whatever model.n_layers says (as before the options existed)."""
    from .features import model_horizons, options
    o = options(mcfg)
    hz, qs = model_horizons(mcfg), mcfg["quantiles"]
    if kind == "ssm":
        return PhysicsSSM(n_desc, n_ctrl, hz, qs, mcfg.get("d_model", 128),
                          mcfg.get("n_layers", 4), mcfg.get("d_state", 16),
                          dropout=float(o["dropout"]), osc=o["osc_states"],
                          osc_periods=tuple(o["osc_period_frames"]),
                          linear_branch=o["linear_branch"], selective=o["selective"],
                          control_in_delta=o["control_in_delta"])
    if o["linear_branch"]:
        raise ValueError("model.linear_branch is an option of the SSM (kind 'ssm') only")
    if o["osc_states"]:
        raise ValueError("model.osc_states is an option of the SSM blocks (kind 'ssm') only")
    if o["selective"] != "full" or not o["control_in_delta"]:
        raise ValueError("model.selective / control_in_delta are options of the SSM (kind 'ssm') only")
    if kind == "lstm":
        return LSTMModel(n_desc, n_ctrl, hz, qs, mcfg.get("d_model", 128), dropout=float(o["dropout"]))
    if kind == "gru":
        return LSTMModel(n_desc, n_ctrl, hz, qs, mcfg.get("d_model", 128), dropout=float(o["dropout"]), cell="gru")
    if kind == "pinn":
        return PINNMLP(n_desc, n_ctrl, hz, qs)
    if kind == "transformer":
        return TransformerModel(n_desc, n_ctrl, hz, qs, mcfg.get("d_model", 128),
                                int(mcfg.get("tf_layers", 2)), int(mcfg.get("tf_heads", 4)),
                                dropout=float(o["dropout"]))
    raise ValueError(kind)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
