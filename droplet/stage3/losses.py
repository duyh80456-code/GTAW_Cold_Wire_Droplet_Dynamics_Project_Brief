"""L = lambda1 L_data + lambda2 L_mass + lambda3 L_detach   (Section 6.3).

Units: descriptors in mm, mm^3; vw in mm/s; material constants SI. Both physics terms are made
dimensionless (mass residual / fed volume; force hinge / pi d_w sigma) so their weights are
comparable across operating conditions. The descriptor table MUST be calibrated (finite
mm_per_px): `train.check_physics_inputs` refuses to enable physics otherwise, because an
uncalibrated table holds pixels in the *_mm columns and the residuals would compare px^3 to mm^3.

Volume: both terms use the predicted median of the `volume_mm3` descriptor (solid of revolution
about the wire axis, descriptors.py) -- the one volume definition of the whole pipeline. pi d_eq^3/6
from the projected-area diameter is NOT used: it is biased for oblate / tear-shaped droplets.

Mass balance over every horizon h > 0 of the model's own predictions:
    V(tau+h | tau) - sg[V(tau | tau)] = vw * pi d_w^2 / 4 * h / fps - Q(tau, tau+h]
Q is the observed volume removed by transfers in the interval. For h = 1 this is the brief's dV/dt
residual, but the volume fed in one frame is far below the volume measurement noise (a 3 % area
error gives ~4.5 % volume error), so the per-frame residual is noise-dominated. The loss is
therefore applied only to horizons >= `min_horizon` frames (config: model.mass_min_horizon_s,
real seconds). `fps` in the batch is the CAPTURE rate, so h / fps is real time. The balance holds only while the droplet is pendant (no liquid bridge draining into the
pool), hence the `pend_h` mask; bridging frames are excluded unless configured otherwise.

Tate-type detachment hinge with predicted detachment probability p:
    p * relu(pi w_neck sigma - rho g V) + (1 - p) * relu(rho g V - kappa pi w_neck sigma)
The force balance is evaluated on the nowcast state (tau), so it only constrains *imminent*
detachment: it is applied to horizons 0 < h <= `detach_max_horizon` (default 1 frame). A droplet
that is too light at tau can legitimately detach later after growing, so applying the hinge to
the long horizons would punish correct predictions.

sg[.] = stop-gradient. The nowcast state (V, w_neck at tau) is an *anchor* in both terms: it is
supervised by the data loss only. Without the stop-gradient the optimiser satisfies the physics
by distorting the nowcast instead of the forecast / the probability (observed on synthetic data:
nowcast nRMSE of neck_mm 0.17 -> 14, tests/test_stage2_stage3.py::test_physics_*).
"""
from __future__ import annotations

from typing import Dict, Sequence

import math

import torch
import torch.nn.functional as F

from ..materials import G


def _masked_mean(x, m):
    return (x * m).sum() / m.sum().clamp_min(1.0)


def pinball(q_pred, target, mask, quantiles: Sequence[float]):
    """q_pred (..., Q), target/mask (...)."""
    qs = torch.as_tensor(quantiles, dtype=q_pred.dtype, device=q_pred.device)
    e = target.unsqueeze(-1) - q_pred
    l = torch.maximum(qs * e, (qs - 1) * e).mean(-1)
    return _masked_mean(l, mask)


def censored_l1(pred, target, cens, mask):
    obs = (pred - target).abs()
    cen = F.relu(target - pred)  # censored: the true value is >= target
    return _masked_mean(torch.where(cens > 0.5, cen, obs), mask)


def data_loss(out, b, quantiles) -> Dict[str, torch.Tensor]:
    lm = b["loss_mask"]
    l_q = pinball(out["q"], b["fut"], b["fut_mask"] * lm[..., None, None], quantiles)
    l_t = censored_l1(out["ttt"], b["ttt"], b["cens"], lm)
    m_d = lm[..., None].expand_as(b["det"]).clone()
    m_d[..., 0] = 0.0  # 'detachment within 0 frames' is undefined
    l_d = _masked_mean(F.binary_cross_entropy_with_logits(out["det"], b["det"], reduction="none"), m_d)
    return {"quantile": l_q, "ttt": l_t, "det": l_d, "data": l_q + l_t + l_d}


class PhysicsLoss:
    def __init__(self, y_mean, y_std, cols: Dict[str, int], horizons: Sequence[int],
                 kappa: float = 1.5, mass_only_when_pendant: bool = True,
                 detach_only_when_pendant: bool = True, min_horizon: int = 30,
                 detach_max_horizon: int = 1):
        self.mu = torch.as_tensor(y_mean, dtype=torch.float32)
        self.sd = torch.as_tensor(y_std, dtype=torch.float32)
        self.c_vol, self.c_neck = cols["volume_mm3"], cols["neck_mm"]
        assert horizons[0] == 0, "horizon 0 (nowcast) must come first: physics uses V(tau|tau)"
        self.h = torch.as_tensor(horizons, dtype=torch.float32)
        self.h_on = (self.h >= max(min_horizon, 1)).float()
        self.h_det = ((self.h > 0) & (self.h <= detach_max_horizon)).float()
        self.kappa = kappa
        self.mass_pend, self.det_pend = mass_only_when_pendant, detach_only_when_pendant

    def _phys(self, out, c):
        med = out["q"][..., out["q"].shape[-1] // 2]                    # (B, L, H, D)
        return med[..., c] * self.sd[c] + self.mu[c]                    # physical units

    def mass(self, out, b):
        V = self._phys(out, self.c_vol).clamp_min(0.0)                  # mm^3, (B, L, H)
        V0 = V[..., :1].detach()                                        # nowcast anchor, sg[.]
        feed_rate = b["vw_mm_s"] * math.pi * b["dw_mm"] ** 2 / 4.0      # mm^3/s, (B,)
        steps = self.h.to(V.device)[None, None, :] / b["fps"][:, None, None]
        fed = feed_rate[:, None, None] * steps                          # (B, 1, H)
        resid = (V - V0) - (fed - b["Qh"])
        r = resid / fed.clamp_min(1e-6)
        m = b["loss_mask"][..., None] * self.h_on.to(r.device)[None, None, :]
        if self.mass_pend:
            m = m * b["pend_h"]
        m = m * torch.isfinite(feed_rate)[:, None, None]
        return _masked_mean(torch.nan_to_num(r) ** 2, m)

    def detach(self, out, b):
        # nowcast state at tau, as an anchor (sg[.]): the hinge shapes p, not the state
        V = self._phys(out, self.c_vol)[..., 0].clamp_min(0.0).detach() * 1e-9    # m^3
        w = self._phys(out, self.c_neck)[..., 0].clamp_min(0.0).detach() * 1e-3   # m
        rho, sig = b["rho"][:, None], b["sigma"][:, None]
        F_st = math.pi * w * sig
        F_g = rho * G * V
        F_ref = (math.pi * b["dw_mm"][:, None] * 1e-3 * sig).clamp_min(1e-9)
        p = torch.sigmoid(out["det"])                                   # (B, L, H)
        hinge = (p * F.relu(F_st - F_g)[..., None]
                 + (1 - p) * F.relu(F_g - self.kappa * F_st)[..., None]) / F_ref[..., None]
        m = b["loss_mask"][..., None] * self.h_det.to(hinge.device)[None, None, :]
        if self.det_pend:
            m = m * b["pendant"][..., None]
        m = m * torch.isfinite(F_ref)[..., None]
        return _masked_mean(torch.nan_to_num(hinge), m)
