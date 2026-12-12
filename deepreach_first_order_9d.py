"""Experimental exact terminal value and initial-slope parametrization.

The analytic slope retains spatial derivatives. The detached validator target
must not be used inside a forward pass. No physics coefficients change.
"""
import math
import torch
import train_overnight as physics
from train_deepreach_uniform_9d import PeriodicDeepReachValue


def initial_reach_slope(z):
    x, y, psi, ue, ve, ui, vi = z[:, :7].unbind(1)
    radius = torch.sqrt(x.square() + y.square() + 1e-12)
    radial_speed = (x * (ue * psi.cos() - ve * psi.sin() - ui)
                    + y * (ue * psi.sin() + ve * psi.cos() - vi)) / radius
    return radial_speed.clamp_max(0)


class FirstOrderDeepReachValue(PeriodicDeepReachValue):
    """V = ell + tau*s0 + scale*tau^2/(tau+c)*N for positive c.

    The physical switching kink of s0 is retained, with spatial derivatives
    defined almost everywhere. Whether this kink hurts training is empirical.
    """
    value_ansatz = "exact_initial_slope_v1"

    def __init__(self, hidden=512, sine_layers=4, value_scale=25.0,
                 horizon=20.0, blend_time=0.5):
        if not math.isfinite(blend_time) or blend_time <= 0:
            raise ValueError("blend_time must be finite and positive")
        super().__init__(hidden, sine_layers, value_scale, horizon)
        # Older loaders must reject this state instead of silently changing V.
        self.register_buffer("blend_time", torch.tensor(float(blend_time)))

    def forward(self, inp):
        z, tau = inp[:, :9], inp[:, 9:10]
        non_heading = torch.cat((z[:, :2], z[:, 3:]), dim=1)
        features = torch.cat((tau / self.horizon,
                              (non_heading - self.state_mid) / self.state_half,
                              z[:, 2:3].cos(), z[:, 2:3].sin()), dim=1)
        blend = tau.square() / (tau + self.blend_time)
        return (physics.terminal(z)[:, None]
                + tau * initial_reach_slope(z)[:, None]
                + self.value_scale * blend * self.net(features))
