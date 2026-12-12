"""Three-state KCS verification game in normalized Nomoto coordinates.

States are relative position and heading ``z=(x/R, y/R, theta)``.  Time is
normalized by ``R/U``.  With the verified KCS Nomoto operating point used by
this benchmark, the normalized equal-car game is

    xdot = -1 + cos(theta) + omega_e*y
    ydot = sin(theta)       - omega_e*x
    theta_dot = omega_p - omega_e,

where both normalized turn controls lie in [-1, 1].
"""
import math
import torch

STATE_LO = [-0.75, -1.25, -math.pi]
STATE_HI = [3.25, 1.25, math.pi]
# Larger box for the paper-faithful reference.  The Merz barrier stays well
# inside these artificial boundaries for every heading slice.
REFERENCE_STATE_LO = [-1.5, -2.5, -math.pi]
REFERENCE_STATE_HI = [4.0, 2.5, math.pi]
HORIZON = 2.5
BETA = 0.5                         # capture radius / minimum turn radius


def terminal(z):
    """Signed distance to the normalized collision disk."""
    return torch.linalg.vector_norm(z[:, :2], dim=1) - BETA


def hamiltonian(z, grad):
    """min_p max_e grad(V).f for the relative KCS game."""
    x, y, th = z.unbind(1)
    qx, qy, qth = grad.unbind(1)
    switching = qx * y - qy * x - qth
    return qx * (-1.0 + th.cos()) + qy * th.sin() + switching.abs() - qth.abs()


def vi_residual(z, value, value_t, grad):
    """Backward reachable tube VI: min(V_t+H, ell-V)=0."""
    return torch.minimum(value_t + hamiltonian(z, grad), terminal(z) - value)
