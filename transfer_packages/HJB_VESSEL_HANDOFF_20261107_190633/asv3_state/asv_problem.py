"""Three-state ASV game calibrated from the symmetry-corrected production model.

States are relative position and heading ``z=(x/R, y/R, theta)``.  Time is
normalized by ``R/U``. The reduced game uses a constant straight-line speed
and symmetric yaw authority derived by ``calibrate_symmetry.py``. The
normalized equal-vessel game is

    xdot = -1 + cos(theta) + omega_e*y
    ydot = sin(theta)       - omega_e*x
    theta_dot = omega_p - omega_e,

where both normalized turn controls lie in [-1, 1].
"""
import json
import math
from pathlib import Path
import torch

_CALIBRATION = json.loads((Path(__file__).with_name("calibration.json")).read_text())
_REDUCED = _CALIBRATION["reduced_three_state_constants"]
ASV_SPEED_M_S = float(_REDUCED["speed_m_s"])
STRAIGHT_EQUILIBRIUM_SPEED_M_S = float(_CALIBRATION["straight_equilibrium_speed_m_s"])
TURN_RATE_POS_RAD_S = float(_CALIBRATION["cases"]["positive_yaw"]["r_rad_s"])
TURN_RATE_NEG_RAD_S = float(_CALIBRATION["cases"]["negative_yaw"]["r_rad_s"])
YAW_RATE_MAX_RAD_S = float(_REDUCED["yaw_rate_limit_rad_s"])
TURN_RADIUS_M = float(_REDUCED["turn_radius_m"])
COLLISION_RADIUS_M = float(_REDUCED["collision_radius_m"])
PHYSICAL_HORIZON_S = float(_REDUCED["physical_horizon_s"])
CALIBRATION_STATUS = _CALIBRATION["status"]

STATE_LO = [-0.75, -1.25, -math.pi]
STATE_HI = [3.25, 1.25, math.pi]
# Larger box for the paper-faithful reference.  The Merz barrier stays well
# inside these artificial boundaries for every heading slice.
REFERENCE_STATE_LO = [-1.5, -2.5, -math.pi]
REFERENCE_STATE_HI = [4.0, 2.5, math.pi]
HORIZON = float(_REDUCED["normalized_horizon"])
BETA = float(_REDUCED["beta"])


def terminal(z):
    """Signed distance to the normalized collision disk."""
    return torch.linalg.vector_norm(z[:, :2], dim=1) - BETA


def hamiltonian(z, grad):
    """min_p max_e grad(V).f for the reduced relative ASV game."""
    x, y, th = z.unbind(1)
    qx, qy, qth = grad.unbind(1)
    switching = qx * y - qy * x - qth
    return qx * (-1.0 + th.cos()) + qy * th.sin() + switching.abs() - qth.abs()


def vi_residual(z, value, value_t, grad):
    """Backward reachable tube VI: min(V_t+H, ell-V)=0."""
    return torch.minimum(value_t + hamiltonian(z, grad), terminal(z) - value)
