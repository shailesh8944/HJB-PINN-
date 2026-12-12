"""Five-state relative KCS game with first-order Nomoto yaw dynamics."""
import math
import torch

# Nomoto-I KCS benchmark from Lotovskyi et al. (2026), DOI
# 10.1201/9781003795490-16. The paper applies this model over [-35, 35] deg
# and validates its 35-deg KCS turning circle against SIMMAN at 24 kn.
KCS_LPP_M = 230.0
KCS_SPEED_KNOTS = 24.0
KCS_SPEED_M_S = KCS_SPEED_KNOTS * 1852.0 / 3600.0
NOMOTO_K_PRIME = 1.0 / 0.7634
NOMOTO_T_PRIME = 1.405 * NOMOTO_K_PRIME
NOMOTO_K_PER_S = NOMOTO_K_PRIME * KCS_SPEED_M_S / KCS_LPP_M
NOMOTO_T_S = NOMOTO_T_PRIME * KCS_LPP_M / KCS_SPEED_M_S
RUDDER_MAX_DEG = 35.0
RUDDER_MAX_RAD = math.radians(RUDDER_MAX_DEG)
TBAR = NOMOTO_T_S * NOMOTO_K_PER_S * RUDDER_MAX_RAD

STATE_LO = [-1.5, -2.5, -math.pi, -1.0, -1.0]
STATE_HI = [4.0, 2.5, math.pi, 1.0, 1.0]
HORIZON = 2.5
BETA = 0.5


def terminal(z):
    """Signed distance to the collision disk; yaw rates do not alter the target."""
    return torch.linalg.vector_norm(z[:, :2], dim=1) - BETA


def dynamics(z, u_e, u_p, tbar=TBAR):
    """Normalized relative dynamics for controls u_e,u_p in [-1,1]."""
    x, y, psi, q_e, q_p = z.unbind(1)
    return torch.stack((
        -1.0 + psi.cos() + q_e*y,
        psi.sin() - q_e*x,
        q_p - q_e,
        (u_e-q_e)/tbar,
        (u_p-q_p)/tbar,
    ), 1)


def hamiltonian(z, grad, tbar=TBAR):
    """max_evader min_pursuer grad(V).f, analytically optimized."""
    x, y, psi, q_e, q_p = z.unbind(1)
    vx, vy, vpsi, vqe, vqp = grad.unbind(1)
    drift = (vx*(-1.0+psi.cos()+q_e*y) + vy*(psi.sin()-q_e*x)
             + vpsi*(q_p-q_e) - vqe*q_e/tbar - vqp*q_p/tbar)
    return drift + vqe.abs()/tbar - vqp.abs()/tbar


def explicit_game_hamiltonian(z, grad, tbar=TBAR):
    """Four-corner max-min calculation used only to test the closed form."""
    candidates=[]
    for u_e in (-1.0, 1.0):
        pursuer=[]
        for u_p in (-1.0, 1.0):
            f=dynamics(z, torch.full_like(z[:, 0],u_e),
                       torch.full_like(z[:, 0],u_p), tbar)
            pursuer.append((grad*f).sum(1))
        candidates.append(torch.minimum(*pursuer))
    return torch.maximum(*candidates)


def brt_residual(z, value, value_tau, grad, tbar=TBAR):
    """Positive-horizon DeepReach BRT residual max(V_tau-H,V-ell)."""
    return torch.maximum(value_tau-hamiltonian(z,grad,tbar), value-terminal(z))
