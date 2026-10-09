"""Fast algebra and normalization checks for the reduced ASV benchmark."""
import math

import torch

from asv_problem import (ASV_SPEED_M_S, BETA, COLLISION_RADIUS_M, HORIZON,
                         PHYSICAL_HORIZON_S, TURN_RADIUS_M,
                         TURN_RATE_NEG_RAD_S, TURN_RATE_POS_RAD_S,
                         YAW_RATE_MAX_RAD_S, hamiltonian, terminal)
from model import DeepReachReferenceValue


def main():
    assert math.isclose(TURN_RADIUS_M, ASV_SPEED_M_S / YAW_RATE_MAX_RAD_S, rel_tol=1e-12)
    assert math.isclose(BETA, COLLISION_RADIUS_M / TURN_RADIUS_M, rel_tol=1e-12)
    assert math.isclose(HORIZON, PHYSICAL_HORIZON_S * YAW_RATE_MAX_RAD_S, rel_tol=1e-12)
    assert math.isclose(TURN_RATE_POS_RAD_S, -TURN_RATE_NEG_RAD_S, abs_tol=1e-12)

    generator = torch.Generator().manual_seed(7)
    z = torch.randn(2048, 3, generator=generator)
    z[:, 2] = (z[:, 2] + math.pi) % (2*math.pi) - math.pi
    p = torch.randn(2048, 3, generator=generator)
    closed = hamiltonian(z, p)
    corners = []
    x, y, th = z.unbind(1)
    for omega_e in (-1.0, 1.0):
        pursuer = []
        for omega_p in (-1.0, 1.0):
            f = torch.stack((-1+th.cos()+omega_e*y, th.sin()-omega_e*x,
                             torch.full_like(x, omega_p-omega_e)), 1)
            pursuer.append((p*f).sum(1))
        corners.append(torch.minimum(*pursuer))
    explicit = torch.maximum(*corners)
    h_error = float((closed-explicit).abs().max())

    model = DeepReachReferenceValue()
    inp = torch.cat((z, torch.zeros(len(z), 1)), 1)
    terminal_error = float((model(inp).squeeze(1)-terminal(z)).abs().max().detach())
    assert h_error < 2e-6
    assert terminal_error == 0.0
    print({"hamiltonian_max_error": h_error, "terminal_max_error": terminal_error,
           "turn_radius_m": TURN_RADIUS_M, "beta": BETA,
           "yaw_rate_limit_rad_s": YAW_RATE_MAX_RAD_S,
           "normalized_10s_horizon": HORIZON})


if __name__ == "__main__":
    main()
