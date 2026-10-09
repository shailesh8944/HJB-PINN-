"""Check the analytical bang-segment solution against numerical integration."""
import numpy as np
from scipy.integrate import solve_ivp

from analytical_segments import segment_state
from kcs_nomoto import TBAR


def rhs(_, z, ue, up):
    x, y, psi, qe, qp = z
    return [
        -1.0 + np.cos(psi) + qe * y,
        np.sin(psi) - qe * x,
        qp - qe,
        (ue - qe) / TBAR,
        (up - qp) / TBAR,
    ]


def main():
    rng = np.random.default_rng(2026)
    worst = 0.0
    for _ in range(20):
        z0 = np.array([
            rng.uniform(-1.0, 3.0), rng.uniform(-2.0, 2.0),
            rng.uniform(-np.pi, np.pi), rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
        ])
        ue, up = rng.choice([-1.0, 1.0], size=2)
        duration = rng.uniform(0.05, 2.5)
        numerical = solve_ivp(rhs, (0.0, duration), z0, args=(ue, up),
                              rtol=2e-11, atol=2e-12).y[:, -1]
        analytical = segment_state(duration, z0, ue, up)
        error = np.max(np.abs(numerical - analytical))
        worst = max(worst, error)
    assert worst < 2e-9, worst
    print({"bang_segment_max_error": worst, "cases": 20})


if __name__ == "__main__":
    main()
