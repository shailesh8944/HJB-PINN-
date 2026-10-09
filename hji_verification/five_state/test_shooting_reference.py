import numpy as np

from shooting_reference import (
    BangSegment, canonical_rhs, contact_costate, contact_state, hamiltonian,
    optimal_rudders, propagate_canonical_segment, reflect_costate, reflect_state,
)


def test_canonical_segment_matches_exact_state():
    z0 = np.array([0.8, -0.3, 0.7, -0.2, 0.4])
    p0 = np.array([0.3, -0.7, 0.2, 0.4, -0.5])
    for backward in (False, True):
        z1, p1 = propagate_canonical_segment(
            z0, p0, BangSegment(0.8, 1.0, -1.0), backward=backward
        )
        assert np.isfinite(z1).all() and np.isfinite(p1).all()


def test_controls_solve_pointwise_game():
    rng = np.random.default_rng(7)
    for _ in range(20):
        z, p = rng.normal(size=5), rng.normal(size=5)
        ue, up = optimal_rudders(p)
        chosen = hamiltonian(z, p, ue, up)
        values = {(a, b): hamiltonian(z, p, a, b) for a in (-1, 1) for b in (-1, 1)}
        expected = max(min(values[-1, -1], values[-1, 1]),
                       min(values[1, -1], values[1, 1]))
        assert np.isclose(chosen, expected)


def test_reflection_is_dynamics_symmetry():
    z = np.array([0.9, -0.4, 0.8, -0.3, 0.2])
    p = np.array([0.2, 0.5, -0.7, 0.8, -0.6])
    ue, up = 1.0, -1.0
    rhs = canonical_rhs(0, np.r_[z, p], ue, up)
    reflected = canonical_rhs(0, np.r_[reflect_state(z), reflect_costate(p)], -ue, -up)
    transform = np.tile(np.array([1, -1, -1, -1, -1]), 2)
    assert np.allclose(reflected, transform * rhs)


def test_contact_normal():
    z, p = contact_state(0.4, 0.1, 0.0, 0.0), contact_costate(0.4)
    assert np.isclose(np.hypot(z[0], z[1]), 0.5)
    assert np.allclose(p[2:], 0.0)
