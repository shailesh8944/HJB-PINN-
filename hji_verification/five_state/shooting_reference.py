"""Characteristic tools for a semi-analytic five-state KCS reference.

This adapts Mitchell's method (constant-control segments, backward
characteristics, and nonlinear shooting) to first-order Nomoto yaw dynamics.
It does not assume that the three-state Merz switch families remain optimal.
"""
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.integrate import solve_ivp

from analytical_segments import segment_state
from kcs_nomoto import BETA, TBAR


@dataclass(frozen=True)
class BangSegment:
    """One positive-duration segment traced backward from collision contact."""

    duration: float
    ue: float
    up: float

    def __post_init__(self):
        if self.duration < 0:
            raise ValueError("segment duration must be nonnegative")
        if abs(self.ue) > 1 or abs(self.up) > 1:
            raise ValueError("normalized rudders must lie in [-1, 1]")


def wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def contact_state(alpha, psi, qe, qp, beta=BETA):
    """Point on the cylindrical collision boundary."""
    return np.array([beta * np.cos(alpha), beta * np.sin(alpha), psi, qe, qp], dtype=float)


def contact_costate(alpha, scale=1.0):
    """Target normal: lambda*grad(sqrt(x^2+y^2)-beta)."""
    return float(scale) * np.array([np.cos(alpha), np.sin(alpha), 0.0, 0.0, 0.0])


def optimal_rudders(costate, zero_value=0.0):
    """Pointwise Isaacs controls away from a switching surface.

    A zero switching function does not determine a unique control.
    ``zero_value`` exposes that ambiguity for diagnostics only.
    """
    p = np.asarray(costate, dtype=float)
    ue = np.sign(p[3]) if p[3] != 0 else zero_value
    up = -np.sign(p[4]) if p[4] != 0 else zero_value
    return float(ue), float(up)


def hamiltonian(state, costate, ue=None, up=None, tbar=TBAR):
    """Evaluate p.f, using the pointwise saddle rudders when omitted."""
    z = np.asarray(state, dtype=float)
    p = np.asarray(costate, dtype=float)
    if ue is None or up is None:
        ue, up = optimal_rudders(p)
    x, y, psi, qe, qp = z
    f = np.array([
        -1.0 + np.cos(psi) + qe * y,
        np.sin(psi) - qe * x,
        qp - qe,
        (ue - qe) / tbar,
        (up - qp) / tbar,
    ])
    return float(p @ f)


def canonical_rhs(_time, state_costate, ue, up, tbar=TBAR):
    """State and Pontryagin costate ODE on one fixed-control segment."""
    x, y, psi, qe, qp, px, py, ppsi, pqe, pqp = state_costate
    state_dot = np.array([
        -1.0 + np.cos(psi) + qe * y,
        np.sin(psi) - qe * x,
        qp - qe,
        (ue - qe) / tbar,
        (up - qp) / tbar,
    ])
    costate_dot = np.array([
        qe * py,
        -qe * px,
        px * np.sin(psi) - py * np.cos(psi),
        -(px * y - py * x - ppsi) + pqe / tbar,
        -ppsi + pqp / tbar,
    ])
    return np.concatenate((state_dot, costate_dot))


def propagate_canonical_segment(
    state, costate, segment: BangSegment, *, backward=True,
    rtol=2e-10, atol=2e-12, check_exact_state=True,
):
    """Propagate a characteristic and check its state against the exact flow."""
    signed_duration = -segment.duration if backward else segment.duration
    initial = np.concatenate((np.asarray(state, float), np.asarray(costate, float)))
    result = solve_ivp(
        canonical_rhs, (0.0, signed_duration), initial,
        args=(segment.ue, segment.up, TBAR), rtol=rtol, atol=atol, method="DOP853",
    )
    if not result.success:
        raise RuntimeError(result.message)
    final_state, final_costate = result.y[:5, -1], result.y[5:, -1]
    if check_exact_state:
        exact = segment_state(signed_duration, state, segment.ue, segment.up)
        error = np.max(np.abs(final_state - exact))
        if error > 2e-8:
            raise RuntimeError(f"canonical state disagrees with exact segment by {error:.3e}")
    return final_state, final_costate


def trace_backward(contact, terminal_costate, segments: Sequence[BangSegment]):
    """Return state and costate nodes in contact-to-initial order."""
    states = [np.asarray(contact, dtype=float)]
    costates = [np.asarray(terminal_costate, dtype=float)]
    for segment in segments:
        state, costate = propagate_canonical_segment(
            states[-1], costates[-1], segment, backward=True
        )
        states.append(state)
        costates.append(costate)
    return np.stack(states), np.stack(costates)


def switching_residuals(costates, segments: Sequence[BangSegment]):
    """Return p_qe/p_qp at each proposed evader/pursuer rudder switch."""
    costates = np.asarray(costates)
    residuals = []
    for i, (near_contact, farther_out) in enumerate(zip(segments[:-1], segments[1:])):
        p = costates[i + 1]
        if near_contact.ue != farther_out.ue:
            residuals.append(p[3])
        if near_contact.up != farther_out.up:
            residuals.append(p[4])
    return np.asarray(residuals, dtype=float)


def reflect_state(state):
    """(x,y,psi,qe,qp) -> (x,-y,-psi,-qe,-qp)."""
    return np.asarray(state, dtype=float) * np.array([1.0, -1.0, -1.0, -1.0, -1.0])


def reflect_costate(costate):
    return np.asarray(costate, dtype=float) * np.array([1.0, -1.0, -1.0, -1.0, -1.0])


def reflect_segments(segments: Iterable[BangSegment]):
    return [BangSegment(s.duration, -s.ue, -s.up) for s in segments]
