"""Piecewise-analytical trajectories for constant five-state rudder controls."""
import numpy as np
from scipy.integrate import quad

from kcs_nomoto import TBAR


def yaw_rate(s, q0, u, tbar=TBAR):
    """Exact normalized yaw rate for constant normalized rudder u."""
    return u + (q0 - u) * np.exp(-np.asarray(s) / tbar)


def integrated_yaw_rate(s, q0, u, tbar=TBAR):
    """Exact heading increment integral_0^s q(sigma) dsigma."""
    s = np.asarray(s)
    return u * s + tbar * (q0 - u) * (1.0 - np.exp(-s / tbar))


def relative_heading(s, psi0, qe0, qp0, ue, up, tbar=TBAR):
    return psi0 + integrated_yaw_rate(s, qp0, up, tbar) - integrated_yaw_rate(s, qe0, ue, tbar)


def segment_state(s, z0, ue, up, tbar=TBAR, quadrature_tolerance=1e-11):
    """Exact yaw solution plus quadrature of the analytical position integral."""
    x0, y0, psi0, qe0, qp0 = map(float, z0)
    s = float(s)

    def integrand(sigma):
        qe_angle = integrated_yaw_rate(sigma, qe0, ue, tbar)
        psi = relative_heading(sigma, psi0, qe0, qp0, ue, up, tbar)
        return np.exp(1j * qe_angle) * (-1.0 + np.exp(1j * psi))

    real = quad(lambda sigma: integrand(sigma).real, 0.0, s,
                epsabs=quadrature_tolerance, epsrel=quadrature_tolerance)[0]
    imag = quad(lambda sigma: integrand(sigma).imag, 0.0, s,
                epsabs=quadrature_tolerance, epsrel=quadrature_tolerance)[0]
    qe_angle = integrated_yaw_rate(s, qe0, ue, tbar)
    position = np.exp(-1j * qe_angle) * (complex(x0, y0) + real + 1j * imag)
    return np.array([
        position.real,
        position.imag,
        relative_heading(s, psi0, qe0, qp0, ue, up, tbar),
        yaw_rate(s, qe0, ue, tbar),
        yaw_rate(s, qp0, up, tbar),
    ])
