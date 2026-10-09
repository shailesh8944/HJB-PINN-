"""Diagnostic: replay the head-on OUTSIDE case and, at each step, print the
pursuer's applied thrust, its heading, the true bearing to the evader, and the
signed angle between them. Reveals whether the pursuer steers toward or away."""
import sys, math
import numpy as np
import torch

from config import M11, M22, M23, DELTA, R_COLLIDE
from controlled_tests import load_model, value
from vessel_dynamics import optimal_controls
from value_network import value_and_grads
from hydrodynamics import nu_dot0

DEVICE = "cpu"
CKPT = sys.argv[1] if len(sys.argv) > 1 else \
    "output/nocoriolis_recheck/step32_10s_lr3e6/seed0_exact_boundary/joint_30000.pt"
X0 = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0


def rel_state(pur, eva):
    xi, yi, pi_, ui, vi, ri = pur
    xe, ye, pe, ue, ve, re = eva
    c, s = math.cos(pi_), math.sin(pi_)
    dx, dy = xe - xi, ye - yi
    X = c * dx + s * dy
    Y = -s * dx + c * dy
    return torch.tensor([[X, Y, pe - pi_, ue, ve, ui, vi, re, ri]],
                        dtype=torch.float32, device=DEVICE)


def vessel_deriv(state, tau_u, tau_r):
    x, y, psi, u, v, r = state
    du, dv, dr = nu_dot0(torch.tensor(u), torch.tensor(v), torch.tensor(r))
    du = float(du) + tau_u / M11
    dv = float(dv) - M23 * tau_r / DELTA
    dr = float(dr) + M22 * tau_r / DELTA
    xdot = u * math.cos(psi) - v * math.sin(psi)
    ydot = u * math.sin(psi) + v * math.cos(psi)
    return np.array([xdot, ydot, r, du, dv, dr])


def main():
    model, ck = load_model(CKPT, DEVICE)
    horizon = float(ck["horizon"])
    pur = np.array([0.0, 0.0, 0.0, 0.8, 0.0, 0.0])
    eva = np.array([X0, 0.0, math.pi, 0.8, 0.0, 0.0])
    dt = 0.02
    V0 = float(value(model, rel_state(pur, eva), horizon))
    print(f"ckpt H={horizon:.0f}s  X0={X0}  V0={V0:+.3f}")
    print(f"{'t':>5} {'sep':>6} {'tau_u':>7} {'tau_r':>7} "
          f"{'pur_hd':>7} {'brg':>7} {'d(brg-hd)':>9} {'r':>7}")
    steps = int(round(horizon / dt))
    for k in range(steps):
        z = rel_state(pur, eva)
        tau_rem = horizon - k * dt          # DECREMENTING remaining time
        _, _, gradV = value_and_grads(model, z, torch.tensor([-tau_rem],
                                      dtype=torch.float32, device=DEVICE))
        ti, te = optimal_controls(gradV.detach())
        ti = ti[0].tolist()
        te = te[0].tolist()
        if k % 25 == 0:
            dx, dy = eva[0] - pur[0], eva[1] - pur[1]
            sep = math.hypot(dx, dy)
            brg = math.atan2(dy, dx)
            hd = pur[2]
            diff = math.atan2(math.sin(brg - hd), math.cos(brg - hd))
            print(f"{k*dt:5.1f} {sep:6.2f} {ti[0]:7.3f} {ti[1]:7.3f} "
                  f"{math.degrees(hd):7.1f} {math.degrees(brg):7.1f} "
                  f"{math.degrees(diff):9.1f} {pur[5]:7.3f}")
        pur = pur + dt * vessel_deriv(pur, ti[0], ti[1])
        eva = eva + dt * vessel_deriv(eva, te[0], te[1])
        if math.hypot(eva[0]-pur[0], eva[1]-pur[1]) <= R_COLLIDE:
            print("CAPTURED at t=%.2f" % (k*dt)); break


if __name__ == "__main__":
    main()
