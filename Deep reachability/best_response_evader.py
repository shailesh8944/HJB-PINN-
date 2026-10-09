"""Honest measurement of the realised head-on capture boundary with a STRONG
(best-response) evader, to decide whether the {V<=0} false-safe band is a real
value-function error or just an artifact of a weak learned-gradient evader.

The pursuer plays its learned feedback control (saddle-point control read off the
value gradient at the shrinking remaining time).  The evader is optimised by CEM
(cross-entropy / random shooting) over its thrust-ANGLE sequence: the admissible
thrust set is the ellipse tau_u=FMAX+ALPHA_U*cos(theta), tau_r=ALPHA_R*sin(theta),
so one angle per time segment fully parameterises the control.  We maximise the
minimum separation over the horizon (i.e. the evader tries hardest to escape).

If the best-response evader still gets caught out to ~3.6 m, the capture is real
and the value under-covers -> sharpen the boundary.  If it escapes from ~2.3 m,
the value boundary is roughly right and the band was measurement noise.

usage: python3 best_response_evader.py [checkpoint.pt]
"""
import sys
import math

import torch

from config import (FMAX, ALPHA_U, ALPHA_R, M11, M22, M23, DELTA, R_COLLIDE)
from controlled_tests import load_model, value
from vessel_dynamics import optimal_controls
from value_network import value_and_grads
from hydrodynamics import nu_dot0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_CKPT = ("output/nocoriolis_recheck/step33_10s_allorient/"
                "seed0_exact_boundary/joint_30000.pt")


def rel_state_batched(pur, eva):
    xi, yi, pi_ = pur[:, 0], pur[:, 1], pur[:, 2]
    ui, vi, ri = pur[:, 3], pur[:, 4], pur[:, 5]
    xe, ye, pe = eva[:, 0], eva[:, 1], eva[:, 2]
    ue, ve, re = eva[:, 3], eva[:, 4], eva[:, 5]
    c, s = torch.cos(pi_), torch.sin(pi_)
    dx, dy = xe - xi, ye - yi
    X = c * dx + s * dy
    Y = -s * dx + c * dy
    return torch.stack([X, Y, pe - pi_, ue, ve, ui, vi, re, ri], 1)


def deriv_batched(state, tau_u, tau_r):
    x, y, psi, u, v, r = (state[:, i] for i in range(6))
    du, dv, dr = nu_dot0(u, v, r)
    du = du + tau_u / M11
    dv = dv - M23 * tau_r / DELTA
    dr = dr + M22 * tau_r / DELTA
    xdot = u * torch.cos(psi) - v * torch.sin(psi)
    ydot = u * torch.sin(psi) + v * torch.cos(psi)
    return torch.stack([xdot, ydot, r, du, dv, dr], 1)


def rollout(model, horizon, X0, angle_seq, dt=0.05):
    """angle_seq: (K, S) evader thrust angles. Returns (K,) minimum separation
    against the learned-feedback pursuer."""
    K, S = angle_seq.shape
    steps = int(round(horizon / dt))
    seg_len = max(1, steps // S)
    pur = torch.tensor([0., 0., 0., 0.8, 0., 0.], device=DEVICE).repeat(K, 1)
    eva = torch.tensor([X0, 0., math.pi, 0.8, 0., 0.], device=DEVICE).repeat(K, 1)
    min_sep = torch.full((K,), float(X0), device=DEVICE)
    for k in range(steps):
        z = rel_state_batched(pur, eva)
        t_in = torch.full((K,), -(horizon - k * dt), device=DEVICE)
        _, _, gradV = value_and_grads(model, z, t_in)
        ti, _ = optimal_controls(gradV.detach())            # learned-feedback pursuer
        seg = min(k // seg_len, S - 1)
        th = angle_seq[:, seg]
        tau_u_e = FMAX + ALPHA_U * torch.cos(th)
        tau_r_e = ALPHA_R * torch.sin(th)
        pur = (pur + dt * deriv_batched(pur, ti[:, 0], ti[:, 1])).detach()
        eva = (eva + dt * deriv_batched(eva, tau_u_e, tau_r_e)).detach()
        sep = torch.sqrt((eva[:, 0] - pur[:, 0])**2 + (eva[:, 1] - pur[:, 1])**2 + 1e-12)
        min_sep = torch.minimum(min_sep, sep)
    return min_sep


def best_response(model, horizon, X0, K=384, S=20, elite=48, iters=6, seed=0):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    mean = torch.zeros(S, device=DEVICE)
    std = torch.full((S,), math.pi, device=DEVICE)
    best = -1.0
    for _ in range(iters):
        angles = mean + std * torch.randn(K, S, device=DEVICE, generator=gen)
        ms = rollout(model, horizon, X0, angles)
        top = ms.topk(elite).indices
        el = angles[top]
        mean, std = el.mean(0), el.std(0).clamp_min(0.05)
        best = max(best, float(ms.max()))
    return best


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CKPT
    model, ck = load_model(ckpt, DEVICE)
    horizon = float(ck["horizon"])
    print(f"checkpoint: {ckpt}\nhorizon={horizon:.0f}s  device={DEVICE}")
    print(f"{'X0':>6} {'best_min_sep':>13} {'outcome':>10}")
    for X0 in [2.3, 2.6, 2.9, 3.2, 3.5, 3.8]:
        bms = best_response(model, horizon, X0)
        print(f"{X0:6.2f} {bms:13.2f} {'ESCAPED' if bms > R_COLLIDE else 'CAUGHT':>10}")


if __name__ == "__main__":
    main()
