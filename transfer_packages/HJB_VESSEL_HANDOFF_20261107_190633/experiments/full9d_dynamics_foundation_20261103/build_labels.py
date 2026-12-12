#!/usr/bin/env python3
"""Generate supervised value labels V(z, T) for DeepReach pretraining.

Why this exists. The literature documents our exact failure: vanilla DeepReach
"converges to l(x)" and "did not evolve through the time curriculum", because
"pure self-supervision remains challenging and unstable" - the nested min-max
in the HJB-VI gives a weak residual gradient over most of the state space.
Every published remedy supplies external value labels:

  DeepReach        10k-60k pretrain + 100k curriculum
  ExactBC          50k-100k pretrain (h = ||O(x,T)||) + 100k-200k curriculum
  MPC-guided       20k supervised pretrain + 40k-200k curriculum (L_PDE + lam*L_data)

Our own step34 lineage did the same thing with rollout capture labels
(capture_weight 1.0) and reached heading span 3.09; the retrain removed them on
principle and collapsed to 0.78; a run with neither reached 0.36.

Labels here come from best-response rollouts rather than MPC. One rollout yields
V at EVERY horizon, because V(z,T) = min over [0,T] of ell is just the running
minimum - so a single pass labels the whole curriculum.

    V(z, T) = min_{s in [0,T]} ell(x(s))

LIMITS. The pursuer uses pure pursuit at full surge and the evader picks its best
fixed thrust-ellipse angle. Both strategies are restricted, so these are
estimates, not game values: a stronger evader raises them, a stronger pursuer
lowers them. Adequate for supervision against 3-4 m errors; NOT a certificate.

Sampling is random over the domain, deliberately disjoint from the structured
240-state reference table used for scoring - training on the validation set
would measure memorisation.
"""
import argparse, json, math
from pathlib import Path

import numpy as np
import torch

from hydrodynamics import damping, TA
from config import (M11, M22, M33, M23, M32, DELTA, DAMP_SIGN,
                    FMAX, ALPHA_U, ALPHA_R, R_COLLIDE, STATE_LO, STATE_HI)

ap = argparse.ArgumentParser()
ap.add_argument('--states', type=int, default=4000)
ap.add_argument('--max-range', type=float, default=13.0,
                help='upper range limit for sampled states; the old 9.0 left the oracle grid extrapolating')
ap.add_argument('--angles', type=int, default=24, help='evader fixed-angle sweep')
ap.add_argument('--horizon', type=float, default=15.0)
ap.add_argument('--dt', type=float, default=0.05)
ap.add_argument('--record-every', type=float, default=1.0, help='horizon grid spacing [s]')
ap.add_argument('--chunk', type=int, default=250)
ap.add_argument('--seed', type=int, default=20261104)
ap.add_argument('--out', default='labels.npz')
a = ap.parse_args()

EA = np.linspace(0, 2*math.pi, a.angles + 1)[:-1]
K = len(EA)
TS = np.arange(a.record_every, a.horizon + 1e-9, a.record_every)      # horizons labelled


def nu_dot(NU):
    t = torch.as_tensor(NU, dtype=torch.float64)
    X, Y, Nn = damping(t[:, 0], t[:, 1], t[:, 2])
    b = DAMP_SIGN*torch.stack((X, Y, Nn), 1).numpy()
    return np.stack([b[:, 0]/M11,
                     (M33*b[:, 1] - M23*b[:, 2])/DELTA,
                     (-M32*b[:, 1] + M22*b[:, 2])/DELTA], 1)


def deriv(S, TAU):
    x, y, psi, u, v, r = S.T
    acc = nu_dot(S[:, 3:])
    return np.stack([u*np.cos(psi) - v*np.sin(psi),
                     u*np.sin(psi) + v*np.cos(psi), r,
                     acc[:, 0] + TAU[:, 0]/M11,
                     acc[:, 1] - M23*TAU[:, 1]/DELTA,
                     acc[:, 2] + M22*TAU[:, 1]/DELTA], 1)


def rk4(S, TAU, dt):
    k1 = deriv(S, TAU); k2 = deriv(S + .5*dt*k1, TAU)
    k3 = deriv(S + .5*dt*k2, TAU); k4 = deriv(S + dt*k3, TAU)
    Q = S + dt*(k1 + 2*k2 + 2*k3 + k4)/6
    Q[:, 2] = np.arctan2(np.sin(Q[:, 2]), np.cos(Q[:, 2]))
    return Q


def ellipse(th):
    return np.stack([FMAX + ALPHA_U*np.cos(th), ALPHA_R*np.sin(th)], 1)


def label_chunk(Z):
    """Z: (n,9) relative states in the pursuer body frame (which is world frame
    here, since the pursuer starts at the origin heading 0). Returns (n, len(TS))."""
    n = len(Z)
    P = np.zeros((n*K, 6)); E = np.zeros((n*K, 6))
    # pursuer at origin heading 0; its own velocities come from the relative state
    P[:, 3] = np.repeat(Z[:, 5], K)      # u_i
    P[:, 4] = np.repeat(Z[:, 6], K)      # v_i
    P[:, 5] = np.repeat(Z[:, 8], K)      # r_i
    E[:, 0] = np.repeat(Z[:, 0], K)      # X
    E[:, 1] = np.repeat(Z[:, 1], K)      # Y
    E[:, 2] = np.repeat(Z[:, 2], K)      # psi_rel
    E[:, 3] = np.repeat(Z[:, 3], K)      # u_e
    E[:, 4] = np.repeat(Z[:, 4], K)      # v_e
    E[:, 5] = np.repeat(Z[:, 7], K)      # r_e
    te = np.tile(ellipse(EA), (n, 1))
    run = np.hypot(E[:, 0]-P[:, 0], E[:, 1]-P[:, 1])
    out = np.empty((n, len(TS)))
    j, steps = 0, int(round(a.horizon/a.dt))
    for k in range(steps):
        los = np.arctan2(E[:, 1]-P[:, 1], E[:, 0]-P[:, 0])
        err = np.arctan2(np.sin(los - P[:, 2]), np.cos(los - P[:, 2]))
        P = rk4(P, ellipse(np.clip(err*3, -1, 1)*math.pi/2), a.dt)
        E = rk4(E, te, a.dt)
        sep = np.hypot(E[:, 0]-P[:, 0], E[:, 1]-P[:, 1])
        # The fitted damping polynomial is NOT globally dissipative: 166/100000
        # states in the configured box have nu.D(nu) < 0, clustered at high |r|
        # (mean |r| 1.08 against a 1.5 edge). Rollouts launched there diverge.
        # Mark those evader strategies dead rather than letting a NaN poison the
        # whole label; if EVERY strategy diverges the state itself is dropped.
        bad = ~np.isfinite(sep) | ~np.isfinite(P).all(1) | ~np.isfinite(E).all(1)
        if bad.any():
            sep = np.where(bad, np.nan, sep)
            P[bad] = 0.; E[bad] = 0.; E[bad, 0] = 1e3     # park them, keep shapes
        run = np.fmin(run, sep)
        t = (k+1)*a.dt
        if j < len(TS) and t >= TS[j] - 1e-9:
            with np.errstate(all='ignore'):
                out[:, j] = np.nanmax(run.reshape(n, K), 1) - R_COLLIDE
            j += 1
    return out


g = np.random.default_rng(a.seed)
lo, hi = np.array(STATE_LO), np.array(STATE_HI)
Z = lo + (hi-lo)*g.random((a.states*4, 9))
d = np.hypot(Z[:, 0], Z[:, 1])
# Range coverage. The state box allows d up to 21.2 m, but labels originally
# stopped at 9.0 and the reference grid at 8.0, so everything beyond was
# supervised by the PDE residual alone. Measured consequence: three models
# trained with DIFFERENT residual weightings all scored exactly 73.5% at d=9 on
# the held-out oracle - bit-identical, i.e. not a training property but an
# absence of data. Extended to 13.0 so the oracle's d=9 is interior.
Z = Z[(d > 1.2) & (d < a.max_range)][:a.states]

V = np.empty((len(Z), len(TS)))
for i in range(0, len(Z), a.chunk):
    V[i:i+a.chunk] = label_chunk(Z[i:i+a.chunk])
    print(f'  {min(i+a.chunk, len(Z))}/{len(Z)}', flush=True)
keep = np.isfinite(V).all(1)
dropped = int((~keep).sum())
Z, V = Z[keep], V[keep]
print(f'dropped {dropped} states where every evader strategy diverged '
      f'(non-dissipative high-|r| corner of the fitted damping)')

np.savez_compressed(a.out, states=Z, horizons=TS, values=V,
                    meta=json.dumps(dict(
                        plant=str(Path(damping.__globals__['__file__']).parent),
                        parity=dict(Dy_u_absv=TA['Dy_u_absv'], Dn_u_absr=TA['Dn_u_absr']),
                        angles=a.angles, dt=a.dt, horizon=a.horizon, seed=a.seed,
                        method='pursuer pure-pursuit full surge; evader best fixed thrust angle',
                        caveat='restricted strategies both sides - estimates, not game values',
                        disjoint_from='reference_frozen_15s.json (structured grid, held out)')))
print(f'\n{len(Z)} states x {len(TS)} horizons = {V.size} labels -> {a.out}')
print(f'V range {V.min():+.3f} .. {V.max():+.3f}   capture labels (V<0): {(V < 0).sum()}')
print(f'at T=15: mean {V[:, -1].mean():+.3f}   at T=1: mean {V[:, 0].mean():+.3f}')
