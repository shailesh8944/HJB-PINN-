#!/usr/bin/env python3
"""Does the frozen-plant candidate inherit the 28-Sep instability?

MANEUVER_AUDIT.md found, in the CORIOLIS-ENABLED production model:
  - a locally unstable equilibrium at tau_r = -0.205940 N.m, eigenvalues
    -1.64756 and 0.070445 +/- 0.517277i;
  - 134 of 100,000 sampled states with negative nu.D(nu).

The frozen-plant candidate (2026-11-03 decision) differs: theta_anneal damping,
BOTH parity regressors zeroed, M23 = M32 = 0.7620, and NO Coriolis. Whether the
defect survives that change decides whether this plant is fit to train on, so it
is measured rather than assumed.

Plant:  M nu_dot = tau - D(nu),  tau = (tau_u, 0, tau_r)

Vectorised over states and over the moment sweep.

Run with the symmetric-retrain source_snapshot first on PYTHONPATH.
"""
import json
from pathlib import Path

import numpy as np
import torch

from hydrodynamics import damping, TA
from config import M11, M22, M33, M23, M32, DAMP_SIGN, STATE_LO, STATE_HI

OUT = Path(__file__).resolve().parent
M23_SYM = M32_SYM = 0.5 * (M23 + M32)          # 0.7620, enforce reciprocity


def make_Minv(sym):
    a = M23_SYM if sym else M23
    b = M32_SYM if sym else M32
    return np.linalg.inv(np.array([[M11, 0., 0.], [0., M22, a], [0., b, M33]]))


def D_vec(NU):
    """Resistive force D(nu) for a batch NU of shape (n,3)."""
    t = torch.as_tensor(NU, dtype=torch.float64)
    X, Y, N = damping(t[:, 0], t[:, 1], t[:, 2], TA)
    return -DAMP_SIGN * torch.stack((X, Y, N), 1).numpy()


def nu_dot(NU, TAU, Minv):
    """NU (n,3), TAU (n,2) -> (n,3)."""
    F = np.zeros_like(NU)
    F[:, 0] = TAU[:, 0]
    F[:, 2] = TAU[:, 1]
    return (F - D_vec(NU)) @ Minv.T


def rk4(NU, TAU, Minv, dt):
    k1 = nu_dot(NU, TAU, Minv)
    k2 = nu_dot(NU + .5*dt*k1, TAU, Minv)
    k3 = nu_dot(NU + .5*dt*k2, TAU, Minv)
    k4 = nu_dot(NU + dt*k3, TAU, Minv)
    return NU + dt*(k1 + 2*k2 + 2*k3 + k4)/6


def jacobian(nu, tau, Minv, eps=1e-6):
    base = np.repeat(nu[None], 6, 0)
    for i in range(3):
        base[2*i, i] += eps
        base[2*i+1, i] -= eps
    f = nu_dot(base, np.repeat(np.array(tau)[None], 6, 0), Minv)
    return np.stack([(f[2*i] - f[2*i+1])/(2*eps) for i in range(3)], 1)


def dissipativity(n=100_000, seed=0):
    g = np.random.default_rng(seed)
    lo = np.array([STATE_LO[5], STATE_LO[6], STATE_LO[8]])   # u_i, v_i, r_i
    hi = np.array([STATE_HI[5], STATE_HI[6], STATE_HI[8]])
    NU = lo + (hi-lo)*g.random((n, 3))
    P = np.einsum('ij,ij->i', NU, D_vec(NU))
    bad = int((P < 0).sum())
    k = int(P.argmin())
    return dict(samples=n, negative_power_states=bad, fraction=bad/n,
                worst_power_W=float(P.min()),
                worst_state=[round(float(x), 4) for x in NU[k]],
                box_u=[STATE_LO[5], STATE_HI[5]],
                box_v=[STATE_LO[6], STATE_HI[6]],
                box_r=[STATE_LO[8], STATE_HI[8]])


def spiral(Minv, tau_u=12.0, moments=None, T=600.0, dt=0.02, tail_s=100.0):
    if moments is None:
        moments = np.linspace(-1.44157755, 1.44157755, 15)
    m = len(moments)
    NU = np.tile(np.array([0.8, 0.0, 0.0]), (m, 1))
    TAU = np.stack([np.full(m, tau_u), np.asarray(moments)], 1)
    n, keep = int(T/dt), int(tail_s/dt)
    tail = np.empty((keep, m, 3))
    for k in range(n):
        NU = rk4(NU, TAU, Minv, dt)
        if k >= n - keep:
            tail[k - (n - keep)] = NU
    rng = tail.max(0) - tail.min(0)
    rows = []
    for i, tr in enumerate(moments):
        fin = NU[i]
        if not np.all(np.isfinite(fin)):
            rows.append(dict(tau_r=float(tr), diverged=True)); continue
        ev = np.linalg.eigvals(jacobian(fin, (tau_u, tr), Minv))
        rows.append(dict(tau_r=float(tr), diverged=False,
                         settled=bool(rng[i].max() < 1e-6),
                         final_nu=[round(float(x), 6) for x in fin],
                         tail_range=[round(float(x), 6) for x in rng[i]],
                         max_real_eig=float(ev.real.max()),
                         eigs=[f'{e.real:.6f}{e.imag:+.6f}j' for e in ev],
                         unstable=bool(ev.real.max() > 0)))
    return rows


if __name__ == '__main__':
    src = Path(damping.__globals__['__file__']).parent
    print(f'physics module : {src}')
    print(f'parity coeffs  : Dy_u_absv={TA["Dy_u_absv"]}, Dn_u_absr={TA["Dn_u_absr"]}')
    print(f'Coriolis here  : {"MASS * v * r" in (src/"hydrodynamics.py").read_text()}\n')

    result = {'physics_module': str(src),
              'parity': {'Dy_u_absv': TA['Dy_u_absv'], 'Dn_u_absr': TA['Dn_u_absr']}}

    print('=== 1. dissipativity of D(nu) over the configured velocity box ===')
    d = dissipativity(); result['dissipativity'] = d
    print(f"  negative nu.D(nu): {d['negative_power_states']}/{d['samples']} "
          f"({100*d['fraction']:.3f}%)   worst {d['worst_power_W']:.6f} W at {d['worst_state']}")
    print('  MANEUVER_AUDIT.md reported 134/100000 on the Coriolis-enabled model\n')

    for sym in (False, True):
        tag = 'M_symmetrised' if sym else 'M_as_identified'
        rows = spiral(make_Minv(sym)); result[tag] = rows
        print(f'=== 2. spiral / stability sweep, {tag} (tau_u=12 N, 600 s) ===')
        print(f'{"tau_r":>11s} {"settled":>8s} {"maxRe(eig)":>11s} {"unstable":>9s}  final (u,v,r)')
        for r in rows:
            if r.get('diverged'):
                print(f'{r["tau_r"]:11.6f} {"DIVERGED":>8s}'); continue
            print(f'{r["tau_r"]:11.6f} {str(r["settled"]):>8s} {r["max_real_eig"]:11.6f} '
                  f'{str(r["unstable"]):>9s}  {r["final_nu"]}')
        nu_ = sum(1 for r in rows if not r.get('diverged') and r['unstable'])
        ns = sum(1 for r in rows if not r.get('diverged') and r['settled'])
        print(f'  unstable: {nu_}/{len(rows)}   settled: {ns}/{len(rows)}\n')

    (OUT/'candidate_plant_stability.json').write_text(json.dumps(result, indent=2)+'\n')
    print(f'wrote {OUT/"candidate_plant_stability.json"}')
