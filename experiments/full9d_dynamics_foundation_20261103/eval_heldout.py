#!/usr/bin/env python3
"""Unbiased policy score on a HELD-OUT oracle grid.

WHY. `best_by_policy.pt` is selected by the training oracle, over ~20
checkpoints, with roughly +-3 points of noise per checkpoint. Its in-sample
maximum is therefore biased upward. Measured: R1b read 89.7% in-sample and
84.3% held out - a 5.4 point selection bias, enough to turn a reported pass
into a fail. Report held-out numbers for any acceptance claim.

The held-out grid is disjoint from the training grid: ranges between the
training ranges, headings offset half a step, bearings interleaved.

    YAW_ORACLE_HELDOUT=1 python3 build_yaw_oracle.py --out yaw_oracle_heldout.npz
    python3 eval_heldout.py <ckpt> [<ckpt> ...] --oracle yaw_oracle_heldout.npz

LIMIT that held-out does not fix: the oracle is built from the same
restricted-strategy family as the labels and the reference table (pursuer
commits a fixed yaw sign, evader a fixed thrust angle). Held-out removes
SELECTION bias, not TEACHER bias. A score here is consistency with our teacher
on unseen states, not correctness.
"""
import argparse, math
from pathlib import Path

import numpy as np
import torch

from controlled_tests import load_model
from value_network import value_and_grads
from vessel_dynamics import optimal_controls
from equivariant_value import EquivariantValue

ap = argparse.ArgumentParser()
ap.add_argument('checkpoints', nargs='+')
ap.add_argument('--oracle', default='yaw_oracle_heldout.npz')
ap.add_argument('--horizon', type=float, default=15.0)
ap.add_argument('--gate', type=float, default=85.0)
ap.add_argument('--plain', action='store_true')
a = ap.parse_args()


def wilson(k, n, z=1.96):
    if n == 0:
        return 0., 0.
    p = k/n; d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    hw = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return max(0., c-hw), min(1., c+hw)


d = np.load(a.oracle, allow_pickle=False)
Z = torch.tensor(d['states'], dtype=torch.float32)
sgn = torch.tensor(d['best_sign'].astype(np.float32))
mar = torch.tensor(d['margin'], dtype=torch.float32)
meta = d['meta']
print(f'oracle {a.oracle}: {len(Z)} decided states, sign balance '
      f'+1 {int((sgn>0).sum())} / -1 {int((sgn<0).sum())} (chance exactly 50%)')
print(f'gate {a.gate}% - PASS requires the 95% interval to EXCLUDE it\n')

for p in a.checkpoints:
    try:
        base, _ = load_model(p, 'cpu')
    except Exception as e:
        print(f'{p}: could not load - {e}')
        continue
    m = base if a.plain else EquivariantValue(base)
    m.eval()
    _, _, g = value_and_grads(m, Z, torch.full((len(Z),), -a.horizon))
    tp, _ = optimal_controls(g.detach())
    cmd = torch.sign(tp[:, 1])
    cmd = torch.where(cmd == 0, torch.ones_like(cmd), cmd)
    ok = (cmd == sgn).float()
    k, n = int(ok.sum()), len(ok)
    lo, hi = wilson(k, n)
    mw = float((mar*ok).sum()/mar.sum())
    if 100*lo > a.gate:
        verdict = 'PASS'
    elif 100*hi < a.gate:
        verdict = 'FAIL (clear)'
    else:
        verdict = 'FAIL (interval straddles gate)' if 100*k/n < a.gate else 'INCONCLUSIVE'
    print(f'{Path(p).parent.parent.name}/{Path(p).name}')
    print(f'  turn {100*k/n:5.1f}%  CI [{100*lo:.1f}, {100*hi:.1f}]  '
          f'margin-weighted {100*mw:5.1f}%  |tau_r| {float(tp[:,1].abs().mean()):.2f}  -> {verdict}')
    for ab in sorted({abs(int(x)) for x in meta[:, 2]}):
        s = np.abs(meta[:, 2]) == ab
        print(f'    |b|={ab:3d}: {100*float(ok[s].mean()):5.1f}%  (n={int(s.sum())})')
    for dd in sorted({float(x) for x in meta[:, 0]}):
        s = meta[:, 0] == dd
        print(f'    d={dd:4.2f}: {100*float(ok[s].mean()):5.1f}%  (n={int(s.sum())})')
    print()
