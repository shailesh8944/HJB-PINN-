#!/usr/bin/env python3
"""Costate signal-to-noise ratio across a training run's checkpoints.

SNR_i = | mean|R(lambda_i = 0)| - mean|R(lambda)| | / mean|R(lambda)|

A component with SNR < 1 carries less information than the achieved training
error, so the loss cannot determine it however long the optimiser runs. The
pursuer's yaw branch is sign(0.351699*lambda_r_i - 0.0091736*lambda_v_i), i.e.
essentially sign(lambda_r_i), so SNR of `r_i` is the number that decides whether
the wrong-yaw problem is solvable by this objective.

Usage:
    python3 snr_log.py <run_dir> [--seed 0] [--states 3000] [--horizon 10]

Run with the training run's own source_snapshot first on PYTHONPATH so the
physics matches the checkpoint.
"""
import argparse, json, re
from pathlib import Path

import torch

from controlled_tests import load_model
from value_network import value_and_grads
from vessel_dynamics import game_vi_residual
from equivariant_value import EquivariantValue
from config import (IX, IY, IPSI, IUE, IVE, IUI, IVI, IRE, IRI,
                    STATE_LO, STATE_HI)

NAMES = {IX: 'x', IY: 'y', IPSI: 'psi', IUE: 'u_e', IVE: 'v_e',
         IUI: 'u_i', IVI: 'v_i', IRE: 'r_e', IRI: 'r_i'}
ORDER = ['x', 'y', 'psi', 'u_e', 'v_e', 'u_i', 'v_i', 'r_e', 'r_i']

ap = argparse.ArgumentParser()
ap.add_argument('run_dir', type=Path)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--states', type=int, default=3000)
ap.add_argument('--horizon', type=float, default=10.0)
ap.add_argument('--equivariant', action='store_true', default=True)
ap.add_argument('--plain', dest='equivariant', action='store_false')
a = ap.parse_args()

g = torch.Generator().manual_seed(11)
lo, hi = torch.tensor(STATE_LO), torch.tensor(STATE_HI)
z = lo + (hi-lo)*torch.rand(a.states*5, 9, generator=g)
d = torch.linalg.vector_norm(z[:, :2], dim=1)
z = z[(d > 1.2) & (d < 8.0)][:a.states]
t = torch.full((len(z),), -a.horizon)

ckpts = sorted((a.run_dir/f'seed{a.seed}_exact_boundary').glob('joint_*.pt'),
               key=lambda p: int(re.search(r'(\d+)', p.name).group(1)))
if not ckpts:
    raise SystemExit(f'no checkpoints under {a.run_dir}/seed{a.seed}_exact_boundary')

print(f'{len(z)} states, horizon {a.horizon} s, {len(ckpts)} checkpoints, '
      f'equivariant={a.equivariant}')
hdr = f'{"step":>7s} {"residual":>9s} ' + ' '.join(f'{c:>6s}' for c in ORDER)
print(hdr); print('-'*len(hdr))

rows = []
for p in ckpts:
    step = int(re.search(r'(\d+)', p.name).group(1))
    m, _ = load_model(p, 'cpu')
    if a.equivariant:
        m = EquivariantValue(m)
    m.eval()
    V, dt, lam = value_and_grads(m, z, t)
    V, dt, lam = V.detach(), dt.detach(), lam.detach()
    base = float(game_vi_residual(z, V, dt, lam).abs().mean())
    snr = {}
    for i in sorted(NAMES):
        lz = lam.clone(); lz[:, i] = 0.
        sig = abs(float(game_vi_residual(z, V, dt, lz).abs().mean()) - base)
        snr[NAMES[i]] = sig/base if base > 0 else 0.0
    rows.append(dict(step=step, residual=base, snr=snr,
                     abs_lambda_r_i=float(lam[:, IRI].abs().mean())))
    print(f'{step:7d} {base:9.5f} ' + ' '.join(f'{snr[c]:6.2f}' for c in ORDER), flush=True)

out = a.run_dir/f'snr_log_seed{a.seed}.json'
out.write_text(json.dumps(dict(
    run=str(a.run_dir), seed=a.seed, states=len(z), horizon=a.horizon,
    note='SNR_i = |d mean|R| when lambda_i zeroed| / mean|R|. '
         'Yaw branch is ~sign(lambda_r_i); SNR > 1 means the loss determines it.',
    rows=rows), indent=2)+'\n')
last = rows[-1]
print(f'\nfinal: residual {last["residual"]:.5f}   '
      f'r_i SNR {last["snr"]["r_i"]:.2f}   '
      f'|lambda_r_i| {last["abs_lambda_r_i"]:.5f}')
print(f'r_i identifiable (SNR>1): {"YES" if last["snr"]["r_i"] > 1 else "NO"}')
print(f'wrote {out}')
