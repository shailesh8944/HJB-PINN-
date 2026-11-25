#!/usr/bin/env python3
"""Cross-check the MAVSIM NumPy runtime against the PyTorch reference.

The MAVSIM controller reimplements the SIREN forward pass and its input
gradient in NumPy, independently of the training code, so the symmetrisation
has to be verified in both runtimes.
"""
import math, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
DR = Path('/mnt/newvolume/HJB-PINN1/Deep reachability')
sys.path.insert(0, str(DR))
from controlled_tests import load_model
from value_network import value_and_grads
from equivariant_value import EquivariantValue
sys.path.insert(0, str(HERE))
from deepreach_policy import DeepReachPolicy, REFLECT

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument('--checkpoint', type=Path,
                 default=DR/'output/nocoriolis_recheck/step34_10s_sharpen/seed0_exact_boundary/joint_30000.pt')
_ap.add_argument('--npz', type=Path, default=HERE/'model_step34.npz')
_a = _ap.parse_args()
CKPT, NPZ = _a.checkpoint, _a.npz
print(f'checkpoint: {CKPT.name}\nnpz       : {NPZ.name}')
HORIZON = 10.0

rng = np.random.default_rng(5)
lo = np.array([-8, -8, -math.pi, -0.2, -0.6, -0.2, -0.6, -1.5, -1.5])
hi = np.array([ 8,  8,  math.pi,  1.2,  0.6,  1.2,  0.6,  1.5,  1.5])
Z = lo + (hi-lo)*rng.random((300, 9))
Z = Z[np.hypot(Z[:, 0], Z[:, 1]) > 1.2]
T = 10.0*rng.random(len(Z))

base, _ = load_model(CKPT, 'cpu'); base.eval()
wrapped = EquivariantValue(base).eval()
plain = DeepReachPolicy(NPZ, symmetrise=False)
symm  = DeepReachPolicy(NPZ, symmetrise=True)

def torch_vg(net, z, t):
    zz = torch.tensor(z[None], dtype=torch.float32)
    tt = torch.tensor([-float(np.clip(t, 0, HORIZON))], dtype=torch.float32)
    V, _, g = value_and_grads(net, zz, tt)
    return float(V.detach()), g.detach().numpy()[0]

ev = dict(plain_v=[], plain_g=[], symm_v=[], symm_g=[], anti_v=[], anti_g=[])
for z, t in zip(Z, T):
    v1, g1 = plain.value_gradient(z, t);  V1, G1 = torch_vg(base, z, t)
    v2, g2 = symm.value_gradient(z, t);   V2, G2 = torch_vg(wrapped, z, t)
    ev['plain_v'].append(abs(v1-V1)); ev['plain_g'].append(np.abs(g1-G1).max())
    ev['symm_v'].append(abs(v2-V2));  ev['symm_g'].append(np.abs(g2-G2).max())
    # exact equivariance of the NumPy symmetrised policy itself
    vr, gr = symm.value_gradient(z*REFLECT, t)
    ev['anti_v'].append(abs(v2-vr)); ev['anti_g'].append(np.abs(g2-REFLECT*gr).max())

print(f'{len(Z)} states, float32 reference vs float64 NumPy runtime\n')
for k, label in (('plain_v','plain  value   NumPy vs torch'), ('plain_g','plain  costate NumPy vs torch'),
                 ('symm_v','symm   value   NumPy vs torch'), ('symm_g','symm   costate NumPy vs torch'),
                 ('anti_v','symm   V(Rz) - V(z)            '), ('anti_g','symm   lam(Rz) - R lam(z)      ')):
    a = np.array(ev[k]); print(f'  {label}:  max {a.max():.3e}   mean {a.mean():.3e}')

# the quantity that actually drives the thrusters
def yaw(pol, z, t):
    _, g = pol.value_gradient(z, t); tp, _ = pol.controls(g); return tp[1]

dm = np.array([abs(yaw(symm, z, t) + yaw(symm, z*REFLECT, t)) for z, t in zip(Z, T)])
dp = np.array([abs(yaw(plain, z, t) + yaw(plain, z*REFLECT, t)) for z, t in zip(Z, T)])
ALPHA_R = 0.21*1.82*9.80665/math.sqrt(2.0)
print(f'\npursuer yaw moment, mirror-pair disagreement (max possible {2*ALPHA_R:.4f} N.m):')
print(f'  plain        max {dp.max():.4f}   mean {dp.mean():.4f}   ({100*dp.mean()/(2*ALPHA_R):.1f}% of max)')
print(f'  symmetrised  max {dm.max():.3e}   mean {dm.mean():.3e}')
ok = (np.array(ev['symm_g']).max() < 2e-4 and dm.max() < 1e-9)
print(f'\nVERDICT: {"PASS" if ok else "FAIL"}')
