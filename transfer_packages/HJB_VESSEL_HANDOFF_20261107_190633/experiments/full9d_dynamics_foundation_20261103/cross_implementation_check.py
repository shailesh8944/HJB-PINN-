#!/usr/bin/env python3
"""P7: do the independent implementations agree on nu_dot after the 2026-11-03 fix?

Compares, on identical states and commands:
  A  physics_snapshots/frozen_nocoriolis_symmetric  (the frozen lineage)
  B  Deep reachability/                             (the live shared modules)
  C  src/dynamics.VesselDynamics driven by config/vessel_config.yaml

A and B must agree to machine precision. C is an independent implementation with
its own code path and its own copy of the constants, so it is the meaningful
cross-check.

MAVSIM cannot be checked offline; it needs a live derivative probe.

Usage:  python3 cross_implementation_check.py --worker <root>   (internal)
        python3 cross_implementation_check.py                   (driver)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path('/mnt/newvolume/HJB-PINN1')
VENV = ('/mnt/newvolume/HJB-PINN1/.kcs-verification-venv/lib/python3.13/site-packages:'
        '/mnt/newvolume/HJB_PINN/.venv/lib/python3.13/site-packages')

# fixed probe set: states inside the operational envelope plus harder corners
def probe_states(n=200, seed=3):
    g = np.random.default_rng(seed)
    lo = np.array([0.0, -0.6, -1.5]); hi = np.array([1.2, 0.6, 1.5])
    NU = lo + (hi-lo)*g.random((n, 3))
    TAU = np.stack([g.uniform(0, 35.7, n), g.uniform(-2.65, 2.65, n)], 1)
    return NU, TAU


def worker():
    """Print nu_dot for the probe set using whatever is first on sys.path."""
    import torch
    from hydrodynamics import nu_dot0, TA
    from config import M11, M22, M23, M32, M33, DELTA
    NU, TAU = probe_states()
    out = []
    for (u, v, r), (tu, tr) in zip(NU, TAU):
        t = lambda x: torch.tensor(float(x), dtype=torch.float64)
        du, dv, dr = nu_dot0(t(u), t(v), t(r))
        # control injection, identical to vessel_dynamics.rhs
        du = float(du) + tu/M11
        dv = float(dv) - M23*tr/DELTA
        dr = float(dr) + M22*tr/DELTA
        out.append([du, dv, dr])
    print('@@JSON@@' + json.dumps(dict(
        nu_dot=out,
        consts=dict(M11=M11, M22=M22, M33=M33, M23=M23, M32=M32, DELTA=DELTA),
        parity=dict(Dy_u_absv=TA['Dy_u_absv'], Dn_u_absr=TA['Dn_u_absr']))))


def run_worker(root, label):
    env_path = f'{root}:{VENV}'
    p = subprocess.run([sys.executable, str(Path(__file__)), '--worker'],
                       env={'PYTHONPATH': env_path, 'PATH': '/usr/bin:/bin'},
                       capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        print(f'  {label}: FAILED\n{p.stderr[-800:]}'); return None
    for line in p.stdout.splitlines():
        if line.startswith('@@JSON@@'):
            return json.loads(line[8:])
    print(f'  {label}: no result\n{p.stdout[-400:]}'); return None


def run_src_dynamics():
    """C: src/dynamics.VesselDynamics via config/vessel_config.yaml."""
    code = r'''
import json, sys
import numpy as np, yaml
sys.path.insert(0, "/mnt/newvolume/HJB-PINN1/src")
sys.path.insert(0, "/mnt/newvolume/HJB-PINN1/experiments/full9d_dynamics_foundation_20261103")
from cross_implementation_check import probe_states
from dynamics import VesselDynamics
cfg = yaml.safe_load(open("/mnt/newvolume/HJB-PINN1/config/vessel_config.yaml"))
vd = VesselDynamics(cfg)
NU, TAU = probe_states()
out = []
for (u,v,r),(tu,tr) in zip(NU,TAU):
    nu = np.array([u,v,r]); tau = np.array([tu,0.0,tr])
    acc = None
    for name in ("accel","nu_dot","derivative","rhs"):
        f = getattr(vd, name, None)
        if f is None: continue
        for args in ((nu,tau),(nu,tau[[0,2]])):
            try:
                acc = np.asarray(f(*args), dtype=float); break
            except Exception: continue
        if acc is not None: break
    if acc is None:
        print("@@ERR@@ no usable accel method; has: " + ",".join(d for d in dir(vd) if not d.startswith("_")))
        sys.exit(1)
    out.append([float(x) for x in acc])
print("@@JSON@@" + json.dumps(dict(nu_dot=out,
      consts=dict(M11=float(vd.M[0,0]), M22=float(vd.M[1,1]), M33=float(vd.M[2,2]),
                  M23=float(vd.M[1,2]), M32=float(vd.M[2,1]),
                  DELTA=float(vd.M[1,1]*vd.M[2,2]-vd.M[1,2]*vd.M[2,1])),
      parity=dict(Dy_u_absv=vd.c["Dy_u_absv"], Dn_u_absr=vd.c["Dn_u_absr"]),
      include_coriolis=bool(vd.include_coriolis))))
'''
    p = subprocess.run([sys.executable, '-c', code],
                       env={'PYTHONPATH': VENV, 'PATH': '/usr/bin:/bin'},
                       capture_output=True, text=True, timeout=300)
    for line in p.stdout.splitlines():
        if line.startswith('@@JSON@@'):
            return json.loads(line[8:])
        if line.startswith('@@ERR@@'):
            print('  C: ' + line[8:]); return None
    print(f'  C: FAILED\n{(p.stderr or p.stdout)[-800:]}'); return None


def main():
    impls = {
        'A frozen_nocoriolis_symmetric': str(ROOT/'physics_snapshots/frozen_nocoriolis_symmetric'),
        'B Deep reachability (live)':    str(ROOT/'Deep reachability'),
    }
    res = {}
    for label, root in impls.items():
        print(f'running {label} ...')
        r = run_worker(root, label)
        if r: res[label] = r
    print('running C src/dynamics via vessel_config.yaml ...')
    c = run_src_dynamics()
    if c: res['C src/dynamics + vessel_config'] = c

    print('\n=== constants ===')
    print(f'{"impl":34s} {"M23":>8s} {"M32":>8s} {"DELTA":>10s} {"Dy_u_absv":>10s} {"Dn_u_absr":>10s}')
    for k, v in res.items():
        c_ = v['consts']; p_ = v['parity']
        print(f'{k:34s} {c_["M23"]:8.4f} {c_["M32"]:8.4f} {c_["DELTA"]:10.4f} '
              f'{p_["Dy_u_absv"]:10.4f} {p_["Dn_u_absr"]:10.4f}')
    if 'include_coriolis' in res.get('C src/dynamics + vessel_config', {}):
        print(f'  C include_coriolis = {res["C src/dynamics + vessel_config"]["include_coriolis"]}')

    print('\n=== pairwise max |nu_dot| difference over 200 states x 3 components ===')
    keys = list(res)
    ok = True
    for i in range(len(keys)):
        for j in range(i+1, len(keys)):
            a = np.array(res[keys[i]]['nu_dot']); b = np.array(res[keys[j]]['nu_dot'])
            d = np.abs(a-b).max()
            scale = max(np.abs(a).max(), 1e-12)
            verdict = 'IDENTICAL' if d < 1e-12 else ('agree' if d/scale < 1e-9 else 'DIFFER')
            if verdict == 'DIFFER': ok = False
            print(f'  {keys[i]:34s} vs {keys[j]:34s}  max|d| = {d:.3e}  ({verdict})')
    (HERE/'cross_implementation_check.json').write_text(json.dumps(
        {k: dict(consts=v['consts'], parity=v['parity']) for k, v in res.items()}, indent=2)+'\n')
    print(f'\nMAVSIM is not checkable offline — needs a live derivative probe.')
    print(f'overall: {"PASS" if ok and len(res) == 3 else "see above"}')


if __name__ == '__main__':
    if '--worker' in sys.argv:
        worker()
    else:
        main()
