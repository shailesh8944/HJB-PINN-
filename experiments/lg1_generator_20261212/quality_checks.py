#!/usr/bin/env python3
"""LG1 label-quality checks G6, G8, G9, G10 (criteria fixed in mpc_labels_21d.tex section 12 before running).

Official checks run at rung 0 (h = 0.5 s), the rung the generator would produce first. The same three checks are
repeated at h = 2.0 s as INFORMATION ONLY, to show what later rungs face (no pass/fail there).
Starts: sampler_contained (70% inside-triangle + 30% SD1), seed 20261215; paths that leave the box are excluded.
Base settings: n = 100 candidates, 10 iterations, 0.1 s knots (owner O1).

G6  convergence: n = 200 and 20 iterations vs base, same starts     pass: median |change| in y^P and in y^E <= 0.05 m
G8  symmetry: labels of a start vs its 11 images (3! pursuer relabellings x port/starboard mirror)
                                                                      pass: median |dy| <= 0.05 m (both sides pooled)
G9  seeds: three generator seeds on the same starts                   pass: median per-start sd <= 0.05 m (pooled)
G10 triangle sweep (information): y^P, y^E on the 30 held-out DR3 triangle scenarios at h = 3.0 s;
    side at which each crosses 0 per heading, compared with the 4.73 m point-mass estimate.
Usage: python quality_checks.py
"""
import json, time, importlib.util, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
def _load(name):
    sp = importlib.util.spec_from_file_location(name, HERE / f'{name}.py'); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
SC = _load('sampler_contained'); G = _load('generator'); T = G.T
res = {}; t0 = time.time()
def record(cid, passed, value, note):
    res[cid] = dict(passed=None if passed is None else bool(passed), value=value, note=note)
    print(f"{cid:8s} {'INFO' if passed is None else ('PASS' if passed else 'FAIL')}  {value}  {note}  [{time.time()-t0:.0f} s]",
          flush=True)

def labels(z, h, seed, n=100, iters=10):
    o = G.generate(z, h, np.random.default_rng(seed), n=n, iters=iters)
    ok = o['validE'] & o['validP'] & np.isfinite(o['yE']) & np.isfinite(o['yP'])
    return o['yE'], o['yP'], ok

def images(z):
    """11 images of each start: pursuer relabellings x mirror, built in the world frame, back to P1's frame."""
    S = G.z_to_world(z); out = []
    for perm in itertools.permutations(range(3)):
        for mirror in (False, True):
            if perm == (0, 1, 2) and not mirror: continue
            Si = S.copy(); Si[:, :3] = S[:, list(perm)]
            if mirror:
                Si[..., 1] *= -1; Si[..., 2] *= -1; Si[..., 4] *= -1; Si[..., 5] *= -1
            out.append(G.world_to_z(Si))
    return out

def suite(h, nstart, official):
    tag = '' if official else f'@{h:g}s'
    z, tags = SC.sample_states(nstart, np.random.default_rng(20261215))
    yE, yP, ok = labels(z, h, 1)
    # G6
    yE2, yP2, ok2 = labels(z, h, 1, n=200, iters=20); m = ok & ok2
    cE, cP = np.median(np.abs(yE2 - yE)[m]), np.median(np.abs(yP2 - yP)[m])
    record('G6' + tag, (cE <= .05 and cP <= .05) if official else None,
           f'median change y^E {cE:.4f} m, y^P {cP:.4f} m',
           f'{int(m.sum())} starts; doubled search moved y^E up at {int((yE2 > yE + 1e-9)[m].sum())}, '
           f'y^P down at {int((yP2 < yP - 1e-9)[m].sum())}; max change E {np.abs(yE2-yE)[m].max():.3f}, P {np.abs(yP2-yP)[m].max():.3f}')
    # G9
    runs = [(yE, yP, ok)] + [labels(z, h, s) for s in (2, 3)]
    m = runs[0][2] & runs[1][2] & runs[2][2]
    sdE = np.std(np.stack([r[0] for r in runs]), 0)[m]; sdP = np.std(np.stack([r[1] for r in runs]), 0)[m]
    sd = np.concatenate([sdE, sdP])
    record('G9' + tag, (np.median(sd) <= .05) if official else None, f'median sd {np.median(sd):.4f} m',
           f'{int(m.sum())} starts x 2 sides; median sd E {np.median(sdE):.4f}, P {np.median(sdP):.4f}; '
           f'95th pct {np.quantile(sd, .95):.3f} m')
    # G8
    k8 = min(nstart, 24); zi = images(z[:k8]); d = []
    for zz in zi:
        a, b, oi = labels(zz, h, 1); mm = ok[:k8] & oi
        d += [np.abs(a - yE[:k8])[mm], np.abs(b - yP[:k8])[mm]]
    d = np.concatenate(d)
    record('G8' + tag, (np.median(d) <= .05) if official else None, f'median |dy| {np.median(d):.4f} m',
           f'{k8} starts x 11 images x 2 sides ({len(d)} pairs); 95th pct {np.quantile(d, .95):.3f} m, max {d.max():.3f} m')
    return dict(yE=yE.tolist(), yP=yP.tolist(), ok=ok.tolist(), tags=tags.tolist())

res['rung0'] = suite(0.5, 64, True)
res['info_2s'] = suite(2.0, 32, False)

# G10 triangle sweep at 3 s
scen = json.loads((G.EXP / 'encirclement_game_20261208' / 'start_scenarios.json').read_text())['scenarios']
Z30 = np.array([s['z'] for s in scen]); meta = [(s['side_m'], s['evader_heading_deg']) for s in scen]
yE, yP, ok = labels(Z30, 3.0, 1)
rows = []
for hd in (0, 15, 30, 45, 60):
    idx = [i for i, m in enumerate(meta) if m[1] == hd]
    line = []
    for i in idx: line.append(f"{meta[i][0]}m:[{yP[i]:+.2f},{yE[i]:+.2f}]")
    def cross_side(y):
        s = [meta[i][0] for i in idx]; v = [y[i] for i in idx]
        for a in range(len(s) - 1):
            if v[a] <= 0 < v[a + 1]: return s[a] + (s[a + 1] - s[a])*(-v[a])/(v[a + 1] - v[a])
        return None
    cP, cE = cross_side(yP), cross_side(yE)
    rows.append(dict(heading=hd, cross_yP=cP, cross_yE=cE))
    print(f"   G10 heading {hd:2d}: " + ' '.join(line) + f"  | y^E crosses 0 at {cE if cE is None else round(cE, 2)} m, "
          f"y^P at {cP if cP is None else round(cP, 2)} m", flush=True)
record('G10', None, 'see table', 'h = 3.0 s, [y^P, y^E] per side and heading; point-mass estimate 4.73 m; '
       f'paths that left the box: {int((~ok).sum())}')
res['G10'] = dict(yE=yE.tolist(), yP=yP.tolist(), meta=meta, crossings=rows)
res['seconds'] = time.time() - t0
(HERE / 'quality_checks_results.json').write_text(json.dumps(res, indent=1))
print(f'done in {res["seconds"]:.0f} s')
