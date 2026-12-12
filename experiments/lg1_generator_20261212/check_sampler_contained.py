#!/usr/bin/env python3
"""Checks for sampler_contained.py (criteria fixed here before the first run), then the rung-0 trial again.

C1  every T start has g_PP <= 0, g_esc <= 0 (E inside), l > 0, and fits the box in every pursuer's frame   all
C2  share of mixed starts already decided at t = 0 (g_0 > 0)                                               <= 0.35
C3  T coverage: edge band (depth < 0.5 m) >= 25%; near capture (0 < l < 0.5 m) >= 10%;
    min side < 3 m >= 10% and max side > 8 m >= 10%                                                       all four
C4  pursuer exchangeability in T: share of starts whose nearest pursuer is P_i, each in [0.28, 0.39]
C5  held out: no start within 1e-3 (21D Euclidean) of any of the 30 DR3 triangle scenarios                 0 starts
C6  reflection balance in T: share of counter-clockwise triangles in [0.45, 0.55]
Trial (information): rung 0 (h = 0.5 s) on 64 mixed starts with the LG1 generator: decided-at-start share,
rows per start, G3, G4, G7 - compared with the SD1-only trial (52/64 decided, 518 + 345 rows).
Usage: python check_sampler_contained.py
"""
import json, time, importlib.util
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
def _load(name):
    sp = importlib.util.spec_from_file_location(name, HERE / f'{name}.py'); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
SC = _load('sampler_contained'); G = _load('generator'); T = G.T
res = {}
def record(cid, passed, value, note):
    res[cid] = dict(passed=None if passed is None else bool(passed), value=value, note=note)
    print(f"{cid:5s} {'INFO' if passed is None else ('PASS' if passed else 'FAIL')}  {value}  {note}", flush=True)

rng = np.random.default_rng(20261214)
n = 20000
z, tags = SC.sample_states(n, rng)
S = G.z_to_world(z); ell, gpp, ge, spc = T.game_terms(S); g = np.maximum(gpp, ge)
isT = np.char.startswith(tags.astype(str), 'T_')
P = S[:, :3, :2]; E = S[:, 3, :2]

# C1 (box in every pursuer's frame: recompute with SD1 fits from the world scene)
W = np.concatenate([P, E[:, None]], 1); psi = S[:, :, 2]
fit = SC.SM.fits(W, psi, 3, SC.SM.POS_BOX)
bad1 = int((isT & ~((gpp <= 0) & (ge <= 0) & (ell > 0) & fit)).sum())
record('C1', bad1 == 0, f'{bad1} bad', f'{int(isT.sum())} T starts checked (g_PP<=0, inside, l>0, box in all frames)')
dec = float((g > 0).mean())
record('C2', dec <= 0.35, f'{dec:.3f}', f'share decided at t=0 (g_0>0) in the mixed set; SD1 part alone: {float((g[~isT] > 0).mean()):.3f}')
depth = -ge[isT]
sides = np.stack([np.linalg.norm(P[:, i] - P[:, j], axis=-1) for i, j in ((0, 1), (0, 2), (1, 2))], 1)[isT]
c3 = dict(edge=float((depth < .5).mean()), near_capture=float(((ell[isT] > 0) & (ell[isT] < .5)).mean()),
          small=float((sides.min(1) < 3).mean()), large=float((sides.max(1) > 8).mean()))
record('C3', c3['edge'] >= .25 and c3['near_capture'] >= .10 and c3['small'] >= .10 and c3['large'] >= .10,
       json.dumps({k: round(v, 3) for k, v in c3.items()}), 'edge band, near capture, min side < 3 m, max side > 8 m')
near = np.linalg.norm(P - E[:, None], axis=-1).argmin(1)[isT]
sh = [float((near == i).mean()) for i in range(3)]
record('C4', all(.28 <= x <= .39 for x in sh), str([round(x, 3) for x in sh]), 'share nearest pursuer = P1, P2, P3 (T)')
scen = json.loads((G.EXP / 'encirclement_game_20261208' / 'start_scenarios.json').read_text())['scenarios']
Z30 = np.array([s['z'] for s in scen])
dmin = np.min(np.linalg.norm(z[:, None] - Z30[None], axis=-1), 1)
record('C5', int((dmin < 1e-3).sum()) == 0, f'{int((dmin < 1e-3).sum())} starts', f'closest start to a held-out scenario: {dmin.min():.3f}')
ccw = float((np.sign(SC._cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])) > 0)[isT].mean())
record('C6', .45 <= ccw <= .55, f'{ccw:.3f}', 'share of counter-clockwise triangles (T)')
res['mode_shares'] = {m: int((tags == m).sum()) for m in np.unique(tags)}

# trial
zt, tt = SC.sample_states(64, np.random.default_rng(20261213))
St = G.z_to_world(zt); gt = np.maximum(*T.game_terms(St)[1:3])
t0 = time.time(); out = G.generate(zt, 0.5, np.random.default_rng(1), n=100, iters=10); cost = time.time() - t0
vE = G.row_validity(out['rowsE'], .5); vP = G.row_validity(out['rowsP'], .5)
badrows = sum(v[k] for v in (vE, vP) for k in ('bad_lower', 'bad_upper', 'bad_time', 'out_of_box'))
okb = out['validE'] & out['validP'] & np.isfinite(out['yE']) & np.isfinite(out['yP'])
gap = (out['yE'] - out['yP'])[okb]; cross = (out['yP'] > out['yE'] + .05)[okb]
record('trial', None, f'decided at t=0: {int((gt > 0).sum())}/64 (was 52/64)',
       f"rows E {vE['n']} P {vP['n']} (was 518 + 345); G3 drift {out['replay_drift']:.1e}; G4 bad rows {badrows}; "
       f"G7 crossing share {cross.mean():.3f}, median gap {np.median(gap):.3f} m, max {gap.max():.3f} m; "
       f"{cost/64:.2f} s per start")
res['trial'] = dict(yE=out['yE'].tolist(), yP=out['yP'].tolist(), tags=tt.tolist(), decided=(gt > 0).tolist())
(HERE / 'sampler_contained_results.json').write_text(json.dumps(res, indent=1))
