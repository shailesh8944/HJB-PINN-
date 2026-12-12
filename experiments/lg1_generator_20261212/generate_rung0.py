#!/usr/bin/env python3
"""Generate the full rung-0 21D label dataset (no training).

Settings: h = 0.5 s, 768 starts from sampler_contained (70% inside-triangle + 30% SD1), seed 20261216; both sides
(y^E vs frozen SE team, y^P vs the stronger of GAP / ST); n = 100, 10 iterations, 0.1 s knots (owner O1).
Validated on write: G3 replay drift <= 2e-5, G4 row validity on every row; G7 bracket reported.
Output: datasets/rung0_h0.5/{rows.npz, manifest.json}. Usage: python generate_rung0.py
"""
import hashlib, json, time, importlib.util
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
def _load(name):
    sp = importlib.util.spec_from_file_location(name, HERE / f'{name}.py'); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
SC = _load('sampler_contained'); G = _load('generator'); T = G.T
H, NSTART, SEED_START, SEED_SEARCH = 0.5, 768, 20261216, 1
OUT = HERE / 'datasets' / 'rung0_h0.5'; OUT.mkdir(parents=True, exist_ok=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

t0 = time.time()
z, tags = SC.sample_states(NSTART, np.random.default_rng(SEED_START))
g0 = np.maximum(*T.game_terms(G.z_to_world(z))[1:3])
chunks = []
for a in range(0, NSTART, 128):                                   # chunks keep memory small; seeds derived per chunk
    o = G.generate(z[a:a+128], H, np.random.default_rng([SEED_SEARCH, a]), n=100, iters=10)
    chunks.append((a, o)); print(f'starts {a}-{a+len(o["yE"])-1}: drift {o["replay_drift"]:.1e}  [{time.time()-t0:.0f} s]', flush=True)

def merge(side):
    keys = ('z', 'tau', 'y', 'w', 'start', 'k')
    out = {k: [] for k in keys}
    for a, o in chunks:
        r = o[f'rows{side}']
        for k in keys: out[k].append(r[k] + (a if k == 'start' else 0))
    return {k: np.concatenate(v) for k, v in out.items()}
rE, rP = merge('E'), merge('P')
yE = np.concatenate([o['yE'] for _, o in chunks]); yP = np.concatenate([o['yP'] for _, o in chunks])
vE = np.concatenate([o['validE'] for _, o in chunks]); vP = np.concatenate([o['validP'] for _, o in chunks])
ev = np.concatenate([o['ev_used'] for _, o in chunks]); drift = max(o['replay_drift'] for _, o in chunks)
valE, valP = G.row_validity(rE, H), G.row_validity(rP, H)
bad = sum(v[k] for v in (valE, valP) for k in ('bad_lower', 'bad_upper', 'bad_time', 'out_of_box'))
okb = vE & vP & np.isfinite(yE) & np.isfinite(yP)
gap = (yE - yP)[okb]; cross = (yP > yE + .05)[okb]
assert drift <= 2e-5, f'G3 failed: {drift}'
assert bad == 0, f'G4 failed: {valE} {valP}'
np.savez_compressed(OUT / 'rows.npz', **{f'{s}_{k}': r[k] for s, r in (('E', rE), ('P', rP)) for k in r},
                    start_z=z, start_tags=tags.astype(str), yE=yE, yP=yP, validE=vE, validP=vP, ev_used=ev.astype(str))
manifest = dict(
    created='2026-12-12', rung=0, horizon_s=H, n_starts=NSTART, seed_starts=SEED_START, seed_search=SEED_SEARCH,
    search=dict(n=100, iters=10, knot_s=0.1, sigmas=[0.7, 0.4, 0.2]),
    opponents=dict(team='SE (frozen rule)', evader='stronger of GAP / ST per start (frozen rules)'),
    sampler='sampler_contained: 70% inside-triangle T + 30% SD1',
    rows=dict(E=int(len(rE['y'])), P=int(len(rP['y']))),
    starts_decided_at_t0=int((g0 > 0).sum()), starts_left_box=dict(E=int((~vE).sum()), P=int((~vP).sum())),
    checks=dict(G3_replay_drift=float(drift), G4=dict(E=valE, P=valP),
                G7=dict(crossing_share=float(cross.mean()), median_gap=float(np.median(gap)), max_gap=float(gap.max()),
                        n=int(okb.sum()))),
    evader_used_for_yP=dict(GAP=int((ev == 'GAP').sum()), ST=int((ev == 'ST').sum())),
    layout='DR2 21D, P1 frame: [q_E, q_2, q_3, th_E, th_2, th_3, nu_1, nu_2, nu_3, nu_E]; tau = time to go (s), '
           'network time t = -tau; y = label (m, <= 0 team win); w = 1/rows per path',
    sources={p: sha(HERE / p) for p in ('generator.py', 'sampler_contained.py', 'generate_rung0.py')} |
            {'tournament.py': sha(G.EXP / 'heuristic_tournament_20261212' / 'tournament.py'),
             'sd1_sampler.py': sha(G.EXP / 'multi_pursuer_sampling_20261208' / 'sampler.py'),
             'dr2_verify_derivation.py': sha(G.EXP / 'four_vessel_derivation_20261208' / 'verify_derivation.py')},
    seconds=time.time() - t0,
    note='Labels are best responses to frozen RULE opponents: valid y^P <= V <= y^E only up to search error. '
         'Not certified values. No training performed.')
(OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1))
print(json.dumps({k: manifest[k] for k in ('rows', 'starts_decided_at_t0', 'starts_left_box', 'checks',
                                           'evader_used_for_yP', 'seconds')}, indent=1))
