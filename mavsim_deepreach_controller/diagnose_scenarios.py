#!/usr/bin/env python3
"""Diagnose every stored MAVSIM run: group by scenario, pair plain vs
symmetrised, and pair mirrored scenarios.

Everything is recomputed from raw_controller_log.csv, so stored runs are
readable whatever metadata they carry.  Scenario identity comes from the log.

  python3 diagnose_scenarios.py [root]     default root: journal_results/
"""
import csv, json, math, sys
from pathlib import Path

ALPHA_R = 0.21*1.82*9.80665/math.sqrt(2.0)
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else
            Path(__file__).resolve().parent/'journal_results')

def analyse(log, meta):
    pol = [r for r in csv.DictReader(log.open(newline='')) if r['phase'] == 'policy']
    if not pol: return None
    f = pol[0]
    sep0 = float(f['separation_m'])
    bearing = math.degrees(math.atan2(float(f['Y']), float(f['X'])))
    heading = math.degrees(float(f['psi_rel']))
    taus, seps, signs = [], [], []
    tow = n = 0
    first_wrong = None
    for r in pol:
        pyaw = float(r['p_yaw_rad'])
        los = math.atan2(float(r['e_y_m'])-float(r['p_y_m']), float(r['e_x_m'])-float(r['p_x_m']))
        err = math.atan2(math.sin(los-pyaw), math.cos(los-pyaw))
        tau = float(r['raw_p_tau_r_Nm'])
        taus.append(tau); seps.append(float(r['separation_m']))
        signs.append(1 if tau > 0 else -1 if tau < 0 else 0)
        if abs(err) > 0.03:
            n += 1
            if tau*err > 0: tow += 1
            elif first_wrong is None: first_wrong = float(r['policy_elapsed_s'])
    mode = meta.get('mode') or ('symmetrised' if meta.get('symmetrise') else 'plain')
    return dict(
        dir=str(log.parent.relative_to(ROOT)), mode=mode,
        model=meta.get('model', '?'), label=meta.get('label', ''),
        scenario=f"d{sep0:.1f}_b{bearing:+.0f}_h{heading:+.0f}",
        samples=len(pol),
        rate_hz=len(pol)/max(1e-9, float(pol[-1]['policy_elapsed_s'])-float(pol[0]['policy_elapsed_s'])),
        sep0=sep0, min_sep=min(seps), final_sep=seps[-1], captured=min(seps) <= 1.0,
        closed=sep0-min(seps),
        toward=(tow/n if n else None), switches=sum(1 for a, b in zip(signs, signs[1:]) if a and b and a != b),
        sum_tau=sum(taus), near_sat=sum(1 for t in taus if abs(t) > 0.95*ALPHA_R),
        first_wrong_turn_s=first_wrong,
        V0=float(pol[0]['V']), value_err=float(pol[0]['V'])-(min(seps)-1.0),
        exits=sum(1 for r in pol if int(r['in_domain']) == 0))

runs = []
for log in sorted(ROOT.rglob('raw_controller_log.csv')):
    mp = log.parent/'run_meta.json'
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    r = analyse(log, meta)
    if r: runs.append(r)

if not runs:
    raise SystemExit(f'no runs with a policy phase found under {ROOT}')

print(f'{len(runs)} run(s) under {ROOT}\n')
h = (f'{"scenario":>18s} {"mode":>12s} {"n":>3s} {"Hz":>5s} {"min_sep":>8s} {"closed":>7s} '
     f'{"cap":>4s} {"toward":>7s} {"sw":>3s} {"sum_tau":>9s} {"sat":>4s} {"wrong@":>7s} {"Verr":>7s}')
print(h); print('-'*len(h))
for r in sorted(runs, key=lambda x: (x['scenario'], x['mode'])):
    tw = f"{r['toward']:.3f}" if r['toward'] is not None else 'n/a'
    fw = f"{r['first_wrong_turn_s']:.1f}" if r['first_wrong_turn_s'] is not None else '-'
    print(f"{r['scenario']:>18s} {r['mode']:>12s} {r['samples']:3d} {r['rate_hz']:5.2f} "
          f"{r['min_sep']:8.3f} {r['closed']:7.3f} {str(r['captured']):>4s} {tw:>7s} "
          f"{r['switches']:3d} {r['sum_tau']:+9.3f} {r['near_sat']:4d} {fw:>7s} {r['value_err']:+7.3f}")

print('\nlegend: closed = initial minus minimum separation [m]; toward = fraction of samples whose')
print('        yaw moment points toward the LOS (DIAGNOSTIC ONLY, not game-optimal ground truth);')
print('        sw = yaw sign reversals; sat = samples above 95% of the 2.650 N.m yaw authority;')
print('        wrong@ = first time the yaw opposed the LOS error; Verr = initial predicted margin')
print('        minus achieved margin (positive = the value was conservative / false-safe).')

by = {}
for r in runs: by.setdefault(r['scenario'], {}).setdefault(r['mode'], []).append(r)

ab = {k: v for k, v in by.items() if len(v) > 1}
print(f'\n=== plain vs symmetrised, same scenario ({len(ab)} available) ===')
if not ab:
    print('  none yet -- a valid A/B needs the SAME scenario run in both modes.')
for s, modes in ab.items():
    print(f'  {s}:')
    for m, rs in modes.items():
        r = rs[-1]
        print(f'    {m:12s} min_sep {r["min_sep"]:6.3f}  toward {r["toward"]}  '
              f'switches {r["switches"]}  sum_tau {r["sum_tau"]:+.3f}  wrong@ {r["first_wrong_turn_s"]}')

def mirror_id(s):
    d, b, h = s.split('_')
    return f"{d}_b{-int(b[1:]):+d}_h{-int(h[1:]):+d}"
pairs = {tuple(sorted((s, mirror_id(s)))) for s in by if mirror_id(s) in by and mirror_id(s) != s}
print(f'\n=== mirror pairs ({len(pairs)} available) ===')
if not pairs:
    print('  none yet -- run a scenario and its mirror (negate bearing AND relative heading).')
for s1, s2 in pairs:
    for m in set(by[s1]) & set(by[s2]):
        a, b = by[s1][m][-1], by[s2][m][-1]
        print(f'  {m:12s} {s1} vs {s2}:  min_sep {a["min_sep"]:.3f} vs {b["min_sep"]:.3f} '
              f'(diff {abs(a["min_sep"]-b["min_sep"]):.4f} m)   sum_tau {a["sum_tau"]:+.3f} vs '
              f'{b["sum_tau"]:+.3f} (sum {a["sum_tau"]+b["sum_tau"]:+.4f}, should be ~0 on a '
              f'symmetric plant with a symmetrised policy)')
out = ROOT/'DIAGNOSIS.json'
out.write_text(json.dumps(runs, indent=2)+'\n')
print(f'\nwrote {out}')
