#!/usr/bin/env python3
"""Compare plain vs symmetrised MAVSIM runs, and mirror pairs across runs.

Reads the directories written by run_symmetry_comparison.sh.  With both halves
of a mirror pair present (C90P/C90M or OB60P/OB60M) it also reports the
mirrored-trajectory disagreement -- which is only expected to vanish on the
matched_symmetric plant, since the shipped config is not reflection symmetric.
"""
import csv, json, math, sys
from pathlib import Path

ALPHA_R = 0.21*1.82*9.80665/math.sqrt(2.0)

def load(d):
    p = d/'raw_controller_log.csv'
    rows = []
    with p.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['phase'] not in ('policy', 'extension'):
                continue
            rows.append(r)
    return rows

def summarise(rows):
    if not rows:
        return None
    raw = [float(r['raw_p_tau_r_Nm']) for r in rows]
    sep = [float(r['separation_m']) for r in rows]
    sgn = [(1 if x > 0 else -1 if x < 0 else 0) for x in raw]
    switches = sum(1 for a, b in zip(sgn, sgn[1:]) if a and b and a != b)
    # does the pursuer's commanded yaw point toward the instantaneous LOS?
    toward = []
    for r in rows:
        los = math.atan2(float(r['e_y_m'])-float(r['p_y_m']), float(r['e_x_m'])-float(r['p_x_m']))
        err = math.atan2(math.sin(los-float(r['p_yaw_rad'])), math.cos(los-float(r['p_yaw_rad'])))
        if abs(err) > 0.03:
            toward.append(float(r['raw_p_tau_r_Nm'])*err > 0)
    return dict(samples=len(rows), min_separation_m=min(sep), final_separation_m=sep[-1],
                captured=bool(min(sep) <= 1.0),
                mean_p_tau_r_Nm=sum(raw)/len(raw),
                sum_p_tau_r_Nm=sum(raw),
                frac_p_tau_r_positive=sum(x > 0 for x in raw)/len(raw),
                yaw_sign_switches=switches,
                toward_los_fraction=(sum(toward)/len(toward) if toward else None),
                in_domain_fraction=sum(int(r['in_domain']) for r in rows)/len(rows))

def mirror_error(a, b):
    """Mirrored-trajectory disagreement between a P run and its M counterpart."""
    n = min(len(a), len(b))
    if n == 0: return None
    dsep = max(abs(float(a[i]['separation_m'])-float(b[i]['separation_m'])) for i in range(n))
    dtau = max(abs(float(a[i]['raw_p_tau_r_Nm'])+float(b[i]['raw_p_tau_r_Nm'])) for i in range(n))
    dy   = max(abs(float(a[i]['p_y_m'])+float(b[i]['p_y_m'])) for i in range(n))
    return dict(compared_samples=n, max_separation_diff_m=dsep,
                max_mirrored_yaw_sum_Nm=dtau,
                max_mirrored_yaw_sum_pct_of_range=100*dtau/(2*ALPHA_R),
                max_pursuer_y_sum_m=dy)

base = Path(sys.argv[1])
out = {}
for mode in ('plain', 'symmetrised'):
    d = base/mode
    if d.is_dir():
        out[mode] = summarise(load(d))
print(f'\n=== {base.name} ===')
hdr = f'{"metric":32s}' + ''.join(f'{m:>16s}' for m in out)
print(hdr); print('-'*len(hdr))
keys = ['min_separation_m','final_separation_m','captured','sum_p_tau_r_Nm','mean_p_tau_r_Nm',
        'frac_p_tau_r_positive','yaw_sign_switches','toward_los_fraction','in_domain_fraction']
for k in keys:
    line = f'{k:32s}'
    for m in out:
        v = out[m][k] if out[m] else None
        line += f'{"n/a":>16s}' if v is None else (f'{v!s:>16s}' if isinstance(v, bool) else f'{v:>16.4f}')
    print(line)

# mirror pair, if the counterpart run exists alongside
cfg = base.name.rsplit('_', 2)[0]
pair = None
if cfg.endswith('P'): pair = cfg[:-1]+'M'
elif cfg.endswith('M'): pair = cfg[:-1]+'P'
mirrors = {}
if pair:
    cands = sorted(base.parent.glob(pair+'_*'))
    if cands:
        other = cands[-1]
        for mode in out:
            if (other/mode).is_dir():
                mirrors[mode] = mirror_error(load(base/mode), load(other/mode))
        print(f'\nmirror pair vs {other.name}:')
        for mode, m in mirrors.items():
            if m:
                print(f'  {mode:12s} max |tau_r(P)+tau_r(M)| = {m["max_mirrored_yaw_sum_Nm"]:.4e} N.m '
                      f'({m["max_mirrored_yaw_sum_pct_of_range"]:.2f}% of range), '
                      f'max |sep diff| = {m["max_separation_diff_m"]:.4e} m')
    else:
        print(f'\nmirror pair {pair} not yet run -- run it to complete the comparison.')
(base/'comparison.json').write_text(json.dumps(dict(runs=out, mirror=mirrors), indent=2)+'\n')
print(f'\nwrote {base/"comparison.json"}')
