#!/usr/bin/env python3
"""Identify, archive and summarise one logged MAVSIM DeepReach run.

The scenario is read out of the log (body-frame relative state), never taken
from a label, because a session's loaded config has twice turned out to differ
from what was assumed.
"""
import argparse, csv, json, math, shutil
from pathlib import Path

ALPHA_R = 0.21*1.82*9.80665/math.sqrt(2.0)   # +/- 2.6503 N.m yaw authority

ap = argparse.ArgumentParser()
ap.add_argument('log', type=Path)
ap.add_argument('--out', type=Path, required=True)
ap.add_argument('--mode', required=True, choices=['plain', 'symmetrised'])
ap.add_argument('--code', default='')
ap.add_argument('--model', default='')
ap.add_argument('--label', default='')
a = ap.parse_args()

rows = list(csv.DictReader(a.log.open(newline='')))
pol = [r for r in rows if r['phase'] == 'policy']
if not pol:
    raise SystemExit('No policy-phase samples in this log -- the run did not engage.')

f = pol[0]
sep0 = float(f['separation_m'])
bearing = math.degrees(math.atan2(float(f['Y']), float(f['X'])))
heading = math.degrees(float(f['psi_rel']))
scen = f"d{sep0:.1f}_b{bearing:+.0f}_h{heading:+.0f}"

tow = n = 0
signs, taus, seps = [], [], []
table = []
for r in pol:
    pyaw = float(r['p_yaw_rad'])
    los = math.atan2(float(r['e_y_m'])-float(r['p_y_m']), float(r['e_x_m'])-float(r['p_x_m']))
    err = math.atan2(math.sin(los-pyaw), math.cos(los-pyaw))
    tau = float(r['raw_p_tau_r_Nm'])
    taus.append(tau); seps.append(float(r['separation_m']))
    signs.append(1 if tau > 0 else -1 if tau < 0 else 0)
    ok = ''
    if abs(err) > 0.03:
        n += 1; good = tau*err > 0; tow += good; ok = 'YES' if good else 'no'
    table.append((float(r['policy_elapsed_s']), float(r['separation_m']), math.degrees(pyaw),
                  math.degrees(los), math.degrees(err), tau, ok, float(r['V']),
                  int(r['in_domain'])))

switches = sum(1 for x, y in zip(signs, signs[1:]) if x and y and x != y)
sat = sum(1 for t in taus if abs(t) > 0.95*ALPHA_R)
meta = dict(
    label=a.label, mode=a.mode, symmetrise=int(a.mode == 'symmetrised'),
    controller_code=a.code, model=a.model, source_log=str(a.log),
    scenario_id=scen,
    scenario=dict(separation_m=sep0, bearing_deg=round(bearing, 3),
                  relative_heading_deg=round(heading, 3),
                  pursuer=[float(f['p_x_m']), float(f['p_y_m']), math.degrees(float(f['p_yaw_rad']))],
                  evader=[float(f['e_x_m']), float(f['e_y_m']), math.degrees(float(f['e_yaw_rad']))]),
    policy_samples=len(pol),
    effective_rate_hz=round(len(pol)/max(1e-9, float(pol[-1]['policy_elapsed_s'])-float(pol[0]['policy_elapsed_s'])), 3),
    initial_separation_m=sep0, min_separation_m=min(seps), final_separation_m=seps[-1],
    captured=bool(min(seps) <= 1.0),
    initial_value=float(pol[0]['V']), final_value=float(pol[-1]['V']),
    value_vs_actual_margin_error_m=round(float(pol[0]['V']) - (min(seps)-1.0), 4),
    toward_los_fraction=(round(tow/n, 4) if n else None), toward_los_samples=n,
    yaw_sign_switches=switches, sum_raw_tau_r_Nm=round(sum(taus), 4),
    mean_raw_tau_r_Nm=round(sum(taus)/len(taus), 4),
    near_saturated_yaw_samples=sat, yaw_authority_Nm=round(ALPHA_R, 4),
    domain_exit_samples=sum(1 for r in pol if int(r['in_domain']) == 0),
    plant='NOT recorded in the controller log; confirm which .mavsim config was loaded',
)
a.out.mkdir(parents=True, exist_ok=True)
shutil.copy2(a.log, a.out/'raw_controller_log.csv')
(a.out/'run_meta.json').write_text(json.dumps(meta, indent=2)+'\n')

print(f"\nscenario detected: {scen}  (separation {sep0:.2f} m, bearing {bearing:+.1f} deg, "
      f"relative heading {heading:+.1f} deg)")
print(f"mode: {a.mode}   policy samples: {len(pol)}   effective rate: {meta['effective_rate_hz']:.2f} Hz\n")
print(f"{'t':>5s} {'sep':>6s} {'p_yaw':>8s} {'LOS':>7s} {'err':>7s} {'raw_tau_r':>10s} {'toward':>7s} {'V':>7s} {'dom':>4s}")
for t, s, py, lo, er, ta, ok, v, dm in table:
    print(f"{t:5.1f} {s:6.3f} {py:8.2f} {lo:7.2f} {er:7.2f} {ta:10.4f} {ok:>7s} {v:7.3f} {dm:4d}")
print(f"\ncaptured={meta['captured']}  min sep {meta['min_separation_m']:.3f} m"
      f"  toward-LOS {meta['toward_los_fraction']}  switches {switches}"
      f"  sum tau_r {meta['sum_raw_tau_r_Nm']:+.4f} N.m  near-saturated {sat}/{len(taus)}")
print(f"value predicted margin {meta['initial_value']:.3f} m vs actual {min(seps)-1.0:.3f} m"
      f"  -> error {meta['value_vs_actual_margin_error_m']:+.3f} m")
print(f"\nstored: {a.out}")
