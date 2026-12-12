#!/usr/bin/env python3
"""Summarize speed, stopping, yaw-rate and turning-radius calibration data."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load(path):
    rows=[]
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            for k in ('sim_time_s','elapsed_s','phase_elapsed_s','x_m','y_m','yaw_rad',
                      'u_mps','v_mps','r_radps','port_rpm','starboard_rpm'):
                r[k]=float(r[k])
            rows.append(r)
    return rows


def tail_mean(values, fraction=.3):
    n=max(1,int(len(values)*fraction)); return statistics.fmean(values[-n:])


def metrics(rows):
    result={'source_rows':len(rows),'vessels':{}}
    for vessel in sorted({r['vessel'] for r in rows}):
        rr=[r for r in rows if r['vessel']==vessel]
        groups=defaultdict(list)
        for r in rr: groups[r['phase']].append(r)
        phases={}
        for phase,g in groups.items():
            speed=[math.hypot(r['u_mps'],r['v_mps']) for r in g]
            yaw=[r['r_radps'] for r in g]
            u=[r['u_mps'] for r in g]
            mean_u=tail_mean(u); mean_r=tail_mean(yaw)
            phases[phase]={
              'samples':len(g),'duration_s':g[-1]['phase_elapsed_s']-g[0]['phase_elapsed_s'],
              'terminal_mean_speed_mps':tail_mean(speed),
              'terminal_mean_surge_mps':mean_u,
              'terminal_mean_yaw_rate_radps':mean_r,
              'terminal_turn_radius_m':abs(mean_u/mean_r) if abs(mean_r)>1e-4 else None,
              'maximum_speed_mps':max(speed),'maximum_abs_yaw_rate_radps':max(abs(x) for x in yaw),
              'path_length_m':sum(math.hypot(b['x_m']-a['x_m'],b['y_m']-a['y_m']) for a,b in zip(g,g[1:])),
            }
        # Each coast phase follows the active phase with the same numeric suffix.
        stops={}
        for phase,g in groups.items():
            if not phase.startswith('coast') and phase!='final_coast': continue
            initial=math.hypot(g[0]['u_mps'],g[0]['v_mps']); threshold=max(.02,.1*initial)
            reached=next((r for r in g if math.hypot(r['u_mps'],r['v_mps'])<=threshold),None)
            if reached:
                stops[phase]={'initial_speed_mps':initial,'threshold_mps':threshold,
                  'stopping_time_s':reached['phase_elapsed_s']-g[0]['phase_elapsed_s'],
                  'stopping_distance_m':math.hypot(reached['x_m']-g[0]['x_m'],reached['y_m']-g[0]['y_m'])}
            else:
                stops[phase]={'initial_speed_mps':initial,'threshold_mps':threshold,
                  'stopping_time_s':None,'stopping_distance_m':None}
        result['vessels'][vessel]={'phases':phases,'stopping_tests':stops}
    return result


def figures(rows,out):
    colors={'sookshma_01':'tab:blue','sookshma_02':'tab:orange'}
    fig,ax=plt.subplots(figsize=(10,8))
    for vessel in sorted({r['vessel'] for r in rows}):
        g=[r for r in rows if r['vessel']==vessel]
        ax.plot([r['x_m'] for r in g],[r['y_m'] for r in g],label=vessel,color=colors.get(vessel))
        ax.scatter(g[0]['x_m'],g[0]['y_m'],marker='o',color=colors.get(vessel))
    ax.axis('equal'); ax.grid(True,alpha=.3); ax.legend(); ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_title('Open-loop calibration trajectories')
    fig.tight_layout(); fig.savefig(out/'calibration_trajectories.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(13,10),sharex=True)
    for vessel in sorted({r['vessel'] for r in rows}):
        g=[r for r in rows if r['vessel']==vessel]; c=colors.get(vessel)
        t=[r['elapsed_s'] for r in g]
        axes[0].plot(t,[math.hypot(r['u_mps'],r['v_mps']) for r in g],label=vessel,color=c)
        axes[1].plot(t,[r['r_radps'] for r in g],label=vessel,color=c)
        axes[2].plot(t,[r['port_rpm'] for r in g],label=f'{vessel} port',color=c)
        axes[2].plot(t,[r['starboard_rpm'] for r in g],label=f'{vessel} starboard',color=c,ls='--')
    axes[0].set_ylabel('Speed [m/s]'); axes[1].set_ylabel('Yaw rate [rad/s]'); axes[2].set_ylabel('RPM'); axes[2].set_xlabel('Elapsed time [s]')
    for ax in axes: ax.grid(True,alpha=.3); ax.legend(ncol=2)
    fig.tight_layout(); fig.savefig(out/'calibration_timeseries.png',dpi=180); plt.close(fig)


def report(m,source,out):
    lines=['# MAVSim open-loop hydrodynamic calibration','',f'Source: `{source}`','']
    for vessel,v in m['vessels'].items():
        lines += [f'## {vessel}','', '| Phase | Steady speed | Steady yaw rate | Turn radius |','|---|---:|---:|---:|']
        for phase,p in v['phases'].items():
            radius='—' if p['terminal_turn_radius_m'] is None else f'{p["terminal_turn_radius_m"]:.3f} m'
            lines.append(f'| {phase} | {p["terminal_mean_speed_mps"]:.3f} m/s | {p["terminal_mean_yaw_rate_radps"]:.4f} rad/s | {radius} |')
        lines += ['', 'Stopping tests are recorded in `metrics.json`; a null stopping result means the vessel did not fall below 10% of its initial coast speed during that coast interval.','']
    lines += ['## Required comparison','',
      'Compare the two vessels for equal-thrust steady speed, mirrored yaw-rate magnitude, port-only versus starboard-only response, differential-turn radius, and coast-down distance. Material mismatches should be corrected in the simulator before using it to validate the DeepReach boundary.','',
      '![Trajectories](calibration_trajectories.png)','', '![Time series](calibration_timeseries.png)','']
    (out/'REPORT.md').write_text('\n'.join(lines))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('csv',type=Path); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True); rows=load(a.csv); m=metrics(rows)
    (a.out/'metrics.json').write_text(json.dumps(m,indent=2)); figures(rows,a.out); report(m,a.csv,a.out); print(a.out/'REPORT.md')

if __name__=='__main__': main()
