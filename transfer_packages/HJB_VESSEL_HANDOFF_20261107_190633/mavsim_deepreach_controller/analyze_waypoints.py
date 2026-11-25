#!/usr/bin/env python3
"""Generate a reproducible waypoint-performance report from a MAVSim CSV log."""
import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def percentile(values, q):
    values = sorted(values)
    if not values:
        return float('nan')
    x = (len(values) - 1) * q
    lo, hi = int(math.floor(x)), int(math.ceil(x))
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - x) + values[hi] * (x - lo)


def segment_error(x, y, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    length = math.hypot(vx, vy)
    if length == 0:
        return math.hypot(x - ax, y - ay)
    return abs(vx * (ay - y) - (ax - x) * vy) / length


def load(path):
    out = []
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            for key in ('sim_time_s', 'x_m', 'y_m', 'yaw_rad', 'u_mps', 'v_mps',
                        'r_radps', 'target_x_m', 'target_y_m', 'distance_m',
                        'heading_error_rad', 'port_rpm', 'starboard_rpm'):
                row[key] = float(row[key])
            row['waypoint_index'] = int(row['waypoint_index'])
            out.append(row)
    return out


def analyse(rows):
    result = {'source_rows': len(rows), 'vessels': {}}
    for vessel in sorted({r['vessel'] for r in rows}):
        rr = [r for r in rows if r['vessel'] == vessel]
        targets = {}
        for r in rr:
            targets[r['waypoint_index']] = (r['target_x_m'], r['target_y_m'])
        indices = sorted(targets)
        transitions, previous = [], None
        for r in rr:
            idx = r['waypoint_index']
            if idx != previous:
                transitions.append({'time_s': r['sim_time_s'], 'waypoint_index': idx,
                                    'x_m': r['x_m'], 'y_m': r['y_m']})
                previous = idx
        cross = []
        by_leg = defaultdict(list)
        for r in rr:
            idx = r['waypoint_index']
            prior = indices[indices.index(idx) - 1]
            ax, ay = targets[prior]
            bx, by = targets[idx]
            e = segment_error(r['x_m'], r['y_m'], ax, ay, bx, by)
            cross.append(e); by_leg[idx].append(e)
        path_length = sum(math.hypot(b['x_m'] - a['x_m'], b['y_m'] - a['y_m'])
                          for a, b in zip(rr, rr[1:]))
        speeds = [math.hypot(r['u_mps'], r['v_mps']) for r in rr]
        heading = [abs(r['heading_error_rad']) for r in rr]
        corner_min = {}
        for idx, (tx, ty) in targets.items():
            corner_min[str(idx)] = min(math.hypot(r['x_m']-tx, r['y_m']-ty) for r in rr)
        full_loops = sum(1 for t in transitions[1:] if t['waypoint_index'] == indices[0])
        duration = rr[-1]['sim_time_s'] - rr[0]['sim_time_s']
        result['vessels'][vessel] = {
            'duration_s': duration, 'samples': len(rr), 'path_length_m': path_length,
            'full_loops_completed': full_loops, 'waypoint_transitions': transitions,
            'corner_min_distance_m': corner_min,
            'cross_track_error_m': {
                'mean': statistics.fmean(cross),
                'rms': math.sqrt(statistics.fmean([x*x for x in cross])),
                'p95': percentile(cross, .95), 'max': max(cross),
                'by_leg_rms': {str(k): math.sqrt(statistics.fmean([x*x for x in v]))
                               for k, v in sorted(by_leg.items())}},
            'speed_mps': {'mean': statistics.fmean(speeds), 'p95': percentile(speeds,.95),
                          'max': max(speeds)},
            'absolute_heading_error_rad': {'mean': statistics.fmean(heading),
                'p95': percentile(heading,.95), 'max': max(heading)},
            'rpm': {'port_mean': statistics.fmean(r['port_rpm'] for r in rr),
                    'starboard_mean': statistics.fmean(r['starboard_rpm'] for r in rr),
                    'maximum': max(max(r['port_rpm'],r['starboard_rpm']) for r in rr)},
        }
    return result


def figures(rows, out):
    colors = {'sookshma_01':'tab:blue', 'sookshma_02':'tab:orange'}
    fig, ax = plt.subplots(figsize=(9,8))
    for vessel in sorted({r['vessel'] for r in rows}):
        rr=[r for r in rows if r['vessel']==vessel]; c=colors.get(vessel)
        ax.plot([r['x_m'] for r in rr],[r['y_m'] for r in rr],color=c,label=vessel)
        targets={r['waypoint_index']:(r['target_x_m'],r['target_y_m']) for r in rr}
        order=sorted(targets); xy=[targets[i] for i in order]+[targets[order[0]]]
        ax.plot([p[0] for p in xy],[p[1] for p in xy],'--',color=c,alpha=.55)
        ax.scatter([p[0] for p in xy[:-1]],[p[1] for p in xy[:-1]],color=c,s=28)
    ax.set_aspect('equal'); ax.grid(True,alpha=.3); ax.legend(); ax.set_xlabel('East X [m]'); ax.set_ylabel('North Y [m]')
    ax.set_title('MAVSim 15 m square waypoint tracking')
    fig.tight_layout(); fig.savefig(out/'trajectory.png',dpi=180); plt.close(fig)

    fig, axes=plt.subplots(3,1,figsize=(12,10),sharex=True)
    for vessel in sorted({r['vessel'] for r in rows}):
        rr=[r for r in rows if r['vessel']==vessel]; c=colors.get(vessel)
        t=[r['sim_time_s']-rr[0]['sim_time_s'] for r in rr]
        axes[0].plot(t,[r['distance_m'] for r in rr],color=c,label=vessel)
        axes[1].plot(t,[math.degrees(r['heading_error_rad']) for r in rr],color=c)
        axes[2].plot(t,[r['port_rpm'] for r in rr],color=c,label=f'{vessel} port')
        axes[2].plot(t,[r['starboard_rpm'] for r in rr],color=c,ls='--',label=f'{vessel} starboard')
    axes[0].set_ylabel('Target distance [m]'); axes[0].legend(); axes[0].grid(True,alpha=.3)
    axes[1].set_ylabel('Heading error [deg]'); axes[1].grid(True,alpha=.3)
    axes[2].set_ylabel('Command [RPM]'); axes[2].set_xlabel('Elapsed simulation time [s]'); axes[2].grid(True,alpha=.3); axes[2].legend(ncol=2)
    fig.tight_layout(); fig.savefig(out/'tracking_timeseries.png',dpi=180); plt.close(fig)


def write_report(metrics, source, out):
    lines=['# MAVSim waypoint performance baseline','',f'Source: `{source}`','',
           'Both vessels were commanded around mirrored 15 m squares using independent differential-thrust waypoint control.','']
    for name,m in metrics['vessels'].items():
        e=m['cross_track_error_m']; s=m['speed_mps']; h=m['absolute_heading_error_rad']
        lines += [f'## {name}','',
          f'- Completed loops: **{m["full_loops_completed"]}**',
          f'- Observed duration: {m["duration_s"]:.1f} s; path length: {m["path_length_m"]:.2f} m',
          f'- Cross-track error: mean {e["mean"]:.3f} m, RMS {e["rms"]:.3f} m, p95 {e["p95"]:.3f} m, maximum {e["max"]:.3f} m',
          f'- Speed: mean {s["mean"]:.3f} m/s, p95 {s["p95"]:.3f} m/s, maximum {s["max"]:.3f} m/s',
          f'- Absolute heading error: mean {math.degrees(h["mean"]):.2f}°, p95 {math.degrees(h["p95"]):.2f}°',
          f'- Minimum distances to corners: '+', '.join(f'WP {k}: {v:.3f} m' for k,v in m['corner_min_distance_m'].items()),'']
    lines += ['## Interpretation','',
      'The completed mirrored loops verify the command connection, actuator identity, corrected steering sign, heading wrapping, and waypoint switching. This is a controller-interface baseline, not yet a hydrodynamic-model validation. The calibration suite must now measure straight-line acceleration, steady speed, stopping response, yaw sign, yaw rate, and turning radius.','',
      '![Trajectory](trajectory.png)','', '![Tracking time series](tracking_timeseries.png)','']
    (out/'REPORT.md').write_text('\n'.join(lines))


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('csv',type=Path); ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    rows=load(a.csv); metrics=analyse(rows)
    (a.out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    figures(rows,a.out); write_report(metrics,a.csv,a.out)
    print(a.out/'REPORT.md')

if __name__=='__main__': main()
