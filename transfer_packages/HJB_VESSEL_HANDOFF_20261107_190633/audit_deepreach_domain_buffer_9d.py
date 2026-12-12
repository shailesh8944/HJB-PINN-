"""Empirical domain-coverage diagnostic, never a training sampler or proof.

Initial body states are uniform in the original box plus its corners. Controls
are admissible ellipse-center, fixed ellipse-boundary, or randomly switched
boundary controls. The same schedules are integrated at two step sizes.
"""
import argparse
import itertools
import json
from pathlib import Path
import torch
import train_overnight as ph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('choose a new result file')
    torch.set_num_threads(4)
    gen = torch.Generator().manual_seed(947121)
    lo = torch.tensor([-.2, -.6, -1.5], dtype=torch.float64)
    hi = torch.tensor([1.2, .6, 1.5], dtype=torch.float64)
    initial = lo+(hi-lo)*torch.rand(4096, 3, generator=gen, dtype=torch.float64)
    corners = torch.tensor(list(itertools.product(*zip(lo.tolist(), hi.tolist()))), dtype=torch.float64)
    initial = torch.cat((initial, corners.repeat_interleave(32, 0)))
    angles = 2*torch.pi*torch.rand(15, len(initial), generator=gen, dtype=torch.float64)
    # Each initial corner is tested with 32 fixed force-ellipse directions.
    angles[:, -256:] = (torch.arange(32, dtype=torch.float64)*2*torch.pi/32).repeat(8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = {'horizon': 1.5, 'random_initial_states': 4096, 'corner_control_pairs': 256,
               'original_body_bounds': [lo.tolist(), hi.tolist()],
               'warning': 'Empirical coverage only, not invariance or a bound for every admissible policy. No training or validation domain changes.',
               'runs': {}}
    for mode in ('center', 'constant_boundary', 'switched_boundary'):
        rows = []
        endpoints = []
        for dt in (.005, .0025):
            nu = initial.clone()
            low, high = nu.min(0).values, nu.max(0).values
            exited = torch.zeros(len(nu), dtype=torch.bool)
            max_speed_integral = 0.
            stopped = None
            for k in range(round(1.5/dt)):
                direction = angles[min(14, int(round(k*dt, 8)/.1)) if mode == 'switched_boundary' else 0]
                force = ph.FMAX+ph.ALPHA_U*direction.cos() if mode != 'center' else torch.full_like(direction, ph.FMAX)
                torque = ph.ALPHA_R*direction.sin() if mode != 'center' else torch.zeros_like(direction)
                def f(n):
                    a = torch.stack(ph.nu_dot0(n[:, 0], n[:, 1], n[:, 2]), 1)
                    a[:, 0] += force/ph.M11
                    a[:, 1] -= ph.M23*torque/ph.DELTA
                    a[:, 2] += ph.M22*torque/ph.DELTA
                    return a
                a = f(nu); b = f(nu+.5*dt*a); c = f(nu+.5*dt*b); d = f(nu+dt*c)
                nu += dt*(a+2*b+2*c+d)/6
                unstable = (~torch.isfinite(nu).all(1)) | (nu.abs().max(1).values > 100.)
                if unstable.any():
                    j = int(unstable.nonzero()[0, 0])
                    stopped = {'reason': 'Numerical diagnostic stopped above 100 in a body coordinate; not a physical clipping rule',
                               'time': (k+1)*dt, 'index': j, 'initial_state': initial[j].tolist(),
                               'is_original_uniform_state': j < 4096,
                               'control_angle': float(direction[j]),
                               'control_force': float(force[j]), 'control_torque': float(torque[j]),
                               'body_state': nu[j].tolist()}
                    break
                low = torch.minimum(low, nu.min(0).values)
                high = torch.maximum(high, nu.max(0).values)
                exited |= ((nu < lo) | (nu > hi)).any(1)
                max_speed_integral += dt*float(torch.linalg.vector_norm(nu[:, :2], dim=1).max())
            endpoints.append(nu)
            rows.append({'dt': dt, 'ever_exit_fraction_uniform': float(exited[:4096].double().mean()),
                         'completed_horizon': stopped is None, 'stopped': stopped,
                         'observed_min_u_v_r': low.tolist(), 'observed_max_u_v_r': high.tolist(),
                         'observed_speed_envelope_integral_m': max_speed_integral})
        results['runs'][mode] = {'refinements': rows,
            'endpoint_refinement_max_abs_difference': (float((endpoints[0]-endpoints[1]).abs().max())
                if all(row['completed_horizon'] for row in rows) else None)}
        args.out.write_text(json.dumps(results, indent=2)+'\n')
    low = torch.tensor([r['refinements'][-1]['observed_min_u_v_r'] for r in results['runs'].values()]).min(0).values
    high = torch.tensor([r['refinements'][-1]['observed_max_u_v_r'] for r in results['runs'].values()]).max(0).values
    results['empirical_body_envelope_not_certified'] = [low.tolist(), high.tolist()]
    results['position_note'] = 'Rotation alone can map original square corners to coordinates of magnitude sqrt(2)*15=21.213m. Body-velocity buffers alone cannot close the relative-position box.'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
