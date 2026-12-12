"""Adaptive integrator cross-check of admissible body-state domain escape."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import torch
import train_overnight as ph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('new output file required')
    torch.set_num_threads(1)
    force, torque = 1.5*ph.FMAX, -.5*ph.ARM*ph.FMAX
    thrust_acc = np.array([force/ph.M11, -ph.M23*torque/ph.DELTA, ph.M22*torque/ph.DELTA])
    def f(t, y):
        u, v, r = torch.from_numpy(y).unbind()
        return np.array([float(a) for a in ph.nu_dot0(u, v, r)])+thrust_acc
    def limit(t, y):
        return 100-np.max(np.abs(y))
    limit.terminal = True
    limit.direction = -1
    result = {'force_N': force, 'torque_Nm': torque,
              'ellipse_constraint': ((force-ph.FMAX)/ph.ALPHA_U)**2+(torque/ph.ALPHA_R)**2,
              'thrusters_N': [(force+torque/ph.ARM)/2, (force-torque/ph.ARM)/2],
              'note': 'Stop at magnitude 100 only for numerical diagnosis; no velocity clipping in physics or training. This does not prove finite-time blow-up.', 'runs': []}
    M = np.array([[ph.M11,0,0],[0,ph.M22,ph.M23],[0,ph.M32,ph.M33]])
    Msym = (M+M.T)/2
    def powers(y):
        u,v,r = torch.from_numpy(y).unbind()
        damping = np.array([float(a) for a in ph.damping(u,v,r,ph.TA)])
        damping_acc = np.linalg.solve(M,-damping)
        full = f(0,y)
        return {'kinetic_energy_J': float(.5*y@Msym@y),
                'kinetic_energy_rate_W': float(y@Msym@full),
                'damping_contribution_W': float(y@Msym@damping_acc),
                'thrust_contribution_W': float(y@Msym@thrust_acc),
                'coriolis_contribution_W': float(y@Msym@(full-damping_acc-thrust_acc))}
    for start in ([1.2,.6,-1.5], [1.19,.59,-1.49]):
        for method, rtol in [('DOP853',1e-8),('DOP853',1e-10),('Radau',1e-9)]:
            sol = solve_ivp(f, [0,1.5], start, method=method, rtol=rtol, atol=rtol*.01,
                            max_step=.01, events=limit, dense_output=True)
            rows = []
            for t in (0.,.1,.5,1.,1.2,1.3,1.35,1.38):
                if t <= sol.t[-1]:
                    y=sol.sol(t)
                    rows.append({'time':t, 'state':y.tolist(), **powers(y)})
            row = {'initial':start,'method':method,'rtol':rtol,'status':int(sol.status),
                   'message':sol.message,'last_time':float(sol.t[-1]),
                   'last_state':sol.y[:,-1].tolist(),'evaluations':sol.nfev,'trajectory':rows}
            result['runs'].append(row)
            args.out.parent.mkdir(parents=True,exist_ok=True)
            args.out.write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps({k:row[k] for k in ('initial','method','rtol','status','last_time','last_state')}),flush=True)


if __name__ == '__main__':
    main()
