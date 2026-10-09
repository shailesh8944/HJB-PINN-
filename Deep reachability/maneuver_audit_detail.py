"""Long fixed-moment checks and symmetry isolation for maneuver_audit.py."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root
import matplotlib.pyplot as plt
import hydrodynamics
from maneuver_audit import OUT, acc, HELM, run, summary, MI, M, Scalar, damping, TA


def main():
    result={}; fig,axs=plt.subplots(2,2,figsize=(13,8))
    for j,tr in enumerate([-.4118793,-.20593965,0.,.20593965]):
        sol=solve_ivp(lambda t,n:acc(n,tr),(0,600),[.8,0,0],rtol=1e-9,atol=1e-11,max_step=.1,dense_output=True)
        assert sol.success
        times=np.linspace(0,600,6001); n=sol.sol(times).T
        check=solve_ivp(lambda t,n:acc(n,tr),(0,600),[.8,0,0],rtol=2e-11,atol=1e-13,max_step=.05,dense_output=True)
        assert check.success
        tail=n[times>=500]; previous=n[(times>=400)&(times<500)]
        roots=[]
        for guess in [[.8,0,0],[.8,-.05,-.1],[.8,.05,.1],[.9,-.1,-.4],[.9,.1,.4]]:
            fit=root(lambda x:acc(x,tr),guess)
            if not fit.success or np.max(abs(acc(fit.x,tr)))>1e-7: continue
            if any(np.linalg.norm(fit.x-np.array(q['nu']))<1e-5 for q in roots): continue
            eps=1e-6
            J=np.column_stack([(acc(fit.x+eps*np.eye(3)[k],tr)-acc(fit.x-eps*np.eye(3)[k],tr))/(2*eps) for k in range(3)])
            roots.append({'nu':fit.x.tolist(),'eigenvalues':[str(e) for e in np.linalg.eigvals(J)],'max_real_eigenvalue':float(np.linalg.eigvals(J).real.max())})
        result[str(tr)]={'tail_r_range_deg_s':np.rad2deg([tail[:,2].min(),tail[:,2].max()]).tolist(),
            'previous_r_range_deg_s':np.rad2deg([previous[:,2].min(),previous[:,2].max()]).tolist(),
            'max_solver_difference':float(np.max(abs(n-check.sol(times).T))), 'equilibria':roots}
        a=axs.flat[j]; a.plot(times,np.rad2deg(n[:,2]),lw=.9)
        a.set(xlabel='Time [s]',ylabel='Yaw rate [deg/s]',title=f'Constant yaw moment {tr:+.3f} N m')
        a.grid(alpha=.25)
        np.savetxt(OUT/f'hold_{tr:+.3f}.csv',np.c_[times,n],delimiter=',',header='t,u,v,r',comments='')
    fig.suptitle('Current model: 600-second fixed-moment checks, surge thrust 12 N')
    fig.tight_layout();fig.savefig(OUT/'long_hold_checks.png',dpi=150);plt.close(fig)
    # Isolate terms that violate reflection symmetry, with no production edit.
    original=hydrodynamics.TA.copy()
    try:
        hydrodynamics.TA['Dy_u_absv']=0.
        hydrodynamics.TA['Dn_u_absr']=0.
        p=run();m=run(sign=-1)
        result['symmetry_isolation']={'terms_temporarily_zeroed':['Dy_u_absv','Dn_u_absr'],
            'positive_turn':summary(p),'negative_turn':summary(m),
            'max_trajectory_reflection_error':float(np.max(abs(p[:,1:7]-m[:,1:7]*np.array([1,-1,-1,1,-1,-1]))))}
    finally:
        hydrodynamics.TA.clear();hydrodynamics.TA.update(original)
    # Exact small-state example demonstrates the polynomial itself adds energy.
    nu=np.array([-.2,.6,-.7]); D=np.array(damping(*map(Scalar,nu)))
    a=acc(nu,tu=0.)
    result['energy_example']={'nu':nu.tolist(),'damping_power_W':float(nu@D),
        'unforced_energy_rate_W':float(nu@((M+M.T)/2)@a)}
    (OUT/'detail_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
