"""Reproducible maneuver audit. Uses production hydrodynamics; never changes it.
Run: .venv/bin/python 'Deep reachability/maneuver_audit.py'
"""
from pathlib import Path
import json
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import M11, M22, M33, M23, M32, MASS, ARM, G, FMAX, STATE_LO, STATE_HI
from hydrodynamics import nu_dot0, damping, TA

OUT = Path(__file__).resolve().parent / 'output' / 'maneuver_audit'
OUT.mkdir(parents=True, exist_ok=True)
M = np.array([[M11,0,0],[0,M22,M23],[0,M32,M33]])
MI = np.linalg.inv(M)
TU = 12.0
HELM = ARM * .6 * G
MODES = ['rigid', 'none', 'full']
LABELS = {'rigid':'Current: rigid-body Coriolis', 'none':'Diagnostic: no Coriolis', 'full':'Diagnostic: full-mass Coriolis'}
COLORS = {'rigid':'#1768ac','none':'#618b25','full':'#b54d22'}
class Scalar(float):
    def abs(self):
        return abs(self)

def acc(nu, tr=0., mode='rigid', tu=TU):
    u,v,r = map(Scalar,nu)
    a = np.array(nu_dot0(u,v,r)) + MI @ np.array([tu,0.,tr])
    if mode != 'rigid':
        rb = np.array([MASS*v*r,-MASS*u*r,0.])
        alt = np.zeros(3)
        if mode == 'full':
            q = M22*v+M23*r
            alt = np.array([q*r,-M11*u*r,M11*u*v-q*u])
        a += MI @ (alt-rb)
    return a

def deriv(s,tr,mode):
    x,y,p,u,v,r=s
    return np.r_[u*np.cos(p)-v*np.sin(p),u*np.sin(p)+v*np.cos(p),r,acc(s[3:],tr,mode)]

def rk(s,tr,mode,dt):
    a=deriv(s,tr,mode); b=deriv(s+dt*a/2,tr,mode)
    c=deriv(s+dt*b/2,tr,mode); d=deriv(s+dt*c,tr,mode)
    return s+dt*(a+2*b+2*c+d)/6

def run(mode='rigid',kind='turn',sign=1,dt=.02,T=120.,perturb=0.):
    s=np.array([0.,0.,0.,.8,perturb,perturb]); rows=[]; side=sign
    for k in range(round(T/dt)+1):
        t=k*dt
        if kind=='zig':
            if side>0 and s[2]>=np.deg2rad(20): side=-1
            elif side<0 and s[2]<=-np.deg2rad(20): side=1
        tr=0. if kind=='straight' else side*HELM
        rows.append(np.r_[t,s,tr])
        if k<round(T/dt): s=rk(s,tr,mode,dt)
    return np.array(rows)

def summary(a, mode="rigid"):
    tail=a[a[:,0]>=a[-1,0]-20]
    nu=tail[:,4:7].mean(0)
    lo=np.array(STATE_LO)[[3,4,7]]; hi=np.array(STATE_HI)[[3,4,7]]
    return dict(final_nu=a[-1,4:7].tolist(),tail_nu_mean=nu.tolist(),
        tail_nu_peak_to_peak=np.ptp(tail[:,4:7],axis=0).tolist(),
        radius_m=float(np.hypot(nu[0],nu[1])/abs(nu[2])) if abs(nu[2])>1e-8 else None,
        max_abs_acceleration=float(np.max(np.abs(acc(a[-1,4:7],a[-1,7],mode)))),
        outside_training_velocity_box=bool(np.any((a[:,4:7]<lo)|(a[:,4:7]>hi))))

def overshoots(a):
    sw=np.where(np.diff(a[:,7])!=0)[0]+1
    result=[]
    for j,i in enumerate(sw):
        end=sw[j+1] if j+1<len(sw) else len(a)
        old=np.sign(a[i-1,7]); r=a[i:end,6]
        cross=np.where(old*r<=0)[0]
        if len(cross):
            segment=old*np.rad2deg(a[i:i+cross[0]+1,3])
            result.append(float(segment.max()-20))
    return dict(first_two_completed_overshoots_deg=result[:2],
                max_completed_overshoot_deg=max(result) if result else None,
                reversals=len(sw),heading_range_deg=np.rad2deg([a[:,3].min(),a[:,3].max()]).tolist())

def spiral(mode):
    # Hold each moment; mark points as unsettled if acceleration and tail range
    # do not both converge. Include exactly zero moment in each branch.
    grid=np.linspace(-ARM*.7*G,ARM*.7*G,15)
    nu=np.array([.8,0.,0.]); rows=[]
    for branch,seq in enumerate([grid[::-1],grid]):
        for tr in seq:
            settled=False
            for chunk in range(6):
                sol=solve_ivp(lambda t,n:acc(n,tr,mode),(0,20),nu,rtol=2e-8,atol=1e-10,max_step=.25,dense_output=True)
                if not sol.success: raise RuntimeError(sol.message)
                tail=sol.sol(np.linspace(10,20,101)).T
                nu=sol.y[:,-1]
                residual=np.max(np.abs(acc(nu,tr,mode)))
                span=np.max(np.ptp(tail,axis=0))
                if residual<1e-7 and span<1e-6:
                    settled=True; break
            rows.append([branch,tr,*tail.mean(0),tail[:,2].min(),tail[:,2].max(),residual,(chunk+1)*20,int(settled)])
    return np.array(rows)

def save(name,a,header):
    np.savetxt(OUT/(name+'.csv'),a,delimiter=',',header=header,comments='')

def main():
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.2})
    rng=np.random.default_rng(42)
    n=rng.uniform([-.2,-.6,-1.5],[1.2,.6,1.5],(1000,3))
    nt=torch.tensor(n,dtype=torch.float64)
    ref=torch.stack(nu_dot0(*nt.T),1).numpy()+MI@np.array([TU,0,0])
    error=np.max(np.abs(ref-np.array([acc(row) for row in n])))
    assert error<1e-11
    force_high=(TU+HELM/ARM)/2
    force_low=(TU-HELM/ARM)/2
    report={'production_torch_match_max_error':float(error),'tau_u_N':TU,'helm_Nm':HELM,
            'thruster_forces_N':{
                'positive_yaw':{'port':force_high,'starboard':force_low},
                'negative_yaw':{'port':force_low,'starboard':force_high}},
            'thruster_max_N':FMAX,'models':{}}
    traces={}; spirals={}
    for mode in MODES:
        print('Running',mode,flush=True)
        plus=run(mode); minus=run(mode,sign=-1)
        zig=run(mode,'zig',T=80)
        exact=run(mode,'straight',T=100)
        p=run(mode,'straight',T=100,perturb=.001)
        m=run(mode,'straight',T=100,perturb=-.001)
        sp=spiral(mode)
        traces[mode]=(plus,minus,zig,exact,p,m); spirals[mode]=sp
        report['models'][mode]={'turn_positive':summary(plus,mode),'turn_negative':summary(minus,mode),'zigzag':overshoots(zig),
            'straight_positive_perturbation':summary(p,mode),'straight_negative_perturbation':summary(m,mode),
            'spiral_unsettled_points':int((sp[:,-1]==0).sum()),'spiral_points':len(sp)}
        for label,a in zip(['turn_positive','turn_negative','zigzag','straight_exact','straight_perturb_positive','straight_perturb_negative'],traces[mode]):
            save(mode+'_'+label,a,'t,x,y,psi,u,v,r,tau_r')
        save(mode+'_spiral',sp,'branch,tau_r,u_mean,v_mean,r_mean,r_min,r_max,acc_residual,hold_s,settled')
    # Actual current-model maneuver panels.
    plus,minus,zig,exact,p,m=traces['rigid']
    fig,ax=plt.subplots(2,3,figsize=(16,9))
    for a,label in [(plus,'Positive moment'),(minus,'Negative moment')]:
        ax[0,0].plot(a[:,2],a[:,1],label=label)
        ax[0,1].plot(a[:,0],np.rad2deg(a[:,6]),label=label)
        ax[0,2].plot(a[:,0],a[:,4],label='u, '+label)
        ax[0,2].plot(a[:,0],a[:,5],'--',label='v, '+label)
    ax[0,0].set(xlabel='East y [m]',ylabel='North x [m]',title='Turning paths: opposite moments'); ax[0,0].set_aspect('equal',adjustable='datalim')
    ax[0,1].set(xlabel='Time [s]',ylabel='Yaw rate [deg/s]',title='Turn settling')
    ax[0,2].set(xlabel='Time [s]',ylabel='Body velocity [m/s]',title='Turn surge and sway')
    ax[1,0].plot(zig[:,0],np.rad2deg(zig[:,3]),label='Heading')
    ax[1,0].axhline(20,color='gray',ls='--',label='Heading switch thresholds'); ax[1,0].axhline(-20,color='gray',ls='--')
    ax[1,0].set(xlabel='Time [s]',ylabel='Heading [deg]',title='Zig-zag: switch moment at ±20°')
    for a,label in [(exact,'Exact zero'),(p,'+0.001 perturbation'),(m,'−0.001 perturbation')]:
        ax[1,1].plot(a[:,0],np.rad2deg(a[:,6]),label=label)
    ax[1,1].set(xlabel='Time [s]',ylabel='Yaw rate [deg/s]',title='Zero moment: perturbation response')
    sp=spirals['rigid']
    for b,label in [(0,'Descending moment'),(1,'Ascending moment')]:
        s=sp[sp[:,0]==b]; mean=np.rad2deg(s[:,4]); low=np.rad2deg(s[:,5]); high=np.rad2deg(s[:,6])
        ax[1,2].plot(s[:,1],mean,'o-',label=label)
        ax[1,2].vlines(s[:,1],low,high,alpha=.6,lw=3)
        bad=s[:,-1]==0
        ax[1,2].scatter(s[bad,1],mean[bad],marker='x',s=90,color='red',label='Unsettled' if b==0 else None)
    ax[1,2].set(xlabel='Yaw moment [N m]',ylabel='Yaw rate [deg/s]',title='Held-moment spiral; bars = final 10 s range')
    for a in ax.flat: a.legend(fontsize=8)
    fig.suptitle('Current Deep reachability dynamics | surge thrust 12 N | turn moment ±1.236 N m')
    fig.tight_layout();fig.savefig(OUT/'current_maneuvers.png',dpi=150);plt.close(fig)
    # Three-mode diagnostic comparison, identical commands and polynomial.
    fig,ax=plt.subplots(3,3,figsize=(15,12))
    for row,mode in enumerate(MODES):
        a,b,z,_,p,m=traces[mode]; color=COLORS[mode]
        ax[row,0].plot(a[:,2],a[:,1],color=color,label='Positive');ax[row,0].plot(b[:,2],b[:,1],'--',color=color,label='Negative')
        ax[row,0].set_aspect('equal',adjustable='datalim');ax[row,0].set(xlabel='East [m]',ylabel='North [m]',title=LABELS[mode]);ax[row,0].legend()
        ax[row,1].plot(z[:,0],np.rad2deg(z[:,3]),color=color)
        ax[row,1].axhline(20,color='gray',ls='--');ax[row,1].axhline(-20,color='gray',ls='--');ax[row,1].set(xlabel='Time [s]',ylabel='Heading [deg]',title='Zig-zag')
        sp=spirals[mode]
        for branch in [0,1]:
            s=sp[sp[:,0]==branch];ax[row,2].plot(s[:,1],np.rad2deg(s[:,4]),'o-' if branch==0 else 's--',label='Down' if branch==0 else 'Up')
            ax[row,2].vlines(s[:,1],np.rad2deg(s[:,5]),np.rad2deg(s[:,6]),alpha=.5)
        ax[row,2].set(xlabel='Yaw moment [N m]',ylabel='Yaw rate [deg/s]',title='Held-moment spiral');ax[row,2].legend()
    fig.suptitle('Sensitivity comparison only: changing Coriolis without refitting is not model validation')
    fig.tight_layout();fig.savefig(OUT/'coriolis_comparison.png',dpi=140);plt.close(fig)
    # Central and one-sided local linearization at steady straight speed.
    speed=brentq(lambda u:acc([u,0,0])[0],.1,1.2)
    stability={}
    for mode in MODES:
        base=np.array([speed,0.,0.]); eps=1e-6
        f=acc(base,mode=mode)
        central=np.column_stack([(acc(base+eps*np.eye(3)[j],mode=mode)-acc(base-eps*np.eye(3)[j],mode=mode))/(2*eps) for j in range(3)])
        sides={}
        for sign in [-1,1]:
            J=np.column_stack([(acc(base+sign*eps*np.eye(3)[j],mode=mode)-f)/(sign*eps) for j in range(3)])
            ev=np.linalg.eigvals(J)
            sides[str(sign)]={'matrix':J.tolist(),'eigenvalues':[str(x) for x in ev],'max_real':float(ev.real.max())}
        stability[mode]={'central_matrix':central.tolist(),'one_sided':sides}
    report['straight_equilibrium_speed']=speed;report['linearizations']=stability
    # Symmetry: f(u,-v,-r,-tau_r) should reflect f(u,v,r,tau_r).
    sgn=np.array([1,-1,-1]); orig=np.array([acc(row) for row in n]); mirrored=np.array([acc(row*sgn) for row in n])
    err=mirrored-orig*sgn
    report['max_reflection_acceleration_error']=np.max(abs(err),axis=0).tolist()
    # Meaningful integrator check at constant input and perturbed zero moment.
    conv={}
    for kind,perturb in [('turn',0),('straight',.001)]:
        coarse=run('rigid',kind,dt=.02,T=100,perturb=perturb)
        fine=run('rigid',kind,dt=.01,T=100,perturb=perturb)
        conv[kind]=np.max(abs(coarse[:,1:7]-fine[::2,1:7]),axis=0).tolist()
    report['dt_halving_max_errors_x_y_psi_u_v_r']=conv
    # Damping passivity screen and exact symmetric-energy derivative.
    nv=rng.uniform([-.2,-.6,-1.5],[1.2,.6,1.5],(100000,3))
    nt=torch.tensor(nv,dtype=torch.float64)
    damp=torch.stack(damping(*nt.T),1).numpy()
    power=np.sum(nv*damp,axis=1)
    aa=torch.stack(nu_dot0(*nt.T),1).numpy()
    edot=np.einsum('ni,ij,nj->n',nv,(M+M.T)/2,aa)
    idx=int(np.argmin(power))
    report['damping_screen']={'samples':len(nv),'negative_damping_power_fraction':float(np.mean(power<0)),
        'min_damping_power_W':float(power[idx]),'worst_nu':nv[idx].tolist(),
        'max_unforced_symmetric_energy_rate_W':float(edot.max())}
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    print('Saved to',OUT,flush=True)

if __name__=='__main__': main()
