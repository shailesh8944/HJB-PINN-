"""Post-training diagnostics for train_overnight.py; never modifies checkpoints.

Rollouts test the learned policies, not the exact minimax solution. A failed
safe prediction under these policies invalidates their safety claim, but alone
does not prove capture against every possible evader policy.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import train_overnight as m


def load(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    s = ck['net']
    linears = [k for k in s if k.endswith('.weight')]
    siren=m.SIREN(s['siren.lo'],s['siren.hi'],s[linears[0]].shape[0],len(linears)-1)
    if ck.get('method') == 'nine-state-balanced-exact-linear-v2':
        from train_overnight_v2 import ExactLinearValue
        net=ExactLinearValue(siren).to(device)
    else:
        net=m.ExactBCValue(siren).to(device)
    net.load_state_dict(s)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, ck


def evaluate(net, z, t, device, gradients=True):
    z = np.asarray(z, dtype=np.float32)
    t = np.broadcast_to(t, (len(z),)).astype(np.float32)
    result = []
    for start in range(0, len(z), 4096):
        inp = torch.tensor(np.column_stack((z[start:start+4096], t[start:start+4096])), device=device)
        inp.requires_grad_(gradients)
        v = net(inp).squeeze(1)
        if gradients:
            g = torch.autograd.grad(v.sum(), inp)[0]
            h = m.game_hamiltonian(inp[:, :9], g[:, :9])
            ell = m.terminal(inp[:, :9])
            r = torch.minimum(g[:, 9]+h, ell-v)
            raw = net.siren(inp).squeeze(1)
            result.append(torch.stack((v, g[:, 9], h, r, ell-v, raw), 1).detach().cpu().numpy())
        else:
            result.append(v.detach().cpu().numpy())
    return np.concatenate(result)


def stats(a):
    a = np.asarray(a)
    return dict(n=int(a.size), mean=float(a.mean()), rms=float(np.sqrt(np.mean(a*a))),
                p50=float(np.median(a)), p95=float(np.quantile(a,.95)), max=float(a.max()))


def residual_summary(a):
    return dict(vi_mse=float(np.mean(a[:,3]**2)), vi_abs=stats(abs(a[:,3])),
                terminal_correction=stats(a[:,4]), negative_raw_fraction=float(np.mean(a[:,5]<-5)),
                continuation_fraction=float(np.mean(a[:,4] > .01)),
                pde_abs=stats(abs(a[:,1]+a[:,2])))


def full_dynamics(z, ti, te):
    a = m.drift0(z)
    for tau, u, v, r in ((ti,m.IUI,m.IVI,m.IRI),(te,m.IUE,m.IVE,m.IRE)):
        a[:,u] += tau[:,0]/m.M11
        a[:,v] -= m.M23*tau[:,1]/m.DELTA
        a[:,r] += m.M22*tau[:,1]/m.DELTA
    return a


def rk4(z, ti, te, dt):
    k1 = full_dynamics(z,ti,te)
    k2 = full_dynamics(z+dt*k1/2,ti,te)
    k3 = full_dynamics(z+dt*k2/2,ti,te)
    k4 = full_dynamics(z+dt*k3,ti,te)
    return z+dt*(k1+2*k2+2*k3+k4)/6


def implementation_checks(checkpoint):
    """Check derivatives, input optimization, and a separate ODE integrator."""
    from scipy.integrate import solve_ivp
    net,_=load(checkpoint,'cpu')
    net=net.double()
    x=torch.tensor([[2,0,math.pi,.8,0,.8,0,0,0,-20]],dtype=torch.float64,requires_grad=True)
    g=torch.autograd.grad(net(x).sum(),x)[0]
    fd=[]
    for j in range(10):
        xp=x.detach().clone();xm=x.detach().clone()
        xp[0,j]+=1e-5;xm[0,j]-=1e-5
        fd.append(float((net(xp)-net(xm))/(2e-5)))
    eh,ei,band=m.isaacs_checks('cpu')
    z0=torch.tensor([[3,.4,2.7,.8,.02,.7,-.03,.05,-.04]],dtype=torch.float64)
    ti=torch.tensor([[m.FMAX+.3*m.ALPHA_U,.4*m.ALPHA_R]],dtype=torch.float64)
    te=torch.tensor([[m.FMAX-.4*m.ALPHA_U,-.3*m.ALPHA_R]],dtype=torch.float64)
    def fun(t,z):
        return full_dynamics(torch.tensor(z[None],dtype=torch.float64),ti,te)[0].numpy()
    reference=solve_ivp(fun,(0,.4),z0[0].numpy(),method='DOP853',rtol=1e-12,atol=1e-13)
    if not reference.success:
        raise RuntimeError(reference.message)
    errors={}
    for dt in [.04,.02,.01,.005]:
        z=z0.clone()
        for _ in range(round(.4/dt)):
            z=rk4(z,ti,te,dt)
        errors[str(dt)]=float(np.max(abs(z[0].numpy()-reference.y[:,-1])))
    # Probability under the actual uniform state sampler, without restricting
    # headings or surge speeds. Low-drift operational states are very rare.
    probability=math.pi*(5**2-1**2)/(30*30)*(.1/1.2)**2*(.2/3)**2
    return dict(gradient_max_absolute_error=float((g-torch.tensor(fd,dtype=torch.float64)).abs().max()),
                hamiltonian_vs_bruteforce_max_error=float(eh),isaacs_gap=float(ei),
                worst_thruster_band_violation=float(band),
                rk4_max_state_error_against_dop853=errors,
                operational_sampling_probability=probability,
                operational_samples_expected_per_training_batch=probability*65536,
                operational_sampling_definition='1 <= distance <= 5 m; |v_e|,|v_i| <= .05 m/s; |r_e|,|r_i| <= .1 rad/s; all headings and surge speeds')


def rollouts(net, states, horizon, dt, device, mode='learned', record=False):
    z = torch.tensor(states, dtype=torch.float32, device=device)
    n = len(z)
    pred = evaluate(net, states, -horizon, device, False)
    minsep = torch.linalg.vector_norm(z[:,:2],dim=1)
    captured = minsep <= 1
    exited = torch.zeros(n,dtype=torch.bool,device=device)
    nonfinite = exited.clone()
    capture_time = torch.full((n,),float('nan'),device=device)
    capture_time[captured] = 0
    lo = net.siren.lo[:9]; hi = net.siren.hi[:9]
    worst = 0.
    traces = []
    steps = round(horizon/dt)
    dt = horizon/steps
    for k in range(steps):
        active = ~(captured | exited | nonfinite)
        if not active.any():
            break
        inp = torch.cat((z, torch.full((n,1),-horizon+k*dt,device=device)),1).requires_grad_(True)
        value = net(inp).sum()
        g = torch.autograd.grad(value,inp)[0][:,:9].detach()
        ti,te = m.optimal_controls(g)
        if mode == 'straight_pursuer':
            ti = torch.zeros_like(ti); ti[:,0] = m.FMAX
        for tau in (ti,te):
            f = torch.stack((tau[:,0]/2+tau[:,1]/(2*m.ARM),tau[:,0]/2-tau[:,1]/(2*m.ARM)),1)
            worst = max(worst,float(torch.maximum(-f,f-m.FMAX).clamp_min(0).max()))
        with torch.no_grad():
            nxt = rk4(z,ti,te,dt)
            nxt[:,2] = torch.remainder(nxt[:,2]+math.pi,2*math.pi)-math.pi
            finite = torch.isfinite(nxt).all(1)
            nonfinite |= active & ~finite
            valid = active & finite
            z[valid] = nxt[valid]
            sep = torch.linalg.vector_norm(z[:,:2],dim=1)
            minsep = torch.minimum(minsep,sep)
            newcapture = valid & (sep<=1)
            capture_time[newcapture] = (k+1)*dt
            captured |= newcapture
            outside = ((z < lo-1e-5) | (z > hi+1e-5)).any(1)
            exited |= valid & ~captured & outside
        if record:
            traces.append(np.column_stack((np.full(n,(k+1)*dt),sep.cpu().numpy())))
    data = dict(predicted_value=pred.tolist(), min_separation=minsep.cpu().tolist(),
                captured=captured.cpu().tolist(), exited_domain=exited.cpu().tolist(),
                nonfinite=nonfinite.cpu().tolist(),
                capture_time=[None if math.isnan(v) else v for v in capture_time.cpu().tolist()],
                worst_thruster_violation=worst, horizon=horizon, dt=dt, policy=mode)
    safe = pred > 0
    cap = captured.cpu().numpy()
    ex = exited.cpu().numpy() | nonfinite.cpu().numpy()
    data['summary'] = dict(n=n, predicted_safe=int(safe.sum()),captured=int(cap.sum()),
                           predicted_safe_but_captured=int((safe & cap).sum()),
                           predicted_danger_but_no_capture=int((~safe & ~cap & ~ex).sum()),
                           incomplete_domain_exit=int(ex.sum()),
                           completed_no_capture=int((~cap & ~ex).sum()))
    return data, traces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint',default='outputs/hji_9d_seed0_150k_run2_20261009/ckpt_0149999.pt')
    ap.add_argument('--out',default='outputs/hji_9d_seed0_150k_run2_20261009/validation_20261011')
    ap.add_argument('--device',default='cuda')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    net,ck = load(args.checkpoint,args.device)
    rng = np.random.default_rng(20261011)
    lo = net.siren.lo.cpu().numpy(); hi = net.siren.hi.cpu().numpy()
    summary = dict(checkpoint=str(Path(args.checkpoint).resolve()),iteration=ck['iter'],seed=20261011,
                   checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                   trainer_sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest())
    summary['implementation_checks']=implementation_checks(args.checkpoint)
    z = rng.uniform(lo[:9],hi[:9],(65536,9)); t=-rng.uniform(0,20,len(z))
    a = evaluate(net,z,t,args.device)
    summary['uniform_holdout'] = residual_summary(a)
    print('Uniform',json.dumps(summary['uniform_holdout']),flush=True)
    # Near-boundary operational states, with low sway and yaw, independently sampled.
    zo = z[:32768].copy()
    radius=rng.uniform(1,5,len(zo)); angle=rng.uniform(-math.pi,math.pi,len(zo))
    zo[:,0]=radius*np.cos(angle); zo[:,1]=radius*np.sin(angle)
    zo[:,[3,5]]=rng.uniform(.4,1.0,(len(zo),2))
    zo[:,[4,6]]=rng.uniform(-.05,.05,(len(zo),2))
    zo[:,[7,8]]=rng.uniform(-.1,.1,(len(zo),2))
    ao=evaluate(net,zo,-rng.uniform(0,20,len(zo)),args.device)
    summary['near_collision_low_sway_yaw']=residual_summary(ao)
    zh=zo.copy(); zh[:,0]=rng.uniform(1,5,len(zh));zh[:,1]=rng.uniform(-.25,.25,len(zh))
    zh[:,2]=math.pi;zh[:,[3,5]]=.8;zh[:,[4,6,7,8]]=0
    ah=evaluate(net,zh,-rng.uniform(0,20,len(zh)),args.device)
    summary['head_on_holdout']=residual_summary(ah)
    print('Head-on',json.dumps(summary['head_on_holdout']),flush=True)
    v0=evaluate(net,z[:4096],0,args.device,False)
    ell=np.sqrt(np.sum(z[:4096,:2].astype(np.float32)**2,axis=1)+1e-12)-1
    summary['terminal_max_error']=float(abs(v0-ell).max())
    summary['obstacle_max_violation']=float(np.maximum(-a[:,4],0).max())
    horizons=np.array([0,.001,.01,.1,.25,.5,1,2,5,10,15,20])
    vv=np.stack([evaluate(net,zo[:4096],-h,args.device,False) for h in horizons],1)
    increases=np.diff(vv,axis=1)
    summary['horizon_monotonicity']=dict(tolerance_m=1e-4,
        fraction_states_with_increase=float(np.mean(np.any(increases>1e-4,axis=1))),
        max_value_increase_m=float(increases.max()))
    probe=np.zeros((len(horizons),9));probe[:,0]=2;probe[:,2]=math.pi;probe[:,[3,5]]=.8
    pa=evaluate(net,probe,-horizons,args.device)
    summary['two_metre_head_on']=dict(horizons=horizons.tolist(),columns=['V','Vt','H','VI','ell_minus_V','raw_N'],values=pa.tolist())
    # Dense centerline and high-resolution zoom distinguish plotting resolution from model error.
    xs=np.linspace(.8,6,1041)
    boundaries=[]
    for speed in [.4,.8,1.2]:
        for heading in [0,math.pi/2,math.pi]:
            for h in [.1,1,5,20]:
                zz=np.zeros((len(xs),9));zz[:,0]=xs;zz[:,2]=heading;zz[:,[3,5]]=speed
                values=evaluate(net,zz,-h,args.device,False)
                edges=np.flatnonzero((values[:-1]<=0)&(values[1:]>0))
                roots=[float(xs[i]-values[i]*(xs[i+1]-xs[i])/(values[i+1]-values[i])) for i in edges]
                boundaries.append(dict(speed=speed,heading=heading,horizon=h,roots=roots))
    summary['positive_x_centerline_boundaries']=boundaries
    # Earlier checkpoints: test the same physical slice rather than different random batches.
    snapshots=[]
    zz=zh[:4096]
    candidate_iterations=[10000,50000,100000,145000,149999,ck['iter']]
    for iteration in dict.fromkeys(candidate_iterations):
        path=Path(args.checkpoint).parent/f'ckpt_{iteration:07d}.pt'
        if not path.exists():
            continue
        nn,_=load(path,args.device)
        aa=evaluate(nn,zz,-20,args.device)
        snapshots.append(dict(iteration=iteration,**residual_summary(aa)))
        del nn
    summary['checkpoint_head_on_comparison']=snapshots
    states=[]
    for heading in [0,math.pi/2,math.pi]:
        for speed in [.4,.8,1.2]:
            for x in [1.05,1.1,1.2,1.5,2,3,5,8]:
                for y in [-1,0,1]:
                    states.append([x,y,heading,speed,0,speed,0,0,0])
    states=np.array(states)
    data,_=rollouts(net,states,20,.02,args.device)
    data['initial_states']=states.tolist()
    (out/'rollouts.json').write_text(json.dumps(data,indent=2))
    summary['learned_policy_rollouts']=data['summary']
    summary['rollout_worst_thruster_violation']=data['worst_thruster_violation']
    print('Rollouts',data['summary'],flush=True)
    # Recheck short-range head-on examples at two step sizes and with a simple pursuer.
    selected=np.array([[x,0,math.pi,.8,0,.8,0,0,0] for x in [1.1,1.2,1.5,2,3,5]])
    checks={}
    for mode in ['learned','straight_pursuer']:
        for dt in [.02,.01]:
            d,tr=rollouts(net,selected,2,dt,args.device,mode,True)
            checks[f'{mode}_dt{dt}']=d
            if mode=='learned' and dt==.01:
                traces=np.array(tr)
    summary['short_horizon_checks']=checks
    summary['short_horizon_initial_states']=selected.tolist()
    # Fine plotting grid focuses on the 1 m boundary.
    xx,yy=np.meshgrid(np.linspace(-.5,4,241),np.linspace(-2,2,221))
    zz=np.zeros((xx.size,9));zz[:,0]=xx.ravel();zz[:,1]=yy.ravel();zz[:,2]=math.pi;zz[:,[3,5]]=.8
    maps={h:evaluate(net,zz,-h,args.device,False).reshape(xx.shape) for h in [.1,1,5,20]}
    fig,axes=plt.subplots(2,2,figsize=(12,9),layout='constrained')
    ax=axes[0,0]
    for h,v in maps.items():
        cs=ax.contour(xx,yy,v,levels=[0],colors=[{.1:'#edb120',1:'#0072bd',5:'#77ac30',20:'#a2142f'}[h]])
        cs.collections[0].set_label(f'{h:g} s') if hasattr(cs,'collections') else None
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],color=c,label=f'{h:g} s') for h,c in [( .1,'#edb120'),(1,'#0072bd'),(5,'#77ac30'),(20,'#a2142f')]]
    interval_path=out/'interval_bounds.json'
    if interval_path.exists():
        bounds=json.loads(interval_path.read_text())
        summary['interval_bound_checks']=[{k:v for k,v in b.items() if k!='trace'} for b in bounds]
        if any(b['initial_separation']==1.2 and b['all_control_pairs_captured_by'] is not None for b in bounds):
            ax.plot(1.2,0,'*',color='#663399',markersize=13)
            handles.append(Line2D([0],[0],marker='*',color='#663399',linestyle='',label='All-control capture: 1.2 m'))
    ax.legend(handles=handles,fontsize=8)
    ax.add_patch(plt.Circle((0,0),1,fill=False,linestyle='--',color='black'))
    ax.set(xlabel='Forward separation X (m)',ylabel='Lateral separation Y (m)',title='Predicted head-on boundary: almost no growth')
    ax.set_aspect('equal');ax.grid(alpha=.2)
    ax=axes[0,1]
    ax.bar(['Uniform 9D','Near collision\nlow sway/yaw','Head-on'],
           [summary[k]['vi_abs']['rms'] for k in ['uniform_holdout','near_collision_low_sway_yaw','head_on_holdout']],color=['#7a9eae','#dba24a','#bf4b45'])
    ax.set(yscale='log',ylabel='Held-out HJI-VI residual RMS',title='Average loss hides encounter errors');ax.grid(axis='y',alpha=.2)
    ax=axes[1,0]
    ax.plot(horizons,pa[:,0],'o-',label='Network V at 2 m')
    ax.axhline(0,color='black',linestyle='--',label='Capture threshold')
    ax.set(xlabel='Prediction horizon (s)',ylabel='Predicted value (m)',title='2 m head-on encounter remains labelled safe');ax.legend();ax.grid(alpha=.2)
    ax=axes[1,1]
    for i,x in enumerate(selected[:,0]):
        ax.plot(traces[:,i,0],traces[:,i,1],label=f'Initial {x:g} m')
    ax.axhline(1,color='black',linestyle='--',label='Collision radius')
    ax.set(xlabel='Elapsed time (s)',ylabel='Separation (m)',title='Learned policies: 2 s horizon, stop at capture')
    ax.legend(ncol=2,fontsize=8);ax.grid(alpha=.2)
    fig.savefig(out/'validation_overview.png',dpi=160);plt.close(fig)
    np.savez_compressed(out/'diagnostics.npz',uniform=a,operational=ao,head_on=ah,
                        horizons=horizons,values_by_horizon=vv,centerline_x=xs)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print('Saved',out,flush=True)


if __name__=='__main__':
    main()
