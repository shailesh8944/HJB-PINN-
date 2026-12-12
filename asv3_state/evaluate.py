"""Compare a trained PINN zero contour with the published Merz barrier.

The analytical curve is generated independently from the MATLAB formulas in
arch-2020-benchmark/Code/Analytic/EvaderOrigin.  It is never imported by train.py.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import root
import matplotlib.pyplot as plt

from asv_problem import (BETA, HORIZON, PHYSICAL_HORIZON_S, STATE_HI,
                         STATE_LO, TURN_RADIUS_M)
from model import DeepReachReferenceValue, ExactBoundaryValue


def cross_xy(cases, theta, beta, left, t):
    if left and cases[0] == 1:
        x=1-2*np.cos(t)+np.cos(theta)-(beta+2*t-2*np.pi-theta)*np.sin(t)
        y=2*np.sin(t)-np.sin(theta)-(beta+2*t-2*np.pi-theta)*np.cos(t)
    elif left:
        x=1-np.cos(t)-beta*np.sin(np.pi+theta/2)-np.cos(theta-t)+np.cos(theta)
        y=np.sin(t)-beta*np.cos(np.pi+theta/2)+np.sin(theta-t)-np.sin(theta)
    elif cases[1] == 1:
        x=2*np.cos(t)-1-np.cos(theta)+(beta+2*t+theta)*np.sin(t)
        y=2*np.sin(t)+np.sin(theta)-(beta+2*t+theta)*np.cos(t)
    else:
        x=-1+np.cos(theta)+(beta-theta)*np.sin(t)
        y=-np.sin(theta)-(beta-theta)*np.cos(t)
    return np.array([x,y])


def crossover(theta, beta=BETA):
    cases=[1,1]; guess=[2.3,2.4]
    def solve(): return root(lambda q: cross_xy(cases,theta,beta,1,q[0])-cross_xy(cases,theta,beta,0,q[1]),guess)
    sol=solve().x; t2p,t2m=sol; t1p=2*t2p-(2*np.pi+theta); t1m=2*t2m+theta; psi=0.
    if t1p < 0:
        cases[:]=[2,1]; guess[:]=[1.6,2.3]; sol=solve().x; t2p,t2m=sol; t1p=0.; t1m=2*t2m+theta; psi=np.pi+theta/2-t2p
    elif t1m > t2m:
        cases[:]=[1,2]; guess[:]=[1.6,2.3]; sol=solve().x; t2p,t2m=sol; t1p=2*t2p-(2*np.pi+theta); t1m=-theta; psi=0.
    if t1m > t2m:
        cases[:]=[2,2]; guess[:]=[1.,1.7]; sol=solve().x; t2p,t2m=sol; t1p=0.; t1m=-theta; psi=np.pi+theta/2-t2p
    return np.array(cases), dict(t1p=t1p,t1m=t1m,t2p=t2p,t2m=t2m,psi=psi), cross_xy(cases,theta,beta,1,t2p)


def traj(kind, sigma, z, t):
    x,y,th=z; tt=np.asarray(t); ths=th+(2*sigma*tt if kind==1 else 0*tt if kind==2 else sigma*tt)
    if kind==1:
        xs=x*np.cos(tt)+sigma*(1-np.cos(tt)+y*np.sin(tt)+np.cos(ths)-np.cos(th+sigma*tt))
        ys=y*np.cos(tt)+np.sin(tt)-sigma*(x*np.sin(tt)+np.sin(ths)-np.sin(th+sigma*tt))
    elif kind==2:
        xs=x*np.cos(tt)+sigma*(1-np.cos(tt)+y*np.sin(tt)-np.cos(th)+np.cos(th+sigma*tt))
        ys=y*np.cos(tt)+np.sin(tt)-sigma*(x*np.sin(tt)-np.sin(th)+np.sin(th+sigma*tt))
    else:
        xs=x*np.cos(tt)-tt*np.sin(ths)+sigma*(1-np.cos(tt)+y*np.sin(tt))
        ys=y*np.cos(tt)-tt*np.cos(ths)+np.sin(tt)-sigma*x*np.sin(tt)
    return np.column_stack((xs,ys,((ths+np.pi)%(2*np.pi))-np.pi))


def two_stage(k1,k2,s1,s2,t1,t2,z):
    mid=traj(k1,s1,z,np.array([t1]))[-1]
    return traj(k2,s2,mid,np.array([t2-t1]))[-1]


def barrier(theta, beta=BETA, step=.025):
    """Direct Python translation of the published MATLAB barrier construction."""
    # MATLAB accepts negative theta slices. Reflect positive slices by symmetry.
    reflected=theta>0; th=-theta if reflected else theta
    cases,p,_=crossover(th,beta); right=[]; left=[]
    if cases[1]==2:
        ts=np.arange(0,p['t2m']-p['t1m']+step,step); mid=traj(3,-1,[0,-beta,0],np.array([p['t1m']]))[-1]
        right.extend(traj(2,-1,mid,ts)[::-1].tolist())
    if cases[1] in (1,2):
        for t1 in np.r_[np.arange(p['t1m'],0,-step),0.]:
            t2=.5*(t1-th); right.append(two_stage(3,1,-1,-1,t1,t2,[0,-beta,0]).tolist())
        for psi in np.r_[np.arange(-step,th/2,-step),th/2]:
            t2=.5*(-th+2*psi); z=[-beta*np.sin(psi),-beta*np.cos(psi),2*psi]
            right.append(traj(1,-1,z,np.array([t2]))[-1].tolist())
    if cases[0]==1:
        for t1 in np.r_[np.arange(p['t1p'],0,-step),0.]:
            t2=.5*(t1+2*np.pi+th); left.append(two_stage(3,1,1,1,t1,t2,[0,-beta,0]).tolist())
    if cases[0] in (1,2):
        for psi in np.r_[np.arange(p['psi'],np.pi+th/2,step),np.pi+th/2]:
            t2=.5*(2*np.pi+th-2*psi); z=[-beta*np.sin(psi),-beta*np.cos(psi),2*psi]
            left.append(traj(1,1,z,np.array([t2]))[-1].tolist())
    right=np.asarray(right); left=np.asarray(left)
    # MATLAB closes the barrier with the active arc of the capture circle.
    psi_m=np.arctan(left[-1,1]/left[-1,0]); psi_p=psi_m-np.pi
    psi=np.linspace(psi_p,psi_m,max(3,int(np.ceil((psi_m-psi_p)/(3*step)))+1))
    circle=np.column_stack((beta*np.cos(psi),beta*np.sin(psi),np.full_like(psi,th)))
    # The MATLAB source uses (cross-track, along-track).  Our HJI dynamics use
    # (along-track, cross-track), so swap x and y.  Reflection is in MATLAB x.
    if reflected:
        right[:,0]*=-1; left[:,0]*=-1; circle[:,0]*=-1
    separator=np.full((1,3),np.nan)
    pts=np.vstack((right,separator,left,separator,circle))
    return pts[:,[1,0]]


def main():
    p=argparse.ArgumentParser(); p.add_argument("checkpoint",type=Path); p.add_argument("--out",type=Path,default=Path("results/comparison")); p.add_argument("--n",type=int,default=401)
    p.add_argument("--horizon",type=float,default=HORIZON,
                   help="remaining-time slice to plot; use the active curriculum horizon for intermediate checkpoints")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True); ck=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
    is_reference=ck.get("method")=="deepreach_reference"
    model=DeepReachReferenceValue() if is_reference else ExactBoundaryValue()
    model.load_state_dict(ck["net"]); model.eval()
    history=ck.get("history",[])
    if history:
        steps=np.array([h["step"] for h in history]); fig_h,ax_h=plt.subplots(2,1,figsize=(8,6),sharex=True)
        if is_reference:
            ax_h[0].plot(steps,[h["vi_mean"] for h in history],label="held batch HJI-VI")
            ax_h[0].plot(steps,[h["vi_p95"] for h in history],label="batch HJI-VI p95")
        else:
            ax_h[0].plot(steps,[h["loss"] for h in history],label="total")
            ax_h[0].plot(steps,[h["vi"] for h in history],label="HJI-VI")
            ax_h[0].plot(steps,[h["obstacle_tail"] for h in history],label="obstacle tail",alpha=.8)
            ax_h[0].plot(steps,[h["monotonic_tail"] for h in history],label="monotonic tail",alpha=.8)
        ax_h[0].set_yscale("symlog",linthresh=1e-5); ax_h[0].set_ylabel("loss"); ax_h[0].grid(alpha=.2); ax_h[0].legend(ncol=2)
        ax_h[1].plot(steps,[h["horizon"] for h in history],color="tab:purple")
        ax_h[1].set(xlabel="training step",ylabel="active horizon"); ax_h[1].grid(alpha=.2)
        fig_h.suptitle(f"Reduced ASV DeepReach training, seed {ck.get('seed','?')}"); fig_h.tight_layout()
        fig_h.savefig(a.out/"training.png",dpi=180); plt.close(fig_h)
    xs=np.linspace(STATE_LO[0],STATE_HI[0],a.n); ys=np.linspace(STATE_LO[1],STATE_HI[1],a.n); X,Y=np.meshgrid(xs,ys)
    angles=np.linspace(-3*np.pi/4,3*np.pi/4,7); fig,axes=plt.subplots(1,7,figsize=(18,3),sharex=True,sharey=True); metrics=[]
    for ax,th in zip(axes,angles):
        z=torch.tensor(np.column_stack((X.ravel(),Y.ravel(),np.full(X.size,th))),dtype=torch.float32)
        model_time=a.horizon if is_reference else -a.horizon
        with torch.no_grad(): v=model(torch.cat((z,torch.full((len(z),1),model_time)),1)).numpy().reshape(X.shape)
        cs=ax.contour(X,Y,v,[0],colors="tab:red"); ana=barrier(float(th)); ax.plot(ana[:,0],ana[:,1],"k--",lw=1.3)
        # symmetric Chamfer distance between sampled analytical and PINN contours
        pred=np.vstack([path.vertices for path in cs.get_paths()]) if cs.get_paths() else np.empty((0,2))
        ana_finite=ana[np.isfinite(ana).all(1)]
        if len(pred):
            from scipy.spatial import cKDTree
            analytical_to_pinn=cKDTree(pred).query(ana_finite)[0]
            pinn_to_analytical=cKDTree(ana_finite).query(pred)[0]
            d=.5*(analytical_to_pinn.mean()+pinn_to_analytical.mean())
            p95=max(np.quantile(analytical_to_pinn,.95),np.quantile(pinn_to_analytical,.95))
        else: d=p95=float("inf"); analytical_to_pinn=pinn_to_analytical=np.array([float("inf")])
        metrics.append({"theta_deg":float(np.degrees(th)),"symmetric_chamfer":float(d),
            "symmetric_chamfer_m":float(d*TURN_RADIUS_M),
            "analytical_to_pinn_mean":float(analytical_to_pinn.mean()),
            "pinn_to_analytical_mean":float(pinn_to_analytical.mean()),
            "symmetric_p95":float(p95),"symmetric_p95_m":float(p95*TURN_RADIUS_M)})
        ax.set_title(f"{np.degrees(th):.0f}°"); ax.set_aspect("equal"); ax.grid(alpha=.2)
    label="paper DeepReach reference" if is_reference else "current ASV PINN"
    axes[0].set_ylabel("y/R"); [ax.set_xlabel("x/R") for ax in axes]
    physical_s=a.horizon/HORIZON*PHYSICAL_HORIZON_S
    fig.suptitle(f"Reduced ASV at {physical_s:g} s: analytical Merz (black dashed), {label} (red)"); fig.tight_layout()
    fig.savefig(a.out/"contours.png",dpi=180); (a.out/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    summary={"physical_horizon_s":physical_s,"normalized_horizon":a.horizon,
        "turn_radius_m":TURN_RADIUS_M,"mean_symmetric_contour_error_R":float(np.mean([m["symmetric_chamfer"] for m in metrics])),
        "mean_symmetric_contour_error_m":float(np.mean([m["symmetric_chamfer_m"] for m in metrics])),
        "worst_slice_mean_error_R":float(np.max([m["symmetric_chamfer"] for m in metrics])),
        "mean_p95_error_R":float(np.mean([m["symmetric_p95"] for m in metrics]))}
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__": main()
