"""Independent global-coordinate NumPy rollout and restricted open-loop game.

This enumerates a finite strategy matrix; its lower/upper values describe ONLY
that restricted matrix game, not certified bounds on the feedback vessel game.
"""
import itertools
import math
import numpy as np
from config import M11, M22, M23, M32, M33, DELTA, FMAX, ALPHA_U, ALPHA_R, STATE_LO, STATE_HI
from hydrodynamics import TA
from pilot_core import ROOT, dump


def acceleration(nu, action):
    u, v, r = nu.T
    # Explicit independent feature assembly; coefficients remain frozen.
    xf = [u,u*u,v*v,r*r,v*r,u**3,u*v*v,u*r*r,u*v*r,np.abs(u)*u]
    yf = [v,r,u*v,u*r,v**3,r**3,u*u*v,u*u*r,v*v*r,v*r*r,np.abs(v)*v,u*np.abs(v)]
    nf = [v,r,u*v,u*r,v**3,r**3,u*u*v,u*u*r,v*v*r,v*r*r,np.abs(r)*r,u*np.abs(r)]
    xkeys = ['Dx_u','Dx_u2','Dx_v2','Dx_r2','Dx_vr','Dx_u3','Dx_uv2','Dx_ur2','Dx_uvr','Dx_absu_u']
    ykeys = ['Dy_v','Dy_r','Dy_uv','Dy_ur','Dy_v3','Dy_r3','Dy_u2v','Dy_u2r','Dy_v2r','Dy_vr2','Dy_absv_v','Dy_u_absv']
    nkeys = ['Dn_v','Dn_r','Dn_uv','Dn_ur','Dn_v3','Dn_r3','Dn_u2v','Dn_u2r','Dn_v2r','Dn_vr2','Dn_absr_r','Dn_u_absr']
    x = -sum(TA[k]*a for k,a in zip(xkeys,xf)) + action[:,0]
    y = -sum(TA[k]*a for k,a in zip(ykeys,yf))
    n = -sum(TA[k]*a for k,a in zip(nkeys,nf)) + action[:,1]
    return np.stack((x/M11, (M33*y-M23*n)/DELTA, (-M32*y+M22*n)/DELTA),1)


def rhs_global(s, a):
    psi, u, v, r = s[:,2], s[:,3], s[:,4], s[:,5]
    return np.column_stack((u*np.cos(psi)-v*np.sin(psi),u*np.sin(psi)+v*np.cos(psi),r,acceleration(s[:,3:],a)))


def step_global(s,a,h):
    a1=rhs_global(s,a); a2=rhs_global(s+h*a1/2,a)
    a3=rhs_global(s+h*a2/2,a); a4=rhs_global(s+h*a3,a)
    return s+h*(a1+2*a2+2*a3+a4)/6


def to_global(z):
    p=np.column_stack((np.zeros((len(z),3)),z[:,5],z[:,6],z[:,8]))
    e=np.column_stack((z[:,:3],z[:,3],z[:,4],z[:,7]))
    return p,e


def relative(p,e):
    delta=e[:,:2]-p[:,:2]; c=np.cos(p[:,2]); s=np.sin(p[:,2])
    angle=e[:,2]-p[:,2]
    return np.column_stack((c*delta[:,0]+s*delta[:,1],-s*delta[:,0]+c*delta[:,1],
                            np.arctan2(np.sin(angle),np.cos(angle)),e[:,3],e[:,4],p[:,3],p[:,4],e[:,5],p[:,5]))


def simulate(z, ps, es, horizon, dt):
    p,e=to_global(z); cost=np.linalg.norm(z[:,:2],axis=1)-1
    valid=np.ones(len(z),bool); count=math.ceil(horizon/dt-1e-9); h=horizon/count
    for k in range(count):
        j=min(ps.shape[1]-1,int(k*ps.shape[1]/count))
        ap=ps[:,j]*[ALPHA_U,ALPHA_R]+[FMAX,0]
        ae=es[:,j]*[ALPHA_U,ALPHA_R]+[FMAX,0]
        p=step_global(p,ap,h); e=step_global(e,ae,h)
        state=relative(p,e)
        valid &= np.isfinite(state).all(1) & (state>=np.array(STATE_LO)-1e-8).all(1) & (state<=np.array(STATE_HI)+1e-8).all(1)
        cost=np.minimum(cost,np.linalg.norm(e[:,:2]-p[:,:2],axis=1)-1)
    return cost,valid,relative(p,e)


def run_audit(out):
    # Include reduced/centre straight thrust to avoid confounding yaw with braking.
    controls=np.array([[1.,0.],[0.,1.],[0.,-1.],[-1.,0.],[0.,0.]])
    codes=list(itertools.product(range(5),repeat=2))
    strategies=np.array([[controls[j] for j in code] for code in codes])
    n=len(strategies); ps=np.repeat(strategies,n,axis=0); es=np.tile(strategies,(n,1,1))
    reports=[]
    for speed,heading in itertools.product((0.,.8),(180.,179.,181.)):
        z=np.array([4.,0.,math.radians(heading),speed,0.,speed,0.,0.,0.])
        states=np.repeat(z[None],n*n,axis=0)
        for horizon in (.5,1.,1.5):
            coarse,ok,_=simulate(states,ps,es,horizon,.05)
            fine,fok,_=simulate(states,ps,es,horizon,.02)
            if not (ok&fok).all(): raise RuntimeError('restricted anchor strategies left domain')
            matrix=fine.reshape(n,n)
            # rows minimize, columns maximize: finite open-loop upper/lower only.
            upper=matrix.max(1).min(); lower=matrix.min(0).max()
            reports.append({'speed':speed,'heading_deg':heading,'horizon':horizon,
                            'restricted_lower':float(lower),'restricted_upper':float(upper),
                            'pursuer_straight_penalty':float(matrix[0].max()-upper),
                            'evader_straight_penalty':float(lower-matrix[:,0].min()),
                            'evader_best_straight_penalty':float(lower-matrix[:,[j for j,c in enumerate(codes) if all(v in (0,3,4) for v in c)]].min(0).max()),
                            'dt_error_max':float(np.abs(coarse-fine).max()),
                            'pursuer_best_sequence':codes[int(matrix.max(1).argmin())],
                            'evader_best_sequence':codes[int(matrix.min(0).argmax())]})
    result={'qualification':'restricted finite open-loop game diagnostic; cannot settle feedback optimality or a true-value cusp',
            'strategy_codes':{'0':'maximum surge, zero yaw','1':'centre surge, positive maximum yaw','2':'centre surge, negative maximum yaw','3':'minimum surge, zero yaw','4':'centre surge, zero yaw'},
            'strategies_per_player':n,'reports':reports}
    dump(out,result)
    return result


if __name__=='__main__':
    (ROOT/'verification').mkdir(exist_ok=True)
    run_audit(ROOT/'verification'/'anchor_audit.json')
