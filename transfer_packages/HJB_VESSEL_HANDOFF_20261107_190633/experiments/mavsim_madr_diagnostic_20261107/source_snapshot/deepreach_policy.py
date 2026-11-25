"""NumPy inference, exact input gradient, Isaacs controls and T200 allocation.

Optional exact reflection symmetrisation (DEEPREACH_SYMMETRISE=1): the learned
costate's heading/velocity block violates port-starboard antisymmetry by
60-104% of its own magnitude, and the pursuer yaw branch is decided almost
entirely by that block (sigma_yaw = 0.35170*lam_r - 0.00918*lam_v).  Averaging
the value over the state and its mirror removes the antisymmetric error mode
exactly, with no retraining and no new export:

    V_sym(z,t)      = ( V(z,t) + V(Rz,t) ) / 2
    grad V_sym(z,t) = ( grad V(z,t) + R grad V(Rz,t) ) / 2

This is the NumPy twin of Deep reachability/equivariant_value.py and is
cross-checked against it.  It costs one extra forward+gradient pass.

The frozen-plant MAVSIM configuration sets the two parity-breaking regressors
to zero and disables a separate Coriolis term.  Functional tests must still
record that MAVSIM's added-mass derivation and buoyancy parameters have not yet
been independently matched to the training plant.
"""
from pathlib import Path
import json, math, os
import numpy as np

# Sign of each relative-state component under the port/starboard reflection
# [x, y, psi, u_e, v_e, u_i, v_i, r_e, r_i]: +1 even, -1 odd.
REFLECT = np.array([1., -1., -1., 1., -1., 1., -1., -1., -1.])

ARM=0.21
FMAX=1.82*9.80665
M11,M22,M33,M23,M32=21.7200,29.2140,2.8632,0.7620,0.7620
DELTA=M22*M33-M23*M32
ALPHA_U=FMAX/math.sqrt(2.0); ALPHA_R=ARM*FMAX/math.sqrt(2.0)
SIG0,SIG1=ALPHA_U**2,ALPHA_R**2
EPS_H=1e-6
R_COLLIDE=1.0
RHO=1000.0; PROP_DIAMETER=0.0762; KT_AHEAD=0.435
RPM_MAX=2128.0
RPM_AT_FMAX=60*math.sqrt(FMAX/(RHO*PROP_DIAMETER**4*KT_AHEAD))

def wrap(a): return math.atan2(math.sin(a),math.cos(a))

class DeepReachPolicy:
    def __init__(self,path=None,symmetrise=None):
        path=Path(path or Path(__file__).with_name('model_step34.npz'))
        # A comma-separated list loads an ENSEMBLE. The accepted model is a
        # 6-network value ensemble; no single seed passes the gates (seed spread
        # is 16 points of commanded turn direction). Averaging is exact here:
        # V = ell + t*mean(N_i) and grad V = grad_ell + t*mean(grad N_i), since
        # ell and the t factor are shared and differentiation is linear.
        paths=[Path(q) for q in str(path).split(',')]
        self.members=[]
        for q in paths:
            d=np.load(q,allow_pickle=False)
            self.members.append(dict(
                lo=d['lo'].astype(np.float64), hi=d['hi'].astype(np.float64),
                ws=[d[f'w{i}'].astype(np.float64) for i in range(4)],
                bs=[d[f'b{i}'].astype(np.float64) for i in range(4)],
                nonneg=bool(int(d['nonneg'])) if 'nonneg' in d.files else False,
                meta=json.loads(str(d['metadata_json']))))
        m0=self.members[0]
        self.lo=m0['lo']; self.hi=m0['hi']; self.meta=m0['meta']
        self.meta['n_members']=len(self.members)
        self.meta['member_paths']=[str(q) for q in paths]
        hs={m['meta']['horizon_s'] for m in self.members}
        if len(hs)!=1: raise ValueError(f'members disagree on horizon_s: {hs}')
        if symmetrise is None:
            symmetrise=os.environ.get('DEEPREACH_SYMMETRISE','0') not in ('0','','false','False')
        required={bool(m['meta'].get('reflection_required',False)) for m in self.members}
        if len(required)>1: raise ValueError('mixed intrinsic reflection models unsupported')
        self.symmetrise=bool(symmetrise) or True in required

    def value_gradient(self,z,remaining_s):
        """Value and costate, exactly reflection-equivariant when symmetrise is set."""
        v,g=self._raw_value_gradient(z,remaining_s)
        if not self.symmetrise: return v,g
        zr=np.asarray(z,dtype=np.float64).reshape(9)*REFLECT
        vr,gr=self._raw_value_gradient(zr,remaining_s)
        return 0.5*(v+vr), 0.5*(g+REFLECT*gr)

    def values(self,z,remaining_s):
        """Batched value-only inference for controller lookahead candidates."""
        z=np.asarray(z,dtype=np.float64).reshape(-1,9)
        rem=np.broadcast_to(np.asarray(remaining_s,dtype=np.float64), (len(z),))
        def raw(zz):
            t=-np.clip(rem,0,self.meta['horizon_s']); x=np.c_[zz,t]; ns=[]
            for M in self.members:
                xs=2*(x-M['lo'])/(M['hi']-M['lo'])-1
                f=[]
                for i in range(10):
                    if i==2: f.extend((np.cos(x[:,i]),np.sin(x[:,i])))
                    else: f.append(xs[:,i])
                h=np.stack(f,axis=1)
                for i in range(3): h=np.sin(30*(h@M['ws'][i].T+M['bs'][i]))
                n=(h@M['ws'][3].T+M['bs'][3]).reshape(-1)
                if M['nonneg']: n=np.logaddexp(0,n)
                ns.append(n)
            ell=np.hypot(zz[:,0],zz[:,1])-R_COLLIDE
            return ell+t*np.mean(ns,axis=0)
        v=raw(z)
        if self.symmetrise: v=.5*(v+raw(z*REFLECT))
        return v

    def _member_correction(self,M,x,t):
        """N and dN/dz for one member. N = softplus(raw) when the member sets it."""
        lo,hi,ws,bs=M['lo'],M['hi'],M['ws'],M['bs']
        xs=2*(x-lo)/(hi-lo)-1; f=[]
        for i in range(10):
            if i==2: f.extend((math.cos(x[i]),math.sin(x[i])))
            else: f.append(xs[i])
        h=np.asarray(f); pre=[]
        for i in range(3):
            a=ws[i]@h+bs[i]; pre.append(a); h=np.sin(30*a)
        raw=float((ws[3]@h+bs[3]).item())
        gh=ws[3][0].copy()
        if M['nonneg']:
            # N = log1p(exp(raw)) >= 0, so dN/draw = sigmoid(raw). Omitting this
            # chain factor gives a wrong costate and therefore a wrong command.
            n=math.log1p(math.exp(-abs(raw)))+max(raw,0.0)      # stable softplus
            gh=gh*(1.0/(1.0+math.exp(-raw)))
        else:
            n=raw
        for i in range(2,-1,-1):
            ga=gh*(30*np.cos(30*pre[i])); gh=ga@ws[i]
        gf=gh; gx=np.zeros(10); k=0
        for i in range(10):
            if i==2:
                gx[i]=gf[k]*(-math.sin(x[i]))+gf[k+1]*math.cos(x[i]); k+=2
            else:
                gx[i]=gf[k]*(2/(hi[i]-lo[i])); k+=1
        return n, gx

    def _raw_value_gradient(self,z,remaining_s):
        z=np.asarray(z,dtype=np.float64).reshape(9); t=-float(np.clip(remaining_s,0,self.meta['horizon_s'])); x=np.r_[z,t]
        ns=[]; gxs=[]
        for M in self.members:
            n,gx=self._member_correction(M,x,t); ns.append(n); gxs.append(gx)
        n=float(np.mean(ns)); gx=np.mean(gxs,axis=0)
        r=max(math.hypot(z[0],z[1]),1e-12); ell=r-R_COLLIDE
        grad_ell=np.zeros(9); grad_ell[0]=z[0]/r; grad_ell[1]=z[1]/r
        return ell+t*n, grad_ell+t*gx[:9]

    @staticmethod
    def controls(p):
        p=np.asarray(p)
        ci0=p[5]/M11; ci1=(M22*p[8]-M23*p[6])/DELTA
        ce0=p[3]/M11; ce1=(M22*p[7]-M23*p[4])/DELTA
        ri=math.sqrt(SIG0*ci0*ci0+SIG1*ci1*ci1+EPS_H); re=math.sqrt(SIG0*ce0*ce0+SIG1*ce1*ce1+EPS_H)
        pursuer=np.array([FMAX-SIG0*ci0/ri,-SIG1*ci1/ri])
        evader=np.array([FMAX+SIG0*ce0/re, SIG1*ce1/re])
        return pursuer,evader

    @staticmethod
    def allocate(tau):
        port=np.clip(tau[0]/2+tau[1]/(2*ARM),0,FMAX)
        stbd=np.clip(tau[0]/2-tau[1]/(2*ARM),0,FMAX)
        return float(port),float(stbd)

    @staticmethod
    def force_to_rpm(force):
        rpm=60*math.sqrt(max(0,float(force))/(RHO*PROP_DIAMETER**4*KT_AHEAD))
        return min(RPM_MAX,rpm)

    def command(self,z,remaining_s):
        v,g=self.value_gradient(z,remaining_s); tp,te=self.controls(g)
        pp,ps=self.allocate(tp); ep,es=self.allocate(te)
        return {'value':v,'gradient':g,'pursuer_tau':tp,'evader_tau':te,'pursuer_force':(pp,ps),'evader_force':(ep,es),'pursuer_rpm':(self.force_to_rpm(pp),self.force_to_rpm(ps)),'evader_rpm':(self.force_to_rpm(ep),self.force_to_rpm(es))}

def relative_state(pursuer,evader):
    pi=float(pursuer.euler_angles.z); pe=float(evader.euler_angles.z); c,s=math.cos(pi),math.sin(pi)
    dx=float(evader.position.x-pursuer.position.x); dy=float(evader.position.y-pursuer.position.y)
    return np.array([c*dx+s*dy,-s*dx+c*dy,wrap(pe-pi),float(evader.linear_velocity.x),float(evader.linear_velocity.y),float(pursuer.linear_velocity.x),float(pursuer.linear_velocity.y),float(evader.angular_velocity.z),float(pursuer.angular_velocity.z)])
