#!/usr/bin/env python3
"""Verify the 2-pursuer/1-evader 15D reach-avoid derivation (DERIVATION.md, checks V1-V8).

Runs the ACTUAL frozen 9D source (madr_3s_20261108/source) for the plant and the 9D
reference, through a tiny NumPy stand-in for torch (the torch runtimes are gone).
Pass thresholds were fixed in DERIVATION.md section 10 before this was run.
Usage: python3 verify_derivation.py   -> prints a table and writes results.json
"""
import json, math, sys, types
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[0] / 'madr_3s_20261108' / 'source'

# --- NumPy stand-in for the few torch calls used by config/hydrodynamics/vessel_dynamics.drift0
class Arr(np.ndarray):
    def abs(self): return np.abs(self)
def A(x): return np.asarray(x, dtype=float).view(Arr)
_t = types.ModuleType('torch')
_t.cos, _t.sin, _t.sqrt, _t.empty_like = np.cos, np.sin, np.sqrt, np.empty_like
_t.Tensor = np.ndarray
sys.modules['torch'] = _t
sys.path.insert(0, str(SRC))
import config as C                      # noqa: E402
from hydrodynamics import nu_dot0       # noqa: E402
import vessel_dynamics as VD9           # noqa: E402

M11, M22, M23, DELTA = C.M11, C.M22, C.M23, C.DELTA
FMAX, ARM, AU, AR, S0, S1, EPS = C.FMAX, C.ARM, C.ALPHA_U, C.ALPHA_R, C.SIG0, C.SIG1, C.EPS_H
RC, RPP = 1.0, 1.5                      # simulation-only defaults (DERIVATION.md section 11)
rng = np.random.default_rng(20261207)
results = {}

def record(cid, value, passed, note=''):
    results[cid] = dict(value=float(value) if value is not None else None, passed=bool(passed), note=note)
    print(f"{cid:4s} {'PASS' if passed else 'FAIL'}  {value:10.3e}  {note}")

# ---------------------------------------------------------------- 15D model
IXE, IYE, IX2, IY2, ITE, IT2 = range(6)
NU = {1: slice(6, 9), 2: slice(9, 12), 'E': slice(12, 15)}

def wrap(a): return np.arctan2(np.sin(a), np.cos(a))

def nudot(nu, tau):
    """Body acceleration of one boat: f0(nu) + G tau.  nu (B,3), tau (B,2)."""
    du, dv, dr = nu_dot0(A(nu[:, 0]), A(nu[:, 1]), A(nu[:, 2]))
    return np.stack([np.asarray(du) + tau[:, 0]/M11,
                     np.asarray(dv) - M23*tau[:, 1]/DELTA,
                     np.asarray(dr) + M22*tau[:, 1]/DELTA], 1)

def f15(z, t1, t2, te):
    """15D relative dynamics (DERIVATION.md section 2)."""
    d = np.empty_like(z)
    u1, v1, r1 = z[:, 6], z[:, 7], z[:, 8]
    for (ix, iy, it, k) in ((IXE, IYE, ITE, 'E'), (IX2, IY2, IT2, 2)):
        uj, vj = z[:, NU[k]][:, 0], z[:, NU[k]][:, 1]
        c, s = np.cos(z[:, it]), np.sin(z[:, it])
        d[:, ix] = uj*c - vj*s - u1 + r1*z[:, iy]
        d[:, iy] = uj*s + vj*c - v1 - r1*z[:, ix]
        d[:, it] = z[:, NU[k]][:, 2] - r1
    d[:, NU[1]] = nudot(z[:, NU[1]], t1)
    d[:, NU[2]] = nudot(z[:, NU[2]], t2)
    d[:, NU['E']] = nudot(z[:, NU['E']], te)
    return d

def ell(z): return np.minimum(np.hypot(z[:, 0], z[:, 1]), np.hypot(z[:, 0]-z[:, 2], z[:, 1]-z[:, 3])) - RC
def gcon(z): return RPP - np.hypot(z[:, 2], z[:, 3])

def cdir(p, k):
    s = NU[k]; pu, pv, pr = p[:, s][:, 0], p[:, s][:, 1], p[:, s][:, 2]
    return pu/M11, (M22*pr - M23*pv)/DELTA

def rho(c0, c1, exact=True):
    """exact: true ellipse support sqrt(s0 c0^2 + s1 c1^2); else the 9D eps-rounded norm."""
    return np.sqrt(S0*c0**2 + S1*c1**2 + (0.0 if exact else EPS))

def H15(z, p, exact=True):
    zero = np.zeros((len(z), 2)); fx = np.full((len(z), 2), 0.0); fx[:, 0] = FMAX
    h = (p * f15(z, fx*0, fx*0, fx*0)).sum(1)          # drift with zero thrust
    for k, sgn in ((1, -1), (2, -1), ('E', +1)):
        c0, c1 = cdir(p, k)
        h += FMAX*c0 + sgn*rho(c0, c1, exact)
    return h

def controls(p):
    out = {}
    for k, sgn in ((1, -1), (2, -1), ('E', +1)):
        c0, c1 = cdir(p, k); r = np.sqrt(S0*c0**2 + S1*c1**2 + EPS)
        out[k] = np.stack([FMAX + sgn*S0*c0/r, sgn*S1*c1/r], 1)
    return out

def sample_z(n):
    lo = [-14, -14, -14, -14, -np.pi, -np.pi] + [-0.2, -0.6, -1.5]*3
    hi = [14, 14, 14, 14, np.pi, np.pi] + [1.2, 0.6, 1.5]*3
    return rng.uniform(lo, hi, size=(n, 15))

def sample_tau(n):
    a = rng.uniform(0, 2*np.pi, n); rr = np.sqrt(rng.uniform(0, 1, n))
    return np.stack([FMAX + AU*rr*np.cos(a), AR*rr*np.sin(a)], 1)

def rk4(f, x, dt):
    k1 = f(x); k2 = f(x+dt/2*k1); k3 = f(x+dt/2*k2); k4 = f(x+dt*k3)
    return x + dt/6*(k1+2*k2+2*k3+k4)

# ---------------------------------------------------------------- V1 symbolic kinematics
import sympy as sp
t = sp.symbols('t')
x1, y1, p1, xj, yj, pj = [sp.Function(n)(t) for n in ('x1', 'y1', 'psi1', 'xj', 'yj', 'psij')]
u1, v1, r1, uj, vj, rj = sp.symbols('u1 v1 r1 uj vj rj')
sub = {sp.Derivative(x1, t): u1*sp.cos(p1)-v1*sp.sin(p1), sp.Derivative(y1, t): u1*sp.sin(p1)+v1*sp.cos(p1),
       sp.Derivative(p1, t): r1, sp.Derivative(xj, t): uj*sp.cos(pj)-vj*sp.sin(pj),
       sp.Derivative(yj, t): uj*sp.sin(pj)+vj*sp.cos(pj), sp.Derivative(pj, t): rj}
Rt = sp.Matrix([[sp.cos(p1), sp.sin(p1)], [-sp.sin(p1), sp.cos(p1)]])
q = Rt * sp.Matrix([xj-x1, yj-y1]); th = pj - p1
qd = q.diff(t).subs(sub); thd = sp.diff(th, t).subs(sub)
X, Y = q[0], q[1]
claim = sp.Matrix([uj*sp.cos(th) - vj*sp.sin(th) - u1 + r1*Y, uj*sp.sin(th) + vj*sp.cos(th) - v1 - r1*X])
diff = [sp.simplify(sp.expand_trig(e)) for e in (qd - claim)] + [sp.simplify(thd - (rj - r1))]
record('V1', sum(1 for e in diff if e != 0), all(e == 0 for e in diff), 'non-zero residual terms (0 = exact)')

# ---------------------------------------------------------------- V2 global vs 15D rollout
def global_rhs(s, taus):
    """s (B,18): per boat [x,y,psi,u,v,r] for boats 1,2,E."""
    d = np.empty_like(s)
    for b in range(3):
        x = s[:, 6*b:6*b+6]; ps, u, v = x[:, 2], x[:, 3], x[:, 4]
        d[:, 6*b] = u*np.cos(ps) - v*np.sin(ps); d[:, 6*b+1] = u*np.sin(ps) + v*np.cos(ps); d[:, 6*b+2] = x[:, 5]
        d[:, 6*b+3:6*b+6] = nudot(x[:, 3:6], taus[b])
    return d

def to_rel(s):
    p1, p2, pe = s[:, 0:2], s[:, 6:8], s[:, 12:14]; c, sn = np.cos(s[:, 2]), np.sin(s[:, 2])
    def rot(d): return np.stack([c*d[:, 0] + sn*d[:, 1], -sn*d[:, 0] + c*d[:, 1]], 1)
    qe, q2 = rot(pe - p1), rot(p2 - p1)
    return np.concatenate([qe, q2, wrap(s[:, 14:15] - s[:, 2:3]), wrap(s[:, 8:9] - s[:, 2:3]),
                           s[:, 3:6], s[:, 9:12], s[:, 15:18]], 1)

def taus_at(tt):   # smooth time-varying controls inside U (zero-order-held per RK4 step)
    a = np.sin(freq*tt + ph)
    return [np.stack([FMAX + 0.7*AU*a[b, :, 0], 0.7*AR*a[b, :, 1]], 1) for b in range(3)]

def v2_err(dt, B=64, horizon=20.0, seed=7):
  global rng
  rng = np.random.default_rng(seed)
  steps = int(round(horizon/dt))
  s = np.zeros((B, 18))
  for b in range(3):
      s[:, 6*b:6*b+2] = rng.uniform(-6, 6, (B, 2)); s[:, 6*b+2] = rng.uniform(-np.pi, np.pi, B)
      s[:, 6*b+3] = rng.uniform(0, 1, B); s[:, 6*b+4] = rng.uniform(-.2, .2, B); s[:, 6*b+5] = rng.uniform(-.5, .5, B)
  z = to_rel(s)
  global freq, ph
  freq = rng.uniform(0.2, 1.5, (3, B, 2)); ph = rng.uniform(0, 2*np.pi, (3, B, 2))
  err = 0.0
  for k in range(steps):
      T = taus_at(k*dt)
      s = rk4(lambda x: global_rhs(x, T), s, dt)
      z = rk4(lambda x: f15(x, T[0], T[1], T[2]), z, dt)
      zr = to_rel(s); dz = zr - z; dz[:, 4:6] = wrap(dz[:, 4:6])
      err = max(err, np.abs(dz).max())
  return err

e_a, e_b = v2_err(0.01), v2_err(0.005)
rng = np.random.default_rng(20261207)
record('V2', e_a, e_a < 1e-6 and e_a/e_b > 10,
       f'dt 0.01: {e_a:.1e}, dt 0.005: {e_b:.1e}, ratio {e_a/e_b:.1f} (RK4 => ~16; exact model => -> 0)')

# ---------------------------------------------------------------- V3a projection onto the real 9D source
n = 20000
z = sample_z(n); t1, t2, te = sample_tau(n), sample_tau(n), sample_tau(n)
d15 = f15(z, t1, t2, te)
idx9 = [IXE, IYE, ITE, 12, 13, 6, 7, 14, 8]          # -> [X,Y,psi,u_e,v_e,u_i,v_i,r_e,r_i]
z9 = A(z[:, idx9])
d9 = np.asarray(VD9.drift0(z9)).copy()
d9[:, C.IUE] += te[:, 0]/M11; d9[:, C.IVE] += -M23*te[:, 1]/DELTA; d9[:, C.IRE] += M22*te[:, 1]/DELTA
d9[:, C.IUI] += t1[:, 0]/M11; d9[:, C.IVI] += -M23*t1[:, 1]/DELTA; d9[:, C.IRI] += M22*t1[:, 1]/DELTA
e3a = np.abs(d15[:, idx9] - d9).max()
record('V3a', e3a, e3a < 1e-12, '15D restricted to P1-E vs actual 9D drift0 + G tau')

# ---------------------------------------------------------------- V3b Hamiltonian reduction + epsilon bias
p9 = rng.normal(size=(n, 9)); p15 = np.zeros((n, 15)); p15[:, idx9] = p9
def H9_exact(z9, p):     # 9D game_hamiltonian with the same exact-at-zero rounding
    a = (p*np.asarray(VD9.drift0(z9))).sum(1)
    ci0, ci1 = p[:, C.IUI]/M11, (M22*p[:, C.IRI] - M23*p[:, C.IVI])/DELTA
    ce0, ce1 = p[:, C.IUE]/M11, (M22*p[:, C.IRE] - M23*p[:, C.IVE])/DELTA
    return a + FMAX*ci0 - rho(ci0, ci1) + FMAX*ce0 + rho(ce0, ce1)
e3b = np.abs(H15(z, p15, True) - H9_exact(z9, p9)).max()
bias = np.mean(H15(z, p15, False) - H15(z, p15, True))
record('V3b', e3b, e3b < 1e-12, f'H15(P2 costate=0) vs H9, exact norm; with 9D eps rounding the offset is {bias:+.6f} = -sqrt(eps)')

# ---------------------------------------------------------------- V4 Hamiltonian vs brute force, Isaacs, feasibility
m = 300
z = sample_z(m); p = rng.normal(size=(m, 15))
th_ = np.linspace(0, 2*np.pi, 3000, endpoint=False)
U = np.stack([FMAX + AU*np.cos(th_), AR*np.sin(th_)], 1)
drift = (p*f15(z, *(np.zeros((m, 2)),)*3)).sum(1)
hb = drift.copy()
for k, op in ((1, np.min), (2, np.min), ('E', np.max)):
    c0, c1 = cdir(p, k); hb += op(c0[:, None]*U[None, :, 0] + c1[:, None]*U[None, :, 1], 1)
e4 = np.abs(H15(z, p, True) - hb).max()
g60 = np.stack([FMAX + AU*np.cos(np.linspace(0, 2*np.pi, 60)), AR*np.sin(np.linspace(0, 2*np.pi, 60))], 1)
gap = 0.0
for i in range(40):
    v = {k: cdir(p[i:i+1], k) for k in (1, 2, 'E')}
    a1 = v[1][0]*g60[:, 0] + v[1][1]*g60[:, 1]; a2 = v[2][0]*g60[:, 0] + v[2][1]*g60[:, 1]
    ae = v['E'][0]*g60[:, 0] + v['E'][1]*g60[:, 1]
    J = a1[:, None, None] + a2[None, :, None] + ae[None, None, :]          # (P1, P2, E)
    gap = max(gap, abs(J.max(2).min() - J.min((0, 1)).max()))
uc = controls(p)
def outside(tau):
    Fp = tau[:, 0]/2 + tau[:, 1]/(2*ARM); Fs = tau[:, 0]/2 - tau[:, 1]/(2*ARM)
    return float(np.maximum(np.clip(-np.minimum(Fp, Fs), 0, None), np.clip(np.maximum(Fp, Fs) - FMAX, 0, None)).max())
viol = max(outside(uc[k]) for k in uc)
zz = sample_z(n); pp = rng.normal(size=(n, 15)); pp[:n//2, 9:12] = 0.0     # half with P2 costate = 0
epsdev = np.abs(H15(zz, pp, False) - H15(zz, pp, True)).max()
ok4 = e4 < 1e-4 and gap < 1e-10 and viol <= 1e-9 and epsdev <= 3*math.sqrt(EPS) + 1e-12
record('V4', e4, ok4, f'H vs brute force; minmax-maxmin gap {gap:.1e}; diamond violation {viol:.1e} N; '
       f'9D-eps rounding moves H by <= {epsdev:.2e} (bound 3 sqrt(eps) = {3*math.sqrt(EPS):.1e})')

# ---------------------------------------------------------------- V5 reflection
Sd = np.array([1, -1, 1, -1, -1, -1, 1, -1, -1, 1, -1, -1, 1, -1, -1.])
St = np.array([1, -1.])
z = sample_z(n); t1, t2, te = sample_tau(n), sample_tau(n), sample_tau(n); p = rng.normal(size=(n, 15))
e5 = max(np.abs(f15(z*Sd, t1*St, t2*St, te*St) - Sd*f15(z, t1, t2, te)).max(),
         np.abs(ell(z*Sd) - ell(z)).max(), np.abs(gcon(z*Sd) - gcon(z)).max(),
         np.abs(H15(z*Sd, p*Sd) - H15(z, p)).max())
record('V5', e5, e5 < 1e-12, 'f equivariant; ell, g, H invariant under port/starboard reflection')

# ---------------------------------------------------------------- V6 pursuer exchange
def Pi(z):
    c, s_ = np.cos(z[:, IT2]), np.sin(z[:, IT2])
    def rT(x, y): return c*x + s_*y, -s_*x + c*y
    xe, ye = rT(z[:, IXE] - z[:, IX2], z[:, IYE] - z[:, IY2]); x2, y2 = rT(-z[:, IX2], -z[:, IY2])
    o = z.copy(); o[:, IXE], o[:, IYE], o[:, IX2], o[:, IY2] = xe, ye, x2, y2
    o[:, ITE] = wrap(z[:, ITE] - z[:, IT2]); o[:, IT2] = wrap(-z[:, IT2])
    o[:, NU[1]], o[:, NU[2]] = z[:, NU[2]], z[:, NU[1]]
    return o
z = sample_z(n)
e6a = max(np.abs(Pi(Pi(z)) - z).max(), np.abs(ell(Pi(z)) - ell(z)).max(), np.abs(gcon(Pi(z)) - gcon(z)).max())
def v6_err(dt):
    r = np.random.default_rng(11)
    z = sample_z(64); z[:, 6:15] *= 0.5; zp = Pi(z); e = 0.0
    for k in range(int(round(20.0/dt))):
        T = taus_at(k*dt)
        z = rk4(lambda x: f15(x, T[0], T[1], T[2]), z, dt)
        zp = rk4(lambda x: f15(x, T[1], T[0], T[2]), zp, dt)
        dz = Pi(z) - zp; dz[:, 4:6] = wrap(dz[:, 4:6]); e = max(e, np.abs(dz).max())
    return e
st = rng.bit_generator.state; e6b = v6_err(0.01); rng.bit_generator.state = st; e6c = v6_err(0.005)
record('V6', e6a, e6a < 1e-12 and e6b < 1e-6 and e6b/e6c > 10,
       f'Pi o Pi = id, ell/g invariant ({e6a:.1e}); rollout equivariance dt 0.01: {e6b:.1e}, '
       f'dt 0.005: {e6c:.1e}, ratio {e6b/e6c:.1f}')

# ---------------------------------------------------------------- V7 event semantics
def functional(L, G):   # Fisac Eq. 4, discrete
    return min(max(L[k], max(G[:k+1])) for k in range(len(L)))
def recursion(L, G):
    v = max(L[-1], G[-1])
    for k in range(len(L)-2, -1, -1):
        v = max(G[k], min(L[k], v))
    return v
mism = 0
for _ in range(10000):
    N = rng.integers(1, 30); L = rng.normal(size=N); G = rng.normal(size=N)
    mism += functional(L, G) != recursion(L, G)
cases = {   # (ell path, g path) -> expected captured?
    'capture, pursuers clear':            ([2, 1, -0.1], [-1, -1, -1], True),
    'capture and violation same instant': ([2, 1, -0.1], [-1, -1, 0.2], False),
    'violation before capture':           ([2, 1, -0.1], [-1, 0.3, -1], False),
    'violation after capture':            ([2, -0.1, 3], [-1, -1, 0.5], True),
    'ell = 0 counts as capture':          ([1, 0.0], [-1, -1], True),
    'g = 0 counts as clear':              ([1, -0.2], [-1, 0.0], True),
}
bad = [k for k, (L, G, exp) in cases.items() if (recursion(L, G) <= 0) != exp]
record('V7', mism, mism == 0 and not bad, f'recursion vs functional mismatches; event cases failed: {bad or "none"}')

# ---------------------------------------------------------------- V8 value structure
n8 = 100000
L, G, Nn = rng.normal(size=n8), rng.normal(size=n8), np.abs(rng.normal(size=n8))*3
tt = -rng.uniform(1e-3, 3, n8)
V = np.maximum(G, L + tt*Nn)
term = np.abs(np.maximum(G, L + 0*Nn) - np.maximum(L, G)).max()
bounds = int((V < G).sum() + (V > np.maximum(L, G) + 1e-15).sum())
Vt = G + rng.uniform(0, 1, n8)*(np.maximum(L, G) - G)            # arbitrary admissible target values
Nrec = np.where(Vt > G, (L - Vt)/(-tt), 1e6)
comp = np.abs(np.maximum(G, L + tt*Nrec) - Vt).max()
neg = int((Nrec < -1e-12).sum())
record('V8', max(term, comp), term == 0 and bounds == 0 and comp < 1e-9 and neg == 0,
       f'terminal exact; bound violations {bounds}; completeness err {comp:.1e}; negative N {neg}')

(HERE / 'results.json').write_text(json.dumps(dict(
    checks=results, R_c=RC, R_PP=RPP, source=str(SRC), seed=20261207,
    all_passed=all(r['passed'] for r in results.values())), indent=2) + '\n')
print('\nALL PASS' if all(r['passed'] for r in results.values()) else '\nSOME CHECKS FAILED')
