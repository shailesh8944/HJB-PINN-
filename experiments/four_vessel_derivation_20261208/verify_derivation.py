#!/usr/bin/env python3
"""Verify the 3-pursuer/1-evader 21D reach-avoid derivation (DERIVATION.md, checks W1-W8).

References used, not re-implemented:
  * the ACTUAL frozen 9D source (madr_3s_20261108/source), and
  * DR1's 15D model functions, loaded from DR1's verify_derivation.py (its model section
    only; DR1's checks are not re-run and its results.json is not touched).
Pass thresholds were fixed in DERIVATION.md section 9 before this was run.
Usage: python3 verify_derivation.py   -> prints a table and writes results.json
"""
import json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DR1 = HERE.parents[0] / 'three_vessel_derivation_20261207' / 'verify_derivation.py'

# --- load DR1's model section (torch shim, 9D source imports, f15, H15, ...) --------------
_src = DR1.read_text()
_cut = _src.index('# ---------------------------------------------------------------- V1')
D1 = {'__file__': str(DR1), '__name__': 'dr1_model'}
exec(compile(_src[:_cut], str(DR1), 'exec'), D1)
C, VD9, A, nudot, wrap, rk4, sample_tau = (D1[k] for k in ('C', 'VD9', 'A', 'nudot', 'wrap', 'rk4', 'sample_tau'))
M11, M22, M23, DELTA = C.M11, C.M22, C.M23, C.DELTA
FMAX, ARM, AU, AR, S0, S1, EPS = C.FMAX, C.ARM, C.ALPHA_U, C.ALPHA_R, C.SIG0, C.SIG1, C.EPS_H
RC, RPP = 1.0, 1.5                       # owner-confirmed 2026-12-08
assert (D1['RC'], D1['RPP']) == (RC, RPP)
rng = np.random.default_rng(20261208)
D1['rng'] = rng                          # DR1's sample_tau draws from its module-level rng
results = {}

def record(cid, value, passed, note=''):
    results[cid] = dict(value=float(value), passed=bool(passed), note=note)
    print(f"{cid:4s} {'PASS' if passed else 'FAIL'}  {value:10.3e}  {note}")

# ---------------------------------------------------------------- 21D model
POS = {'E': (0, 1), 2: (2, 3), 3: (4, 5)}
TH = {'E': 6, 2: 7, 3: 8}
NU = {1: slice(9, 12), 2: slice(12, 15), 3: slice(15, 18), 'E': slice(18, 21)}
PLAYERS = ((1, -1), (2, -1), (3, -1), ('E', +1))

def f21(z, T):
    """T: dict boat -> (B,2) thrust."""
    d = np.empty_like(z); u1, v1, r1 = z[:, 9], z[:, 10], z[:, 11]
    for j in ('E', 2, 3):
        ix, iy = POS[j]; it = TH[j]; nu = z[:, NU[j]]
        c, s = np.cos(z[:, it]), np.sin(z[:, it])
        d[:, ix] = nu[:, 0]*c - nu[:, 1]*s - u1 + r1*z[:, iy]
        d[:, iy] = nu[:, 0]*s + nu[:, 1]*c - v1 - r1*z[:, ix]
        d[:, it] = nu[:, 2] - r1
    for k in (1, 2, 3, 'E'):
        d[:, NU[k]] = nudot(z[:, NU[k]], T[k])
    return d

def q(z, j): return np.zeros((len(z), 2)) if j == 1 else z[:, list(POS[j])]
def dist(a, b): return np.hypot(*(a - b).T)
def ell21(z): return np.minimum.reduce([dist(q(z, 'E'), q(z, i)) for i in (1, 2, 3)]) - RC
def g21(z): return RPP - np.minimum.reduce([dist(q(z, i), q(z, j)) for i, j in ((1, 2), (1, 3), (2, 3))])

def cdir(p, k):
    s = p[:, NU[k]]; return s[:, 0]/M11, (M22*s[:, 2] - M23*s[:, 1])/DELTA
def rho(c0, c1, exact=True): return np.sqrt(S0*c0**2 + S1*c1**2 + (0.0 if exact else EPS))
def zeroT(n): return {k: np.zeros((n, 2)) for k in (1, 2, 3, 'E')}

def H21(z, p, exact=True):
    h = (p*f21(z, zeroT(len(z)))).sum(1)
    for k, sgn in PLAYERS:
        c0, c1 = cdir(p, k); h += FMAX*c0 + sgn*rho(c0, c1, exact)
    return h

def controls(p):
    out = {}
    for k, sgn in PLAYERS:
        c0, c1 = cdir(p, k); r = np.sqrt(S0*c0**2 + S1*c1**2 + EPS)
        out[k] = np.stack([FMAX + sgn*S0*c0/r, sgn*S1*c1/r], 1)
    return out

def sample_z(n):
    lo = [-14]*6 + [-np.pi]*3 + [-0.2, -0.6, -1.5]*4
    hi = [14]*6 + [np.pi]*3 + [1.2, 0.6, 1.5]*4
    return rng.uniform(lo, hi, size=(n, 21))
def sampT(n): return {k: sample_tau(n) for k in (1, 2, 3, 'E')}
ANG = [6, 7, 8]

# ---------------------------------------------------------------- W1 symbolic kinematics (generic boat j)
import sympy as sp
t = sp.symbols('t')
x1, y1, p1, xj, yj, pj = [sp.Function(n)(t) for n in ('x1', 'y1', 'psi1', 'xj', 'yj', 'psij')]
u1, v1, r1, uj, vj, rj = sp.symbols('u1 v1 r1 uj vj rj')
sub = {sp.Derivative(x1, t): u1*sp.cos(p1)-v1*sp.sin(p1), sp.Derivative(y1, t): u1*sp.sin(p1)+v1*sp.cos(p1),
       sp.Derivative(p1, t): r1, sp.Derivative(xj, t): uj*sp.cos(pj)-vj*sp.sin(pj),
       sp.Derivative(yj, t): uj*sp.sin(pj)+vj*sp.cos(pj), sp.Derivative(pj, t): rj}
Rt = sp.Matrix([[sp.cos(p1), sp.sin(p1)], [-sp.sin(p1), sp.cos(p1)]])
qq = Rt*sp.Matrix([xj-x1, yj-y1]); th = pj - p1
claim = sp.Matrix([uj*sp.cos(th) - vj*sp.sin(th) - u1 + r1*qq[1], uj*sp.sin(th) + vj*sp.cos(th) - v1 - r1*qq[0]])
res = [sp.simplify(sp.expand_trig(e)) for e in (qq.diff(t).subs(sub) - claim)] + [sp.simplify(sp.diff(th, t).subs(sub) - (rj - r1))]
record('W1', sum(e != 0 for e in res), all(e == 0 for e in res), 'non-zero residual terms (0 = exact); holds for j = E, 2, 3')

# ---------------------------------------------------------------- W2 global four-boat vs 21D rollout
BOATS = (1, 2, 3, 'E')          # global layout: 6 per boat in this order
def global_rhs(s, T):
    d = np.empty_like(s)
    for b, k in enumerate(BOATS):
        x = s[:, 6*b:6*b+6]; ps, u, v = x[:, 2], x[:, 3], x[:, 4]
        d[:, 6*b] = u*np.cos(ps) - v*np.sin(ps); d[:, 6*b+1] = u*np.sin(ps) + v*np.cos(ps); d[:, 6*b+2] = x[:, 5]
        d[:, 6*b+3:6*b+6] = nudot(x[:, 3:6], T[k])
    return d

def to_rel(s):
    P = {k: s[:, 6*b:6*b+6] for b, k in enumerate(BOATS)}
    c, sn = np.cos(P[1][:, 2]), np.sin(P[1][:, 2])
    def rot(d): return np.stack([c*d[:, 0] + sn*d[:, 1], -sn*d[:, 0] + c*d[:, 1]], 1)
    pos = [rot(P[j][:, :2] - P[1][:, :2]) for j in ('E', 2, 3)]
    ang = [wrap(P[j][:, 2:3] - P[1][:, 2:3]) for j in ('E', 2, 3)]
    return np.concatenate(pos + ang + [P[k][:, 3:6] for k in (1, 2, 3, 'E')], 1)

def make_controls(B, seed):
    r = np.random.default_rng(seed)
    fr, ph = r.uniform(0.2, 1.5, (4, B, 2)), r.uniform(0, 2*np.pi, (4, B, 2))
    def T_at(tt):
        a = np.sin(fr*tt + ph)
        return {k: np.stack([FMAX + 0.7*AU*a[b, :, 0], 0.7*AR*a[b, :, 1]], 1) for b, k in enumerate(BOATS)}
    return T_at

def w2_err(dt, B=64, horizon=20.0):
    r = np.random.default_rng(7); s = np.zeros((B, 24))
    for b in range(4):
        s[:, 6*b:6*b+2] = r.uniform(-6, 6, (B, 2)); s[:, 6*b+2] = r.uniform(-np.pi, np.pi, B)
        s[:, 6*b+3] = r.uniform(0, 1, B); s[:, 6*b+4] = r.uniform(-.2, .2, B); s[:, 6*b+5] = r.uniform(-.5, .5, B)
    z = to_rel(s); T_at = make_controls(B, 8); err = 0.0
    for k in range(int(round(horizon/dt))):
        T = T_at(k*dt)
        s = rk4(lambda x: global_rhs(x, T), s, dt); z = rk4(lambda x: f21(x, T), z, dt)
        dz = to_rel(s) - z; dz[:, ANG] = wrap(dz[:, ANG]); err = max(err, np.abs(dz).max())
    return err
e_a, e_b = w2_err(0.01), w2_err(0.005)
record('W2', e_a, e_a < 1e-6 and e_a/e_b > 10, f'dt 0.01: {e_a:.1e}, dt 0.005: {e_b:.1e}, ratio {e_a/e_b:.1f} (RK4 => ~16)')

# ---------------------------------------------------------------- W3 nested reductions
n = 20000
I15 = [0, 1, 2, 3, 6, 7, 9, 10, 11, 12, 13, 14, 18, 19, 20]        # 21D -> DR1 15D layout
P3IDX = [4, 5, 8, 15, 16, 17]
z = sample_z(n); T = sampT(n); d21 = f21(z, T)
e15 = np.abs(d21[:, I15] - D1['f15'](z[:, I15], T[1], T[2], T['E'])).max()
I9 = [0, 1, 6, 18, 19, 9, 10, 20, 11]                                 # -> [X,Y,psi,u_e,v_e,u_i,v_i,r_e,r_i]
d9 = np.asarray(VD9.drift0(A(z[:, I9]))).copy(); te, t1 = T['E'], T[1]
d9[:, C.IUE] += te[:, 0]/M11; d9[:, C.IVE] += -M23*te[:, 1]/DELTA; d9[:, C.IRE] += M22*te[:, 1]/DELTA
d9[:, C.IUI] += t1[:, 0]/M11; d9[:, C.IVI] += -M23*t1[:, 1]/DELTA; d9[:, C.IRI] += M22*t1[:, 1]/DELTA
e9 = np.abs(d21[:, I9] - d9).max()
record('W3a', max(e15, e9), max(e15, e9) < 1e-12, f'vs DR1 f15: {e15:.1e}; vs actual 9D drift0 + G tau: {e9:.1e}')

p = rng.normal(size=(n, 21)); p[:, P3IDX] = 0.0
h15 = np.abs(H21(z, p) - D1['H15'](z[:, I15], p[:, I15], True)).max()
p9 = rng.normal(size=(n, 9)); pp = np.zeros((n, 21)); pp[:, I9] = p9
z9 = A(z[:, I9])
ci0, ci1 = p9[:, C.IUI]/M11, (M22*p9[:, C.IRI] - M23*p9[:, C.IVI])/DELTA
ce0, ce1 = p9[:, C.IUE]/M11, (M22*p9[:, C.IRE] - M23*p9[:, C.IVE])/DELTA
H9 = (p9*np.asarray(VD9.drift0(z9))).sum(1) + FMAX*ci0 - rho(ci0, ci1) + FMAX*ce0 + rho(ce0, ce1)
h9 = np.abs(H21(z, pp) - H9).max()
record('W3b', max(h15, h9), max(h15, h9) < 1e-12, f'H21(P3 costate 0) vs DR1 H15: {h15:.1e}; H21(P2,P3 costate 0) vs H9: {h9:.1e}')

zf = sample_z(n); ang = rng.uniform(0, 2*np.pi, n); R = rng.uniform(100, 1000, n)
zf[:, 4], zf[:, 5] = R*np.cos(ang), R*np.sin(ang)
e3c = max(np.abs(ell21(zf) - D1['ell'](zf[:, I15])).max(), np.abs(g21(zf) - D1['gcon'](zf[:, I15])).max())
record('W3c', e3c, e3c == 0.0, 'ell21, g21 vs DR1 ell15, g15 with P3 >= 100 m away (exact)')

# ---------------------------------------------------------------- W4 Hamiltonian vs brute force, Isaacs, feasibility
m = 300; z = sample_z(m); p = rng.normal(size=(m, 21))
th_ = np.linspace(0, 2*np.pi, 3000, endpoint=False)
U = np.stack([FMAX + AU*np.cos(th_), AR*np.sin(th_)], 1)
hb = (p*f21(z, zeroT(m))).sum(1)
for k, sgn in PLAYERS:
    c0, c1 = cdir(p, k); vals = c0[:, None]*U[None, :, 0] + c1[:, None]*U[None, :, 1]
    hb += vals.min(1) if sgn < 0 else vals.max(1)
e4 = np.abs(H21(z, p) - hb).max()
gg = np.linspace(0, 2*np.pi, 24, endpoint=False)
Ug = np.stack([FMAX + AU*np.cos(gg), AR*np.sin(gg)], 1)
gap = 0.0
for i in range(20):
    a = {k: cdir(p[i:i+1], k) for k in (1, 2, 3, 'E')}
    a = {k: v[0]*Ug[:, 0] + v[1]*Ug[:, 1] for k, v in a.items()}
    J = a[1][:, None, None, None] + a[2][None, :, None, None] + a[3][None, None, :, None] + a['E'][None, None, None, :]
    gap = max(gap, abs(J.max(3).min() - J.min((0, 1, 2)).max()))
uc = controls(p)
def outside(tau):
    Fp = tau[:, 0]/2 + tau[:, 1]/(2*ARM); Fs = tau[:, 0]/2 - tau[:, 1]/(2*ARM)
    return float(np.maximum(np.clip(-np.minimum(Fp, Fs), 0, None), np.clip(np.maximum(Fp, Fs) - FMAX, 0, None)).max())
viol = max(outside(uc[k]) for k in uc)
zz = sample_z(n); pq = rng.normal(size=(n, 21)); pq[:n//2, 12:18] = 0.0      # half with P2 and P3 costate 0
dev = H21(zz, pq, False) - H21(zz, pq, True); epsdev = np.abs(dev).max()
far_bias = dev[:n//2].mean()
ok4 = e4 < 1e-4 and gap < 1e-10 and viol <= 1e-9 and epsdev <= 4*math.sqrt(EPS) + 1e-12
record('W4', e4, ok4, f'H vs brute force; minmax-maxmin gap {gap:.1e}; diamond violation {viol:.1e} N; '
       f'eps rounding moves H by <= {epsdev:.2e} (bound 4 sqrt(eps) = {4*math.sqrt(EPS):.1e}); '
       f'mean offset with P2,P3 costate 0: {far_bias:+.5f}')

# ---------------------------------------------------------------- W5 reflection
Sd = np.array([1, -1, 1, -1, 1, -1, -1, -1, -1] + [1, -1, -1]*4, float); St = np.array([1, -1.])
z = sample_z(n); T = sampT(n); p = rng.normal(size=(n, 21))
e5 = max(np.abs(f21(z*Sd, {k: v*St for k, v in T.items()}) - Sd*f21(z, T)).max(),
         np.abs(ell21(z*Sd) - ell21(z)).max(), np.abs(g21(z*Sd) - g21(z)).max(),
         np.abs(H21(z*Sd, p*Sd) - H21(z, p)).max())
record('W5', e5, e5 < 1e-12, 'f equivariant; ell, g, H invariant under port/starboard reflection')

# ---------------------------------------------------------------- W6 pursuer permutations
SIG = list(range(21))
for a_, b_ in ((2, 4), (3, 5), (7, 8), (12, 15), (13, 16), (14, 17)):
    SIG[a_], SIG[b_] = b_, a_
def sigma(z): return z[:, SIG]
def Pi(z):
    c, s_ = np.cos(z[:, 7]), np.sin(z[:, 7])
    def rT(x, y): return c*x + s_*y, -s_*x + c*y
    o = z.copy()
    o[:, 0], o[:, 1] = rT(z[:, 0] - z[:, 2], z[:, 1] - z[:, 3])
    o[:, 2], o[:, 3] = rT(-z[:, 2], -z[:, 3])
    o[:, 4], o[:, 5] = rT(z[:, 4] - z[:, 2], z[:, 5] - z[:, 3])
    o[:, 6] = wrap(z[:, 6] - z[:, 7]); o[:, 7] = wrap(-z[:, 7]); o[:, 8] = wrap(z[:, 8] - z[:, 7])
    o[:, NU[1]], o[:, NU[2]] = z[:, NU[2]], z[:, NU[1]]
    return o
def adiff(a, b):
    d = a - b; d[:, ANG] = wrap(d[:, ANG]); return np.abs(d).max()
z = sample_z(n); T = sampT(n); p = rng.normal(size=(n, 21))
Tsw = {1: T[1], 2: T[3], 3: T[2], 'E': T['E']}
e_sig = max(np.abs(sigma(sigma(z)) - z).max(), np.abs(f21(sigma(z), Tsw) - sigma(f21(z, T))).max(),
            np.abs(ell21(sigma(z)) - ell21(z)).max(), np.abs(g21(sigma(z)) - g21(z)).max(),
            np.abs(H21(sigma(z), sigma(p)) - H21(z, p)).max())
e_pi = max(adiff(Pi(Pi(z)), z), np.abs(ell21(Pi(z)) - ell21(z)).max(), np.abs(g21(Pi(z)) - g21(z)).max())
cyc = lambda x: sigma(Pi(x))
e_cyc = adiff(cyc(cyc(cyc(z))), z); e_cyc1 = adiff(cyc(z), z)          # order exactly 3, not 1
def w6_err(dt):
    r = np.random.default_rng(11)
    z = r.uniform([-14]*6 + [-np.pi]*3 + [-0.1, -0.3, -0.75]*4, [14]*6 + [np.pi]*3 + [0.6, 0.3, 0.75]*4, (64, 21))
    zp = Pi(z); T_at = make_controls(64, 12); e = 0.0
    for k in range(int(round(20.0/dt))):
        T = T_at(k*dt); Tp = {1: T[2], 2: T[1], 3: T[3], 'E': T['E']}
        z = rk4(lambda x: f21(x, T), z, dt); zp = rk4(lambda x: f21(x, Tp), zp, dt)
        e = max(e, adiff(Pi(z), zp))
    return e
e6b, e6c = w6_err(0.01), w6_err(0.005)
ok6 = e_sig < 1e-12 and e_pi < 1e-12 and e_cyc < 1e-12 and e_cyc1 > 1e-3 and e6b < 1e-6 and e6b/e6c > 10
record('W6', max(e_sig, e_pi, e_cyc), ok6,
       f'sigma {e_sig:.1e}; Pi involution/ell/g {e_pi:.1e}; (sigma Pi)^3 = id {e_cyc:.1e} (sigma Pi != id: {e_cyc1:.1f}); '
       f'Pi rollout dt 0.01: {e6b:.1e}, dt 0.005: {e6c:.1e}, ratio {e6b/e6c:.1f}')

# ---------------------------------------------------------------- W7 event semantics and world-frame ell/g
def functional(L, G): return min(max(L[k], max(G[:k+1])) for k in range(len(L)))
def recursion(L, G):
    v = max(L[-1], G[-1])
    for k in range(len(L)-2, -1, -1): v = max(G[k], min(L[k], v))
    return v
mism = 0
for _ in range(10000):
    N = rng.integers(1, 30); L = rng.normal(size=N); G = rng.normal(size=N)
    mism += functional(L, G) != recursion(L, G)
cases = [([2, 1, -0.1], [-1, -1, -1], True), ([2, 1, -0.1], [-1, -1, 0.2], False), ([2, 1, -0.1], [-1, 0.3, -1], False),
         ([2, -0.1, 3], [-1, -1, 0.5], True), ([1, 0.0], [-1, -1], True), ([1, -0.2], [-1, 0.0], True)]
bad = sum((recursion(L, G) <= 0) != e for L, G, e in cases)

nw = 20000; s = np.zeros((nw, 24))
for b in range(4):
    s[:, 6*b:6*b+2] = rng.uniform(-8, 8, (nw, 2)); s[:, 6*b+2] = rng.uniform(-np.pi, np.pi, nw)
h = nw//2                                   # half the scenes: put one pair right at a boundary
for i in range(h):
    a_, b_ = rng.choice(4, 2, replace=False); rad = RC if 3 in (a_, b_) else RPP
    ang_ = rng.uniform(0, 2*np.pi); rr = rad + rng.choice([-1, 1])*10**rng.uniform(-9, -2)
    s[i, 6*b_:6*b_+2] = s[i, 6*a_:6*a_+2] + rr*np.array([np.cos(ang_), np.sin(ang_)])
W = [s[:, 6*b:6*b+2] for b in range(4)]     # world positions: 1, 2, 3, E
lw = np.minimum.reduce([dist(W[3], W[i]) for i in range(3)]) - RC
gw = RPP - np.minimum.reduce([dist(W[i], W[j]) for i, j in ((0, 1), (0, 2), (1, 2))])
zr = to_rel(s); el, gl = ell21(zr), g21(zr)
e7v = max(np.abs(el - lw).max(), np.abs(gl - gw).max())
signs = int(((el <= 0) != (lw <= 0)).sum() + ((gl <= 0) != (gw <= 0)).sum())
record('W7', e7v, mism == 0 and bad == 0 and e7v < 1e-12 and signs == 0,
       f'recursion mismatches {mism}; event cases failed {bad}/6; ell/g vs world {e7v:.1e}; sign disagreements {signs}')

# ---------------------------------------------------------------- W8 value structure with 21D ell, g
n8 = 100000; z = sample_z(n8); L, G = ell21(z), g21(z)
Nn = np.abs(rng.normal(size=n8))*3; tt = -rng.uniform(1e-3, 3, n8)
V = np.maximum(G, L + tt*Nn)
term = np.abs(np.maximum(G, L) - np.maximum(L, G)).max()
bounds = int((V < G).sum() + (V > np.maximum(L, G) + 1e-15).sum())
Vt = G + rng.uniform(0, 1, n8)*(np.maximum(L, G) - G)
Nrec = np.where(Vt > G, (L - Vt)/(-tt), 1e6)
comp = np.abs(np.maximum(G, L + tt*Nrec) - Vt).max(); neg = int((Nrec < -1e-12).sum())
record('W8', max(term, comp), term == 0 and bounds == 0 and comp < 1e-9 and neg == 0,
       f'terminal exact; bound violations {bounds}; completeness err {comp:.1e}; negative N {neg}; '
       f'constraint active (g > l) in {np.mean(G > L):.1%} of samples')

(HERE/'results.json').write_text(json.dumps(dict(
    checks=results, R_c=RC, R_PP=RPP, dr1_reference=str(DR1), seed=20261208,
    all_passed=all(r['passed'] for r in results.values())), indent=2) + '\n')
print('\nALL PASS' if all(r['passed'] for r in results.values()) else '\nSOME CHECKS FAILED')
