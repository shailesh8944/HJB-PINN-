"""State sampler for the 15D (2 pursuers) and 21D (3 pursuers) reach-avoid games (DESIGN.md section 3).

Layout (DR1 / DR2), N = number of pursuers, dim = 6N + 3:
    [q_E, q_2, ..., q_N, theta_E, theta_2, ..., theta_N, nu_1, ..., nu_N, nu_E],   q = (X, Y), nu = (u, v, r)
Scenes are built in a world frame with every pursuer exchangeable, then expressed in P1's body frame.
NumPy only; a torch port for training must reproduce check_sampler.py's numbers.
"""
import math
import numpy as np

R_C, R_PP = 1.0, 1.5
POS_BOX = 15.0
NU_LO = np.array([-0.2, -0.6, -1.5])
NU_HI = np.array([1.2, 0.6, 1.5])
CLOSING = 2.0*math.hypot(1.2, 0.6)           # worst-case closing speed inside the box [m/s]
SHARES = dict(U=.20, C=.20, K=.20, E=.20, Q=.10, S=.05, D=.05)
BAND = (-.5, 1.0)                            # revision 1 (was -0.3..2.0): offset from R_c / R_PP
FORMATIONS = ('ring', 'pincer', 'same_lane', 'crossing', 'random')


def layout(N):
    a0, v0 = 2*N, 3*N
    return dict(dim=6*N + 3, pos=list(range(2*N)), ang=list(range(a0, a0 + N)),
                y=list(range(1, 2*N, 2)), nu=lambda k: slice(v0 + 3*k, v0 + 3*k + 3))   # k = 0..N-1 pursuers, N = E


def wrap(a): return np.arctan2(np.sin(a), np.cos(a))
def unit(a): return np.stack([np.cos(a), np.sin(a)], -1)


def to_rel(W, psi, N):
    """W (n, N+1, 2) world positions [P1..PN, E]; psi (n, N+1) world headings -> P1-frame positions, headings."""
    c, s = np.cos(psi[:, 0]), np.sin(psi[:, 0])
    d = W - W[:, :1]
    X = c[:, None]*d[..., 0] + s[:, None]*d[..., 1]
    Y = -s[:, None]*d[..., 0] + c[:, None]*d[..., 1]
    order = [N] + list(range(1, N))                       # E first, then P2..PN
    pos = np.stack([X[:, order], Y[:, order]], -1).reshape(len(W), -1)
    ang = wrap(psi[:, order] - psi[:, :1])
    return pos, ang


def fits(W, psi, N, box):
    """Revision 1: accept a scene only if it fits the box in EVERY pursuer's frame (symmetric in pursuers)."""
    ok = np.ones(len(W), bool)
    for i in range(N):
        c, s = np.cos(psi[:, i]), np.sin(psi[:, i]); d = W - W[:, i:i+1]
        X = c[:, None]*d[..., 0] + s[:, None]*d[..., 1]; Y = -s[:, None]*d[..., 0] + c[:, None]*d[..., 1]
        ok &= (np.abs(X) <= box).all(1) & (np.abs(Y) <= box).all(1)
    return ok


# ----------------------------------------------------------------- scene components (world frame)
def _uniform(n, N, rng, box):
    """All boats i.i.d. in a world square (revision 1: exchangeable, so no pursuer is favoured)."""
    W = rng.uniform(-.75*box, .75*box, (n, N + 1, 2))
    psi = rng.uniform(-np.pi, np.pi, (n, N + 1))
    return W, psi


def _capture(n, N, rng, box):
    W, psi = _uniform(n, N, rng, box)
    i = rng.integers(0, N, n)
    W[:, N] = W[np.arange(n), i] + (R_C + rng.uniform(*BAND, n))[:, None]*unit(rng.uniform(0, 2*np.pi, n))
    return W, psi


def _clearance(n, N, rng, box):
    W, psi = _uniform(n, N, rng, box)
    ij = np.argsort(rng.random((n, N)), 1)[:, :2]                       # random distinct pair
    a, b = ij[:, 0], ij[:, 1]; ar = np.arange(n)
    W[ar, b] = W[ar, a] + (R_PP + rng.uniform(*BAND, n))[:, None]*unit(rng.uniform(0, 2*np.pi, n))
    cont = rng.random(n) < .5                                          # contested: E near the pair too
    host = np.where(rng.random(n) < .5, a, b)
    near = W[ar, host] + (R_C + rng.uniform(0, 3, n))[:, None]*unit(rng.uniform(0, 2*np.pi, n))
    W[cont, N] = near[cont]
    return W, psi


def _encounter(n, N, rng, box):
    W = np.zeros((n, N + 1, 2)); psi = rng.uniform(-np.pi, np.pi, (n, N + 1))
    W[:, N] = rng.uniform(-8, 8, (n, 2))
    form = rng.integers(0, len(FORMATIONS), n)
    a0 = rng.uniform(0, 2*np.pi, n)
    rng_ = rng.uniform(2, 10, (n, N))
    bear = rng.uniform(0, 2*np.pi, (n, N))                             # 'random' default
    k = np.arange(N)
    ring = form == 0; bear[ring] = a0[ring, None] + 2*np.pi*k/N + rng.normal(0, .2, (ring.sum(), N))
    pin = form == 1; bear[pin, 0] = a0[pin] + rng.normal(0, .2, pin.sum())
    bear[pin, 1] = a0[pin] + np.pi + rng.normal(0, .2, pin.sum())
    lane = form == 2; bear[lane] = a0[lane, None] + rng.normal(0, .15, (lane.sum(), N))
    perm = rng.permuted(np.tile(k, (n, 1)), axis=1)                    # exchangeable role assignment
    bear = np.take_along_axis(bear, perm, 1); rng_ = np.take_along_axis(rng_, perm, 1)
    W[:, :N] = W[:, N:N+1] + rng_[..., None]*unit(bear)
    los = np.arctan2(W[:, N:N+1, 1] - W[:, :N, 1], W[:, N:N+1, 0] - W[:, :N, 0])   # pursuer -> E bearing
    psi[:, :N] = los + rng.normal(0, .4, (n, N))
    cross = form == 3
    psi[cross, :N] = los[cross] + np.where(rng.random((cross.sum(), N)) < .5, 1, -1)*np.pi/2
    return W, psi


def _kink(n, N, rng, box):
    W = np.zeros((n, N + 1, 2)); psi = rng.uniform(-np.pi, np.pi, (n, N + 1))
    W[:, N] = rng.uniform(-8, 8, (n, 2))
    d = rng.uniform(R_C, 8, n)
    r = np.empty((n, N))
    r[:, 0] = d; r[:, 1] = d + rng.uniform(-.3, .3, n)
    if N > 2:
        three = rng.random(n) < .5
        r[:, 2] = np.where(three, d + rng.uniform(-.3, .3, n), d + .5 + rng.uniform(0, 8, n))
    r = rng.permuted(r, axis=1)
    W[:, :N] = W[:, N:N+1] + r[..., None]*unit(rng.uniform(0, 2*np.pi, (n, N)))
    return W, psi


def _symmetric(n, N, rng, box):
    W = np.zeros((n, N + 1, 2)); W[..., 0] = rng.uniform(-12, 12, (n, N + 1))
    psi = np.where(rng.random((n, N + 1)) < .5, 0.0, np.pi)
    return W, psi


def _reduction(n, N, rng, box, t_stage):
    W = np.zeros((n, N + 1, 2)); psi = rng.uniform(-np.pi, np.pi, (n, N + 1))
    c = rng.uniform(-4, 4, (n, 2))
    rr = 4*np.sqrt(rng.random((n, N + 1)))
    W[:] = c[:, None] + rr[..., None]*unit(rng.uniform(0, 2*np.pi, (n, N + 1)))
    far = rng.integers(0, N, n)
    R = 4 + max(R_C, R_PP) + CLOSING*t_stage + rng.uniform(0, 3, n)
    W[np.arange(n), far] = c + R[:, None]*unit(rng.uniform(0, 2*np.pi, n))
    return W, psi, far


# ----------------------------------------------------------------- velocities and assembly
def _velocities(n, N, rng, operating_only=False):
    nu = rng.uniform(NU_LO, NU_HI, (n, N + 1, 3))
    op = np.ones(n, bool) if operating_only else rng.random(n) < .5
    nu[op] *= np.array([.6, .6, .4])
    rest = op & (rng.random(n) < .25)
    nu[rest] = 0.0
    return nu


def sample_states(n, N, rng, t_stage=3.0, interior=False, shares=None):
    """Returns z (n, 6N+3), tags (n,) and far (n,) = index of the far pursuer for tag 'D' (else -1)."""
    shares = shares or SHARES
    L = layout(N); box = 9.0 if interior else POS_BOX
    names = list(shares); p = np.array([shares[k] for k in names]); p = p/p.sum()
    tags = np.array(names)[rng.choice(len(names), n, p=p)]
    z = np.full((n, L['dim']), np.nan); far = -np.ones(n, int)
    todo = np.arange(n); attempts = np.zeros(n, int)
    while len(todo):
        for tag in names:
            idx = todo[tags[todo] == tag]
            if not len(idx): continue
            m = len(idx); fk = -np.ones(m, int)
            if tag == 'D': W, psi, fk = _reduction(m, N, rng, box, t_stage)
            else: W, psi = dict(U=_uniform, C=_capture, K=_clearance, E=_encounter, Q=_kink,
                                S=_symmetric)[tag](m, N, rng, box)
            pos, ang = to_rel(W, psi, N)
            nu = _velocities(m, N, rng, interior)
            if tag == 'S': nu[..., 1:] = 0.0; nu[..., 0] = np.abs(nu[..., 0])
            zz = np.concatenate([pos, ang, nu.reshape(m, -1)], 1)
            ok = fits(W, psi, N, box)
            z[idx[ok]] = zz[ok]; far[idx[ok]] = fk[ok]
            attempts[idx[~ok]] += 1
        # rows still unfilled (NaN) are redrawn with the same tag; D rows that keep failing fall back to U
        bad = todo[~np.isfinite(z[todo]).all(1)]
        stuck = bad[(tags[bad] == 'D') & (attempts[bad] >= 50)]
        tags[stuck] = 'U'
        todo = bad
    flip = rng.random(n) < .5                                          # port/starboard mirror
    S = np.ones(L['dim']); S[L['y']] = -1; S[L['ang']] = -1
    for k in range(N + 1):
        s_ = L['nu'](k); S[s_.start + 1] = -1; S[s_.start + 2] = -1
    z[flip] *= S
    z[:, L['ang']] = wrap(z[:, L['ang']])
    return z, tags, far
