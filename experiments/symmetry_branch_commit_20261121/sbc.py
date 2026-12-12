"""SB1: symmetry branch commit (SBC) hybrid evader, frozen-plant evaluation.

HYBRID / ASSISTED controller layer. Not raw HJI inference; never use its
rollouts as training labels. Protocol and pass/fail: PROTOCOL.md (written
before this file was run). Read-only use of the 3 s seed-1 checkpoint and
its frozen source snapshot.
"""
import json, math, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / 'madr_3s_20261108'
sys.path.insert(0, str(EXP / 'runs/diagnostic_001/source_snapshot'))
from pilot_core import load_model, policy, values, step, contained, terminal, command, project, sha  # noqa: E402
from config import FMAX, ALPHA_U, ALPHA_R  # noqa: E402

CKPT = EXP / 'runs/diagnostic_001/madr_full_seed1/stage4_step3000.pt'
QUERY = 3.0          # rolling query horizon, as in MAVSIM M3
T_END = 15.0

# SBC parameters (fixed in PROTOCOL.md before running)
EPS_SYM = 0.02
YAW_EPS = 0.05       # N m
HOLD = 2.0           # s
DELTA = 0.05         # m, branch must beat raw by this
TIE_TOL = 1e-6
SBC_DT = 0.05        # internal decision rollout step, independent of sim dt
THETAS = (60., 90., 120.)


def asym(z):
    return torch.sqrt(z[:, 1]**2 + torch.sin(z[:, 2])**2 + (z[:, [4, 6, 7, 8]]**2).sum(1))


def to_a(u):
    """Inverse of pilot_core.command: physical (surge N, yaw N m) -> unit-ellipse action."""
    return project(torch.stack(((u[:, 0] - FMAX) / ALPHA_U, u[:, 1] / ALPHA_R), 1))


class SBC:
    """Batched evader layer. enabled=False is the raw neural evader."""

    def __init__(self, model, enabled, tie=1.0):
        self.m, self.enabled, self.tie = model, enabled, tie

    def reset(self, n, dev):
        self.latch = torch.full((n, 2), float('nan'), dtype=torch.float64, device=dev)
        self.until = torch.full((n,), -1.0, dtype=torch.float64, device=dev)
        self.log = [[] for _ in range(n)]

    @torch.no_grad()
    def decide(self, z):
        """Return physical evader command (rows, 2) or NaN rows = keep raw; plus records."""
        b = len(z)
        acts = [None]  # None = raw neural feedback
        for th in THETAS:
            for s in (1.0, -1.0):
                r = math.radians(th)
                acts.append((math.cos(r), s * math.sin(r)))
        k = len(acts)
        zz = z.repeat_interleave(k, 0)
        ecmd = torch.full((b * k, 2), float('nan'), dtype=z.dtype, device=z.device)
        for j, a in enumerate(acts):
            if a is not None:
                ecmd[j::k] = command(z.new_tensor([a]))
        use = torch.isfinite(ecmd[:, 0])
        mn, ok = terminal(zz), contained(zz)
        for _ in range(round(HOLD / SBC_DT)):
            p, e = policy(self.m, zz, QUERY)
            e = torch.where(use[:, None], ecmd, e)
            nz = step(zz, p, e, SBC_DT); g = contained(nz); ok &= g
            zz = torch.where(g[:, None], nz, zz); mn = torch.minimum(mn, terminal(zz))
        S = torch.minimum(mn, values(self.m, zz, QUERY)).masked_fill(~ok, -float('inf')).reshape(b, k)
        out = torch.full((b, 2), float('nan'), dtype=z.dtype, device=z.device)
        recs = []
        for i in range(b):
            s = S[i]; raw = float(s[0]); best_branch = float(s[1:].max())
            rec = dict(scores={('raw' if a is None else f'th{THETAS[(j-1)//2]:g}{"+" if a[1] > 0 else "-"}'): float(s[j])
                               for j, a in enumerate(acts)})
            if best_branch - raw <= DELTA:
                rec['choice'] = 'raw'
            else:
                cand = [j for j in range(1, k) if float(s[j]) >= best_branch - TIE_TOL]
                pref = [j for j in cand if acts[j][1] * self.tie > 0]
                j = (pref or cand)[0]
                rec['tie'] = len(cand) > 1 and len(pref) < len(cand)
                rec['choice'] = f'th{THETAS[(j-1)//2]:g}{"+" if acts[j][1] > 0 else "-"}'
                out[i] = ecmd[i * k + j]
            recs.append(rec)
        return out, recs

    @torch.no_grad()
    def __call__(self, z, t, e_raw, active):
        if not self.enabled:
            return e_raw
        latched = (t < self.until) & torch.isfinite(self.latch[:, 0])
        trig = active & ~latched & (t >= self.until) & (asym(z) < EPS_SYM) & (e_raw[:, 1].abs() < YAW_EPS)
        if trig.any():
            ix = trig.nonzero().squeeze(1)
            t0 = time.perf_counter(); cmd, recs = self.decide(z[ix]); ms = (time.perf_counter() - t0) * 1e3
            for n, i in enumerate(ix.tolist()):
                rec = dict(recs[n], t=float(t), asym=float(asym(z[i:i+1])), raw_yaw=float(e_raw[i, 1]),
                           batch_decision_ms=ms)
                self.log[i].append(rec)
                if torch.isfinite(cmd[n, 0]):
                    self.latch[i] = cmd[n]
                # either way: no re-evaluation for HOLD s (cooldown)
                self.until[i] = t + HOLD
            latched = (t < self.until) & torch.isfinite(self.latch[:, 0])
        return torch.where(latched[:, None], self.latch, e_raw)


def initial(cases, dev):
    rows = []
    for c in cases:
        h = math.radians(c['heading'])
        rows.append([c['range'], c.get('Y', 0.0), math.atan2(math.sin(h), math.cos(h)), 0, 0, 0, 0, 0, 0])
    return torch.tensor(rows, dtype=torch.float64, device=dev)


class MPCPursuer:
    """P2: receding-horizon sequence search over 3 s, evader predicted as neural feedback."""

    def __init__(self, m, n=48, segs=6, iters=3, replan=0.25, dt=0.05, sigma=0.5, seed=0):
        self.m, self.n, self.segs, self.iters, self.replan, self.dt, self.sigma = m, n, segs, iters, replan, dt, sigma
        self.gen = torch.Generator(device='cuda' if torch.cuda.is_available() else 'cpu').manual_seed(seed)

    def reset(self, b, dev):
        self.mean = torch.zeros(b, self.segs, 2, dtype=torch.float64, device=dev)
        self.mean[..., 0] = 1.0
        self.next_plan = 0.0; self.cur = None

    @torch.no_grad()
    def plan(self, z, p_neural):
        b, n, s = len(z), self.n, self.segs
        shift = torch.cat((self.mean[:, 1:], self.mean[:, -1:]), 1)
        best = torch.full((b,), float('inf'), dtype=z.dtype, device=z.device); mean = shift.clone()
        for it in range(self.iters):
            seq = project(mean[:, None] + self.sigma * torch.randn(b, n, s, 2, dtype=z.dtype, device=z.device, generator=self.gen))
            seq[:, 0] = mean
            seq[:, 1] = to_a(p_neural)[:, None, :]  # neural-pursuer-like constant
            if it == 0:
                ang = torch.arange(6, device=z.device, dtype=z.dtype) * (math.pi / 3)
                seq[:, 2:8] = torch.stack((ang.cos(), ang.sin()), 1)[None, :, None, :]
            zz = z.repeat_interleave(n, 0); sq = seq.reshape(b * n, s, 2)
            mn, ok = terminal(zz), contained(zz); steps = round(QUERY / self.dt)
            for k in range(steps):
                pp = command(sq[:, min(s - 1, k * s // steps)])
                _, e = policy(self.m, zz, QUERY)
                nz = step(zz, pp, e, self.dt); g = contained(nz); ok &= g
                zz = torch.where(g[:, None], nz, zz); mn = torch.minimum(mn, terminal(zz))
            c = torch.minimum(mn, values(self.m, zz, QUERY)).masked_fill(~ok, float('inf')).reshape(b, n)
            val, ix = c.min(1); imp = val < best
            mean[imp] = seq[torch.arange(b, device=z.device), ix][imp]; best = torch.where(imp, val, best)
        self.mean = mean
        return command(mean[:, 0])

    def __call__(self, z, t, p_neural):
        if self.cur is None or t >= self.next_plan - 1e-9:
            self.cur = self.plan(z, p_neural); self.next_plan = t + self.replan
        return self.cur


@torch.no_grad()
def simulate(m, z0, evader, pursuer='neural', dt=0.025, pseq=None, mpc=None, record=False):
    """Batched closed-loop 15 s encounter. pursuer in {'neural','mpc','seq'}."""
    b, dev = len(z0), z0.device
    z = z0.clone(); evader.reset(b, dev)
    if mpc is not None: mpc.reset(b, dev)
    mn = terminal(z); active = torch.ones(b, dtype=torch.bool, device=dev)
    cap = torch.full((b,), float('nan'), dtype=torch.float64, device=dev); exit_t = cap.clone()
    steps = round(T_END / dt); traj = [] if record else None; yaw0 = None
    for k in range(steps):
        if not active.any(): break
        t = k * dt
        p, e = policy(m, z, QUERY)
        if pursuer == 'mpc': p = mpc(z, t, p)
        elif pursuer == 'seq': p = command(pseq[:, min(pseq.shape[1] - 1, int(t / T_END * pseq.shape[1]))])
        e = evader(z, torch.tensor(t, dtype=torch.float64, device=dev), e, active)
        if yaw0 is None: yaw0 = torch.stack((p[:, 1], e[:, 1]), 1).clone()
        nz = step(z, p, e, dt); g = contained(nz)
        newexit = active & ~g; exit_t[newexit] = (k + 1) * dt; active &= g
        z = torch.where(active[:, None], nz, z)
        cur = terminal(z); mn = torch.where(active, torch.minimum(mn, cur), mn)
        newcap = active & (cur <= 0); cap[newcap] = (k + 1) * dt; active &= ~newcap
        if record and k % round(0.5 / dt) == 0: traj.append(z.clone())
    return dict(min_sep_m=(mn + 1).tolist(), capture_s=cap.tolist(), exit_s=exit_t.tolist(),
                init_yaw=yaw0.tolist(), log=[list(x) for x in evader.log],
                traj=torch.stack(traj, 1).tolist() if record else None)


@torch.no_grad()
def best_response(m, z0, evader_factory, n=128, segs=30, iters=8, sigma=0.5, seed=1, seed_seq=None, dt=0.05):
    """P3: open-loop 15 s pursuer sequence search against the actual evader policy."""
    b, dev = len(z0), z0.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    mean = torch.zeros(b, segs, 2, dtype=torch.float64, device=dev); mean[..., 0] = 1.0
    if seed_seq is not None: mean = seed_seq.clone()
    best = torch.full((b,), float('inf'), dtype=torch.float64, device=dev)
    for it in range(iters):
        seq = project(mean[:, None] + sigma * torch.randn(b, n, segs, 2, dtype=torch.float64, device=dev, generator=gen))
        seq[:, 0] = mean
        if it == 0:
            ang = torch.arange(8, device=dev, dtype=torch.float64) * (math.pi / 4)
            seq[:, 1:9] = torch.stack((ang.cos(), ang.sin()), 1)[None, :, None, :] * 0.6
            seq[:, 9] = torch.tensor([1.0, 0.0], dtype=torch.float64, device=dev)
        r = simulate(m, z0.repeat_interleave(n, 0), evader_factory(), 'seq', dt, pseq=seq.reshape(b * n, segs, 2))
        ms = torch.tensor(r['min_sep_m'], device=dev, dtype=torch.float64)
        ms = ms.masked_fill(torch.isfinite(torch.tensor(r['exit_s'], device=dev)), float('inf')).reshape(b, n)
        val, ix = ms.min(1); imp = val < best
        mean[imp] = seq[torch.arange(b, device=dev), ix][imp]; best = torch.where(imp, val, best)
        sigma *= 0.8
    return mean, best


def pursuer_seq_from_neural(m, z0, evader, dt=0.025, segs=30):
    """Average the neural pursuer's actions per segment, as a P3 warm start."""
    b, dev = len(z0), z0.device
    z = z0.clone(); evader.reset(b, dev); acc = torch.zeros(b, segs, 2, dtype=torch.float64, device=dev)
    cnt = torch.zeros(segs, dtype=torch.float64, device=dev); steps = round(T_END / dt)
    with torch.no_grad():
        for k in range(steps):
            t = k * dt; p, e = policy(m, z, QUERY)
            e = evader(z, torch.tensor(t, dtype=torch.float64, device=dev), e, torch.ones(b, dtype=torch.bool, device=dev))
            j = min(segs - 1, int(t / T_END * segs)); acc[:, j] += to_a(p); cnt[j] += 1
            nz = step(z, p, e, dt); z = torch.where(contained(nz)[:, None], nz, z)
    return project(acc / cnt[None, :, None])
