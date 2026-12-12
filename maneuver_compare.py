"""
Side-by-side comparison: current Deep-reachability coupled 3-DOF dynamics
(theta_anneal damping, coupled M) run WITH and WITHOUT the separate C(v)v
Coriolis term. Same test methodology as HJB_PINN/src/maneuvers.py: turning
circle, Kempf zig-zag, Dieudonne spiral. No production files are modified;
this is a standalone diagnostic against config.py / hydrodynamics.py values.
"""
import sys
sys.path.insert(0, "/mnt/newvolume/HJB-PINN1/Deep reachability")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import M11, M22, M33, M23, M32, DELTA, DAMP_SIGN, ARM, FMAX
from hydrodynamics import TA

G = 9.80665
FMAX_KGF = FMAX / G


def damping(u, v, r, c=TA):
    au, av, ar = abs(u), abs(v), abs(r)
    X = (c["Dx_u"]*u + c["Dx_u2"]*u*u + c["Dx_v2"]*v*v + c["Dx_r2"]*r*r + c["Dx_vr"]*v*r
         + c["Dx_u3"]*u**3 + c["Dx_uv2"]*u*v*v + c["Dx_ur2"]*u*r*r + c["Dx_uvr"]*u*v*r
         + c["Dx_absu_u"]*au*u)
    Y = (c["Dy_v"]*v + c["Dy_r"]*r + c["Dy_uv"]*u*v + c["Dy_ur"]*u*r + c["Dy_v3"]*v**3
         + c["Dy_r3"]*r**3 + c["Dy_u2v"]*u*u*v + c["Dy_u2r"]*u*u*r + c["Dy_v2r"]*v*v*r
         + c["Dy_vr2"]*v*r*r + c["Dy_absv_v"]*av*v + c["Dy_u_absv"]*u*av)
    N = (c["Dn_v"]*v + c["Dn_r"]*r + c["Dn_uv"]*u*v + c["Dn_ur"]*u*r + c["Dn_v3"]*v**3
         + c["Dn_r3"]*r**3 + c["Dn_u2v"]*u*u*v + c["Dn_u2r"]*u*u*r + c["Dn_v2r"]*v*v*r
         + c["Dn_vr2"]*v*r*r + c["Dn_absr_r"]*ar*r + c["Dn_u_absr"]*u*ar)
    return X, Y, N


def full_nu_dot(u, v, r, tau_u, tau_r, coriolis_on):
    X, Y, N = damping(u, v, r, TA)
    if coriolis_on:
        a = M22*v + M23*r
        b_u = tau_u + DAMP_SIGN*X + a*r
        b_v = DAMP_SIGN*Y - M11*u*r
        b_r = tau_r + DAMP_SIGN*N - a*u + M11*u*v
    else:
        b_u = tau_u + DAMP_SIGN*X
        b_v = DAMP_SIGN*Y
        b_r = tau_r + DAMP_SIGN*N
    du = b_u / M11
    dv = (M33*b_v - M23*b_r) / DELTA
    dr = (-M32*b_v + M22*b_r) / DELTA
    return du, dv, dr


def state_dot(s, tau_u, tau_r, coriolis_on):
    x, y, psi, u, v, r = s
    du, dv, dr = full_nu_dot(u, v, r, tau_u, tau_r, coriolis_on)
    return np.array([u*np.cos(psi) - v*np.sin(psi),
                      u*np.sin(psi) + v*np.cos(psi),
                      r, du, dv, dr])


def rk4(s, tau_u, tau_r, dt, coriolis_on):
    k1 = state_dot(s, tau_u, tau_r, coriolis_on)
    k2 = state_dot(s + .5*dt*k1, tau_u, tau_r, coriolis_on)
    k3 = state_dot(s + .5*dt*k2, tau_u, tau_r, coriolis_on)
    k4 = state_dot(s + dt*k3, tau_u, tau_r, coriolis_on)
    return s + dt/6*(k1 + 2*k2 + 2*k3 + k4)


def cmd_to_tau(T0, dF):
    Fp = np.clip(T0 + dF/2, 0, FMAX_KGF); Fs = np.clip(T0 - dF/2, 0, FMAX_KGF)
    tau_u = (Fp + Fs) * G
    tau_r = ARM * (Fp - Fs) * G
    return tau_u, tau_r, Fp, Fs


# ---------------------------------------------------------------------
# 1. TURNING CIRCLE
# ---------------------------------------------------------------------
def turning_circle(coriolis_on, T0=0.9, dF=1.0, straight=5.0, T=35.0, dt=0.02):
    tau_u0, tau_r0, _, _ = cmd_to_tau(T0, 0.0)
    tau_u1, tau_r1, _, _ = cmd_to_tau(T0, dF)
    s = np.zeros(6); log = []
    for k in range(int(T/dt)):
        t = k*dt
        tu, tr = (tau_u0, tau_r0) if t < straight else (tau_u1, tau_r1)
        log.append([t, *s])
        s = rk4(s, tu, tr, dt, coriolis_on)
    return np.array(log)


# ---------------------------------------------------------------------
# 2. KEMPF ZIG-ZAG
# ---------------------------------------------------------------------
def zigzag(coriolis_on, T0=0.9, dF=0.6, psi0_deg=20.0, T=70.0, dt=0.02):
    psi0 = np.deg2rad(psi0_deg)
    s = np.zeros(6); log = []; sign = +1.0
    for k in range(int(T/dt)):
        t = k*dt; psi = s[2]
        if sign > 0 and psi >= psi0: sign = -1.0
        elif sign < 0 and psi <= -psi0: sign = +1.0
        tu, tr, Fp, Fs = cmd_to_tau(T0, sign*dF)
        log.append([t, s[0], s[1], s[2], s[5], sign*dF, Fp, Fs])
        s = rk4(s, tu, tr, dt, coriolis_on)
    return np.array(log)


# ---------------------------------------------------------------------
# 3. DIEUDONNE SPIRAL
# ---------------------------------------------------------------------
def spiral(coriolis_on, T0=0.9, dFmax=1.5, step=0.2, hold=20.0, dt=0.02):
    seq = list(np.arange(dFmax, -dFmax-1e-9, -step)) + list(np.arange(-dFmax, dFmax+1e-9, step))
    branch = ["down"]*len(np.arange(dFmax, -dFmax-1e-9, -step)) + \
             ["up"]*len(np.arange(-dFmax, dFmax+1e-9, step))
    s = np.zeros(6)
    tu0, tr0, _, _ = cmd_to_tau(T0, 0.0)
    for _ in range(int(6/dt)): s = rk4(s, tu0, tr0, dt, coriolis_on)
    rows = []
    for dF, br in zip(seq, branch):
        tu, tr, _, _ = cmd_to_tau(T0, dF)
        for _ in range(int(hold/dt)): s = rk4(s, tu, tr, dt, coriolis_on)
        rows.append([dF, s[3], s[4], np.rad2deg(s[5]), br])
    return rows


def run_all(coriolis_on):
    tc = turning_circle(coriolis_on)
    zz = zigzag(coriolis_on)
    sp = spiral(coriolis_on)
    return tc, zz, sp


OUT = "/mnt/newvolume/HJB-PINN1/Deep reachability/output/coriolis_comparison"

results = {}
for label, flag in [("without_coriolis", False), ("with_coriolis", True)]:
    tc, zz, sp = run_all(flag)
    results[label] = dict(tc=tc, zz=zz, sp=sp)

# ============ FIGURE 1: turning circle comparison ============
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for row, (label, title) in enumerate([("without_coriolis", "WITHOUT Coriolis (D(v)v only)"),
                                       ("with_coriolis", "WITH Coriolis (C(v)v + D(v)v)")]):
    tc = results[label]["tc"]
    u, v, r = tc[-1, 4], tc[-1, 5], tc[-1, 6]
    U = np.hypot(u, v); R = U/abs(r) if abs(r) > 1e-6 else np.inf
    ax = axes[row, 0]
    ax.plot(tc[:, 2], tc[:, 1], "b-"); ax.plot(tc[0, 2], tc[0, 1], "go")
    ax.axis("equal"); ax.grid(True, alpha=.3)
    ax.set_xlabel("y East [m]"); ax.set_ylabel("x North [m]")
    ax.set_title(f"{title}\nTurning circle: R={R:.2f} m, r={np.rad2deg(r):.1f} deg/s, u_final={u:.3f} m/s")
    ax = axes[row, 1]
    ax.plot(tc[:, 0], np.rad2deg(tc[:, 6]), label="yaw rate r [deg/s]")
    ax.plot(tc[:, 0], tc[:, 4], label="surge u [m/s]")
    ax.plot(tc[:, 0], tc[:, 5], label="sway v [m/s]")
    ax.set_xlabel("t [s]"); ax.grid(True, alpha=.3); ax.legend(); ax.set_title("States")
    ax = axes[row, 2]
    drift = np.rad2deg(np.arctan2(-tc[:, 5], np.maximum(tc[:, 4], 1e-3)))
    ax.plot(tc[:, 0], drift, "m"); ax.set_xlabel("t [s]"); ax.set_ylabel("drift angle [deg]")
    ax.grid(True, alpha=.3); ax.set_title("Drift angle")
fig.tight_layout()
fig.savefig(f"{OUT}/compare_turning_circle.png", dpi=130); plt.close(fig)

# ============ FIGURE 2: zig-zag comparison ============
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for row, (label, title) in enumerate([("without_coriolis", "WITHOUT Coriolis"),
                                       ("with_coriolis", "WITH Coriolis")]):
    zz = results[label]["zz"]
    ax = axes[row, 0]
    ax.plot(zz[:, 0], np.rad2deg(zz[:, 3]), "b", lw=1.6, label="heading psi [deg]")
    ax.plot(zz[:, 0], np.rad2deg(zz[:, 4]), "g", alpha=.6, label="yaw rate [deg/s]")
    ax.plot(zz[:, 0], np.sign(zz[:, 5])*20.0, "r--", lw=0.9, label="turn command (+/-20 band)")
    ax.axhline(20, color="0.7", lw=.6); ax.axhline(-20, color="0.7", lw=.6)
    ax.set_xlabel("t [s]"); ax.grid(True, alpha=.3); ax.legend()
    psi_max, psi_min = np.rad2deg(zz[:, 3]).max(), np.rad2deg(zz[:, 3]).min()
    ax.set_title(f"{title}\nZig-zag 20/20: heading range [{psi_min:.1f}, {psi_max:.1f}] deg")
    ax = axes[row, 1]
    ax.plot(zz[:, 0], zz[:, 6], "C0", label="F_port [kgf]")
    ax.plot(zz[:, 0], zz[:, 7], "C1", label="F_stbd [kgf]")
    ax.set_xlabel("t [s]"); ax.set_ylabel("thrust [kgf]"); ax.grid(True, alpha=.3)
    ax.legend(); ax.set_title("Thruster forces")
fig.tight_layout()
fig.savefig(f"{OUT}/compare_zigzag.png", dpi=130); plt.close(fig)

# ============ FIGURE 3: spiral comparison (overlay, direct) ============
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
gaps = {}
for ax, (label, title) in zip(axes, [("without_coriolis", "WITHOUT Coriolis"),
                                      ("with_coriolis", "WITH Coriolis")]):
    sp = results[label]["sp"]
    down = [(d, r) for d, u, v, r, b in sp if b == "down"]
    up = [(d, r) for d, u, v, r, b in sp if b == "up"]
    gap = max(abs(dr - ur) for (dd, dr), (uu, ur) in zip(sorted(down), sorted(up)))
    gaps[label] = gap
    ax.plot([d for d, r in up], [r for d, r in up], "s-", color="tab:green", ms=4, label="sweep up")
    ax.plot([d for d, r in down], [r for d, r in down], "o--", color="tab:blue", ms=4, label="sweep down")
    ax.axhline(0, color="k", lw=.6); ax.axvline(0, color="k", lw=.6)
    ax.set_xlabel("thrust differential dF [kgf]"); ax.set_ylabel("steady yaw rate r [deg/s]")
    ax.set_title(f"{title}\nDieudonne spiral: max up/down gap = {gap:.2f} deg/s")
    ax.grid(True, alpha=.3); ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/compare_spiral.png", dpi=130); plt.close(fig)

# ---- console summary ----
print("=" * 70)
print("SUMMARY (current Deep-reachability coupled M + theta_anneal damping)")
print("=" * 70)
for label, title in [("without_coriolis", "WITHOUT Coriolis"), ("with_coriolis", "WITH Coriolis")]:
    tc, zz, sp = results[label]["tc"], results[label]["zz"], results[label]["sp"]
    u, v, r = tc[-1, 4], tc[-1, 5], tc[-1, 6]
    U = np.hypot(u, v); R = U/abs(r) if abs(r) > 1e-6 else np.inf
    psi = np.rad2deg(zz[:, 3])
    print(f"\n--- {title} ---")
    print(f"  Turning circle: steady R={R:.2f} m, r={np.rad2deg(r):.1f} deg/s, u_final={u:.4f} m/s")
    print(f"  Zig-zag: heading range [{psi.min():.1f}, {psi.max():.1f}] deg (command band +/-20)")
    print(f"  Spiral up/down gap: {gaps[label]:.3f} deg/s")
print("\nSaved figures to:", OUT)
