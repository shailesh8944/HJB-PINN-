"""Standard ship-maneuvering test suite for the identified 3-DOF model as
wired into the HJI trainer (hydrodynamics.nu_dot0 + coupled control injection,
exactly as vessel_scenarios.vessel_deriv). Open-loop, single vessel.

Tests:
  1. Dieudonne spiral  -> directional-stability signature (single-valued r(tau_r)
                          = stable; hysteresis loop = unstable).
  2. Zig-zag 20/20     -> overshoot / yaw checking ability.
  3. Turning circle    -> steady turn radius at a fixed helm.
  4. Straight line     -> port/starboard symmetry.

usage: python3 maneuvering_suite.py
"""
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import M11, M22, M23, DELTA, FMAX, ARM
from hydrodynamics import nu_dot0


def deriv(state, tau_u, tau_r):
    """d/dt of one boat [x,y,psi,u,v,r] under thruster (tau_u,tau_r).
    Identical dynamics to vessel_scenarios.vessel_deriv."""
    x, y, psi, u, v, r = state
    du, dv, dr = nu_dot0(torch.tensor(u), torch.tensor(v), torch.tensor(r))
    du = float(du) + tau_u / M11
    dv = float(dv) - M23 * tau_r / DELTA
    dr = float(dr) + M22 * tau_r / DELTA
    xdot = u * math.cos(psi) - v * math.sin(psi)
    ydot = u * math.sin(psi) + v * math.cos(psi)
    return np.array([xdot, ydot, r, du, dv, dr])


def rk4(state, tau_u, tau_r, dt):
    k1 = deriv(state, tau_u, tau_r)
    k2 = deriv(state + 0.5 * dt * k1, tau_u, tau_r)
    k3 = deriv(state + 0.5 * dt * k2, tau_u, tau_r)
    k4 = deriv(state + dt * k3, tau_u, tau_r)
    return state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


# a moderate cruise thrust (~holds u around 0.8 m/s) and a modest helm moment
# kept inside the identified/trusted envelope (differential thrust <~0.7 kgf).
TAU_U_CRUISE = 12.0                 # N  (surge)
KGF = 9.80665
TAU_R_HELM = ARM * 0.6 * KGF        # ~0.6 kgf differential -> moment [N m]


# ---------------------------------------------------------------------------
def spiral_test(dt=0.02):
    """Dieudonne: quasi-static ramp of helm up->down->up, record r vs tau_r."""
    tau_max = ARM * 0.7 * KGF
    ramp = 220.0                     # s per leg (slow => quasi-steady)
    legs = [( +tau_max, ramp), (-tau_max, ramp), (+tau_max, ramp)]
    # build a slow triangular tau_r(t): 0->+max->-max->+max->0
    seq = [0.0, +tau_max, -tau_max, +tau_max, 0.0]
    cmd_t, cmd_v = [], []
    T = 0.0
    for a, b in zip(seq[:-1], seq[1:]):
        n = int(ramp / dt)
        for i in range(n):
            cmd_t.append(T); cmd_v.append(a + (b - a) * i / n); T += dt
    cmd_t = np.array(cmd_t); cmd_v = np.array(cmd_v)

    s = np.array([0.0, 0.0, 0.0, 0.6, 0.0, 0.0])
    taur_hist, r_hist = [], []
    for tr in cmd_v:
        s = rk4(s, TAU_U_CRUISE, float(tr), dt)
        taur_hist.append(tr); r_hist.append(s[5])
    return np.array(taur_hist), np.array(r_hist), cmd_t


def zigzag_test(psi_switch_deg=20.0, dt=0.02, t_end=80.0):
    s = np.array([0.0, 0.0, 0.0, 0.8, 0.0, 0.0])
    sw = math.radians(psi_switch_deg)
    sign = +1.0
    t, psi_h, cmd_h, r_h = [], [], [], []
    T = 0.0
    while T < t_end:
        if sign > 0 and s[2] >= sw:
            sign = -1.0
        elif sign < 0 and s[2] <= -sw:
            sign = +1.0
        tau_r = sign * TAU_R_HELM
        s = rk4(s, TAU_U_CRUISE, tau_r, dt)
        t.append(T); psi_h.append(math.degrees(s[2]))
        cmd_h.append(sign * psi_switch_deg); r_h.append(s[5]); T += dt
    return np.array(t), np.array(psi_h), np.array(cmd_h), np.array(r_h)


def turning_circle(dt=0.02, t_end=120.0):
    s = np.array([0.0, 0.0, 0.0, 0.8, 0.0, 0.0])
    xs, ys, r_h, t = [], [], [], []
    T = 0.0
    while T < t_end:
        s = rk4(s, TAU_U_CRUISE, TAU_R_HELM, dt)
        xs.append(s[0]); ys.append(s[1]); r_h.append(s[5]); t.append(T); T += dt
    return np.array(xs), np.array(ys), np.array(r_h), np.array(t)


def straight_line(dt=0.02, t_end=40.0):
    s = np.array([0.0, 0.0, 0.0, 0.8, 0.0, 0.0])
    xs, ys, v_h, r_h, t = [], [], [], [], []
    T = 0.0
    while T < t_end:
        s = rk4(s, TAU_U_CRUISE, 0.0, dt)
        xs.append(s[0]); ys.append(s[1]); v_h.append(s[4]); r_h.append(s[5]); t.append(T); T += dt
    return np.array(xs), np.array(ys), np.array(v_h), np.array(r_h), np.array(t)


def main():
    out = Path("output/coriolis_comparison")
    out.mkdir(parents=True, exist_ok=True)

    taur, rr, _ = spiral_test()
    zt, zpsi, zcmd, zr = zigzag_test()
    tcx, tcy, tcr, tct = turning_circle()
    slx, sly, slv, slr, slt = straight_line()

    # ---- summary numbers ----
    # steady turn radius from the last third of the circle (fit centre)
    n = len(tcx); tail = slice(2 * n // 3, n)
    xc = tcx[tail].mean(); yc = tcy[tail].mean()
    R_turn = np.hypot(tcx[tail] - xc, tcy[tail] - yc).mean()
    r_steady = tcr[tail].mean()

    # zigzag overshoot: max |psi| beyond the 20 deg switch
    overshoot = zpsi.max() - 20.0

    # straight-line asymmetry: net lateral drift & yaw
    lateral = sly[-1]
    yaw_final = slr[-1]

    print("=" * 60)
    print("MANEUVERING SUITE  (rigid-body Coriolis, eqs 7-9)")
    print("=" * 60)
    print(f"cruise tau_u = {TAU_U_CRUISE:.2f} N   helm tau_r = {TAU_R_HELM:.3f} N m "
          f"(~0.6 kgf diff)")
    print(f"[turning circle] steady radius  R = {R_turn:.3f} m")
    print(f"[turning circle] steady yaw rate r = {r_steady:+.4f} rad/s")
    print(f"[zig-zag 20/20 ] first overshoot   = {overshoot:+.2f} deg")
    print(f"[straight line ] lateral drift      = {lateral:+.3e} m")
    print(f"[straight line ] final yaw rate     = {yaw_final:+.3e} rad/s")
    # spiral single-valued check: compare r at same tau_r on up vs down leg
    print(f"[spiral        ] r range = [{rr.min():+.4f}, {rr.max():+.4f}] rad/s")

    # ---- figure ----
    fig, ax = plt.subplots(2, 2, figsize=(13, 11))

    ax[0, 0].plot(taur, rr, lw=0.8, color="tab:blue")
    ax[0, 0].axhline(0, color="k", lw=0.6); ax[0, 0].axvline(0, color="k", lw=0.6)
    ax[0, 0].set_xlabel("helm moment  tau_r  [N m]")
    ax[0, 0].set_ylabel("yaw rate  r  [rad/s]")
    ax[0, 0].set_title("Dieudonne spiral  (single-valued through 0 = stable)")
    ax[0, 0].grid(alpha=0.3)

    ax[0, 1].plot(zt, zpsi, color="tab:blue", label="heading psi")
    ax[0, 1].plot(zt, zcmd, color="tab:red", ls="--", lw=1, label="command +/-20 deg")
    ax[0, 1].set_xlabel("time [s]"); ax[0, 1].set_ylabel("heading psi [deg]")
    ax[0, 1].set_title(f"Zig-zag 20/20  (overshoot {overshoot:+.1f} deg)")
    ax[0, 1].grid(alpha=0.3); ax[0, 1].legend(fontsize=8)

    ax[1, 0].plot(tcx, tcy, color="tab:blue")
    ax[1, 0].plot(xc, yc, "k+", ms=10)
    ax[1, 0].set_aspect("equal")
    ax[1, 0].set_xlabel("world X [m]"); ax[1, 0].set_ylabel("world Y [m]")
    ax[1, 0].set_title(f"Turning circle  (R = {R_turn:.2f} m, r = {r_steady:+.3f} rad/s)")
    ax[1, 0].grid(alpha=0.3)

    ax[1, 1].plot(slt, slv, color="tab:green", label="sway v [m/s]")
    ax[1, 1].plot(slt, slr, color="tab:orange", label="yaw r [rad/s]")
    ax[1, 1].set_xlabel("time [s]"); ax[1, 1].set_ylabel("v, r")
    ax[1, 1].set_title(f"Straight line  (lateral drift {lateral:+.1e} m)")
    ax[1, 1].grid(alpha=0.3); ax[1, 1].legend(fontsize=8)

    fig.suptitle("Maneuvering suite - identified model as wired in HJI trainer "
                 "(rigid-body Coriolis)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    png = out / "maneuvering_rigidbody.png"
    fig.savefig(png, dpi=120)
    plt.close(fig)
    print(f"\nsaved -> {png}")


if __name__ == "__main__":
    main()
