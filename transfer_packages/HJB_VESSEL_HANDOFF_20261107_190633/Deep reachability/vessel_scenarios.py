"""Two-vessel head-on pursuit-evasion scenarios with full telemetry.

For a trained value network we visualise the learned capture set and play the
real saddle-point game forward in the WORLD frame using the CORRECT feedback
control (evaluated at the shrinking remaining time tau).  Two scenarios:

  * ESCAPE  : evader starts JUST OUTSIDE the capture set  -> should escape.
  * CAPTURE : evader starts INSIDE the capture set        -> should be caught.

Each scenario writes, into its own folder:
  <case>_animation.gif  : world-frame boats + heading + trails, with the
                          predicted capture region ("danger area") drawn
                          co-moving/rotating with the pursuer, and the
                          collision disk.
  <case>_telemetry.png  : time series of surge u, sway v, yaw-rate r, heading
                          psi, thruster tau_u, thruster tau_r, separation, and
                          the network's predicted value V(t) - for both vessels.

usage: python3 vessel_scenarios.py [checkpoint.pt] [out_dir]
"""
import sys
import math
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

from config import M11, M22, M23, DELTA, R_COLLIDE
from controlled_tests import load_model, value
from vessel_dynamics import optimal_controls
from value_network import value_and_grads
from hydrodynamics import nu_dot0

DEVICE = "cpu"
DEFAULT_CKPT = ("output/nocoriolis_recheck/step34_10s_sharpen/"
                "seed0_exact_boundary/joint_30000.pt")
PUR = "#d62728"   # pursuer red
EVA = "#1f77b4"   # evader blue


# ----------------------------------------------------------------------------
# dynamics helpers
# ----------------------------------------------------------------------------
def rel_state(pur, eva):
    """Relative 9-state (evader in pursuer body frame) from absolute poses."""
    xi, yi, pi_, ui, vi, ri = pur
    xe, ye, pe, ue, ve, re = eva
    c, s = math.cos(pi_), math.sin(pi_)
    dx, dy = xe - xi, ye - yi
    X = c * dx + s * dy
    Y = -s * dx + c * dy
    return torch.tensor([[X, Y, pe - pi_, ue, ve, ui, vi, re, ri]],
                        dtype=torch.float32, device=DEVICE)


def vessel_deriv(state, tau_u, tau_r):
    """d/dt of one boat [x,y,psi,u,v,r] under thruster (tau_u,tau_r)."""
    x, y, psi, u, v, r = state
    du, dv, dr = nu_dot0(torch.tensor(u), torch.tensor(v), torch.tensor(r))
    du = float(du) + tau_u / M11
    dv = float(dv) - M23 * tau_r / DELTA
    dr = float(dr) + M22 * tau_r / DELTA
    xdot = u * math.cos(psi) - v * math.sin(psi)
    ydot = u * math.sin(psi) + v * math.cos(psi)
    return np.array([xdot, ydot, r, du, dv, dr])


def simulate(model, horizon, X0, dt=0.02):
    """Head-on: pursuer at origin facing +x, evader ahead at (X0,0) facing -x.
    Returns a telemetry dict with per-step histories and the capture flag."""
    pur = np.array([0.0, 0.0, 0.0, 0.8, 0.0, 0.0])          # x,y,psi,u,v,r
    eva = np.array([X0, 0.0, math.pi, 0.8, 0.0, 0.0])
    V0 = float(value(model, rel_state(pur, eva), horizon))
    steps = int(round(horizon / dt))
    log = {k: [] for k in ("t", "sep", "V",
                           "pur", "eva",
                           "tau_u_i", "tau_r_i", "tau_u_e", "tau_r_e")}
    captured = False
    for k in range(steps + 1):
        z = rel_state(pur, eva)
        tau_rem = horizon - k * dt                       # shrinking remaining time
        v_pred, _, gradV = value_and_grads(
            model, z, torch.tensor([-max(tau_rem, 0.0)],
                                   dtype=torch.float32, device=DEVICE))
        ti, te = optimal_controls(gradV.detach())
        ti, te = ti[0].tolist(), te[0].tolist()
        d = math.hypot(eva[0] - pur[0], eva[1] - pur[1])
        log["t"].append(k * dt); log["sep"].append(d)
        log["V"].append(float(v_pred.detach()))
        log["pur"].append(pur.copy()); log["eva"].append(eva.copy())
        log["tau_u_i"].append(ti[0]); log["tau_r_i"].append(ti[1])
        log["tau_u_e"].append(te[0]); log["tau_r_e"].append(te[1])
        if d <= R_COLLIDE:
            captured = True
            break
        if k == steps:
            break
        pur = pur + dt * vessel_deriv(pur, ti[0], ti[1])
        eva = eva + dt * vessel_deriv(eva, te[0], te[1])
    for key in log:
        log[key] = np.array(log[key])
    log["V0"], log["X0"], log["captured"] = V0, X0, captured
    log["horizon"] = horizon
    return log


# ----------------------------------------------------------------------------
# capture-set boundary in the (pursuer) relative frame, head-on slice
# ----------------------------------------------------------------------------
def capture_boundary(model, horizon, extent=6.0, n=240):
    xs = np.linspace(-extent, extent, n)
    ys = np.linspace(-extent, extent, n)
    gx, gy = np.meshgrid(xs, ys)
    z = torch.zeros(gx.size, 9)
    z[:, 0] = torch.tensor(gx.ravel(), dtype=torch.float32)
    z[:, 1] = torch.tensor(gy.ravel(), dtype=torch.float32)
    z[:, 2] = math.pi
    z[:, 3] = z[:, 5] = 0.8
    with torch.no_grad():
        Vg = value(model, z, horizon).numpy().reshape(gx.shape)
    cs = plt.contour(xs, ys, Vg, levels=[0.0])
    segs = cs.allsegs[0]
    plt.close()
    if not segs:
        return np.empty((0, 2))
    return max(segs, key=len)          # largest closed loop = capture region


def to_world(seg_rel, pur):
    """Rotate+translate a relative-frame curve into world by the pursuer pose."""
    xi, yi, psi = pur[0], pur[1], pur[2]
    c, s = math.cos(psi), math.sin(psi)
    X, Y = seg_rel[:, 0], seg_rel[:, 1]
    wx = xi + c * X - s * Y
    wy = yi + s * X + c * Y
    return np.column_stack([wx, wy])


# ----------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------
def render_animation(log, seg_rel, title, out_gif, stride=8):
    P = np.stack(log["pur"]); E = np.stack(log["eva"])
    fig, ax = plt.subplots(figsize=(7.2, 7.0))
    ax.set_aspect("equal")
    allx = np.concatenate([P[:, 0], E[:, 0]]); ally = np.concatenate([P[:, 1], E[:, 1]])
    m = 2.5
    ax.set_xlim(allx.min() - m, allx.max() + m)
    ax.set_ylim(ally.min() - m, ally.max() + m)
    ax.set_xlabel("world X [m]"); ax.set_ylabel("world Y [m]")

    region = Polygon(to_world(seg_rel, P[0]) if len(seg_rel) else [[0, 0]],
                     closed=True, fc=PUR, ec=PUR, alpha=0.15, lw=1.5, zorder=1,
                     label="capture region (V≤0)")
    ax.add_patch(region)
    disk = plt.Circle((P[0, 0], P[0, 1]), R_COLLIDE, fc="none", ec="k",
                      ls="--", lw=1, zorder=2)
    ax.add_patch(disk)
    (p_trail,) = ax.plot([], [], "-", color=PUR, lw=1.2, alpha=0.45)
    (e_trail,) = ax.plot([], [], "-", color=EVA, lw=1.2, alpha=0.45)
    (p_dot,) = ax.plot([], [], "o", color=PUR, ms=10, zorder=6, label="pursuer")
    (e_dot,) = ax.plot([], [], "o", color=EVA, ms=10, zorder=6, label="evader")
    (p_head,) = ax.plot([], [], "-", color=PUR, lw=2.5, zorder=6)
    (e_head,) = ax.plot([], [], "-", color=EVA, lw=2.5, zorder=6)
    ax.legend(loc="upper right", fontsize=8)
    txt = ax.set_title(title, fontsize=10)
    L = 0.9
    frames = list(range(0, len(P), stride)) + [len(P) - 1]

    def update(k):
        if len(seg_rel):
            region.set_xy(to_world(seg_rel, P[k]))
        disk.center = (P[k, 0], P[k, 1])
        for trail, dot, head, S in ((p_trail, p_dot, p_head, P),
                                    (e_trail, e_dot, e_head, E)):
            trail.set_data(S[:k + 1, 0], S[:k + 1, 1])
            dot.set_data([S[k, 0]], [S[k, 1]])
            head.set_data([S[k, 0], S[k, 0] + L * math.cos(S[k, 2])],
                          [S[k, 1], S[k, 1] + L * math.sin(S[k, 2])])
        cap = "CAPTURED" if log["sep"][:k + 1].min() <= R_COLLIDE else "free"
        txt.set_text(f"{title}\nt={log['t'][k]:4.1f}s  sep={log['sep'][k]:4.2f} m  [{cap}]")
        return region, disk, p_trail, e_trail, p_dot, e_dot, p_head, e_head, txt

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(out_gif, writer=PillowWriter(fps=8))
    plt.close(fig)


def render_telemetry(log, title, out_png):
    P = np.stack(log["pur"]); E = np.stack(log["eva"]); t = log["t"]
    fig, ax = plt.subplots(4, 2, figsize=(12, 12), sharex=True)

    def two(a, yi, ye, ylab, deg=False):
        f = math.degrees if deg else (lambda x: x)
        a.plot(t, [f(v) for v in yi], color=PUR, label="pursuer")
        a.plot(t, [f(v) for v in ye], color=EVA, label="evader")
        a.set_ylabel(ylab); a.grid(alpha=0.3); a.legend(fontsize=8)

    ax[0, 0].plot(t, log["sep"], "k")
    ax[0, 0].axhline(R_COLLIDE, color="r", ls="--", lw=1, label=f"R={R_COLLIDE:g} m")
    ax[0, 0].set_ylabel("separation [m]"); ax[0, 0].grid(alpha=0.3); ax[0, 0].legend(fontsize=8)
    ax[0, 1].plot(t, log["V"], color="tab:purple")
    ax[0, 1].axhline(0, color="k", ls="--", lw=1)
    ax[0, 1].set_ylabel("predicted value V(t)"); ax[0, 1].grid(alpha=0.3)

    two(ax[1, 0], P[:, 3], E[:, 3], "surge u [m/s]")
    two(ax[1, 1], P[:, 4], E[:, 4], "sway v [m/s]")
    two(ax[2, 0], P[:, 5], E[:, 5], "yaw rate r [rad/s]")
    two(ax[2, 1], P[:, 2], E[:, 2], "heading psi [deg]", deg=True)
    two(ax[3, 0], log["tau_u_i"], log["tau_u_e"], "thruster tau_u")
    two(ax[3, 1], log["tau_r_i"], log["tau_r_e"], "thruster tau_r")
    ax[3, 0].set_xlabel("time [s]"); ax[3, 1].set_xlabel("time [s]")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CKPT
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else \
        Path("output/nocoriolis_recheck/vessel_scenarios")
    model, ck = load_model(ckpt, DEVICE)
    horizon = float(ck["horizon"])
    seg_rel = capture_boundary(model, horizon)

    # locate the head-on boundary crossing, then place the two cases around it
    Xs = np.linspace(0.5, 5.0, 91)
    z = torch.zeros(len(Xs), 9); z[:, 0] = torch.tensor(Xs, dtype=torch.float32)
    z[:, 2] = math.pi; z[:, 3] = z[:, 5] = 0.8
    Vaxis = value(model, z, horizon).detach().numpy()
    vcross = Xs[np.argmax(Vaxis >= 0)]           # network {V=0} head-on crossing

    # realised closed-loop capture crossing: largest head-on X0 that is actually
    # caught when BOTH boats play the learned feedback game.  With the sharpened
    # (conservative) value this sits INSIDE the {V=0} crossing, so we anchor the
    # demonstration cases to it rather than to {V=0}.
    realized = 0.0
    for Xp in np.arange(2.0, vcross + 0.6, 0.3):
        if simulate(model, horizon, float(Xp))["captured"]:
            realized = float(Xp)
    gap_mid = 0.5 * (realized + vcross) if vcross > realized else vcross + 0.35
    cases = [
        ("1_captured", max(realized - 0.6, 1.0),
         "INSIDE realised capture set (pursuer catches)"),
        ("2_conservative", gap_mid,
         "CONSERVATIVE gap: {V<=0} predicts danger, competent evader still escapes"),
        ("3_clear",  vcross + 1.3,
         "WELL OUTSIDE {V<=0} (true, certified escape)"),
    ]
    print(f"checkpoint: {ckpt}")
    print(f"horizon={horizon:.0f}s  network {{V=0}} X≈{vcross:.2f} m  "
          f"realised capture X≈{realized:.2f} m")

    for name, X0, label in cases:
        case_dir = out_dir / name
        case_dir.mkdir(parents=True, exist_ok=True)
        log = simulate(model, horizon, X0)
        status = "CAPTURED" if log["captured"] else "ESCAPED"
        title = (f"{label}\nX0={X0:.2f} m,  V0={log['V0']:+.2f},  "
                 f"min_sep={log['sep'].min():.2f} m  [{status}]")
        render_animation(log, seg_rel, title, str(case_dir / f"{name}_animation.gif"))
        render_telemetry(log, title, str(case_dir / f"{name}_telemetry.png"))
        print(f"  {name}: X0={X0:.2f}  V0={log['V0']:+.3f}  "
              f"min_sep={log['sep'].min():.2f}  {status}  -> {case_dir}")


if __name__ == "__main__":
    main()
