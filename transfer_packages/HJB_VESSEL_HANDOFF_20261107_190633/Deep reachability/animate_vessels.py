"""Two-vessel head-on game animation in the WORLD frame, to verify the learned
capture set: from an initial separation INSIDE the danger set the pursuer
captures the evader; from OUTSIDE, the evader escapes.

Both vessels are simulated with their own absolute dynamics. Each step the
relative state (evader in the pursuer's body frame) is fed to the trained value
network; the saddle-point controls (pursuer minimising separation, evader
maximising) are read off the value gradient and applied to each boat.

usage: python3 animate_vessels.py [checkpoint.pt] [out.gif]
"""
import sys
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from config import M11, M22, M23, DELTA, R_COLLIDE
from controlled_tests import load_model, value
from vessel_dynamics import optimal_controls
from value_network import value_and_grads
from hydrodynamics import nu_dot0

DEVICE = "cpu"
DEFAULT_CKPT = ("output/nocoriolis_recheck/step31_9s_lr3e6/"
                "seed0_exact_boundary/joint_30000.pt")


def rel_state(pur, eva):
    """Relative 9-state (evader in pursuer body frame) from absolute poses."""
    xi, yi, pi_, ui, vi, ri = pur
    xe, ye, pe, ue, ve, re = eva
    c, s = math.cos(pi_), math.sin(pi_)
    dx, dy = xe - xi, ye - yi
    X = c * dx + s * dy
    Y = -s * dx + c * dy
    z = torch.tensor([[X, Y, pe - pi_, ue, ve, ui, vi, re, ri]],
                     dtype=torch.float32, device=DEVICE)
    return z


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


def simulate(model, horizon, X0, Y0=0.0, dt=0.02):
    """Head-on: pursuer at origin facing +x, evader ahead at (X0,Y0) facing -x."""
    pur = np.array([0.0, 0.0, 0.0, 0.8, 0.0, 0.0])          # x,y,psi,u,v,r
    eva = np.array([X0, Y0, math.pi, 0.8, 0.0, 0.0])
    with torch.no_grad():
        V0 = float(value(model, rel_state(pur, eva), horizon))
    steps = int(round(horizon / dt))
    P, E, sep = [pur[:3].copy()], [eva[:3].copy()], [math.hypot(X0, Y0)]
    captured = False
    for k in range(steps):
        z = rel_state(pur, eva)
        tau_rem = horizon - k * dt          # remaining time drives the feedback control
        _, _, gradV = value_and_grads(model, z, torch.tensor([-tau_rem],
                                      dtype=torch.float32, device=DEVICE))
        ti, te = optimal_controls(gradV.detach())
        ti, te = ti[0].tolist(), te[0].tolist()
        pur = pur + dt * vessel_deriv(pur, ti[0], ti[1])
        eva = eva + dt * vessel_deriv(eva, te[0], te[1])
        d = math.hypot(eva[0] - pur[0], eva[1] - pur[1])
        P.append(pur[:3].copy()); E.append(eva[:3].copy()); sep.append(d)
        if d <= R_COLLIDE:
            captured = True
            break   # game over at capture; don't simulate meaningless post-capture motion
    return np.array(P), np.array(E), np.array(sep), V0, captured


def boat(ax, color, label):
    (trail,) = ax.plot([], [], "-", color=color, lw=1.2, alpha=0.45)
    (dot,) = ax.plot([], [], "o", color=color, ms=9, zorder=5, label=label)
    (head,) = ax.plot([], [], "-", color=color, lw=2.5, zorder=5)
    return trail, dot, head


def draw(ax, P, E, sep, V0, captured, title, step_stride):
    ax.set_aspect("equal")
    allx = np.concatenate([P[:, 0], E[:, 0]])
    ally = np.concatenate([P[:, 1], E[:, 1]])
    m = 2.0
    ax.set_xlim(allx.min() - m, allx.max() + m)
    ax.set_ylim(ally.min() - m, ally.max() + m)
    ax.set_xlabel("world X [m]"); ax.set_ylabel("world Y [m]")
    p_trail, p_dot, p_head = boat(ax, "#d62728", "pursuer")
    e_trail, e_dot, e_head = boat(ax, "#1f77b4", "evader")
    ring = plt.Circle((0, 0), R_COLLIDE, fc="none", ec="k", ls="--", lw=1)
    ax.add_patch(ring)
    ax.legend(loc="upper right", fontsize=8)
    txt = ax.set_title(title, fontsize=10)
    frames = list(range(0, len(P), step_stride)) + [len(P) - 1]
    L = 0.9  # heading arrow length

    def update(k):
        for trail, dot, head, S in ((p_trail, p_dot, p_head, P),
                                    (e_trail, e_dot, e_head, E)):
            trail.set_data(S[:k + 1, 0], S[:k + 1, 1])
            dot.set_data([S[k, 0]], [S[k, 1]])
            head.set_data([S[k, 0], S[k, 0] + L * math.cos(S[k, 2])],
                          [S[k, 1], S[k, 1] + L * math.sin(S[k, 2])])
        ring.center = (E[k, 0], E[k, 1])
        cap = "CAPTURED" if sep[:k + 1].min() <= R_COLLIDE else "free"
        txt.set_text(f"{title}\nt={k*0.02:4.1f}s  sep={sep[k]:4.2f} m  [{cap}]")
        return p_trail, p_dot, p_head, e_trail, e_dot, e_head, ring, txt

    return update, frames


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CKPT
    out_gif = sys.argv[2] if len(sys.argv) > 2 else \
        "output/nocoriolis_recheck/figures/vessels_headon.gif"
    model, ck = load_model(ckpt, DEVICE)
    horizon = float(ck["horizon"])

    # pick an inside case (V<0) and an outside case (V>0) on the head-on axis
    inside_X = min([1.5, 2.0, 2.5], key=lambda X:
                   float(value(model, rel_state(
                       np.array([0, 0, 0, .8, 0, 0]),
                       np.array([X, 0, math.pi, .8, 0, 0])), horizon)))
    outside_X = 6.0
    cases = [("INSIDE capture set", inside_X), ("OUTSIDE capture set", outside_X)]

    sims = []
    for label, X0 in cases:
        P, E, sep, V0, cap = simulate(model, horizon, X0)
        sims.append((label, X0, P, E, sep, V0, cap))
        print(f"{label}: X0={X0:.1f}m  V0={V0:+.3f}  min_sep={sep.min():.2f}m  "
              f"{'CAPTURED' if cap else 'ESCAPED'}")

    stride = 8
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    updaters, frame_lists = [], []
    for ax, (label, X0, P, E, sep, V0, cap) in zip(axes, sims):
        title = f"{label}  (X0={X0:.1f} m, V0={V0:+.2f})"
        upd, frames = draw(ax, P, E, sep, V0, cap, title, stride)
        updaters.append(upd); frame_lists.append(frames)
    nframes = max(len(f) for f in frame_lists)

    def update(i):
        arts = []
        for upd, frames in zip(updaters, frame_lists):
            k = frames[min(i, len(frames) - 1)]
            arts += list(upd(k))
        return arts

    fig.suptitle(f"Head-on pursuit–evasion (H={horizon:.0f}s model): "
                 f"red=pursuer, blue=evader, dashed=collision disk (R={R_COLLIDE:g} m)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    anim = FuncAnimation(fig, update, frames=nframes, blit=False)
    anim.save(out_gif, writer=PillowWriter(fps=8))
    plt.close(fig)
    print("saved:", out_gif)


if __name__ == "__main__":
    main()
