"""Closed-loop verification ANIMATION for an exact-boundary checkpoint.

Drives the real two-player game forward from a head-on grid of initial states
using the saddle-point controls read off the trained value gradient (pursuer
minimising separation, evader maximising), then checks the realised minimum
separation against the network's own {V<=0} danger prediction.

Outputs a GIF of the relative-position tracks evolving over the horizon (points
coloured by predicted danger, collision disk + predicted tube boundary overlaid)
and prints the agreement / false-safe / false-danger verification numbers.

usage: python3 animate_verify.py [checkpoint.pt] [out.gif]
"""
import sys
import math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from config import (IX, IY, IPSI, IUE, IVE, IUI, IVI, IRE, IRI,
                    M11, M22, M23, DELTA, R_COLLIDE)
from controlled_tests import load_model, value
from vessel_dynamics import drift0, optimal_controls
from value_network import value_and_grads

DEVICE = "cpu"   # keep off the GPU while training runs there
DEFAULT_CKPT = ("output/nocoriolis_recheck/step30_8s_lr3e6/"
                "seed0_exact_boundary/joint_30000.pt")


def rollout(ckpt_path, ng=40, dt=0.02, record_every=8):
    model, ck = load_model(ckpt_path, DEVICE)
    horizon = float(ck["horizon"])
    xs = np.linspace(-12, 12, ng)
    ys = np.linspace(-12, 12, ng)
    XX, YY = np.meshgrid(xs, ys)
    n = ng * ng
    z = torch.zeros(n, 9, device=DEVICE)
    z[:, IX] = torch.tensor(XX.ravel(), dtype=torch.float32)
    z[:, IY] = torch.tensor(YY.ravel(), dtype=torch.float32)
    z[:, IPSI] = math.pi
    z[:, IUE] = z[:, IUI] = 0.8

    with torch.no_grad():
        V0 = value(model, z, horizon)
    pred_danger = (V0 <= 0).cpu().numpy()

    steps = int(round(horizon / dt))
    t_elapsed = torch.zeros(n, device=DEVICE)
    min_sep = torch.sqrt(z[:, IX]**2 + z[:, IY]**2).clone()
    frames = [z[:, [IX, IY]].clone().cpu().numpy()]
    for step in range(steps):
        t_in = -(horizon - t_elapsed)
        _, _, gradV = value_and_grads(model, z, t_in)
        gradV = gradV.detach()
        with torch.no_grad():
            a = drift0(z)
            ti, te = optimal_controls(gradV)
            a[:, IUE] += te[:, 0] / M11
            a[:, IVE] -= M23 * te[:, 1] / DELTA
            a[:, IRE] += M22 * te[:, 1] / DELTA
            a[:, IUI] += ti[:, 0] / M11
            a[:, IVI] -= M23 * ti[:, 1] / DELTA
            a[:, IRI] += M22 * ti[:, 1] / DELTA
            z = z + dt * a
            t_elapsed = t_elapsed + dt
            sep = torch.sqrt(z[:, IX]**2 + z[:, IY]**2 + 1e-12)
            min_sep = torch.minimum(min_sep, sep)
        if (step + 1) % record_every == 0:
            frames.append(z[:, [IX, IY]].clone().cpu().numpy())

    realised = (min_sep <= R_COLLIDE).cpu().numpy()
    stats = dict(
        horizon=horizon,
        agree=float(np.mean(realised == pred_danger)),
        false_safe=float(np.mean(realised & ~pred_danger)),
        false_danger=float(np.mean(~realised & pred_danger)),
        pred_frac=float(pred_danger.mean()),
        realised_frac=float(realised.mean()),
    )
    # static predicted tube boundary at full horizon for the backdrop
    gx, gy = np.meshgrid(np.linspace(-12, 12, 160), np.linspace(-12, 12, 160))
    zg = torch.zeros(gx.size, 9, device=DEVICE)
    zg[:, IX] = torch.tensor(gx.ravel(), dtype=torch.float32)
    zg[:, IY] = torch.tensor(gy.ravel(), dtype=torch.float32)
    zg[:, IPSI] = math.pi
    zg[:, IUE] = zg[:, IUI] = 0.8
    with torch.no_grad():
        Vg = value(model, zg, horizon).cpu().numpy().reshape(gx.shape)
    return frames, pred_danger, realised, stats, (gx, gy, Vg)


def animate(frames, pred_danger, stats, tube, out_gif, dt=0.02, record_every=8):
    gx, gy, Vg = tube
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.contour(gx, gy, Vg, levels=[0.0], colors="k", linewidths=1.5,
               linestyles="--")
    disk = plt.Circle((0, 0), R_COLLIDE, fc="none", ec="lime", lw=2)
    ax.add_patch(disk)
    danger = pred_danger.astype(bool)
    p0 = frames[0]
    sc_d = ax.scatter(p0[danger, 0], p0[danger, 1], s=10, c="#d62728",
                      label="predicted danger (V≤0)")
    sc_s = ax.scatter(p0[~danger, 0], p0[~danger, 1], s=10, c="#1f77b4",
                      label="predicted safe (V>0)")
    ax.set_xlim(-12, 12); ax.set_ylim(-12, 12); ax.set_aspect("equal")
    ax.set_xlabel("relative X [m]"); ax.set_ylabel("relative Y [m]")
    ax.legend(loc="upper right", fontsize=9)
    title = ax.set_title("")

    def update(k):
        p = frames[k]
        sc_d.set_offsets(p[danger])
        sc_s.set_offsets(p[~danger])
        title.set_text(f"H={stats['horizon']:.0f}s closed-loop  "
                       f"t={k*record_every*dt:4.1f}s   "
                       f"(agree={stats['agree']*100:.1f}%, "
                       f"false-safe={stats['false_safe']*100:.2f}%)")
        return sc_d, sc_s, title

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    anim.save(out_gif, writer=PillowWriter(fps=8))
    plt.close(fig)


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CKPT
    out_gif = sys.argv[2] if len(sys.argv) > 2 else \
        "output/nocoriolis_recheck/figures/rollout_verify.gif"
    frames, pred, realised, stats, tube = rollout(ckpt)
    animate(frames, pred, stats, tube, out_gif)
    print("checkpoint:", ckpt)
    print(f"horizon: {stats['horizon']:.0f}s   grid: {len(pred)} states")
    print(f"predicted-danger fraction : {stats['pred_frac']*100:.1f}%")
    print(f"realised-danger fraction  : {stats['realised_frac']*100:.1f}%")
    print(f"agreement                 : {stats['agree']*100:.2f}%")
    print(f"false-SAFE  (pred safe, collided) : {stats['false_safe']*100:.2f}%  <- dangerous")
    print(f"false-DANGER(pred danger, safe)   : {stats['false_danger']*100:.2f}%  <- conservative")
    print("saved:", out_gif)


if __name__ == "__main__":
    main()
