"""How the learned capture set ("danger area") changes with the RELATIVE heading
between pursuer and evader.  In the relative 9-state only psi_rel = psi_e - psi_i
(plus the body-frame velocities) changes the geometry; an absolute rotation of
both boats merely spins the whole picture.  So we sweep psi_rel and, for each,
draw the {V<=0} slice in the pursuer body frame.  No retraining required.

Also prints the mean |VI residual| on each slice so you can see whether the
network is as well-trained off the head-on axis as it is on it.

usage: python3 render_orientation_sweep.py [checkpoint.pt] [out_dir]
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

from config import R_COLLIDE
from controlled_tests import load_model, value
from vessel_dynamics import game_vi_residual
from value_network import value_and_grads

DEVICE = "cpu"
DEFAULT_CKPT = ("output/nocoriolis_recheck/step34_10s_sharpen/"
                "seed0_exact_boundary/joint_30000.pt")


def slice_grid(psi_rel, n=220, extent=6.0, speed=0.8):
    xs = np.linspace(-extent, extent, n)
    ys = np.linspace(-extent, extent, n)
    gx, gy = np.meshgrid(xs, ys)
    z = torch.zeros(gx.size, 9)
    z[:, 0] = torch.tensor(gx.ravel(), dtype=torch.float32)
    z[:, 1] = torch.tensor(gy.ravel(), dtype=torch.float32)
    z[:, 2] = psi_rel
    z[:, 3] = z[:, 5] = speed          # evader & pursuer surge in body frame
    return z, gx, gy, xs, ys


def value_slice(model, horizon, psi_rel, **kw):
    z, gx, gy, xs, ys = slice_grid(psi_rel, **kw)
    with torch.no_grad():
        V = torch.cat([value(model, b, horizon) for b in z.split(8192)])
    return V.numpy().reshape(gx.shape), xs, ys


def vi_on_slice(model, horizon, psi_rel, n=48):
    """Mean |VI residual| on the slice at a random remaining time."""
    z, gx, gy, xs, ys = slice_grid(psi_rel, n=n)
    tc = -horizon * torch.rand(z.shape[0])
    v, dt, g = value_and_grads(model, z, tc)
    return float(game_vi_residual(z, v, dt, g).abs().mean().detach())


def cell_area(xs, ys):
    return float((xs[1] - xs[0]) * (ys[1] - ys[0]))


def split_components(Vg):
    """Label connected {V<=0} components; return (labels, largest_id, areas_cells).
    Falls back to a single component if scipy is unavailable."""
    mask = Vg <= 0
    try:
        from scipy import ndimage
        lab, nc = ndimage.label(mask)
    except Exception:
        return mask.astype(int), 1, {1: int(mask.sum())}
    areas = {c: int((lab == c).sum()) for c in range(1, nc + 1)}
    largest = max(areas, key=areas.get) if areas else 0
    return lab, largest, areas


def draw_vessels(ax, psi_rel_rad, L=1.4):
    """Sketch both boats' headings: pursuer fixed at the body-frame origin
    pointing +X (heading 0); evader heading = psi_rel shown as a labelled key.
    Every point of the plot is a candidate evader POSITION; the arrow only sets
    the evader's ORIENTATION, which is constant across the slice."""
    ax.annotate("", xy=(L, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="navy", lw=2.2))
    ax.plot(0, 0, "o", color="navy", ms=5, zorder=5)
    ax.text(0.15, 0.45, "pursuer", color="navy", fontsize=8, fontweight="bold")
    ex, ey = -4.2, 4.2
    dx, dy = L * math.cos(psi_rel_rad), L * math.sin(psi_rel_rad)
    ax.annotate("", xy=(ex + dx, ey + dy), xytext=(ex, ey),
                arrowprops=dict(arrowstyle="-|>", color="darkred", lw=2.2))
    ax.plot(ex, ey, "o", color="darkred", ms=5, zorder=5)
    ax.text(ex, ey - 1.0, "evader\nheading", color="darkred", fontsize=7.5,
            ha="center", va="top")


def render_grid(model, horizon, out_png, headings_deg):
    n = len(headings_deg)
    cols = min(4, n); rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows),
                             squeeze=False)
    print(f"{'psi_rel':>8} {'capture_area':>13} {'islands':>8} {'mean|VI|':>9}")
    for i, deg in enumerate(headings_deg):
        ax = axes[i // cols][i % cols]
        psi = math.radians(deg)
        Vg, xs, ys = value_slice(model, horizon, psi)
        vmax = float(np.abs(Vg).max())
        ax.contourf(xs, ys, Vg, levels=40, cmap="RdBu", vmin=-vmax, vmax=vmax)
        gx, gy = np.meshgrid(xs, ys)
        lab, largest, areas = split_components(Vg)
        ca = cell_area(xs, ys)
        # main (physical) capture region: solid black boundary
        main_mask = np.where(lab == largest, -1.0, 1.0)
        ax.contour(xs, ys, main_mask, levels=[0.0], colors="k", linewidths=2.0)
        # spurious disconnected islands: dashed grey, ringed + labelled
        n_islands = 0
        for c, cells in areas.items():
            if c == largest or cells < 3:
                continue
            n_islands += 1
            cm = lab == c
            cx, cy = gx[cm].mean(), gy[cm].mean()
            other = np.where(cm, -1.0, 1.0)
            ax.contour(xs, ys, other, levels=[0.0], colors="0.4",
                       linewidths=1.2, linestyles="--")
            ax.add_patch(plt.Circle((cx, cy), 0.9, fill=False, ec="0.4",
                                    lw=1.0, ls=":"))
            ax.annotate("spurious\nisland", xy=(cx, cy), xytext=(cx, cy - 1.9),
                        ha="center", va="top", fontsize=7, color="0.35",
                        arrowprops=dict(arrowstyle="->", color="0.5", lw=.8))
        ax.add_patch(plt.Circle((0, 0), R_COLLIDE, fill=False, ec="lime",
                                lw=1.5, ls="--"))
        draw_vessels(ax, psi)
        area_main = areas.get(largest, 0) * ca
        vi = vi_on_slice(model, horizon, psi)
        print(f"{deg:6.0f} deg {area_main:10.2f} m^2 {n_islands:8d} {vi:9.4f}")
        ax.set_title(f"psi_rel={deg:.0f} deg\ncapture area={area_main:.1f} m$^2$, "
                     f"|VI|={vi:.3f}")
        ax.set_xlabel("rel X [m]"); ax.set_ylabel("rel Y [m]")
        ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)
        ax.set_aspect("equal")
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")
    fig.suptitle(f"Capture set vs relative heading (H={horizon:.0f}s).  psi_rel=180 deg "
                 f"is head-on.\nPursuer at origin (heading +X); evader heading = psi_rel. "
                 f"Solid = capture set; dashed grey = spurious {{V<=0}} island (escapes on rollout).",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def render_gif(model, horizon, out_gif, n_frames=48):
    degs = np.linspace(0, 360, n_frames, endpoint=False)
    Vg0, xs, ys = value_slice(model, horizon, 0.0)
    vmax = 6.0
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.set_aspect("equal"); ax.set_xlabel("rel X [m]"); ax.set_ylabel("rel Y [m]")
    disk = plt.Circle((0, 0), R_COLLIDE, fill=False, ec="lime", lw=1.5, ls="--")
    ax.add_patch(disk)
    ca = cell_area(xs, ys)

    def update(k):
        for c in list(ax.collections):
            c.remove()
        ax.add_patch(disk)
        psi = math.radians(degs[k])
        Vg, _, _ = value_slice(model, horizon, psi, n=160)
        ax.contourf(xs[:160] if False else np.linspace(xs[0], xs[-1], 160),
                    np.linspace(ys[0], ys[-1], 160), Vg, levels=40,
                    cmap="RdBu", vmin=-vmax, vmax=vmax)
        ax.contour(np.linspace(xs[0], xs[-1], 160),
                   np.linspace(ys[0], ys[-1], 160), Vg, levels=[0.0],
                   colors="k", linewidths=2.0)
        area = float((Vg <= 0).sum()) * (float(np.linspace(xs[0], xs[-1], 160)[1]
                     - np.linspace(xs[0], xs[-1], 160)[0]) ** 2)
        ax.set_title(f"psi_rel={degs[k]:.0f} deg  capture area={area:.1f} m$^2$")
        return ax.collections

    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    anim.save(out_gif, writer=PillowWriter(fps=8))
    plt.close(fig)


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CKPT
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else \
        Path("output/nocoriolis_recheck/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    model, ck = load_model(ckpt, DEVICE)
    horizon = float(ck["horizon"])
    print(f"checkpoint: {ckpt}\nhorizon={horizon:.0f}s")
    render_grid(model, horizon, str(out_dir / "capture_vs_heading.png"),
                headings_deg=[0, 45, 90, 135, 180, 225, 270, 315])
    render_gif(model, horizon, str(out_dir / "capture_vs_heading.gif"))
    print("saved:", out_dir / "capture_vs_heading.png",
          "and", out_dir / "capture_vs_heading.gif")


if __name__ == "__main__":
    main()
