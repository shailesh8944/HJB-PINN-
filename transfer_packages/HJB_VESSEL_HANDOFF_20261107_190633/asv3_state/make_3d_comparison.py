"""Render the full three-state ASV BRT boundary at the 10 s horizon."""
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from asv_problem import HORIZON, REFERENCE_STATE_HI, REFERENCE_STATE_LO
from evaluate import barrier
from model import DeepReachReferenceValue


def predict(model, states, device, batch=32768):
    result = []
    for start in range(0, len(states), batch):
        z = torch.as_tensor(states[start:start + batch], dtype=torch.float32, device=device)
        tau = torch.full((len(z), 1), HORIZON, device=device)
        with torch.no_grad():
            result.append(model(torch.cat((z, tau), 1)).squeeze(1).cpu().numpy())
    return np.concatenate(result)


def radial_resample(points, angles):
    points = points[np.isfinite(points).all(axis=1)]
    polar = np.arctan2(points[:, 1], points[:, 0])
    radius = np.linalg.norm(points, axis=1)
    order = np.argsort(polar)
    polar, radius = polar[order], radius[order]
    # Keep the outer boundary when several sampled points share an angle.
    bins = np.round(polar, 5)
    unique = np.unique(bins)
    p = np.array([polar[bins == key].mean() for key in unique])
    r = np.array([radius[bins == key].max() for key in unique])
    return np.interp(angles, p, r, period=2 * math.pi)


def pinn_contour(model, theta, X, Y, device):
    states = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, theta))).astype("float32")
    values = predict(model, states, device).reshape(X.shape)
    fig, ax = plt.subplots()
    contour = ax.contour(X, Y, values, [0])
    paths = contour.get_paths()
    vertices = max((path.vertices for path in paths), key=len)
    plt.close(fig)
    return vertices


def contour_stack(model, device, grid_n, heading_n):
    xs = np.linspace(REFERENCE_STATE_LO[0], REFERENCE_STATE_HI[0], grid_n)
    ys = np.linspace(REFERENCE_STATE_LO[1], REFERENCE_STATE_HI[1], grid_n)
    X, Y = np.meshgrid(xs, ys)
    # Avoid drawing the periodic seam twice.
    headings = np.linspace(-math.pi + 0.02, math.pi - 0.02, heading_n)
    analytical, pinn = [], []
    for theta in headings:
        analytical.append(barrier(float(theta)))
        pinn.append(pinn_contour(model, theta, X, Y, device))
    return headings, analytical, pinn


def style(ax, title, azimuth):
    ax.set_title(title, pad=12)
    ax.set_xlabel("relative x/R", labelpad=8)
    ax.set_ylabel("relative y/R", labelpad=8)
    ax.set_zlabel("relative heading θ", labelpad=8)
    ax.set_zticks([-math.pi, -math.pi / 2, 0, math.pi / 2, math.pi])
    ax.set_zticklabels(["−π", "−π/2", "0", "π/2", "π"])
    ax.set_xlim(-0.8, 3.2); ax.set_ylim(-1.3, 1.3); ax.set_zlim(-math.pi, math.pi)
    ax.view_init(elev=24, azim=azimuth)
    ax.set_box_aspect((1.55, 1.0, 1.45))
    ax.grid(alpha=0.25)


def analytical_segments(curve):
    finite = np.isfinite(curve).all(axis=1)
    changes = np.diff(np.r_[False, finite, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    return [curve[start:stop] for start, stop in zip(starts, stops)]


def draw_analytical(ax, headings, analytical, view_azimuth):
    for theta, curve in zip(headings, analytical):
        for segment in analytical_segments(curve):
            ax.plot(segment[:, 0], segment[:, 1], np.full(len(segment), theta),
                    color="black", alpha=0.95, linewidth=1.35, linestyle="--")
    style(ax, "Analytical Merz boundary", view_azimuth)


def draw_stack(ax, headings, analytical, pinn, view_azimuth):
    selected = set(np.linspace(0, len(headings) - 1, 9).round().astype(int))
    for index, (theta, analytical_curve, pinn_curve) in enumerate(zip(headings, analytical, pinn)):
        z_pinn = np.full(len(pinn_curve), theta)
        ax.plot(pinn_curve[:, 0], pinn_curve[:, 1], z_pinn,
                color="#e53935", alpha=0.52, linewidth=1.0)
        for segment in analytical_segments(analytical_curve):
            ax.plot(segment[:, 0], segment[:, 1], np.full(len(segment), theta),
                    color="black", alpha=1.0, linewidth=1.75, linestyle="--")
        if index in selected:
            polygon = np.column_stack((pinn_curve[:, 0], pinn_curve[:, 1], z_pinn))
            ax.add_collection3d(Poly3DCollection(
                [polygon], facecolor="#ef5350", edgecolor="none", alpha=0.10
            ))
    style(ax, "Overlay: PINN red · analytical black dashed", view_azimuth)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--grid", type=int, default=251)
    parser.add_argument("--headings", type=int, default=65)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = DeepReachReferenceValue()
    model.load_state_dict(checkpoint["net"])
    model.to(args.device).eval()
    headings, analytical, pinn = contour_stack(model, args.device, args.grid, args.headings)

    fig = plt.figure(figsize=(16, 7))
    first = fig.add_subplot(121, projection="3d")
    second = fig.add_subplot(122, projection="3d")
    draw_analytical(first, headings, analytical, -58)
    draw_stack(second, headings, analytical, pinn, -58)
    fig.suptitle("Symmetry-corrected three-state ASV backward reachable boundary at 10 s", fontsize=15)
    fig.text(
        0.5, 0.015,
        "State: (relative x/R, relative y/R, relative heading θ). The enclosed volume is predicted capturable.",
        ha="center", fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(args.out.resolve())


if __name__ == "__main__":
    main()
