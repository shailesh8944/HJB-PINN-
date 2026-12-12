"""Create an orientation guide for the fixed-heading KCS/Air3D slices."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.patches import Polygon
import numpy as np
from scipy.spatial import cKDTree

from evaluate import barrier


ANGLES = [-135, -90, -45, 0, 45, 90, 135]


def ship(ax, center, heading_deg, color, label, scale=0.30):
    """Draw a simple pointed hull with its bow aligned to heading_deg."""
    hull = np.array([
        [0.55, 0.0], [0.18, 0.20], [-0.42, 0.17],
        [-0.52, 0.0], [-0.42, -0.17], [0.18, -0.20],
    ]) * scale
    a = np.deg2rad(heading_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    hull = hull @ rot.T + np.asarray(center)
    ax.add_patch(Polygon(hull, closed=True, facecolor=color, edgecolor="black", lw=0.8, zorder=3))
    d = np.array([np.cos(a), np.sin(a)])
    ax.annotate("", np.asarray(center) + 0.52*d, np.asarray(center) + 0.05*d,
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color=color), zorder=4)
    if label:
        ax.text(center[0], center[1]-0.34, label, color=color, ha="center", va="top",
                fontsize=9, weight="bold")


def capturable_polygon(theta_deg):
    """Join the two Merz barrier branches and active capture-circle arc."""
    points = barrier(np.deg2rad(theta_deg))
    cuts = np.where(~np.isfinite(points).all(axis=1))[0]
    pieces = [p[np.isfinite(p).all(axis=1)] for p in np.split(points, cuts)]
    branch_a, branch_b, circle = [p for p in pieces if len(p)]
    return np.vstack((branch_a, circle[::-1], branch_b[::-1]))


def representative_inside(poly):
    """Choose a visible point well inside the shaded capturable region."""
    xmin, ymin = poly.min(axis=0); xmax, ymax = poly.max(axis=0)
    xx, yy = np.meshgrid(np.linspace(xmin, xmax, 100), np.linspace(ymin, ymax, 100))
    candidates = np.column_stack((xx.ravel(), yy.ravel()))
    candidates = candidates[MplPath(poly).contains_points(candidates)]
    distance = cKDTree(poly).query(candidates)[0]
    # Keep a visible margin from V=0, then choose a state away from the evader.
    clear = candidates[distance >= min(0.12, 0.55*distance.max())]
    return clear[np.argmax(np.linalg.norm(clear, axis=1))]


def main():
    out = Path(__file__).parent / "results" / "validated_3state" / "heading_orientation_guide.png"
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5), constrained_layout=True)
    axes = axes.ravel()

    # Coordinate-definition panel.
    ax = axes[0]
    ship(ax, (0, 0), 0, "#1f77b4", "Evader E")
    ship(ax, (1.55, 0.75), 45, "#d62728", "Pursuer P")
    ax.annotate("", (1.55, 0.75), (0, 0), arrowprops=dict(arrowstyle="->", lw=1.8, color="0.25"))
    ax.text(0.75, 0.48, r"$\mathbf{r}=(x,y)$", color="0.2", fontsize=10, rotation=22)
    ax.annotate("", (1.0, 0), (0, 0), arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate("", (0, 1.0), (0, 0), arrowprops=dict(arrowstyle="->", color="black"))
    ax.text(1.04, 0, r"$+x$", va="center")
    ax.text(0, 1.04, r"$+y$", ha="center")
    ax.text(0.04, -0.9, r"Evader-fixed frame: $\chi_e=0$", fontsize=10)
    ax.text(0.04, -1.12, r"$\theta=\chi_p-\chi_e$", fontsize=11, weight="bold")
    ax.set_title("Coordinate convention", weight="bold")
    ax.set_xlim(-0.65, 2.25); ax.set_ylim(-1.3, 1.35)
    ax.set_aspect("equal"); ax.grid(alpha=0.18)

    # Seven fixed relative-heading panels with the analytical capturable set.
    for ax, theta in zip(axes[1:], ANGLES):
        e = (0.0, 0.0)
        poly = capturable_polygon(theta)
        p = representative_inside(poly)
        ax.fill(poly[:, 0], poly[:, 1], color="#f7b6b2", alpha=0.72, zorder=0,
                label=r"capturable: $V\leq0$")
        ax.plot(np.r_[poly[:, 0], poly[0, 0]], np.r_[poly[:, 1], poly[0, 1]],
                color="black", lw=1.6, zorder=1, label=r"analytical $V=0$")
        ship(ax, e, 0, "#1f77b4", "", scale=0.21)
        ship(ax, p, theta, "#d62728", "", scale=0.21)
        ax.text(e[0], e[1]-0.24, "E", color="#1f77b4", ha="center", weight="bold")
        ax.text(p[0], p[1]-0.24, "P", color="#d62728", ha="center", weight="bold")
        ax.plot([e[0], p[0]], [e[1], p[1]], ls="--", lw=1, color="0.4", zorder=2)
        sense = "CCW / port" if theta > 0 else "CW / starboard" if theta < 0 else "same heading"
        ax.set_title(rf"$\theta={theta}^\circ$", fontsize=13, weight="bold")
        ax.text(1.1, -1.18, sense, ha="center", fontsize=9)
        ax.set_xlim(-0.75, 3.0); ax.set_ylim(-1.32, 1.32)
        ax.set_aspect("equal"); ax.grid(alpha=0.18)
        ax.axhline(0, color="0.8", lw=0.7); ax.axvline(0, color="0.8", lw=0.7)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(
        "Orientation and analytical capturability region for each fixed-heading slice\n"
        "Pink states satisfy V≤0; the red vessel marks one example capturable position",
        fontsize=15, weight="bold",
    )
    fig.savefig(out, dpi=220, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
