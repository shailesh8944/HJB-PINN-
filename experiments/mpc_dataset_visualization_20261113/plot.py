"""Plot extracted retained MPC data and a separate learned-value slice."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.patches import Circle
import numpy as np

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "plot_data.npz")
S = json.loads((HERE / "summary.json").read_text())
P = "#2166ac"
E = "#d95f02"


def style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 220,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.18,
    })


def save(fig, stem):
    fig.savefig(HERE / f"{stem}.png", bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def generation():
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    ax = axes[0, 0]
    starts = D["starts"]
    near = D["near_mask"].astype(bool)
    ax.scatter(starts[~near, 0], starts[~near, 1], s=8, alpha=0.3,
               color="#6d6d6d", rasterized=True, label=f"Other starts ({(~near).sum()})")
    ax.scatter(starts[near, 0], starts[near, 1], s=19, alpha=0.7,
               color="#bc2b35", rasterized=True, label=f"Near head-on / low speed ({near.sum()})")
    ax.add_patch(Circle((0, 0), 1, color="#b2182b", alpha=0.08, ec="#b2182b"))
    ax.set(xlabel="Relative X (m)", ylabel="Relative Y (m)",
           title="A  Sampled starting states: 3 s refresh")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[0, 1]
    for role, color, label in (("p", P, "Pursuer: lower score"), ("e", E, "Evader: higher score")):
        score = D[f"{role}_search"]
        benefit = score[:, 0:1] - score if role == "p" else score - score[:, 0:1]
        x = np.arange(score.shape[1])
        ax.plot(x, benefit.mean(axis=0), color=color, lw=2.2, label=label)
        ax.fill_between(x, np.quantile(benefit, 0.1, axis=0),
                        np.quantile(benefit, 0.9, axis=0), color=color, alpha=0.13)
    ax.set(xlabel="Full-horizon Gaussian search iteration (0 = warm start)",
           ylabel="Mean improvement from warm start (m)",
           title="B  Saved best-score improvement, 768 starts")
    ax.legend(fontsize=8)

    ax = axes[0, 2]
    angle = np.linspace(0, 2 * np.pi, 360)
    ax.plot(np.cos(angle), np.sin(angle), color="black", lw=1.2, label="Thrust ellipse boundary")
    for role, color, label in (("p", P, "Pursuer winners"), ("e", E, "Evader winners")):
        control = D[f"{role}_first_control"]
        ax.scatter(control[:, 0], control[:, 1], s=12, alpha=0.25,
                   color=color, rasterized=True, label=label)
    ax.set(xlim=(-1.08, 1.08), ylim=(-1.08, 1.08),
           xlabel="Normalized surge control", ylabel="Normalized yaw control",
           title="C  Winning first-step controls")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1, 0]
    ax.add_patch(Circle((0, 0), 1, color="#b2182b", alpha=0.08, ec="#b2182b",
                        label="1 m simulation capture disk"))
    for role, color, label in (("p", P, "Pursuer optimized"), ("e", E, "Evader optimized")):
        path = D[f"{role}_example_path"]
        ax.plot(path[:, 0], path[:, 1], color=color, lw=2, label=label)
        ax.scatter(path[-1, 0], path[-1, 1], color=color, marker="x", s=55)
    start = D["example_start"]
    ax.scatter(start[0], start[1], color="black", marker="*", s=120, zorder=5,
               label="Shared initial state")
    ax.set(xlabel="Relative X (m)", ylabel="Relative Y (m)",
           title=f"D  Two separate optimized responses from start #{int(D['example_index'])}")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for role, color, label in (("p", P, "Pursuer response"), ("e", E, "Evader response")):
        path = D[f"{role}_example_path"]
        t = np.arange(len(path)) * float(D[f"{role}_example_dt"])
        margin = np.hypot(path[:, 0], path[:, 1]) - 1
        ax.plot(t, margin, color=color, lw=2, label=label)
    ax.axhline(0, color="#b2182b", ls="--", lw=1)
    ax.set(xlabel="Elapsed rollout time (s)", ylabel="Distance minus 1 m (m)",
           title="E  Physical margin along the two saved trajectories")
    ax.legend(fontsize=8)

    ax = axes[1, 2]
    for role, color, label in (("p", P, "Pursuer: minimize"), ("e", E, "Evader: maximize")):
        hist = D[f"{role}_example_search"]
        ax.plot(np.arange(len(hist)), hist, "-o", ms=4, color=color, lw=2, label=label)
    ax.set(xlabel="Full-horizon search iteration", ylabel="Best minimum margin (m)",
           title="F  Selected start: best saved score")
    ax.legend(fontsize=8)
    fig.suptitle("Actual retained MPC generation • seed 1 • 3.0 s • refresh 1500\n"
                 "Each role optimizes separately against frozen feedback from the other role",
                 fontsize=15)
    save(fig, "mpc_generation_3s")


def labels():
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for ax, role, color, title in (
        (axes[0, 0], "p", P, "A  Pursuer response labels"),
        (axes[0, 1], "e", E, "B  Evader response labels"),
    ):
        t = D[f"{role}_times"]
        y = D[f"{role}_targets"]
        hb = ax.hexbin(t, y, gridsize=(56, 45), mincnt=1, cmap="viridis",
                       norm=LogNorm(), extent=(0, 3, -1.1, 9))
        fig.colorbar(hb, ax=ax, label="Rows per bin (log scale)")
        ax.axhline(0, color="#b2182b", lw=1, ls="--")
        ax.set(xlabel="Time-to-go (s)", ylabel="MPC suffix target (m)", title=title)

    ax = axes[1, 0]
    rng = np.random.default_rng(20261113)
    for role, color, label in (("p", P, "Pursuer"), ("e", E, "Evader")):
        z = D[f"{role}_states"]
        y = D[f"{role}_targets"]
        idx = rng.choice(len(y), size=min(5000, len(y)), replace=False)
        ell = np.hypot(z[idx, 0], z[idx, 1]) - 1
        ax.scatter(ell, y[idx], color=color, s=6, alpha=0.12,
                   rasterized=True, label=label)
    ax.plot([-1, 10], [-1, 10], "k--", lw=1, label="Target = current margin")
    ax.set(xlim=(-1.1, 9.5), ylim=(-1.1, 9.5),
           xlabel="Current distance minus 1 m (m)",
           ylabel="MPC suffix target (m)",
           title="C  Targets versus instantaneous margin")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    h = D["horizons"]
    width = 0.10
    p_rows = [S["stages"][str(float(x))]["p"]["rows"] for x in h]
    e_rows = [S["stages"][str(float(x))]["e"]["rows"] for x in h]
    p_neg = [S["stages"][str(float(x))]["p"]["negative_fraction"] * 100 for x in h]
    e_neg = [S["stages"][str(float(x))]["e"]["negative_fraction"] * 100 for x in h]
    ax.bar(h - width / 2, np.array(p_rows) / 1000, width, color=P, alpha=0.65,
           label="Pursuer rows (thousands)")
    ax.bar(h + width / 2, np.array(e_rows) / 1000, width, color=E, alpha=0.65,
           label="Evader rows (thousands)")
    other = ax.twinx()
    other.plot(h, p_neg, "-o", color=P, lw=2, label="Pursuer nonpositive (%)")
    other.plot(h, e_neg, "-o", color=E, lw=2, label="Evader nonpositive (%)")
    ax.set(xlabel="Training horizon (s)", ylabel="Retained suffix rows (thousands)",
           title="D  Dataset growth through the curriculum")
    other.set_ylabel("Nonpositive target rows (%)")
    handles, labels1 = ax.get_legend_handles_labels()
    h2, labels2 = other.get_legend_handles_labels()
    ax.legend(handles + h2, labels1 + labels2, fontsize=8, loc="upper left")
    fig.suptitle("Approximate MPC label set • one saved refresh per horizon (update 1500)\n"
                 "Suffix rows from each trajectory are correlated; row counts are not independent state counts",
                 fontsize=14)
    save(fig, "mpc_dataset_labels")


def value_slice():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True,
                             sharex=True, sharey=True)
    all_values = np.concatenate([D[f"value_slice_{h:.1f}"].ravel() for h in (1.8, 2.4, 3.0)])
    limit = max(float(np.nanmax(np.abs(all_values))), 1.0)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    xx, yy = D["grid_x"], D["grid_y"]
    for ax, horizon in zip(axes, (1.8, 2.4, 3.0)):
        z = D[f"value_slice_{horizon:.1f}"]
        mesh = ax.pcolormesh(xx, yy, z, cmap="RdBu", norm=norm, shading="auto")
        if z.min() < 0 < z.max():
            ax.contour(xx, yy, z, levels=[0], colors="black", linewidths=1.5)
        ax.add_patch(Circle((0, 0), 1, fill=False, ec="#d95f02", lw=1.5, ls="--"))
        ax.set(title=f"Learned V at {horizon:.1f} s", xlabel="Relative X (m)")
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Relative Y (m)")
    mask = D["near_mask"].astype(bool)
    axes[-1].scatter(D["starts"][mask, 0], D["starts"][mask, 1], s=12,
                     facecolors="none", edgecolors="black", linewidths=0.7,
                     label=f"Near-slice MPC starts ({mask.sum()})")
    axes[-1].legend(fontsize=8, loc="upper right")
    fig.colorbar(mesh, ax=axes, label="Learned value V (m)", shrink=0.85)
    fig.suptitle("Paper-style value slices from the saved 3 s neural checkpoint\n"
                 "Fixed relative heading = 180°, all body velocities and yaw rates = 0; "
                 "black contour = model V = 0", fontsize=14)
    save(fig, "learned_value_slices")


if __name__ == "__main__":
    style()
    generation()
    labels()
    value_slice()
