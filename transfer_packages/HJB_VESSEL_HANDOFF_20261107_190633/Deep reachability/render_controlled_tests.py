"""Render actual checkpoint predictions and simulated policies at saved stages."""
import argparse
import base64
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/hjb-pinn-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle
import numpy as np
import torch

from config import M11, M22, M23, DELTA, R_COLLIDE, STATE_LO, STATE_HI
from controlled_tests import load_model, value
from vessel_dynamics import drift0, optimal_controls


BOUNDS = [-2., 10., -5., 5.]
GRID = 49


def initial_state(distance, device):
    return torch.tensor([[distance, 0., math.pi, .8, 0., .8, 0., 0., 0.]], device=device)


def poses(z, pursuer):
    x, y, psi = pursuer
    X, Y, relative = z[:3]
    return [x, y, psi, x + X * math.cos(psi) - Y * math.sin(psi),
            y + X * math.sin(psi) + Y * math.cos(psi), psi + relative]


def map_mask(model, state, remaining, device):
    xs = torch.linspace(BOUNDS[0], BOUNDS[1], GRID, device=device)
    ys = torch.linspace(BOUNDS[2], BOUNDS[3], GRID, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    z = torch.tensor(state, device=device).repeat(GRID * GRID, 1)
    z[:, 0], z[:, 1] = xx.flatten(), yy.flatten()
    with torch.no_grad():
        mask = (value(model, z, remaining) <= 0).cpu().numpy()
    return base64.b64encode(np.packbits(mask).tobytes()).decode("ascii")


def decode_mask(encoded):
    raw = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    return np.unpackbits(raw)[:GRID * GRID].reshape(GRID, GRID)


def simulate(model, distance, horizon, device, dt=.01, frame_count=13, masks=True):
    z = initial_state(distance, device)
    pursuer = np.zeros(3)
    frames, stopped = [], "horizon reached"
    count = max(1, math.ceil(horizon / dt))
    wanted = set(np.linspace(0, count, min(frame_count, count + 1)).round().astype(int))
    lo, hi = np.array(STATE_LO), np.array(STATE_HI)
    min_sep = distance
    for step in range(count + 1):
        elapsed = min(step * dt, horizon)
        remaining = max(0., horizon - elapsed)
        state = z[0].detach().cpu().numpy()
        sep = float(np.linalg.norm(state[:2]))
        min_sep = min(min_sep, sep)
        invalid = not np.isfinite(state).all()
        outside = bool(np.any(state < lo - 1e-5) or np.any(state > hi + 1e-5))
        if invalid:
            stopped = "non-finite state"
            break
        collision = sep <= R_COLLIDE
        if collision:
            stopped = "collision"
        elif outside:
            stopped = "outside training domain"
        if step in wanted or collision or outside:
            with torch.no_grad():
                v = float(value(model, z, remaining)[0])
            frame = dict(t=round(elapsed, 4), remaining=round(remaining, 4),
                         pose=np.round(poses(state, pursuer), 5).tolist(),
                         state=np.round(state, 5).tolist(), sep=round(sep, 5), value=round(v, 5))
            if masks:
                frame["mask"] = map_mask(model, state, remaining, device)
            frames.append(frame)
        if collision or outside or elapsed >= horizon:
            break
        zg = z.detach().requires_grad_(True)
        v = value(model, zg, remaining)
        g = torch.autograd.grad(v.sum(), zg)[0].detach()
        with torch.no_grad():
            ti, te = optimal_controls(g)
            dz = drift0(z)
            for tau, indices in [(te, (3, 4, 7)), (ti, (5, 6, 8))]:
                dz[:, indices[0]] += tau[:, 0] / M11
                dz[:, indices[1]] -= M23 * tau[:, 1] / DELTA
                dz[:, indices[2]] += M22 * tau[:, 1] / DELTA
            h = min(dt, horizon - elapsed)
            psi = pursuer[2]
            pursuer += h * np.array([state[5]*math.cos(psi)-state[6]*math.sin(psi),
                                    state[5]*math.sin(psi)+state[6]*math.cos(psi), state[8]])
            z = z + h * dz
            z[:, 2] = torch.remainder(z[:, 2] + math.pi, 2 * math.pi) - math.pi
    return dict(distance=distance, horizon=horizon, status=stopped, min_sep=min_sep, frames=frames)


def reference(distance=8.):
    duration = (distance - R_COLLIDE) / 1.6
    frames = []
    for elapsed in np.linspace(0, duration, 45):
        sep = distance - 1.6 * elapsed
        frames.append(dict(t=round(float(elapsed), 4), remaining=0.,
                           pose=[.8*elapsed, 0., 0., distance-.8*elapsed, 0., math.pi],
                           state=[sep, 0., math.pi, .8, 0., .8, 0., 0., 0.],
                           sep=float(sep), value=None))
    return dict(distance=distance, horizon=duration, status="constant-speed reference; collision", frames=frames)


def draw_boat(ax, x, y, psi, color, label=None):
    ax.plot(x, y, marker=(3, 0, math.degrees(psi) - 90), ms=11, color=color, label=label)


def draw_frame(fig, axes, item, trajectory, index):
    f = trajectory["frames"][index]
    p = f["pose"]
    for ax in axes:
        ax.clear()
        ax.set_aspect("equal")
        ax.grid(alpha=.15)
    ax, rel = axes
    ps = np.array([fr["pose"] for fr in trajectory["frames"]])
    ax.set_xlim(min(-2, ps[:, [0, 3]].min() - 1), max(10, ps[:, [0, 3]].max() + 1))
    ax.set_ylim(min(-5, ps[:, [1, 4]].min() - 1), max(5, ps[:, [1, 4]].max() + 1))
    ax.plot(ps[:index+1, 0], ps[:index+1, 1], color="#2267ac", lw=1)
    ax.plot(ps[:index+1, 3], ps[:index+1, 4], color="#14916a", lw=1)
    draw_boat(ax, *p[:3], "#2267ac", "Pursuer")
    draw_boat(ax, *p[3:], "#14916a", "Evader")
    ax.add_patch(Circle(p[:2], R_COLLIDE, color="#d95b60", alpha=.18))
    ax.plot([p[0], p[3]], [p[1], p[4]], color="#555555", ls=":")
    ax.set_title(f"World: separation {f['sep']:.2f} m", fontsize=11)
    ax.set_xlabel("World X [m]"); ax.set_ylabel("World Y [m]")
    ax.legend(loc="upper right", fontsize=8)
    if "mask" in f:
        rel.imshow(decode_mask(f["mask"]), origin="lower", extent=BOUNDS, interpolation="nearest",
                   cmap=ListedColormap(["#f5f6f7", "#ee9fa2"]), vmin=0, vmax=1)
    rel.add_patch(Circle((0, 0), R_COLLIDE, fill=False, color="#222222", ls="--", lw=1.2))
    draw_boat(rel, 0, 0, 0, "#2267ac")
    draw_boat(rel, *f["state"][:3], "#14916a")
    rel.set_xlim(*BOUNDS[:2]); rel.set_ylim(*BOUNDS[2:])
    rel.set_xlabel("Evader X in pursuer frame [m]"); rel.set_ylabel("Evader Y [m]")
    rel.set_title(f"Predicted danger slice | remaining {f['remaining']:.2f} s" if "mask" in f
                  else "Collision disk only; no learned prediction", fontsize=11)
    fig.suptitle(f"{item['label']} | {item['stage']} | elapsed {f['t']:.2f} s", fontsize=12)
    fig.texts[-1].set_text("Red: model prediction, not certified | Dashed circle: actual 1 m collision threshold"
                            if "mask" in f else "Straight constant-speed reference, not the optimizing HJI solution")


def save_gif(item, trajectory, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    fig.subplots_adjust(left=.065, right=.98, bottom=.16, top=.84, wspace=.25)
    fig.suptitle("")
    fig.text(.5, .035, "", ha="center", fontsize=9)
    animation = FuncAnimation(fig, lambda i: draw_frame(fig, axes, item, trajectory, i),
                              frames=len(trajectory["frames"]), interval=120)
    animation.save(path, writer=PillowWriter(fps=8), dpi=90)
    draw_frame(fig, axes, item, trajectory, 0)
    fig.savefig(path.with_suffix(".png"), dpi=120)
    plt.close(fig)


def summary_plot(manifest, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    names = list(dict.fromkeys(run["name"] for run in manifest["runs"]))
    colors = plt.get_cmap("tab10")
    for i, name in enumerate(names):
        runs = [r for r in manifest["runs"] if r["name"] == name]
        for j, run in enumerate(runs):
            x = [int(s["stage"].split("_")[-1]) for s in run["stages"]]
            for ax, key in zip(axes, ["terminal_headon_l1", "disk_coverage_t0", "slope_x4"]):
                ax.plot(x, [s["metrics"][key] for s in run["stages"]], color=colors(i),
                        ls="-" if j == 0 else "--", label=name.replace("_", " ") if j == 0 else None)
    axes[1].axhline(1, color="black", ls=":", lw=1)
    axes[2].axhline(-1.6, color="black", ls=":", lw=1)
    for ax, title in zip(axes, ["Terminal head-on error [m]", "Terminal collision coverage (r <= .95 m)",
                               "Initial time slope at X=4 [m/s]"]):
        ax.set_title(title, fontsize=10); ax.set_xlabel("Joint training updates"); ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.suptitle("Controlled 2 s experiments | seed 0 solid, seed 1 dashed | dotted: exact reference")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prior", type=Path)
    ap.add_argument("--extra-study", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(4)
    manifest = json.loads((args.study / "manifest.json").read_text())
    if args.extra_study:
        manifest["runs"] += json.loads((args.extra_study / "manifest.json").read_text())["runs"]
    out = args.study / "visuals"
    out.mkdir(exist_ok=True)
    summary_plot(manifest, out / "comparison.png")
    dataset = dict(bounds=BOUNDS, grid=GRID, items=[])
    ref = dict(id="geometry", label="Constant-speed geometry", stage="Reference", horizon=4.375,
               trajectories=[reference(d) for d in [2., 4., 8.]])
    dataset["items"].append(ref)
    save_gif(ref, ref["trajectories"][-1], out / "00_headon_geometry.gif")
    entries = []
    if args.prior:
        entries.append(("Previous 100k run", dict(stage="Final checkpoint", checkpoint=str(args.prior), horizon=20.)))
    for run in manifest["pretraining"] + manifest["runs"]:
        if run["seed"] == 0:
            for stage in run["stages"]:
                entries.append((run["name"].replace("_", " "), stage))
    for i, (label, stage) in enumerate(entries):
        model, _ = load_model(stage["checkpoint"], args.device)
        item = dict(id=f"stage{i}", label=label, stage=stage["stage"], horizon=stage["horizon"],
                    checkpoint=stage["checkpoint"], trajectories=[])
        for distance in [2., 4., 8.]:
            item["trajectories"].append(simulate(model, distance, stage["horizon"], args.device))
        dataset["items"].append(item)
        save_gif(item, item["trajectories"][-1], out / f"{i+1:02d}_{label.replace(' ', '_')}_{stage['stage'].replace(' ', '_')}.gif")
        if stage["stage"].endswith("01200"):
            coarse = item["trajectories"][0]
            fine = simulate(model, 2., stage["horizon"], args.device, dt=.005, masks=False)
            item["step_check"] = dict(coarse_min_sep=coarse["min_sep"], fine_min_sep=fine["min_sep"],
                                      difference=abs(coarse["min_sep"] - fine["min_sep"]),
                                      coarse_status=coarse["status"], fine_status=fine["status"])
        (out / "scenes.json").write_text(json.dumps(dataset, separators=(",", ":")) + "\n")
        print(f"Rendered {i+1}/{len(entries)}: {label}, {stage['stage']}", flush=True)
    print(f"Visuals complete: {out}", flush=True)


if __name__ == "__main__":
    main()
