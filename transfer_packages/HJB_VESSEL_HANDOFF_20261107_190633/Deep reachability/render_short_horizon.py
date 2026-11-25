"""Close-up maps and real policy rollouts for the bounded exact-boundary test."""
import argparse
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

from controlled_tests import load_model, value
from render_controlled_tests import draw_boat, simulate
from value_network import value_and_grads


BOUNDS = [-1.3, 2., -1.4, 1.4]
GRID = 121


def study_label(manifest):
    settings = manifest.get("settings", {})
    sampling = settings.get("sampling", "uniform")
    if sampling == "near_boundary_mixture":
        fraction = 100 * settings.get("boundary_fraction", 0.5)
        return f"{fraction:.0f}% near-boundary sampling"
    if sampling == "uniform":
        return "Uniform sampling"
    return sampling.replace("_", " ").title()


def danger(model, state, remaining, device):
    x = torch.linspace(BOUNDS[0], BOUNDS[1], GRID, device=device)
    y = torch.linspace(BOUNDS[2], BOUNDS[3], GRID, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    z = torch.tensor(state, device=device).repeat(GRID * GRID, 1)
    z[:, 0], z[:, 1] = xx.flatten(), yy.flatten()
    with torch.no_grad():
        result = torch.cat([value(model, b, remaining) for b in z.split(2048)])
    return result.cpu().numpy().reshape(GRID, GRID)


def map_axes(ax, field, state, horizon):
    x = np.linspace(BOUNDS[0], BOUNDS[1], GRID)
    y = np.linspace(BOUNDS[2], BOUNDS[3], GRID)
    ax.contourf(x, y, (field <= 0).astype(float), levels=[-.5, .5, 1.5], colors=["#f7f8fa", "#eea3a7"])
    if field.min() < 0 < field.max():
        ax.contour(x, y, field, levels=[0], colors=["#b41f35"], linewidths=1.1)
    ax.add_patch(Circle((0, 0), 1., fill=False, ec="#333333", ls="--", lw=1.2))
    draw_boat(ax, 0, 0, 0, "#2267ac")
    draw_boat(ax, *state[:3], "#14916a")
    ax.set_xlim(*BOUNDS[:2]); ax.set_ylim(*BOUNDS[2:]); ax.set_aspect("equal")
    ax.set_xlabel("Evader X in pursuer frame [m]"); ax.set_ylabel("Evader Y [m]")
    ax.set_title(f"Predicted danger | remaining {horizon:.3f} s", fontsize=10)
    ax.grid(alpha=.14)


def render_rollout(model, stage, seed, directory, device):
    trajectory = simulate(model, 1.15, stage["horizon"], device, dt=.001, frame_count=15, masks=False)
    frames = trajectory["frames"]
    fields = [danger(model, f["state"], f["remaining"], device) for f in frames]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.subplots_adjust(left=.075, right=.98, bottom=.17, top=.82, wspace=.32)
    title = fig.suptitle("")
    fig.text(.5, .025, "Blue: pursuer | Green: evader | Red: model danger | Dashed: 1 m collision boundary", ha="center", fontsize=9)
    poses = np.array([f["pose"] for f in frames])

    def draw(i):
        f = frames[i]
        world, relative = axes
        world.clear(); relative.clear()
        for offset, color, label in [(0, "#2267ac", "Pursuer"), (3, "#14916a", "Evader")]:
            world.plot(poses[:i+1, offset], poses[:i+1, offset+1], color=color, lw=1)
            draw_boat(world, *poses[i, offset:offset+3], color, label)
        world.add_patch(Circle(poses[i, :2], 1., color="#d95b60", alpha=.15))
        world.plot([poses[i, 0], poses[i, 3]], [poses[i, 1], poses[i, 4]], ":", color="#555555")
        world.set_xlim(-1.3, 2.); world.set_ylim(-1.4, 1.4); world.set_aspect("equal")
        world.set_xlabel("World X [m]"); world.set_ylabel("World Y [m]")
        world.set_title(f"Separation {f['sep']:.3f} m | elapsed {f['t']:.3f} s", fontsize=10)
        world.legend(loc="upper right", fontsize=8); world.grid(alpha=.14)
        map_axes(relative, fields[i], f["state"], f["remaining"])
        title.set_text(f"Exact terminal | seed {seed} | {stage['stage']} | V(start)={frames[0]['value']:.3f} m")

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=140)
    path = directory / f"seed{seed}_{stage['stage']}.gif"
    anim.save(path, writer=PillowWriter(fps=7), dpi=110)
    draw(0); fig.savefig(path.with_suffix(".png"), dpi=140); plt.close(fig)
    return dict(seed=seed, stage=stage["stage"], horizon=stage["horizon"], trajectory=trajectory,
                initial_danger_x_max=float(np.linspace(BOUNDS[0], BOUNDS[1], GRID)[fields[0][GRID//2] <= 0].max()))


def learning_animation(manifest, directory, device, filename="learning_progress"):
    runs = manifest["runs"]
    fields = []
    state = [1.15, 0., math.pi, .8, 0., .8, 0., 0., 0.]
    for run in runs:
        run_fields = []
        for stage in run["stages"]:
            model, _ = load_model(stage["checkpoint"], device)
            run_fields.append(danger(model, state, stage["horizon"], device))
        fields.append(run_fields)
    fig, axes = plt.subplots(1, len(runs), figsize=(5*len(runs), 4.8), squeeze=False)
    fig.subplots_adjust(left=.075, right=.98, bottom=.21, top=.82, wspace=.32)
    title = fig.suptitle("")
    caption = fig.text(.5, .025, "", ha="center", fontsize=9)

    def draw(i):
        for j, run in enumerate(runs):
            ax = axes[0, j]; ax.clear()
            stage = run["stages"][i]
            map_axes(ax, fields[j][i], state, stage["horizon"])
            slope = stage["metrics"]["slope_x4"]
            label = run.get("display_label", f"Seed {run['seed']}")
            ax.set_title(f"{label} | horizon {stage['horizon']:.3f} s\nInitial time slope: {slope:.3f} m/s", fontsize=10)
        title.set_text(f"Learning progress | {runs[0]['stages'][i]['stage']} | exact slope at X=4: -1.600 m/s")
        caption.set_text("Red: learned danger slice | Dashed: exact terminal collision disk\nTerminal geometry is enforced; time evolution is learned. Vessel markers are schematic.")

    anim = FuncAnimation(fig, draw, frames=len(runs[0]["stages"]), interval=1300)
    anim.save(directory / f"{filename}.gif", writer=PillowWriter(fps=1), dpi=110)
    draw(len(runs[0]["stages"])-1)
    png_name = "final_danger_maps" if filename == "learning_progress" else filename
    fig.savefig(directory / f"{png_name}.png", dpi=140); plt.close(fig)


def compare_slopes(manifest, baseline, directory, device):
    distances = np.linspace(1.01, 8., 180)
    fig, axes = plt.subplots(1, len(manifest["runs"]), figsize=(10, 4.2), squeeze=False, sharey=True)
    records = []
    for i, run in enumerate(manifest["runs"]):
        previous = next(r for r in baseline["runs"] if r["seed"] == run["seed"])
        record = dict(seed=run["seed"], separation=distances.tolist())
        baseline_label = study_label(baseline)
        study_run_label = study_label(manifest)
        if baseline_label == study_run_label:
            baseline_label += f" | {baseline['settings']['horizon']:.1f} s"
            study_run_label += f" | {manifest['settings']['horizon']:.1f} s"
        for source, name, color, linestyle in [(previous, baseline_label, "#777777", "--"),
                                               (run, study_run_label, "#2267ac", "-")]:
            model, _ = load_model(source["stages"][-1]["checkpoint"], device)
            z = torch.zeros(len(distances), 9, device=device)
            z[:, 0] = torch.tensor(distances, device=device, dtype=z.dtype)
            z[:, 2] = math.pi; z[:, 3] = z[:, 5] = .8
            _, dt, _ = value_and_grads(model, z, torch.zeros(len(z), device=device))
            slopes = -dt.detach().cpu().numpy()
            record[name] = slopes.tolist()
            axes[0, i].plot(distances, slopes, color=color, ls=linestyle, label=name)
        ax = axes[0, i]
        ax.axhline(-1.6, color="black", lw=1.2, label="Exact initial slope")
        ax.axvline(1.1, color="#b41f35", lw=1, ls=":", label="1.1 m validation probe")
        ax.set_xlabel("Initial head-on separation [m]")
        ax.set_ylabel("Initial remaining-time slope [m/s]")
        ax.set_title(f"Seed {run['seed']}")
        ax.grid(alpha=.15); ax.legend(fontsize=8)
        records.append(record)
    fig.suptitle("Head-on time slope versus separation | black line: exact initial slope")
    fig.tight_layout(); fig.savefig(directory / "slope_comparison.png", dpi=140); plt.close(fig)
    (directory / "slope_comparison.json").write_text(json.dumps(records, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--baseline-study", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(4)
    manifest = json.loads((args.study / "manifest.json").read_text())
    out = args.study / "visuals"; out.mkdir(exist_ok=True)
    records = []
    for run in manifest["runs"]:
        for stage in run["stages"]:
            model, _ = load_model(stage["checkpoint"], args.device)
            record = render_rollout(model, stage, run["seed"], out, args.device)
            if stage == run["stages"][-1]:
                fine = simulate(model, 1.15, stage["horizon"], args.device, dt=.0005, masks=False)
                record["step_check"] = dict(coarse_min_sep=record["trajectory"]["min_sep"],
                    fine_min_sep=fine["min_sep"], coarse_status=record["trajectory"]["status"], fine_status=fine["status"])
            records.append(record)
            print(f"Rendered seed {run['seed']}, {stage['stage']}", flush=True)
    learning_animation(manifest, out, args.device)
    if args.baseline_study:
        baseline = json.loads((args.baseline_study / "manifest.json").read_text())
        compare_slopes(manifest, baseline, out, args.device)
        for run in manifest["runs"]:
            previous = next(r for r in baseline["runs"] if r["seed"] == run["seed"])
            if [(s["stage"], s["horizon"]) for s in previous["stages"]] != [(s["stage"], s["horizon"]) for s in run["stages"]]:
                continue
            pair = [dict(previous, display_label=f"{study_label(baseline)}, seed {run['seed']}"),
                    dict(run, display_label=f"{study_label(manifest)}, seed {run['seed']}")]
            learning_animation(dict(runs=pair), out, args.device, f"seed{run['seed']}_residual_comparison")
    (out / "rollouts.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"COMPLETE: {out}", flush=True)


if __name__ == "__main__":
    main()
