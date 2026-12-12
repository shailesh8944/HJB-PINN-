"""Read-only extraction of retained MPC refreshes for publication-style plots."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUN = ROOT / "experiments/madr_3s_20261108/runs/diagnostic_001/madr_full_seed1"
SOURCE = ROOT / "experiments/madr_3s_20261108/source"
sys.path.insert(0, str(SOURCE))
from pilot_core import load_model, values  # noqa: E402


def arr(x):
    return x.detach().cpu().numpy()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def all_traces(chunks, key):
    return torch.cat([chunk[key] for chunk in chunks], dim=0)


def main():
    refresh = RUN / "dataset_stage4_update1500.pt"
    checkpoint = RUN / "stage4_step3000.pt"
    saved = torch.load(refresh, map_location="cpu", weights_only=False)
    starts = saved["provenance"]["starts"]
    h = torch.atan2(torch.sin(starts[:, 2] - math.pi), torch.cos(starts[:, 2] - math.pi))
    near = (h.abs() <= math.radians(5)) & (starts[:, 3:].abs().amax(1) <= 0.2)
    tight = near & (starts[:, 0] >= 4) & (starts[:, 0] <= 6) & (starts[:, 1].abs() <= 0.25)
    selection = torch.where(tight)[0]
    if not len(selection):
        selection = torch.where(near)[0]
    if not len(selection):
        raise RuntimeError("no near-head-on example in retained starts")
    p_score = all_traces(saved["provenance"]["traces"]["p"], "score")
    e_score = all_traces(saved["provenance"]["traces"]["e"], "score")
    example = int(selection[(p_score[selection] - e_score[selection]).abs().argmax()])
    chunk, within = divmod(example, 16)

    output = {
        "starts": arr(starts),
        "near_mask": arr(near),
        "tight_mask": arr(tight),
        "example_start": arr(starts[example]),
        "example_index": np.array(example),
        "horizons": np.array([1.8, 2.1, 2.4, 2.7, 3.0]),
    }
    summary = {
        "source_dataset": str(refresh.relative_to(ROOT)),
        "source_dataset_sha256": digest(refresh),
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": digest(checkpoint),
        "refresh": 1500,
        "stage": 4,
        "horizon_s": 3.0,
        "starts": int(len(starts)),
        "near_heading_5deg_velocity_abs_le_0p2": int(near.sum()),
        "tight_x4to6_y0p25_count": int(tight.sum()),
        "example_index": example,
        "mpc_iterations_full_search": 7,
        "candidates_per_iteration": 100,
        "gaussian_sigma_normalized_control": 0.7,
        "data_kind": "approximate single-player response targets against frozen neural opponent",
    }

    stage_summary = {}
    for stage, horizon in enumerate(output["horizons"]):
        path = RUN / f"dataset_stage{stage}_update1500.pt"
        obj = torch.load(path, map_location="cpu", weights_only=False)
        stage_summary[str(float(horizon))] = {
            "file": str(path.relative_to(ROOT)),
            "sha256": digest(path),
            "starts": int(len(obj["provenance"]["starts"])),
        }
        for role in ("p", "e"):
            rows = obj["data"][role]
            stage_summary[str(float(horizon))][role] = {
                "rows": int(len(rows["states"])),
                "trajectories_retained": int(torch.unique(rows["trajectory_ids"]).numel()),
                "negative_fraction": float((rows["targets"] <= 0).float().mean()),
            }
    summary["stages"] = stage_summary

    for role in ("p", "e"):
        rows = saved["data"][role]
        traces = saved["provenance"]["traces"][role]
        search = all_traces(traces, "search_history")
        first_control = all_traces(traces, "sequence")[:, 0, :]
        chosen = traces[chunk]
        start_rows = rows["step_ids"] == 0
        prefix = f"{role}_"
        output[prefix + "states"] = arr(rows["states"])
        output[prefix + "times"] = arr(rows["times"])
        output[prefix + "targets"] = arr(rows["targets"])
        output[prefix + "trajectory_ids"] = arr(rows["trajectory_ids"])
        output[prefix + "start_states"] = arr(rows["states"][start_rows])
        output[prefix + "start_targets"] = arr(rows["targets"][start_rows])
        output[prefix + "search"] = arr(search)
        output[prefix + "first_control"] = arr(first_control)
        output[prefix + "example_path"] = arr(chosen["path"][within])
        output[prefix + "example_score"] = arr(chosen["score"][within])
        output[prefix + "example_dt"] = arr(chosen["dt"][within])
        output[prefix + "example_search"] = arr(chosen["search_history"][within])
        benefit = (search[:, 0] - search[:, -1]) if role == "p" else (search[:, -1] - search[:, 0])
        summary[role] = {
            "rows": int(len(rows["states"])),
            "retained_start_rows": int(start_rows.sum()),
            "negative_fraction_rows": float((rows["targets"] <= 0).float().mean()),
            "mean_search_benefit_m": float(benefit.mean()),
            "fraction_search_improved": float((benefit > 1e-6).float().mean()),
            "example_score_m": float(chosen["score"][within]),
        }

    # Paper-style fixed-state slices of the learned network. These are NOT MPC labels.
    model, _ = load_model(checkpoint, "cpu")
    grid_x = np.linspace(-2, 8, 151, dtype=np.float32)
    grid_y = np.linspace(-4, 4, 121, dtype=np.float32)
    xx, yy = np.meshgrid(grid_x, grid_y)
    state = np.zeros((xx.size, 9), dtype=np.float32)
    state[:, 0] = xx.ravel()
    state[:, 1] = yy.ravel()
    state[:, 2] = math.pi
    z = torch.from_numpy(state)
    output["grid_x"] = xx
    output["grid_y"] = yy
    with torch.no_grad():
        for horizon in (1.8, 2.4, 3.0):
            pieces = [arr(values(model, part, horizon)) for part in z.split(1024)]
            output[f"value_slice_{horizon:.1f}"] = np.concatenate(pieces).reshape(xx.shape)

    np.savez_compressed(HERE / "plot_data.npz", **output)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("starts", "example_index", "p", "e")}, indent=2))


if __name__ == "__main__":
    main()
