"""Independent validation for a trained reduced three-state ASV DeepReach model.

This script never supplies analytical or rollout data to training. It checks a
completed checkpoint using held-out samples, reflection symmetry, time nesting,
the analytical Merz barrier at the full horizon, and closed-loop saddle-policy
rollouts obtained from the learned value gradient.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial import cKDTree

from asv_problem import (
    BETA,
    HORIZON,
    PHYSICAL_HORIZON_S,
    REFERENCE_STATE_HI,
    REFERENCE_STATE_LO,
    TURN_RADIUS_M,
    hamiltonian,
    terminal,
)
from evaluate import barrier
from model import DeepReachReferenceValue, value_and_grads


def quantiles(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(values.mean()),
        "median": float(np.quantile(values, 0.5)),
        "p95": float(np.quantile(values, 0.95)),
        "p99": float(np.quantile(values, 0.99)),
        "max": float(values.max()),
    }


def predict(model, states, tau, device, batch=32768):
    output = []
    for start in range(0, len(states), batch):
        z = torch.as_tensor(states[start:start + batch], dtype=torch.float32, device=device)
        t = torch.full((len(z), 1), float(tau), device=device)
        with torch.no_grad():
            output.append(model(torch.cat((z, t), 1)).squeeze(1).cpu().numpy())
    return np.concatenate(output)


def heldout_residual(model, count, seed, device, batch=8192):
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(REFERENCE_STATE_LO), np.asarray(REFERENCE_STATE_HI)
    errors = []
    for start in range(0, count, batch):
        n = min(batch, count - start)
        states = rng.uniform(lo, hi, size=(n, 3)).astype("float32")
        tau = rng.uniform(0, HORIZON, size=n).astype("float32")
        z = torch.as_tensor(states, device=device)
        t = torch.as_tensor(tau, device=device)
        value, dvdt, grad = value_and_grads(model, z, t)
        residual = torch.maximum(dvdt - hamiltonian(z, grad), value - terminal(z))
        errors.append(residual.detach().abs().cpu().numpy())
    return quantiles(np.concatenate(errors))


def structural_checks(model, count, seed, device):
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(REFERENCE_STATE_LO), np.asarray(REFERENCE_STATE_HI)
    states = rng.uniform(lo, hi, size=(count, 3)).astype("float32")
    tau = rng.uniform(0, HORIZON, size=count).astype("float32")

    terminal_prediction = predict(model, states, 0.0, device)
    terminal_truth = np.linalg.norm(states[:, :2], axis=1) - BETA
    terminal_error = np.abs(terminal_prediction - terminal_truth)

    reflected = states.copy()
    reflected[:, 1] *= -1
    reflected[:, 2] *= -1
    original_value = predict_variable_tau(model, states, tau, device)
    reflected_value = predict_variable_tau(model, reflected, tau, device)
    symmetry_error = np.abs(original_value - reflected_value)

    periodic_a = states.copy(); periodic_a[:, 2] = -math.pi
    periodic_b = states.copy(); periodic_b[:, 2] = math.pi
    periodic_value_a = predict_variable_tau(model, periodic_a, tau, device)
    periodic_value_b = predict_variable_tau(model, periodic_b, tau, device)
    periodic_error = np.abs(periodic_value_a - periodic_value_b)
    return {
        "terminal_value_absolute_error": quantiles(terminal_error),
        "reflection": {
            "absolute_error": quantiles(symmetry_error),
            "capture_class_disagreement_fraction": float(
                ((original_value <= 0) != (reflected_value <= 0)).mean()
            ),
        },
        "heading_periodicity": {
            "absolute_error": quantiles(periodic_error),
            "capture_class_disagreement_fraction": float(
                ((periodic_value_a <= 0) != (periodic_value_b <= 0)).mean()
            ),
        },
    }


def predict_variable_tau(model, states, tau, device, batch=32768):
    output = []
    for start in range(0, len(states), batch):
        z = torch.as_tensor(states[start:start + batch], dtype=torch.float32, device=device)
        t = torch.as_tensor(tau[start:start + batch, None], dtype=torch.float32, device=device)
        with torch.no_grad():
            output.append(model(torch.cat((z, t), 1)).squeeze(1).cpu().numpy())
    return np.concatenate(output)


def horizon_nesting(model, count, seed, device):
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(REFERENCE_STATE_LO), np.asarray(REFERENCE_STATE_HI)
    states = rng.uniform(lo, hi, size=(count, 3)).astype("float32")
    seconds = np.asarray([0, 2, 4, 6, 8, 10], dtype=float)
    taus = seconds / PHYSICAL_HORIZON_S * HORIZON
    values = np.stack([predict(model, states, tau, device) for tau in taus])
    # A backward reachable tube grows with available time, so V should not rise.
    increases = np.diff(values, axis=0)
    tolerance = 1e-4
    pairwise = []
    for i in range(len(seconds) - 1):
        previously_capturable = values[i] <= 0
        lost = previously_capturable & (values[i + 1] > 0)
        pairwise.append({
            "from_s": float(seconds[i]),
            "to_s": float(seconds[i + 1]),
            "raw_value_violation_fraction": float((increases[i] > tolerance).mean()),
            "capture_set_loss_fraction_all_states": float(lost.mean()),
            "capture_set_loss_fraction_of_previous_set": float(
                lost.sum() / max(previously_capturable.sum(), 1)
            ),
            "positive_increase": quantiles(np.maximum(increases[i], 0)),
        })
    any_set_loss = np.zeros(count, dtype=bool)
    for i in range(len(seconds) - 1):
        any_set_loss |= (values[i] <= 0) & (values[i + 1] > 0)
    return {
        "horizons_seconds": seconds.tolist(),
        "pairwise": pairwise,
        "any_raw_value_violation_fraction": float((increases > tolerance).any(axis=0).mean()),
        "any_capture_set_loss_fraction": float(any_set_loss.mean()),
    }


def analytical_contours(model, out, device, grid_n=301):
    xs = np.linspace(REFERENCE_STATE_LO[0], REFERENCE_STATE_HI[0], grid_n)
    ys = np.linspace(REFERENCE_STATE_LO[1], REFERENCE_STATE_HI[1], grid_n)
    X, Y = np.meshgrid(xs, ys)
    headings = np.arange(-165, 166, 15)
    fig, axes = plt.subplots(5, 5, figsize=(15, 15), sharex=True, sharey=True)
    metrics = []
    for ax, degrees in zip(axes.flat, headings):
        theta = math.radians(float(degrees))
        states = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, theta))).astype("float32")
        values = predict(model, states, HORIZON, device).reshape(X.shape)
        contour = ax.contour(X, Y, values, [0], colors="tab:red", linewidths=1.2)
        analytical = barrier(theta)
        ax.plot(analytical[:, 0], analytical[:, 1], "k--", linewidth=1.0)
        predicted = np.vstack([p.vertices for p in contour.get_paths()]) if contour.get_paths() else np.empty((0, 2))
        finite = analytical[np.isfinite(analytical).all(1)]
        if len(predicted):
            a2p = cKDTree(predicted).query(finite)[0]
            p2a = cKDTree(finite).query(predicted)[0]
            mean = 0.5 * (a2p.mean() + p2a.mean())
            p95 = max(np.quantile(a2p, 0.95), np.quantile(p2a, 0.95))
        else:
            mean = p95 = float("inf")
        metrics.append({
            "heading_deg": int(degrees),
            "mean_symmetric_error_R": float(mean),
            "mean_symmetric_error_m": float(mean * TURN_RADIUS_M),
            "symmetric_p95_R": float(p95),
            "symmetric_p95_m": float(p95 * TURN_RADIUS_M),
        })
        ax.set_title(f"{degrees}°", fontsize=9)
        ax.set_aspect("equal"); ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(headings):]:
        ax.axis("off")
    fig.suptitle("10 s ASV validation: analytical Merz (black dashed), PINN (red)")
    fig.tight_layout()
    fig.savefig(out / "analytical_23_headings.png", dpi=180)
    plt.close(fig)
    return {
        "heading_count": len(metrics),
        "mean_error_m": float(np.mean([m["mean_symmetric_error_m"] for m in metrics])),
        "worst_heading_mean_error_m": float(max(m["mean_symmetric_error_m"] for m in metrics)),
        "worst_heading_deg": int(max(metrics, key=lambda m: m["mean_symmetric_error_m"])["heading_deg"]),
        "mean_p95_m": float(np.mean([m["symmetric_p95_m"] for m in metrics])),
        "per_heading": metrics,
    }


def plot_horizons(model, out, device, grid_n=301):
    xs = np.linspace(REFERENCE_STATE_LO[0], REFERENCE_STATE_HI[0], grid_n)
    ys = np.linspace(REFERENCE_STATE_LO[1], REFERENCE_STATE_HI[1], grid_n)
    X, Y = np.meshgrid(xs, ys)
    seconds = [2, 4, 6, 8, 10]
    headings = [-90, 0, 90]
    fig, axes = plt.subplots(len(headings), len(seconds), figsize=(15, 8), sharex=True, sharey=True)
    for row, degrees in enumerate(headings):
        states = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, math.radians(degrees)))).astype("float32")
        for col, sec in enumerate(seconds):
            tau = sec / PHYSICAL_HORIZON_S * HORIZON
            values = predict(model, states, tau, device).reshape(X.shape)
            axes[row, col].contourf(X, Y, values, levels=[-1e9, 0], colors=["#f5a3a3"], alpha=0.65)
            axes[row, col].contour(X, Y, values, [0], colors="tab:red", linewidths=1.4)
            axes[row, col].set_aspect("equal"); axes[row, col].grid(alpha=0.2)
            if row == 0: axes[row, col].set_title(f"{sec} s")
            if col == 0: axes[row, col].set_ylabel(f"θ={degrees}°\ny/R")
            if row == len(headings) - 1: axes[row, col].set_xlabel("x/R")
    fig.suptitle("Predicted capturable set (shaded) as the available horizon increases")
    fig.tight_layout()
    fig.savefig(out / "horizon_growth.png", dpi=180)
    plt.close(fig)


def select_rollout_states(model, count_each, seed, device):
    rng = np.random.default_rng(seed)
    selected = {"inside": [], "outside": []}
    lo, hi = np.asarray(REFERENCE_STATE_LO), np.asarray(REFERENCE_STATE_HI)
    for _ in range(30):
        states = rng.uniform(lo, hi, size=(50000, 3)).astype("float32")
        distance = np.linalg.norm(states[:, :2], axis=1)
        values = predict(model, states, HORIZON, device)
        masks = {
            "inside": (values < -0.01) & (values > -0.12) & (distance > BETA + 0.03),
            "outside": (values > 0.01) & (values < 0.12) & (distance > BETA + 0.03),
        }
        for label, mask in masks.items():
            needed = count_each - len(selected[label])
            if needed > 0:
                candidates = states[mask]
                selected[label].extend(candidates[:needed])
        if all(len(v) >= count_each for v in selected.values()):
            break
    if not all(len(v) >= count_each for v in selected.values()):
        raise RuntimeError("Could not find enough near-boundary rollout states")
    states = np.vstack((selected["inside"][:count_each], selected["outside"][:count_each])).astype("float32")
    labels = np.array([1] * count_each + [0] * count_each, dtype=bool)
    return states, labels


def policy_rollouts(model, count_each, seed, device, dt=0.01):
    initial, predicted_inside = select_rollout_states(model, count_each, seed, device)
    z = torch.as_tensor(initial, device=device)
    captured = torch.linalg.vector_norm(z[:, :2], dim=1) <= BETA
    minimum_distance = torch.linalg.vector_norm(z[:, :2], dim=1)
    steps = int(math.ceil(HORIZON / dt))
    for index in range(steps):
        tau = max(HORIZON - index * dt, 0.0)
        active = ~captured
        if not bool(active.any()):
            break
        za = z[active].detach()
        ta = torch.full((len(za),), tau, device=device)
        _, _, grad = value_and_grads(model, za, ta)
        x, y, theta = za.unbind(1)
        qx, qy, qtheta = grad.detach().unbind(1)
        switching = qx * y - qy * x - qtheta
        omega_e = torch.where(switching >= 0, 1.0, -1.0)
        omega_p = torch.where(qtheta >= 0, -1.0, 1.0)
        derivative = torch.stack((
            -1.0 + theta.cos() + omega_e * y,
            theta.sin() - omega_e * x,
            omega_p - omega_e,
        ), 1)
        updated = za + min(dt, tau) * derivative
        updated[:, 2] = torch.remainder(updated[:, 2] + math.pi, 2 * math.pi) - math.pi
        z = z.clone(); z[active] = updated
        distance = torch.linalg.vector_norm(z[:, :2], dim=1)
        minimum_distance = torch.minimum(minimum_distance, distance)
        captured |= distance <= BETA
    captured_np = captured.cpu().numpy()
    min_distance = minimum_distance.cpu().numpy()
    return {
        "rollouts_per_class": count_each,
        "integration_dt_normalized": dt,
        "integration_dt_seconds": dt / HORIZON * PHYSICAL_HORIZON_S,
        "inside_capture_fraction": float(captured_np[predicted_inside].mean()),
        "outside_capture_fraction": float(captured_np[~predicted_inside].mean()),
        "classification_accuracy": float((captured_np == predicted_inside).mean()),
        "inside_minimum_distance_m": quantiles(min_distance[predicted_inside] * TURN_RADIUS_M),
        "outside_minimum_distance_m": quantiles(min_distance[~predicted_inside] * TURN_RADIUS_M),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--heldout", type=int, default=250000)
    parser.add_argument("--structural", type=int, default=100000)
    parser.add_argument("--nesting", type=int, default=100000)
    parser.add_argument("--rollouts-per-class", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261009)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = DeepReachReferenceValue()
    model.load_state_dict(checkpoint["net"])
    model.to(args.device).eval()

    results = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_step": checkpoint.get("step"),
        "validation_seed": args.seed,
        "device": args.device,
        "heldout_count": args.heldout,
        "heldout_hji_vi_absolute_residual": heldout_residual(model, args.heldout, args.seed, args.device),
        "structural": structural_checks(model, args.structural, args.seed + 1, args.device),
        "horizon_nesting": horizon_nesting(model, args.nesting, args.seed + 2, args.device),
    }
    results["analytical_full_horizon"] = analytical_contours(model, args.out, args.device)
    plot_horizons(model, args.out, args.device)
    results["closed_loop_rollouts"] = policy_rollouts(
        model, args.rollouts_per_class, args.seed + 3, args.device
    )
    (args.out / "validation.json").write_text(json.dumps(results, indent=2) + "\n")
    summary = {
        "checkpoint_step": results["checkpoint_step"],
        "heldout_residual": results["heldout_hji_vi_absolute_residual"],
        "terminal_error_max": results["structural"]["terminal_value_absolute_error"]["max"],
        "reflection_error_p95": results["structural"]["reflection"]["absolute_error"]["p95"],
        "reflection_class_disagreement_fraction": results["structural"]["reflection"]["capture_class_disagreement_fraction"],
        "periodicity_error_p95": results["structural"]["heading_periodicity"]["absolute_error"]["p95"],
        "periodicity_class_disagreement_fraction": results["structural"]["heading_periodicity"]["capture_class_disagreement_fraction"],
        "nesting_any_raw_value_violation_fraction": results["horizon_nesting"]["any_raw_value_violation_fraction"],
        "nesting_any_capture_set_loss_fraction": results["horizon_nesting"]["any_capture_set_loss_fraction"],
        "analytical_mean_error_m": results["analytical_full_horizon"]["mean_error_m"],
        "analytical_worst_heading_mean_error_m": results["analytical_full_horizon"]["worst_heading_mean_error_m"],
        "rollouts": results["closed_loop_rollouts"],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
