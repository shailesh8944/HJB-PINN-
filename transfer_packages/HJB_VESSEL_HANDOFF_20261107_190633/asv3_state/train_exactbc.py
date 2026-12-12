"""ExactBC-enhanced DeepReach training for the reduced three-state ASV game.

Two-phase training following arxiv 2404.00814 Sec. IV-B:
  Phase 1 (pretrain): minimize |N(z, 0)| so the correction starts near zero.
  Phase 2 (curriculum): standard HJI-VI curriculum, identical to train.py.

Everything else is unchanged — same architecture, same Hamiltonian, same
checkpoint format — so validate_baseline.py works without modification.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from asv_problem import (
    ASV_SPEED_M_S, BETA, COLLISION_RADIUS_M, HORIZON,
    CALIBRATION_STATUS, PHYSICAL_HORIZON_S,
    REFERENCE_STATE_HI, REFERENCE_STATE_LO,
    STRAIGHT_EQUILIBRIUM_SPEED_M_S, TURN_RADIUS_M,
    TURN_RATE_NEG_RAD_S, TURN_RATE_POS_RAD_S,
    YAW_RATE_MAX_RAD_S, hamiltonian, terminal,
)
from model import DeepReachReferenceValue, value_and_grads


def uniform(n, device, generator):
    lo = torch.tensor(REFERENCE_STATE_LO, device=device)
    hi = torch.tensor(REFERENCE_STATE_HI, device=device)
    return lo + (hi - lo) * torch.rand(n, 3, device=device, generator=generator)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/exactbc_100k_seed0"))
    p.add_argument("--device", choices=["cpu", "cuda"],
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--pretrain-steps", type=int, default=50000,
                   help="steps to suppress correction at tau=0 before HJI")
    p.add_argument("--curriculum-steps", type=int, default=100000,
                   help="HJI-VI curriculum steps (same as train.py --steps)")
    p.add_argument("--points", type=int, default=65000)
    p.add_argument("--source-points", type=int, default=1000)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint-every", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--zero-init-output", action="store_true", default=True,
                   help="zero-init the output layer before pretraining (ExactBC default)")
    p.add_argument("--allow-model-derived-calibration", action="store_true")
    a = p.parse_args()

    if not a.allow_model_derived_calibration:
        p.error("supply measured calibration or use --allow-model-derived-calibration")
    if not 0 <= a.source_points < a.points:
        p.error("source-points must lie in [0, points)")

    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    generator = torch.Generator(device=a.device).manual_seed(a.seed)

    model = DeepReachReferenceValue().to(a.device)
    if a.zero_init_output:
        with torch.no_grad():
            last = [m for m in model.net if isinstance(m, torch.nn.Linear)][-1]
            last.weight.zero_()
            last.bias.zero_()

    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    pretrain_history = []
    curriculum_history = []
    started = time.monotonic()

    # ------------------------------------------------------------------ #
    # Phase 1: pretrain — suppress correction network at tau = 0          #
    # Loss = mean |N(z, 0)|   (the tau=0 slice of the correction output)  #
    # ------------------------------------------------------------------ #
    print(json.dumps({"phase": "pretrain", "total_steps": a.pretrain_steps}), flush=True)
    for step in range(1, a.pretrain_steps + 1):
        z = uniform(a.points, a.device, generator)
        tau = torch.zeros(a.points, device=a.device)
        inp = torch.cat((z, tau[:, None]), 1)
        optimizer.zero_grad(set_to_none=True)
        loss = model.correction(inp).abs().mean()
        loss.backward()
        optimizer.step()
        if step == 1 or step % a.log_every == 0 or step == a.pretrain_steps:
            rec = {"phase": "pretrain", "step": step,
                   "correction_mean": float(loss.detach())}
            pretrain_history.append(rec)
            print(json.dumps(rec), flush=True)
        if step % a.checkpoint_every == 0 or step == a.pretrain_steps:
            torch.save({"net": model.state_dict(), "method": "exactbc_pretrain",
                        "phase": "pretrain", "step": step,
                        "pretrain_history": pretrain_history},
                       a.out / f"pretrain_step{step:06d}.pt")

    pretrain_elapsed = time.monotonic() - started
    print(json.dumps({"phase": "pretrain_done",
                      "elapsed_s": pretrain_elapsed,
                      "final_correction_mean": pretrain_history[-1]["correction_mean"]}),
          flush=True)

    # ------------------------------------------------------------------ #
    # Phase 2: HJI-VI curriculum — identical to train.py                  #
    # ------------------------------------------------------------------ #
    print(json.dumps({"phase": "curriculum", "total_steps": a.curriculum_steps}), flush=True)
    for step in range(1, a.curriculum_steps + 1):
        active = HORIZON * step / a.curriculum_steps
        z = uniform(a.points, a.device, generator)
        tau = active * torch.rand(a.points, device=a.device, generator=generator)
        if a.source_points:
            tau[-a.source_points:] = 0.
        optimizer.zero_grad(set_to_none=True)
        value, dvdt, grad = value_and_grads(model, z, tau)
        residual = torch.maximum(dvdt - hamiltonian(z, grad), value - terminal(z))
        loss = residual.abs().sum()
        loss.backward()
        optimizer.step()
        record = (step == 1 or step % a.log_every == 0
                  or step % a.checkpoint_every == 0 or step == a.curriculum_steps)
        if record:
            curriculum_history.append({
                "step": step,
                "vi_mean": float(residual.abs().mean().detach()),
                "vi_p95": float(residual.abs().detach().quantile(.95)),
                "horizon": active, "lr": a.lr,
            })
        if step == 1 or step % a.log_every == 0:
            print(json.dumps({"phase": "curriculum", **curriculum_history[-1]}), flush=True)
        if step % a.checkpoint_every == 0 or step == a.curriculum_steps:
            path = a.out / f"seed{a.seed}_step{step:06d}.pt"
            torch.save({
                "net": model.state_dict(),
                "method": "exactbc_deepreach",
                "time_coordinate": "positive",
                "seed": a.seed,
                "step": step,
                "history": curriculum_history,  # validate_baseline.py reads this key
            }, path)

    config = {
        "method": "ExactBC-DeepReach-ASV3",
        "reference": "arxiv 2404.00814 Sec. IV-B",
        "analytical_or_grid_training_labels": False,
        "problem": "reduced-3state-ASV-Merz",
        "calibration_status": CALIBRATION_STATUS,
        "result_status": "diagnostic_not_physical_validation",
        "seed": a.seed,
        "pretrain_steps": a.pretrain_steps,
        "curriculum_steps": a.curriculum_steps,
        "zero_init_output": a.zero_init_output,
        "points": a.points,
        "source_points": a.source_points,
        "lr": a.lr,
        "horizon": HORIZON,
        "state_lo": REFERENCE_STATE_LO,
        "state_hi": REFERENCE_STATE_HI,
        "physical_calibration": {
            "source": "asv3_state/calibration.json",
            "speed_m_s": ASV_SPEED_M_S,
            "turn_rate_positive_rad_s": TURN_RATE_POS_RAD_S,
            "turn_rate_negative_rad_s": TURN_RATE_NEG_RAD_S,
            "symmetric_yaw_rate_limit_rad_s": YAW_RATE_MAX_RAD_S,
            "turn_radius_m": TURN_RADIUS_M,
            "collision_radius_m": COLLISION_RADIUS_M,
            "beta": BETA,
            "physical_horizon_s": PHYSICAL_HORIZON_S,
            "straight_equilibrium_speed_m_s": STRAIGHT_EQUILIBRIUM_SPEED_M_S,
        },
        "architecture": {
            "raw_inputs": ["tau", "x_normalized", "y_normalized", "theta_normalized"],
            "hidden": 512, "sine_hidden_layers": 4, "w0": 30, "value_scale": 25.0,
        },
        "pretrain_loss": "mean(abs(N(z,0)))",
        "curriculum_loss": "sum(abs(max(V_tau-H, V-ell)))",
        "sampling": "uniform",
        "checkpoint": str((a.out / f"seed{a.seed}_step{a.curriculum_steps:06d}.pt").resolve()),
        "elapsed_seconds": time.monotonic() - started,
        "pretrain_final_correction_mean": pretrain_history[-1]["correction_mean"],
    }
    (a.out / "manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps({"done": True, "elapsed_s": config["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
