"""Derive the symmetric three-state ASV constants from the production plant."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from dynamics import VesselDynamics
from thruster import Thruster


def rk4(dynamics, state, tau, dt):
    k1 = dynamics.state_dot(state, tau)
    k2 = dynamics.state_dot(state + 0.5 * dt * k1, tau)
    k3 = dynamics.state_dot(state + 0.5 * dt * k2, tau)
    k4 = dynamics.state_dot(state + dt * k3, tau)
    return state + dt * (k1 + 2*k2 + 2*k3 + k4) / 6


def integrate(dynamics, state, tau, duration, dt):
    trace = []
    for k in range(round(duration / dt) + 1):
        trace.append(np.r_[k * dt, state])
        if k < round(duration / dt):
            state = rk4(dynamics, state, tau, dt)
    return np.asarray(trace), state


def steady_summary(trace, tail_s=20.0):
    tail = trace[trace[:, 0] >= trace[-1, 0] - tail_s]
    u, v, r = tail[:, 4:7].mean(axis=0)
    speed = float(np.hypot(u, v))
    return {
        "u_m_s": float(u), "v_m_s": float(v), "r_rad_s": float(r),
        "resultant_speed_m_s": speed,
        "turn_radius_m": speed / abs(float(r)),
        "tail_peak_to_peak_u_v_r": np.ptp(tail[:, 4:7], axis=0).tolist(),
    }


def main():
    base = yaml.safe_load((ROOT / "config" / "vessel_config.yaml").read_text())
    override = yaml.safe_load((HERE / "symmetry_override.yaml").read_text())
    config = deepcopy(base)
    active = override["active_coefficient_set"]
    if config["model"]["active_coeff_set"] != active:
        raise RuntimeError("symmetry override coefficient set does not match production active set")
    original = {}
    for name, value in override["coefficient_overrides"].items():
        original[name] = float(config["coefficients"][active][name])
        config["coefficients"][active][name] = float(value)

    dynamics = VesselDynamics(config)
    thruster = Thruster(config, str(ROOT / "config"))
    command = override["calibration_command"]
    tau_u = float(command["total_surge_force_N"])
    tau_r = float(command["yaw_moment_magnitude_Nm"])
    dt = float(command["integration_step_s"])
    high_N = 0.5 * (tau_u + tau_r / thruster.arm)
    low_N = 0.5 * (tau_u - tau_r / thruster.arm)
    high, low = high_N / thruster.g, low_N / thruster.g
    base_force = 0.5 * (high + low)

    straight_tau, _ = thruster.allocate(base_force, base_force)
    straight, initial = integrate(dynamics, np.zeros(6), straight_tau,
                                  float(command["straight_settle_s"]), dt)
    cases = {}
    traces = []
    for name, forces in {
        "positive_yaw": (high, low),
        "negative_yaw": (low, high),
    }.items():
        tau, actual = thruster.allocate(*forces)
        trace, _ = integrate(dynamics, initial.copy(), tau,
                             float(command["turn_duration_s"]), dt)
        traces.append(trace)
        cases[name] = {
            "port_force_N": actual[0] * thruster.g,
            "starboard_force_N": actual[1] * thruster.g,
            "tau_u_N": float(tau[0]), "tau_r_Nm": float(tau[2]),
            **steady_summary(trace),
        }

    pos, neg = cases["positive_yaw"], cases["negative_yaw"]
    tolerance = 1e-10
    symmetry_errors = {
        "u_m_s": abs(pos["u_m_s"] - neg["u_m_s"]),
        "v_m_s": abs(pos["v_m_s"] + neg["v_m_s"]),
        "r_rad_s": abs(pos["r_rad_s"] + neg["r_rad_s"]),
        "speed_m_s": abs(pos["resultant_speed_m_s"] - neg["resultant_speed_m_s"]),
        "radius_m": abs(pos["turn_radius_m"] - neg["turn_radius_m"]),
    }
    if max(symmetry_errors.values()) > tolerance:
        raise RuntimeError(f"corrected plant failed reflection check: {symmetry_errors}")

    reduced_speed = 0.5 * (pos["resultant_speed_m_s"] + neg["resultant_speed_m_s"])
    yaw_limit = 0.5 * (abs(pos["r_rad_s"]) + abs(neg["r_rad_s"]))
    radius = reduced_speed / yaw_limit
    game = override["reduced_game"]
    horizon_s = float(game["physical_horizon_s"])
    collision_radius = float(game["collision_radius_m"])
    result = {
        "status": "model-derived symmetry-corrected calibration; not an independent sea-trial validation",
        "base_config": str((ROOT / "config" / "vessel_config.yaml").resolve()),
        "override": str((HERE / "symmetry_override.yaml").resolve()),
        "active_coefficient_set": active,
        "coefficient_changes": {
            key: {"original": original[key], "corrected": float(value)}
            for key, value in override["coefficient_overrides"].items()
        },
        "straight_equilibrium_speed_m_s": float(straight[-2001:, 4].mean()),
        "cases": cases,
        "symmetry_errors": symmetry_errors,
        "reflection_tolerance": tolerance,
        "reduced_three_state_constants": {
            "speed_m_s": reduced_speed,
            "yaw_rate_limit_rad_s": yaw_limit,
            "turn_radius_m": radius,
            "collision_radius_m": collision_radius,
            "beta": collision_radius / radius,
            "physical_horizon_s": horizon_s,
            "normalized_horizon": horizon_s * yaw_limit,
        },
        "reduction_note": "The constant-speed Dubins reduction uses steady turning resultant speed so U/omega reproduces the corrected turning radius.",
    }
    (HERE / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
