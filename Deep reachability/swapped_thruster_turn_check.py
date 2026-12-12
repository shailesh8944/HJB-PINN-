"""Independent mirrored-thruster turning check using production ASV classes."""
from pathlib import Path
import copy
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dynamics import VesselDynamics
from thruster import Thruster

OUT = Path(__file__).resolve().parent / "output" / "swapped_thruster_check"
OUT.mkdir(parents=True, exist_ok=True)


def rk4(dynamics, state, tau, dt):
    k1 = dynamics.state_dot(state, tau)
    k2 = dynamics.state_dot(state + 0.5*dt*k1, tau)
    k3 = dynamics.state_dot(state + 0.5*dt*k2, tau)
    k4 = dynamics.state_dot(state + dt*k3, tau)
    return state + dt*(k1 + 2*k2 + 2*k3 + k4)/6


def integrate(dynamics, state, tau, duration, dt):
    rows = []
    for k in range(round(duration/dt)+1):
        rows.append(np.r_[k*dt, state])
        if k < round(duration/dt):
            state = rk4(dynamics, state, tau, dt)
    return np.asarray(rows), state


def fit_circle(x, y):
    # x^2+y^2 + A*x+B*y+C = 0
    A = np.column_stack((x, y, np.ones_like(x)))
    a, b, c = np.linalg.lstsq(A, -(x*x+y*y), rcond=None)[0]
    center = np.array([-a/2, -b/2])
    radius = np.sqrt(max(0.0, center@center-c))
    radial = np.hypot(x-center[0], y-center[1])
    return center, float(radius), float(np.sqrt(np.mean((radial-radius)**2)))


def summarize(trace, tail_seconds=20.0, fit_seconds=30.0):
    tail = trace[trace[:, 0] >= trace[-1, 0]-tail_seconds]
    mean_nu = tail[:, 4:7].mean(axis=0)
    speed = float(np.hypot(mean_nu[0], mean_nu[1]))
    kinematic_radius = speed/abs(mean_nu[2])
    fit = trace[trace[:, 0] >= trace[-1, 0]-fit_seconds]
    center, circle_radius, circle_rmse = fit_circle(fit[:, 1], fit[:, 2])
    return {
        "tail_mean_u_v_r": mean_nu.tolist(),
        "tail_peak_to_peak_u_v_r": np.ptp(tail[:, 4:7], axis=0).tolist(),
        "resultant_speed_m_s": speed,
        "kinematic_radius_m": float(kinematic_radius),
        "circle_fit_radius_m": circle_radius,
        "circle_fit_center_m": center.tolist(),
        "circle_fit_radial_rmse_m": circle_rmse,
    }


def main():
    config = yaml.safe_load((ROOT / "config" / "vessel_config.yaml").read_text())
    dynamics = VesselDynamics(config)
    thruster = Thruster(config, str(ROOT / "config"))
    dt = 0.01

    tau_u = 12.0
    tau_r = 1.2356379
    arm = thruster.arm
    high_N = (tau_u + tau_r/arm)/2
    low_N = (tau_u - tau_r/arm)/2
    high_kgf = high_N/thruster.g
    low_kgf = low_N/thruster.g
    base_kgf = (high_kgf+low_kgf)/2

    straight_tau, _ = thruster.allocate(base_kgf, base_kgf)
    initial = np.zeros(6)
    _, turn_initial = integrate(dynamics, initial, straight_tau, 60.0, dt)

    commands = {
        "positive_yaw": (high_kgf, low_kgf),
        "negative_yaw": (low_kgf, high_kgf),
    }
    traces = {}
    result = {
        "dt_s": dt,
        "straight_settle_s": 60.0,
        "turn_duration_s": 120.0,
        "common_turn_initial_state": turn_initial.tolist(),
        "cases": {},
        "command_pwm_us": {
            "high": thruster.pwm_from_force_kgf(high_kgf),
            "low": thruster.pwm_from_force_kgf(low_kgf),
        },
    }
    for name, (fp, fs) in commands.items():
        applied_tau, actual = thruster.allocate(fp, fs)
        trace, _ = integrate(dynamics, turn_initial.copy(), applied_tau, 120.0, dt)
        traces[name] = trace
        result["cases"][name] = {
            "F_port_kgf": actual[0], "F_starboard_kgf": actual[1],
            "F_port_N": actual[0]*thruster.g, "F_starboard_N": actual[1]*thruster.g,
            "tau_u_N": float(applied_tau[0]), "tau_r_Nm": float(applied_tau[2]),
            **summarize(trace),
        }
        np.savetxt(OUT/f"{name}.csv", trace, delimiter=",",
                   header="t,x,y,psi,u,v,r", comments="")

    pos, neg = traces["positive_yaw"], traces["negative_yaw"]
    # Expected mirrored columns: t,x,-y,-psi,u,-v,-r.
    reflection_sign = np.array([1, 1, -1, -1, 1, -1, -1])
    result["max_reflection_error_t_x_y_psi_u_v_r"] = np.max(
        np.abs(pos-neg*reflection_sign), axis=0).tolist()
    rp = result["cases"]["positive_yaw"]["kinematic_radius_m"]
    rn = result["cases"]["negative_yaw"]["kinematic_radius_m"]
    result["turn_radius_difference_percent_of_positive"] = 100*(rn-rp)/rp

    # Reflection requires Y(u,-v,-r)=-Y(u,v,r) and N(u,-v,-r)=-N(u,v,r).
    # The fitted u|v| and u|r| regressors are even under this reflection.  Remove
    # them individually and together to measure their contribution without
    # changing the applied thruster commands or any other vessel parameter.
    ablations = {
        "original": (),
        "zero_Dy_u_absv": ("Dy_u_absv",),
        "zero_Dn_u_absr": ("Dn_u_absr",),
        "zero_both_parity_breaking_terms": ("Dy_u_absv", "Dn_u_absr"),
    }
    result["symmetry_term_ablation"] = {}
    zero_both_traces = None
    active_set = config["model"]["active_coeff_set"]
    for label, terms in ablations.items():
        test_config = copy.deepcopy(config)
        for term in terms:
            test_config["coefficients"][active_set][term] = 0.0
        test_dynamics = VesselDynamics(test_config)
        _, test_initial = integrate(test_dynamics, initial.copy(), straight_tau, 60.0, dt)
        radii = []
        test_traces = []
        for fp, fs in commands.values():
            applied_tau, _ = thruster.allocate(fp, fs)
            test_trace, _ = integrate(test_dynamics, test_initial.copy(), applied_tau, 120.0, dt)
            test_traces.append(test_trace)
            radii.append(summarize(test_trace)["kinematic_radius_m"])
        result["symmetry_term_ablation"][label] = {
            "positive_radius_m": radii[0],
            "negative_radius_m": radii[1],
            "difference_percent_of_positive": 100*(radii[1]-radii[0])/radii[0],
        }
        if label == "zero_both_parity_breaking_terms":
            zero_both_traces = test_traces
            result["zero_both_full_results"] = {
                "positive_yaw": summarize(test_traces[0]),
                "negative_yaw": summarize(test_traces[1]),
            }
            np.savetxt(OUT/"zero_both_positive_yaw.csv", test_traces[0], delimiter=",",
                       header="t,x,y,psi,u,v,r", comments="")
            np.savetxt(OUT/"zero_both_negative_yaw.csv", test_traces[1], delimiter=",",
                       header="t,x,y,psi,u,v,r", comments="")
    (OUT/"metrics.json").write_text(json.dumps(result, indent=2)+"\n")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    axes[0].plot(pos[:, 2]-pos[0, 2], pos[:, 1]-pos[0, 1], label="port high: +yaw")
    axes[0].plot(-(neg[:, 2]-neg[0, 2]), neg[:, 1]-neg[0, 1], "--",
                 label="reflected starboard high: -yaw")
    axes[0].set(xlabel="reflected lateral displacement [m]", ylabel="forward displacement [m]",
                title="Trajectories after mirroring")
    axes[0].axis("equal"); axes[0].legend(); axes[0].grid(alpha=.25)
    axes[1].plot(pos[:, 0], np.rad2deg(pos[:, 6]), label="port high")
    axes[1].plot(neg[:, 0], -np.rad2deg(neg[:, 6]), "--", label="-(starboard high)")
    axes[1].set(xlabel="turn time [s]", ylabel="mirrored yaw rate [deg/s]",
                title="Yaw-rate magnitudes")
    axes[1].legend(); axes[1].grid(alpha=.25)
    axes[2].bar(["port high", "starboard high"], [rp, rn], color=["#1f77b4", "#ff7f0e"])
    axes[2].set(ylabel="steady turning radius [m]", title="Radius from speed / |yaw rate|")
    axes[2].grid(axis="y", alpha=.25)
    fig.suptitle("Production ASV dynamics: exact port/starboard force swap")
    fig.savefig(OUT/"swapped_turns.png", dpi=180)

    zpos, zneg = zero_both_traces
    zrp = result["zero_both_full_results"]["positive_yaw"]["kinematic_radius_m"]
    zrn = result["zero_both_full_results"]["negative_yaw"]["kinematic_radius_m"]
    zfig, zaxes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    zaxes[0].plot(zpos[:, 2]-zpos[0, 2], zpos[:, 1]-zpos[0, 1], label="port high: +yaw")
    zaxes[0].plot(-(zneg[:, 2]-zneg[0, 2]), zneg[:, 1]-zneg[0, 1], "--",
                  label="reflected starboard high: -yaw")
    zaxes[0].set(xlabel="reflected lateral displacement [m]", ylabel="forward displacement [m]",
                 title="Mirrored trajectories overlap")
    zaxes[0].axis("equal"); zaxes[0].legend(); zaxes[0].grid(alpha=.25)
    zaxes[1].plot(zpos[:, 0], np.rad2deg(zpos[:, 6]), label="port high")
    zaxes[1].plot(zneg[:, 0], -np.rad2deg(zneg[:, 6]), "--", label="-(starboard high)")
    zaxes[1].set(xlabel="turn time [s]", ylabel="mirrored yaw rate [deg/s]",
                 title="Yaw-rate magnitudes overlap")
    zaxes[1].legend(); zaxes[1].grid(alpha=.25)
    zaxes[2].bar(["port high", "starboard high"], [zrp, zrn], color=["#1f77b4", "#ff7f0e"])
    zaxes[2].set(ylabel="steady turning radius [m]", title="Equal steady radii")
    zaxes[2].grid(axis="y", alpha=.25)
    zfig.suptitle(r"ASV symmetry check with $D_{y,u|v|}=D_{n,u|r|}=0$")
    zfig.savefig(OUT/"zero_parity_terms_turns.png", dpi=180)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
