# MAVSim–DeepReach 9D Boundary Integration Report

**Date:** 1 November 2026  
**Purpose:** Integrate the two-vessel 9D DeepReach pursuit–evasion solution with MAVSim, reproduce the learned capture boundary in simulation, and generate evidence suitable for later physical-vessel validation.

## 1. Executive conclusion

MAVSim already exposes the interfaces needed for this experiment. A controller receives the states of every vessel in one `control_loop(vessel_states)` call and can return a nested command dictionary for both vessels. MAVSim publishes world position and heading, body-frame linear and angular velocities, the complete simulator state, and state derivatives. It accepts named thruster commands in RPM.

The learned network cannot be connected directly to the current locally exported `Untitled.mavsim` configuration and expected to reproduce the trained boundary. That archive currently contains one vessel with mass 29 kg, one centerline thruster, simple damping coefficients, and no coupled added-mass matrix. The DeepReach game was trained for two identical planar vessels with mass 20 kg, a coupled effective sway–yaw mass matrix, symmetric no-Coriolis damping, and two differential thrusters at lateral arms ±0.21 m. The simulator configuration, force-to-RPM map, coordinate transformation, and action allocation must therefore be matched first.

The recommended integration uses one external controller process bound to both vessels through a multi-vessel token. This keeps both state observations synchronized and evaluates one zero-sum game at a common time. The controller constructs the exact 9D relative state, evaluates the trained value network and gradient, obtains pursuer and evader generalized commands from the same Isaacs saddle-point law used in training, converts generalized surge force and yaw moment to port/starboard thrust, inverts the MAVSim propeller model to RPM, and returns commands for both vessels.

## 2. Sources reviewed

The following MAVSim sources were reviewed:

- Complete local Quarto documentation source under `/mnt/newvolume/mavsim/quarto/mavsim_doc/`.
- Controller guide and examples under `/mnt/newvolume/mavsim/examples/`.
- ROS 2 vessel interface in `ros2_ws/src/mavsim/mavsim/class_vessel_pub_sub_ros2.py`.
- Vessel dynamics and propeller-force implementation in `ros2_ws/src/mavsim/mavsim/class_vessel.py`.
- Actuator message definition in `ros2_ws/src/interfaces/msg/Actuator.msg`.
- Backend multi-vessel command routing in `web_platform/backend/app/api/control.py`.
- Locally exported configurations `R18T90.mavsim` and `/mnt/newvolume/Untitled.mavsim`.
- The immutable DeepReach training snapshot under `/mnt/newvolume/HJB-PINN1/experiments/step34_symmetry_full_retrain_20261101/source_snapshot/`.

The public MAV Lab description confirms that MAVSim is a browser-based marine-vehicle simulator intended for maneuvering and autonomy research. The repository is the more precise source for this integration because it defines the actual deployed message layouts and controller behavior.

## 3. MAVSim architecture relevant to the experiment

### 3.1 Session and controller workflow

The normal sequence is:

1. Configure both vessels in the web interface.
2. Start the session with **External controllers present** enabled.
3. Select **Wait for all controllers** if separate processes are used, or bind both vessels to one multi-vessel token.
4. Enable bag recording.
5. Run the controller using `examples/start.sh --token <token.json> --rate <Hz>`.
6. MAVSim performs the handshake, obtains vessel configurations, connects to rosbridge, invokes `control_loop`, routes returned commands, and records the session.

For this game, one controller bound to both vessels is preferred. Two independent processes introduce asynchronous observations and can evaluate different network states at the same nominal simulation instant.

### 3.2 State available to the controller

The current documentation specifies a dictionary keyed by each vessel's ROS name, such as `pursuer_01` and `evader_02`. Each `VesselState` provides:

- world-frame position `(x,y,z)` in metres;
- body-frame linear velocity `(u,v,w)` in m/s;
- body-frame angular velocity `(p,q,r)` in rad/s;
- Euler angles `(phi,theta,psi)` in radians;
- quaternion orientation;
- actuator states;
- simulation timestamp.

The underlying ROS simulator publishes:

- `/<namespace>/<name>_<id>/odometry_sim`;
- `/<namespace>/<name>_<id>/vessel_state`;
- `/<namespace>/<name>_<id>/vessel_state_der`;
- `/<namespace>/<name>_<id>/actuator_cmd`.

The complete Euler-state message is:

```text
[time, u, v, w, p, q, r, x, y, z, phi, theta, psi, actuator states...]
```

The controller-facing abstraction should be used rather than manually subscribing unless a diagnostic node needs raw messages.

### 3.3 Commands

MAVSim identifies actuators using configuration IDs:

- `th_XX`: thruster command in RPM;
- `cs_XX`: control-surface angle in degrees.

For multiple controlled vessels, the controller returns:

```python
{
    "pursuer_01": {"th_01": rpm_port_p, "th_02": rpm_starboard_p},
    "evader_02":  {"th_01": rpm_port_e, "th_02": rpm_starboard_e},
}
```

MAVSim converts RPM to revolutions per second, applies actuator time constants and rate limits, and computes propeller force using the configured diameter, advance coefficient and `J_vs_KT` curve. A two-second command watchdog zeros the actuators if commands stop.

### 3.4 Documentation-version caution

Some older example text uses `control_loop(odometry)`. The current Quarto documentation and current controller template use `control_loop(vessel_states)`. The current template and running container interface are authoritative for the two-vessel implementation.

## 4. DeepReach model that must be reproduced

The trained state is

\[
z=[X,Y,\psi_{rel},u_e,v_e,u_p,v_p,r_e,r_p].
\]

Here `(X,Y)` is the evader position relative to the pursuer, expressed in the pursuer body frame; `psi_rel` is evader heading minus pursuer heading; `e` denotes evader and `p` denotes pursuer.

The trained bounds are:

| State | Minimum | Maximum |
|---|---:|---:|
| `X`, `Y` | -15 m | 15 m |
| `psi_rel` | -π | π |
| `u_e`, `u_p` | -0.2 m/s | 1.2 m/s |
| `v_e`, `v_p` | -0.6 m/s | 0.6 m/s |
| `r_e`, `r_p` | -1.5 rad/s | 1.5 rad/s |

The terminal target is the one-metre collision disc:

\[
\ell(z)=\sqrt{X^2+Y^2}-1.
\]

The model horizon is 10 s. The current full retraining uses symmetric no-Coriolis hydrodynamics.

### 4.1 Effective planar mass matrix

The trained planar dynamics use

\[
M=\begin{bmatrix}
21.7200 & 0 & 0\\
0 & 29.2140 & 0.7626\\
0 & 0.7614 & 2.8632
\end{bmatrix}.
\]

This includes the rigid-body and added-mass terms. The off-diagonal sway–yaw entries are part of both the drift and optimal-control mapping and must not be dropped in MAVSim.

### 4.2 Thruster model used by the game

Each vessel has two unidirectional thrusters with:

- lateral arm `a = 0.21 m`;
- maximum thrust per thruster `Fmax = 1.82g = 17.848 N`;
- generalized command `(tau_u,tau_r)`.

The port/starboard allocation used by the trained admissible set is

\[
F_{port}=\frac{\tau_u}{2}+\frac{\tau_r}{2a},\qquad
F_{starboard}=\frac{\tau_u}{2}-\frac{\tau_r}{2a}.
\]

Both forces must remain in `[0,Fmax]`. Thruster names and port/starboard signs must be verified with a static yaw test before closed-loop simulation.

## 5. Exact transformation from MAVSim to the 9D network input

Let pursuer world position be `p_p=[x_p,y_p]`, evader world position be `p_e=[x_e,y_e]`, and pursuer yaw be `psi_p`. Define

\[
R(\psi_p)=\begin{bmatrix}\cos\psi_p&-\sin\psi_p\\
\sin\psi_p&\cos\psi_p\end{bmatrix}.
\]

Then

\[
\begin{bmatrix}X\\Y\end{bmatrix}
=R(\psi_p)^T(p_e-p_p),
\qquad
\psi_{rel}=\operatorname{wrap}_{[-\pi,\pi]}(\psi_e-\psi_p).
\]

MAVSim already supplies `u`, `v`, and `r` in the body frame, so the final input is

```python
z = [X, Y, psi_rel,
     evader.u, evader.v,
     pursuer.u, pursuer.v,
     evader.r, pursuer.r]
```

This ordering must be preserved exactly. The earlier symptom of the pursuer initially moving away can be produced by any of the following: reversing `p_e-p_p`, using `R` instead of `R.T`, reversing `psi_e-psi_p`, swapping pursuer and evader velocity slots, or applying the min/max actions to the wrong vessel.

## 6. Neural-game control calculation

At each control cycle:

1. Form `z` from the common timestamp.
2. Check every component against the trained domain.
3. Evaluate `V(z,t)` and `p=∇_z V` using the immutable checkpoint implementation.
4. Call the same `optimal_controls(p)` function used by training.
5. Assign `ti` to the pursuer and `te` to the evader.
6. Convert each `(tau_u,tau_r)` to port/starboard force.
7. Convert force to MAVSim RPM using the configured propeller curve.
8. Return commands for both vessels.

The trained control should not be recreated with an independent sign convention. Importing or copying the immutable `optimal_controls` implementation prevents divergence between training and simulation.

### 6.1 Time input

The value function uses remaining time. For a 10-second trial starting at simulation time `t0`, use

\[
s=\max(0,10-(t-t_0)),\qquad t_{network}=-s.
\]

Do not feed elapsed positive time into a network trained on `[-10,0]`.

### 6.2 Force-to-RPM conversion

MAVSim computes thrust approximately as

\[
F=K_T(J)\rho D^4 n^2,
\qquad J=\frac{u_{local}}{nD},
\]

with `n` in revolutions per second. Consequently, RPM cannot be chosen from a fixed linear gain without changing the game dynamics. The controller should solve for `n` numerically from the same configured `J_vs_KT` relation at the current local inflow, then publish `60n` RPM.

For the initial still-water verification, a zero-inflow approximation may be used only after confirming:

\[
n\approx\sqrt{F/(K_T(0)\rho D^4)}.
\]

The maximum RPM must produce 17.848 N per thruster. If it does not, modify the propeller configuration or command map before boundary testing.

## 7. Configuration audit

### 7.1 Current local archive

`/mnt/newvolume/Untitled.mavsim` currently contains:

- one vessel (`nagents=1`);
- mass 29 kg;
- one centerline thruster at `[-0.4,0,0]`;
- no explicit coupled added-mass matrix;
- simple damping values near `-0.01`;
- no Coriolis;
- 0.1 s simulator time step.

This is useful as a UI/communication test but is not dynamically equivalent to the trained two-player game.

### 7.2 Required DeepReach-equivalent configuration

Create or export a configuration with:

- exactly two identical vessels;
- unique ROS names, for example `pursuer_01` and `evader_02`;
- planar surge, sway and yaw active;
- the trained rigid mass, yaw inertia and coupled added mass;
- the same symmetric damping polynomial coefficients as the final training snapshot;
- Coriolis disabled for this no-Coriolis checkpoint;
- two forward thrusters per vessel at lateral positions `y=+0.21` and `y=-0.21` m;
- per-thruster maximum force 17.848 N;
- matching actuator lag and rate limits recorded explicitly;
- no waves, current, wind, or sensor noise during baseline validation;
- simulation step preferably 0.02 s, with a paired 0.05 s run;
- simulation duration at least 10 s plus a short initialization interval.

If the web editor cannot represent the full damping polynomial and coupled matrix, MAVSim must be extended or configured through its underlying vessel model. Using a simplified approximation would validate a different system and must be reported as such.

## 8. Boundary-simulation experiment design

### Phase A — Interface verification

1. Run both vessels with zero commands and verify state indexing.
2. Command each thruster separately and confirm the sign of surge and yaw.
3. Verify port/starboard allocation with known `(tau_u,tau_r)` commands.
4. Rotate and mirror artificial states and verify action symmetry.
5. Verify that the pursuer Hamiltonian action moves in the capture direction and the evader action opposes it.

**Pass condition:** no sign, frame, naming, or allocation discrepancies.

### Phase B — Open-loop dynamics equivalence

For randomly selected in-domain states and actions, compare one MAVSim step with the training dynamics:

- `u_dot`, `v_dot`, `r_dot` for each vessel;
- relative `X_dot`, `Y_dot`, `psi_rel_dot`;
- force/moment and actuator saturation.

Use at least 1,000 states. Report mean, p95 and maximum error for every derivative. This phase is required before interpreting any boundary mismatch as a neural-network error.

### Phase C — Closed-loop point tests

Test the eight relative headings:

```text
0°, 45°, 90°, 135°, 180°, 225°, 270°, 315°
```

At each heading select initial points:

- at least 0.5 m inside the predicted capture boundary;
- approximately 0.25 m inside;
- on the predicted boundary;
- approximately 0.25 m outside;
- at least 0.5 m outside.

Run the pursuer and evader with the neural saddle-point policy for 10 s. Record capture when separation reaches 1 m.

### Phase D — Boundary reconstruction

For each heading and bearing ray:

1. bracket one captured and one escaped initial condition;
2. use bisection to locate the simulated transition radius;
3. compare it with the network `V=0` radius;
4. repeat with `dt=0.05 s` and `dt=0.02 s`.

Plot network contour, MAVSim rollout contour, false-safe region, false-danger region, domain-exit states, and disconnected components without artificial smoothing.

### Phase E — Robustness after baseline agreement

Only after the calm-water deterministic baseline passes, add one factor at a time:

- actuator lag;
- state noise;
- command delay;
- current;
- wind;
- waves;
- parameter mismatch.

These tests quantify robustness and must not be mixed with baseline model validation.

## 9. Acceptance criteria

Use the previously agreed geometry criteria:

- mean eight-angle IoU > 0.85;
- mean boundary error < 0.15 m;
- inside-capture rate > 90%;
- outside-escape rate > 90%;
- no disconnected capture islands;
- stable classification at 0.05 s and 0.02 s integration;
- no validation state leaving the trained velocity/yaw-rate domain.

Additionally require:

- no command/observation timestamp skew exceeding one controller period;
- no unexpected thruster saturation;
- no actuator-watchdog events;
- matched one-step derivatives within predefined tolerances;
- the one-metre terminal collision disc represented exactly.

## 10. Required logging

Record both the MAVSim bag and a controller audit table containing:

- simulation timestamp and controller wall time;
- both raw vessel states;
- constructed 9D state;
- domain-margin for all nine coordinates;
- remaining horizon;
- value `V`;
- all nine gradient components;
- HJI and obstacle branch values;
- pursuer and evader `(tau_u,tau_r)`;
- allocated port/starboard forces;
- requested and achieved RPM;
- achieved forces/moments if available;
- separation, minimum separation and capture result;
- saturation, clipping, stale-state and domain-exit flags.

This log is necessary to distinguish a network error from a dynamics, transformation, actuator, or timing error.

## 11. Implementation deliverables

The integration should produce:

1. `deepreach_two_vessel_controller.py` — one multi-vessel controller.
2. `deepreach_checkpoint.py` — immutable checkpoint loading and evaluation.
3. `state_transform.py` — tested world-to-relative transformation.
4. `thruster_allocation.py` — force/moment allocation and propeller inversion.
5. `domain_guard.py` — diagnostics for trained-domain exits.
6. `experiment_scenarios.yaml` — eight headings and boundary offsets.
7. `run_boundary_campaign.py` — repeatable scenario runner.
8. `analyze_boundary_campaign.py` — IoU, boundary error and false-safe/false-danger figures.
9. A corrected two-vessel `.mavsim` archive that matches the trained physics.

## 12. Immediate next step

Export the actual two-vessel configuration currently saved in the MAVSim web interface as a `.mavsim` file. Audit that archive against the immutable DeepReach `config.py`, `hydrodynamics.py`, and `vessel_dynamics.py`. Then create a controller in dry-run mode that reads both states and logs the 9D state, value, gradient and proposed force commands without publishing actuators. Once the signs, domains and force allocation pass, enable commands at low speed and run the eight-angle boundary campaign.

## 13. Publication interpretation

Agreement between the network contour and MAVSim closed-loop rollout validates the learned solution only if MAVSim implements the same dynamics, action bounds, terminal target, time horizon, and player convention. If the simulator uses different mass, damping, Coriolis, thruster geometry, or actuator dynamics, the result is a robustness or transfer experiment rather than direct validation of the trained HJI boundary. This distinction should be explicit in the paper.
