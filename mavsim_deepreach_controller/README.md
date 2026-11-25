# MAVSim external DeepReach controller

## Current state (2026-11-22)

**Model in use:** `model_madr_3s_seed1_20261108.npz` (+ `.json`). This is the 3 s MADR seed-1 diagnostic exported from
`experiments/madr_3s_20261108/runs/diagnostic_001/madr_full_seed1/stage4_step3000.pt`. It is reflection-symmetric by
construction, it is a diagnostic checkpoint and not an accepted safety model, and it is run with a rolling 3 s query.
`model_step34.npz` and `model_retrain_seed1.npz`, which older text below calls the defaults, are **no longer in this
folder**, so always pass a model explicitly.

**Run one scenario and record it** (load your scenario in MAVSim, start a fresh session, paste its code):

```bash
DEEPREACH_CLOCK_MODE=rolling DEEPREACH_QUERY_HORIZON_S=3.0 DEEPREACH_RUN_S=15 \
  ./run_scenario.sh CODE sbc|plain|symmetrised model_madr_3s_seed1_20261108.npz LABEL
```

| mode | policy | label in `run_meta.json` |
|---|---|---|
| `plain` | raw HJI gradient policy | `raw HJI gradient` |
| `sbc` | raw + SB1 symmetry branch commit (exact head-on tie fix) | `HYBRID ... (not raw HJI)` |
| `symmetrised` | raw + runtime reflection averaging (no-op for this model, which is already symmetric) | `raw HJI gradient` |

The launcher runs `preflight_check.py` first, then the policy runs for 15 s after a 3 s warmup. The results go to
`journal_results/scenarios_20261102/<timestamp>_<mode>/`:
- `raw_controller_log.csv` has one row per control cycle;
- `run_meta.json` has the summary: min separation, capture, SBC activity and boat displacement;
- `CHECKSUMS.sha256`.

**Stationary sessions.** Some MAVSim sessions accept every command (HTTP 200) but never move either vessel. In
`controller_*.csv` the velocity stays at about 1e-34. This has happened in plain runs as well as SBC runs; it is a
simulator-side fault. If `run_meta.json` shows `evader_displacement_m` close to 0, the run is invalid. Reset the session
and use a new code. Freezes tend to come in streaks when a session is started within a few minutes of the previous run,
so wait about 5 min between runs. Every HTTP exchange with MAVSim is logged to `logs/http_<t>.csv`, with tokens removed;
it is filed as `http_exchange_log.csv` and summarised under `http_exchange` in `run_meta.json`. Compare a frozen run's
replies with a moving run's. To disable the log, set `DEEPREACH_HTTP_LOG=0`.

## Architecture

```
training (PyTorch, ../experiments/...)  -> stage4_step3000.pt
export_model.py                         -> model_*.npz  (weights + lo/hi + metadata; no torch needed)
start_deepreach.sh  -> docker mavlab/mavsim-controller, this folder mounted read-only at /app/user_code,
                       logs/ -> /tmp/deepreach_logs, all DEEPREACH_* env passed through
my_controller.py    -> HTTP keep-alive patch; picks DeepReachController (MAVSIM_CONTROLLER_MODE=deepreach)
deepreach_controller.py: control_loop(vessel_states), called about 3 Hz in live sessions
   1. relative_state(): pursuer-body-frame 9D state z = [X, Y, psi_rel, u_e, v_e, u_p, v_p, r_e, r_p]
   2. clock: rolling mode -> time-to-go always DEEPREACH_QUERY_HORIZON_S (3 s);
      phase warmup -> policy (first horizon) -> extension (later horizons) -> complete
   3. deepreach_policy.py  DeepReachPolicy.command(z, t):
        V = (|XY| - 1 m) + t * N(z, t)   (SIREN, 3 x 512 sine layers, softplus N >= 0)
        exact grad V by hand-written NumPy backprop; reflection-averaged (V(z)+V(Rz))/2
        controls(): closed-form Isaacs saddle -> pursuer / evader (surge force, yaw moment)
        allocate(): -> port / starboard thrust (0..17.848 N);  force_to_rpm(): T200, KT = 0.435
   4. optional assistance layers (each env-flagged, default OFF, logged, hybrid):
        pursuit guard, pursuer yaw strength, value branch selector, evader yaw hold,
        danger yaw assist, SB1 symmetry branch commit
   5. returns {vessel: {th_01: stbd_rpm, th_02: port_rpm}} -> MAVSim /api/control; one CSV row per call
record_run.py / analyze_deepreach.py -> journal_results/...
```

Only the **gradient** drives the boats. The value V itself is logged and is used only by the lookahead layers.

**SB1 symmetry branch commit** (`DEEPREACH_SYMMETRY_BRANCH_COMMIT=1`, set by `run_scenario.sh ... sbc`). Full write-up:
`../experiments/symmetry_branch_commit_20261121/REPORT.md`.
- **Why it exists.** At an exact head-on start from rest (Y=0, psi=180°, v=r=0) the reflection-symmetric value has zero
  odd costates, so the raw evader yaw command is 0 and the evader drives straight in.
- **What it does.** SB1 scores the raw policy and ±60/90/120° evader turn prefixes. Each candidate is rolled out for
  2 s in the frozen plant against the neural pursuer and scored with the learned terminal V. SB1 commits the best
  candidate for 2 s; an exact tie goes to the `+` side.
- **When it runs.** The decision costs about 12 s live (about 100 ms per policy call inside a running session), so it
  runs in a background thread during warmup while the boats are held at 0 RPM. Warmup waits until the decision is
  ready. Off the symmetry set SB1 never activates.
- `DEEPREACH_SBC_SYNC=1` is for offline tests only.

**Live MAVSim results so far** (4 m, 180°, rest start, rolling 3 s):

| run | mode | captured | min separation | first ≤ 1 m |
|---|---|---|---|---|
| K9E3X2 | plain | yes | 0.05 m | 8.6 s |
| 9G744M | sbc | yes | 0.829 m | about 10.2 s |
| O4DD9W | sbc (repeat) | yes | 0.831 m | 9.9 s |

At 4 m SBC delays the capture and keeps the boats further apart, but it does not prevent the capture. This matches
the offline prediction. 5 m/180° is the case where an escape is predicted offline, and only against the neural
pursuer. Stronger MPC or best-response pursuers capture every 4–5 m head-on start.

## Historical notes (step-34 / 10 s era; defaults below are outdated)

This package controls both vessels from one multi-vessel MAVSim token. `sookshma_01` is the pursuer and `sookshma_02` is the evader. It constructs the exact trained 9D relative state, evaluates the original step-34 no-Coriolis checkpoint, applies the saved Isaacs saddle law, allocates generalized force/moment to port and starboard thrust, and converts force to 16 V T200 RPM.

The default is **dry run**: it sends zero RPM while logging the proposed value, forces and RPM. This is intentional because the current `.mavsim` archive still has the dynamics and topic discrepancies documented in `../SOOKSHMA_MULTI_MAVSIM_AUDIT_20261101.md`.

## Run

1. Start the two-vessel simulation with external controllers enabled.
2. On Sessions, select both vessels and download one multi-vessel token.
   The launcher uses the official `mavlab/mavsim-controller:latest` image unless `MAVSIM_IMAGE` is set.
3. Dry run first:

```bash
DEEPREACH_ENABLE_COMMANDS=0 ./start_deepreach.sh --token /path/to/token.json --rate 10
```

For a controller code shown by MAVSim, use:

```bash
DEEPREACH_ENABLE_COMMANDS=0 ./start_deepreach.sh ABC123 --rate 10
```

The launcher defaults to the hosted backend at `https://mavsim.mavlab.in`.
Set `MAVSIM_BACKEND_URL` only when using a local MAVSim backend.

4. Inspect `logs/controller_*.csv`. Confirm vessel names, state signs and proposed RPM.
5. After the simulator configuration and four open-loop sign tests pass, enable commands:

```bash
DEEPREACH_ENABLE_COMMANDS=1 ./start_deepreach.sh --token /path/to/token.json --rate 10
```

The controller stops commands after its 10-second finite horizon. It is an experimental boundary-validation controller, not a collision-avoidance safety system.
It first holds zero command for `DEEPREACH_WARMUP_S` (default 3 seconds), then
runs the policy for exactly 10 seconds. To run the first commanded simulator test:

```bash
DEEPREACH_ENABLE_COMMANDS=1 ./start_deepreach.sh ABC123 --rate 10
```

For a diagnostic pursuit run, the optional integration guard rejects a
pursuer yaw command that bends away from the current line of sight:

```bash
DEEPREACH_ENABLE_COMMANDS=1 DEEPREACH_PURSUIT_GUARD=1 ./start_deepreach.sh ABC123 --rate 10
```

The CSV records both the raw network yaw moment and the applied yaw moment.
Any run using this guard is a hybrid-controller diagnostic and must not be
reported as an unmodified DeepReach-policy validation.

To observe a longer closed-loop interaction, set the commanded duration. The
network time coordinate restarts at each 10-second boundary so every inference
stays inside the trained time domain:

```bash
DEEPREACH_ENABLE_COMMANDS=1 DEEPREACH_PURSUIT_GUARD=1 DEEPREACH_RUN_S=20 \
  ./start_deepreach.sh ABC123 --rate 10
```

Samples after the first 10 seconds are marked `phase=extension` and carry a
nonzero `horizon_cycle`. This is receding-horizon hybrid operation, not a
DeepReach solution trained or certified beyond 10 seconds.

`DEEPREACH_MODEL_PATH` may select a separately exported diagnostic model. The
default remains the original `model_step34.npz`; diagnostic exports never
replace it and inherit the validation status recorded with their experiment.

Generate the rollout report afterward with:

```bash
latest=$(ls -t logs/controller_*.csv | head -1)
python3 analyze_deepreach.py "$latest" --out reports/deepreach_latest
```

## Independent waypoint tracking

Start a new two-vessel MAVSim session and run:

```bash
./start_waypoints.sh ABC123 --rate 10
```

The waypoints are relative to each vessel's initial position. `sookshma_01`
traces a 15 m square in the positive X/Y directions, while `sookshma_02`
traces its mirror in the negative X/Y directions. Both routes loop and are
controlled simultaneously. Logs are written to `logs/waypoints_*.csv`.

Useful optional settings are `WAYPOINT_MAX_RPM`, `WAYPOINT_TOLERANCE_M`, and
`WAYPOINT_LOOP=0`. Set `WAYPOINT_ENABLE_COMMANDS=0` for a dry run.

Generate the baseline performance report from a waypoint log with:

```bash
python3 analyze_waypoints.py logs/waypoints_TIMESTAMP.csv --out reports/waypoint_TIMESTAMP
```

## Automated hydrodynamic calibration

Start a fresh two-vessel session in open water, with generous separation and
no nearby obstacles, then run:

```bash
./start_calibration.sh ABC123 --rate 10
```

The 193-second schedule performs equal-thrust tests at 600, 1000 and 1500 RPM,
coast-down intervals, port-only and starboard-only tests, and mirrored
differential-thrust turns. Vessel 2 mirrors the turning commands so sign and
port/starboard asymmetry can be detected in one run. The controller sends zero
commands after completion and writes `logs/calibration_*.csv`.

After the run, generate its calibration report with:

```bash
python3 analyze_calibration.py logs/calibration_TIMESTAMP.csv --out reports/calibration_TIMESTAMP
```

## Fixed conventions

- Pursuer: `sookshma_01`
- Evader: `sookshma_02`
- Actuator 1 / `th_01`: starboard
- Actuator 2 / `th_02`: port
- Force range: 0 to 17.848 N per thruster
- Configured RPM range: 0 to 2128 RPM
- Maximum command generated for the trained 17.848 N limit: 2093 RPM when MAVSim uses constant `KT=0.435`
- T200 model: diameter 0.0762 m, ahead `KT=0.435`, water density 1000 kg/m3
- Remaining-time input: countdown mode `horizon - elapsed`; rolling mode (current) constant `DEEPREACH_QUERY_HORIZON_S` (3 s)
