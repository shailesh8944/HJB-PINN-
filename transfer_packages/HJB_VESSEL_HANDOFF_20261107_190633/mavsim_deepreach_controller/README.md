# MAVSim external DeepReach controller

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
- Remaining-time input: `10 - elapsed` seconds
