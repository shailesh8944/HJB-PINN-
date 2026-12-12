# AFCOSsim local control-rate patch

## Claim

The first local run WSUUCM reached 4.09 Hz, not 10 Hz.  A deterministic
0.1-second `rclpy.spin_once` wait occurred once per vessel command, creating a
0.2-second two-vessel delay per controller cycle.  The offline publisher now
uses a non-blocking spin.  The one-horizon runner also checked the wrong CSV
column for completion and has been corrected.

## Evidence

- Run: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_174354_symmetrised/`
- Blocking call: `/mnt/newvolume/AFCOSsim/simulation_task/app/services/ros_publisher.py`
- Runner: `mavsim_deepreach_controller/run_scenario.sh`

WSUUCM: 61 policy samples, 4.09 Hz, head-on 5 m/178 deg, capture at 0.159 m.
The ensemble predicted +0.909 m escape but realised -0.841 m capture; this is
not valid value-function evidence until plant matching and timing are settled.

## Changes

1. In AFCOS offline mode, `rclpy.spin_once` now uses `timeout_sec=0.0`.
   Non-offline behavior retains the prior 0.1-second timeout.
2. `run_scenario.sh` now detects `phase=complete` in CSV column 7 rather than
   mistakenly comparing column 4 (`sim_time_s`) to the string `complete`.

Both files pass syntax checks; the simulation-task was restarted and its health
endpoint passed.  A fresh local session is required to measure the new rate.

## Uncertainty and next action

The patch removes the known fixed 0.2-second delay but does not guarantee 10
Hz.  The simulator consumed about 75% of one CPU during the previous run, and
the sequential backend forwarding path may remain limiting.  Measure a fresh
identical local run before further changes.
