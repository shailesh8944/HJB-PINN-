# Review of existing Apollonius/NMPC three-pursuer fleet

## Claim

The owner correctly identified an existing, previously run three-pursuer implementation outside HJB-PINN1. `main_mpc_evader_ros2.py` defaults to three pursuers and `apollonius_tradeoff`, invokes `fleet_simulation.run_simulation_with_live_vis`, and saves trajectories, metrics, and geometry diagnostics. `cooperative_pursuer.py` sorts pursuers around E and combines surround, inward hunt, polygon-maintenance, and inter-pursuer repulsion with an avoidance latch. Capture is by any pursuer.

`mpc_evader.py` optimizes an evader rudder sequence using an MMG/CasADi model and distance, heading, separation, and optional goal costs. Its forecast for each pursuer is constant world velocity from current surge/sway/heading, while actual pursuers update their control each loop. The default goal weights in `main_mpc_evader_ros2.py` are nonzero. The evader objective therefore differs from the no-goal minimum-separation HJI objective in `Deep reachability/Documents/PROBLEM_STATEMENT.md`. The HJI workspace uses a 3-DOF Fossen model and paired-thruster control ellipse, whereas this fleet uses rudder and maintained speed. Trajectory/control labels cannot be transplanted directly without reconciling state, dynamics, controls, objective and horizon.

The Apollonius geometry/analytic monitor in `pe_game_geometry.py` uses nominal Vp/Ve=0.5/0.577, speed-ratio clipping to below one, overlapping-angle diagnostics and a Nomoto-based capture prediction. It is useful to sample and stratify geometries, but the circle and prediction are not certified values for the fleet dynamics. If actual speed ratio reaches or exceeds one, clipping should not silently be treated as true geometry.

## Evidence

- Source: `/mnt/newvolume/apollonius-nmpc-fleet/ros2_ws/mpc_apolonius/{main_mpc_evader_ros2.py,fleet_simulation.py,cooperative_pursuer.py,mpc_evader.py,pe_game_geometry.py}`.
- Retained N=3 sweep: `/mnt/newvolume/apollonius-nmpc-fleet/results/offset_sweep_20260702_083342/`. Its `sweep_config.json` specifies 120 s goal-seeking runs, 0.1 s timestep, N=3..8 and heading offsets. Fifteen N=3 trial directories with `run_result.json` exist; 6 report `captured`, 9 `reached_goal`, all report `solver_ok=true`. Their `pe_validation.json` files mark 8/15 initial analytical capture/escape predictions correct. Direct read-only calculation from `run_timeseries.csv` found minimum sampled P-P center distances of 3.339 to 7.647 m across the 15 trials. The per-run metrics track minimum P-E separation but do not report P-P clearance.
- This is one particular sweep with two intended trials per cell but only 15 retained N=3 runs; no inference about missing run or general success rate.

## Uncertainty

No replay or independent dynamics parity check was run. Saved artifacts establish what was recorded, not whether the fleet is an optimal differential-game solution. The exact mapping from the fleet's 13-element Makara state and rudder actuation to the frozen HJI vessel state and paired thrusters is unresolved. Point-sampled P-P distances do not establish hull or between-sample clearance.

## Files changed

This new handoff and `COLLABORATION/DECISIONS.md` only.

## Recommended next action

Use the existing N=3 controller and saved runs as a baseline and candidate geometry sampler. Before using data for HJI training, define a shared vessel plant, objective and event-time safety convention; generate joint pursuer-team versus one-evader rollouts under that plant; save both role responses and independent holdout/exploitability tests. Preserve the old run artifacts and do not start production training while P8 is blocked.
