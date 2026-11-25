# Three pursuers, one evader: speed-regime-independent game plan

Status: design proposal. No production training or controller change. This plan supersedes the earlier assumption that the existing three-pursuer simulator still needs to be built: `/mnt/newvolume/apollonius-nmpc-fleet/ros2_ws/mpc_apolonius/` already supplies a ROS2/Makara baseline and retained runs. Dynamics reconciliation is a separate prerequisite before transferring labels into this project's HJI trainer.

## 1. Freeze one game specification

Use three pursuers as a single coordinated player with joint action `(a_P1,a_P2,a_P3)` and one evader action `a_E`. For the initial research game, use evader survival over a stated finite horizon, matching the current HJI project's objective. A goal-reaching evader is a separately named reach-avoid game and dataset; never merge its labels with the survival-only game.

Define capture target `ell(z)=min_i (||p_i-p_E||-R_cap,i) <= 0`. Define safe pursuer-team region `d(P_i,P_j)>R_PP,ij` for all three pairs, with event priority specified if capture and inter-pursuer contact coincide. Put collision constraints in the game/trajectory generator rather than treating a repulsion term as a guarantee. Set capture and safety distances from the chosen simulator and eventual vessel geometry, not from the old 1 m disk by default.

Use a common translation/rotation-reduced state. If the existing HJI six-state vessel plant is adopted for four boats, the relative state is 21D plus time. This count does not automatically apply to the Makara 13-element odometry vector; first identify which components are dynamic and necessary for a Markov model. The team Hamiltonian uses `min_(a_P1,a_P2,a_P3) max_(a_E) grad(V)·f`, with the reach-avoid boundary/obstacle convention derived and independently checked.

## 2. Generalize the geometry before generating any labels

For an idealized constant-speed point-motion benchmark, define arrival-time advantage at candidate location x for pursuer i:

`g_i(x) = ||x-p_i|| / v_Pi - ||x-p_E|| / v_E`.

`g_i>0` means E reaches x before P_i. E wins the straight-arrival comparison against all three only when `min_i g_i(x)>0`. The equal-arrival locus is `||x-p_i|| = lambda_i ||x-p_E||`, `lambda_i=v_Pi/v_E`. For lambda below one, the evader-favored side is outside the corresponding circle; above one it is inside; at one the boundary is a perpendicular bisector. Compute decisions from `g_i`, not the circle center/radius, because `(1-lambda_i^2)` is singular near one. For zero or near-zero speeds, choose a documented design speed or a vehicle-specific travel-time model; do not divide by instantaneous zero surge. For unequal vessel speeds, use individual lambda_i.

The geometry is a simple-motion arrival-time *feature*, not a finite-horizon capture value or proof that an evader can safely follow a path to x. The repository's `pe_game_geometry.py` clamps `lambda<1`, and `fleet_simulation.py` clips per-step speed ratios below one, so they cannot label the other regimes without redesign. Verify geometry on hand-computed cases for lambda<1, =1, >1, unequal speeds, and configurations where a circle/half-plane switches the active pursuer.

## 3. Use the existing fleet baseline honestly

Retain the current `apollonius_tradeoff` pursuer controller, `pdf_los` comparison, and evader NMPC as named baselines. Its surround/hunt/maintenance and heuristic avoidance are valuable cooperative behavior, but it does not solve the joint HJI game. The evader NMPC predicts pursuers at constant velocity, while closed-loop pursuers replan. The default evader objective also includes a goal. Preserve old runs and use their geometry and failure cases to design the new scenario set.

Create a fixed scenario matrix before model selection: pursuer slower/equal/faster than E; mixed pursuer speeds; ring, pincer, same-lane, open-gap, and crossing formations; near the capture and P-P boundaries; mirrored and pursuer-permuted cases; initial turning/velocity states; and one disabled pursuer. Hold out full geometries and speed regimes, not random time steps from the same trajectories. Use a shared starting-state/plant/constraint setup for all baselines.

## 4. Generate game-aligned data and train in stages

Stage A: solve a reduced simple-motion game on selected low-dimensional slices and compare its capture/escape boundary with the arrival-time geometry. This tests what the Apollonius feature predicts before the full vessel model enters.

Stage B: roll out the common vessel plant with the existing fleet-style policy as the initial pursuer baseline and multiple evader baselines. Save full state, time-to-go, all four controls, minimum capture margin over the horizon, minimum P-P clearance, first event, solver status, and scenario/plant version. A rollout is a label for the *tested policy pair*, not an HJI value.

Stage C: for each sampled joint state, optimize all three pursuer controls together against one evader policy, then optimize the evader against that pursuer team. Alternate/falsify with multi-start response searches and a diverse opponent pool, including the old NMPC evader and turning escape strategies. Enforce P-P trajectory feasibility and flag infeasible starts. Keep the two role response bounds and search gaps; never collapse a single fixed-opponent trajectory into an asserted minimax value. If action sequences or branch choices tie, retain that ambiguity instead of averaging controls.

Stage D: use those approximate targets as auxiliary supervision in a bounded, versioned 21D reach-avoid HJI/MADR pilot. Preserve the exact terminal/capture condition, correct team/evader action order, and the state constraint. Use Apollonius quantities for sampling, optional input features, and warm starts, with an ablation that removes them. Sample uniformly as well as near geometric transitions; do not let attractive ring cases dominate. Keep production DeepReach training blocked until P8 is resolved.

## 5. Acceptance and interpretation

Before any claim of cooperative improvement, compare learned team policy with the existing Apollonius tradeoff, LOS, and joint-MPC baselines under identical states and evader pools. Report capture rate/time, min E distance, minimum swept P-P clearance, constraint violations, solver failures, domain exits, and response-search gaps with uncertainty across seeds. Test swaps of identical pursuers, reflection, equal-speed limit continuity, and transitions where the nearest/active pursuer changes. Evaluate both pursuer-team and evader best responses on frozen holdouts, including cases where the evader beats the original NMPC policy. Inspect policy actions as well as value error; a smooth value can hide a bad steering branch.

Acceptance requires predeclared numerical gates chosen after the model and clearances are fixed. Passing self-play or having a closed Apollonius gap is insufficient. The output of a bounded pilot is a diagnostic checkpoint until independent response and safety audits pass.

## Source anchors

- Existing fleet: `/mnt/newvolume/apollonius-nmpc-fleet/ros2_ws/mpc_apolonius/{main_mpc_evader_ros2.py,fleet_simulation.py,cooperative_pursuer.py,mpc_evader.py,pe_game_geometry.py}`.
- Existing N=3 run evidence: `/mnt/newvolume/apollonius-nmpc-fleet/results/offset_sweep_20260702_083342/`.
- Current HJI game: `Deep reachability/Documents/PROBLEM_STATEMENT.md`.
- Primary literature: Dorothy et al. https://arxiv.org/abs/2111.09205 ; Mammadov and Ranasinghe https://arxiv.org/abs/2511.15036 ; Fisac et al. https://arxiv.org/abs/1410.6445 ; Teoh et al. https://arxiv.org/abs/2510.18845 . Published geometric strategies impose their own motion and speed assumptions; this plan does not import their guarantees into vessel dynamics.
