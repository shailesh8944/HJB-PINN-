# Decision log

## 2026-11-03 — Joint pretraining gate

**Decision:** production training is blocked until both plant validity and
costate identifiability pass.

**Evidence:**

- `experiments/full9d_dynamics_foundation_20261103/audit_result.json`
- `experiments/costate_sensitivity_20261102/`
- `experiments/step34_symmetry_full_retrain_20261101/`

**Reason:** a correct plant with an underdetermined costate can yield the wrong
policy, while an identifiable objective on the wrong plant will not transfer.

## 2026-11-03 — Separate symmetry gates

**Decision:** value/boundary reflection and raw-policy reflection must be
measured and accepted separately.

**Reason:** earlier retraining could pass geometric symmetry while yaw-control
reflection remained wrong over much of the control range.

## 2026-11-03 — Coriolis convention: NONE (project owner decision)

**Decision:** the frozen plant carries **no separate `C(nu)nu` term**. Adding
one would double-count.

**Evidence:**

- `Deep reachability/Documents/PROBLEM_STATEMENT.md:31-41` — "theta_anneal was
  identified as the total velocity-dependent reaction, so a separate `C(nu)*nu`
  term would double-count the vr/ur/uv coupling already present in `D(nu)*nu`";
  the Coriolis-enabled model was course-unstable (61 deg/s spiral hysteresis,
  surge collapse, runaway zig-zag) and the disabled model was not
  (`output/coriolis_comparison`).
- Structural corroboration: the theta_anneal basis already contains `Dx_vr`,
  `Dy_ur`, `Dn_uv`, `Dx_uvr`, `Dy_v2r` and similar products — exactly the
  couplings a Coriolis matrix supplies.
- `Deep reachability/Documents/MANEUVER_AUDIT.md` — the Coriolis-enabled
  production model has a locally unstable equilibrium at `-0.205940 N.m`
  (eigenvalues `0.070445 +/- 0.517277i`, positive real part).

**Supersedes:** `config/vessel_config.yaml:79-80`, which states
`include_coriolis: true` with "the identified polynomial is D(v)v only". That
line is now marked **wrong** for the theta_anneal coefficient set.

**Implementations that must be corrected to match:**

- `Deep reachability/hydrodynamics.py:56-58` — carries stray rigid-body
  Coriolis (`+m*v*r`, `-m*u*r`), matching neither document.
- `src/dynamics.py:28-30` — effective-mass general-form Coriolis.
- `sookshma_multi.mavsim` — `coriolis_flag: true`, and both parity-breaking
  regressors live.

**Residual uncertainty:** the theta_anneal fitting code and dataset are not in
the repository, so this rests on a documentary assertion plus manoeuvring
evidence, not on the identification record. P2 is documented, not closed.

**Frozen-plant candidate:** theta_anneal damping, `Dy_u_absv = Dn_u_absr = 0`,
`M23 = M32 = 0.7620`, no Coriolis.

## 2026-11-03 — MAVSIM mass corrected to 20.0 kg

**Decision:** `sookshma_multi.mavsim` `inertia.mass` set to **20.0 kg**, matching
the identified model (`Deep reachability/config.py` `MASS = 20.0`). Was 20.75.
Fixed by the project owner in the MAVSIM session; the local master was out of
sync and has been aligned, and all 21 files in `mavsim_configs/` regenerated.
Backup: `sookshma_multi.mavsim.PRE_MASS20_20261103`.

**Still open on the MAVSIM plant:** `inertia.added_mass_matrix` is `null`, so
MAVSIM derives its own added mass from geometry rather than from the identified
`M` (`M11=21.72, M22=29.214, M33=2.8632, M23=M32=0.7620`). Our reciprocity fix
does not reach it. `buoyancy_mass` also still differs between the two agents
(20.7758 vs 20.75). Both must be settled before the P7 MAVSIM derivative probe
can pass.

## 2026-11-03 — Experiment sequencing

**Decision:** desk/simulation gates precede pilot training. Full actuator and
real-vessel identification gates deployment training and water trials. Any
earlier pilot must be explicitly non-deployment and cannot support a validated
boundary claim.


## 2026-11-06 — Readiness audit blocks the prepared fresh launcher

Source hashes and CUDA/teacher availability are necessary but insufficient. Do not use the prepared launcher for production until the reproducible readiness defects and missing both-player/rung acceptance are resolved. Preserve completed artifacts and the frozen source snapshot; implement changes in a versioned successor. This operationalizes the owner's request to prevent known failures before training. Evidence: `experiments/pretraining_readiness_audit_20261106/REPORT.md`, `experiments/pretraining_readiness_audit_20261106/fresh_source_checks.json`. Local best-response search gaps must not be called certified upper bounds without bounded search error and matching strategy class.

## 2026-11-06 — Owner authorizes a bounded MADR-style diagnostic

Proceed with a versioned successor at `experiments/madr_pilot_20261106/`, comparing PDE-only and adversarial MPC supervision across three seeds. This is explicitly non-deployment: production gates are unchanged. Frozen dynamics and the actuator ellipse are preserved. Approximate neural-opponent rollout targets are allowed for this separately documented pilot; they are not independently verified teachers and do not satisfy the prepared production teacher gate. At each horizon 0.5, 1.0, 1.5 s, both-player held-out screening must pass; failed stages are held only to a fixed update budget, then stopped. No extension beyond 1.5 s is authorized by this diagnostic configuration.

The independent restricted strategy probe now includes low/centre/full straight thrust as well as yaw. At 4 m exact head-on over 0.5–1.5 s, minimum straight evader thrust is competitive with every tested turning strategy. This is a finite open-loop finding, not a solution of the feedback game; do not require nonzero yaw or attribute lower closing speed to turning without a thrust-matched comparison. Evidence: pilot `verification/anchor_audit.json`.

## Owner-authorized horizon hypothesis test
For T7 only, advance diagnostic training at fixed budgets despite finite-response screening failures to test whether extended horizons improve policies. Advancement is not acceptance; previous trained terminal models can contain known errors. Numerical/data failures still halt. Production and deployment remain blocked. Fixed weight and architecture, three matched seeds, .2 vs .5 s lookahead through1.5 s.

Owner authorizes direct in-place training-code update and checkpoint continuation; supersedes proposed official benchmark reproduction and lookahead ablation. Preserved run snapshots serve as previous versions. Diagnostic1.5s ceiling and production block remain.

Owner-authorized MAVSIM diagnostics use a separately named MADR export, retain intrinsic reflection and training normalization. Explicit rolling query1.3s over15s is not15s value-function validation. First head-on run captured at9s; initial positive1.3s value must not be interpreted as15s safety. Preserve raw policy; test offset mirror pair before adding any symmetry-breaking guidance. Evidence experiments/mavsim_madr_diagnostic_20261107/REPORT.md.

## 2026-11-07 — Consolidated diagnostic conclusions and proposed continuation
Preserve completed1.5s runs; final evaluations contain unresolved failures. Head-on capture is avoidable against tested neural pursuers using a feasible early-turn evader strategy in frozen dynamics; this is not optimal-pursuer or real-vessel escape certification. Smooth reflection symmetry, sparse inspected near-rest/head-on data and a measured short-versus-long objective tradeoff are distinct issues. Longer horizon alone cannot remove exact symmetry. Proposed next bounded candidate is3s after final-failure review, with targeted and broad sampling plus independent regressions; not a launched/accepted production change. Owner intends separate real-vessel calibration alongside training, with dynamics reconciliation before autonomous encounters. Do not silently modify physics or add steering assistance. Evidence and authorization boundaries: messages/20261107_1858_codex_training_mavsim_next_strategy.md.
2026-11-08 owner says move ahead after proposed bounded3s experiment: authorize non-deployment successor through3s, superseding1.5s ceiling for this experiment only. Preserve frozen dynamics, completed runs and all validation failures; no hardware deployment or acceptance inferred.

## 2026-11-09 — Proposed three-vessel architecture, planning only

**Proposal:** Represent two cooperative pursuers and one evader in a 15D joint relative state. Capture by either pursuer is the target, while pursuer-pursuer collision is an unsafe state. Evaluate a three-vessel baseline using two existing 9D pairwise controllers, one evader action, and a joint safety supervisor before considering a 15D constrained reach-avoid/MADR pilot. The pairwise baseline is a heuristic, not a solution to the joint game. Use the same frozen dynamics initially, then update vessel-specific parameters from calibration.

**Evidence:** `experiments/two_pursuer_plan_20261109/PLAN.md`; current 9D implementation in `experiments/madr_3s_20261108/source/`; current two-vessel interface in `mavsim_deepreach_controller/deepreach_controller.py`.

**Status:** Design proposal only, pending implementation request. Existing production training and hardware deployment gates remain in force.

## 2026-11-15 — Three pursuers and one evader: geometric data proposal

**Proposal, not an approved training result:** Extend the team game to three pursuers and one evader only after a three-vessel baseline. With the existing six-state vessel model, removing common planar position and heading leaves a 21D relative state plus time. The target is capture by any pursuer; all three pursuer-pursuer collision pairs are unsafe. Generate joint, safety-constrained pursuer actions against one evader action. Treat Apollonius geometry as a simple-motion benchmark, feature, sampler, or warm start, not as exact value/control labels for the inertial finite-horizon vessel HJI game. An evader MPC dataset against a fixed pursuer policy gives best responses to that policy, not a minimax guarantee. Validate both players by held-out response searches and matched baselines before any claim of cooperation or safety.

**Evidence:** Existing vessel game in `Deep reachability/Documents/PROBLEM_STATEMENT.md`; two-pursuer architecture in `experiments/two_pursuer_plan_20261109/PLAN.md`; saved MPC-label limitations in `experiments/mpc_dataset_visualization_20261113/REPORT.md`; literature and detailed handoff in `COLLABORATION/messages/20261115_1148_codex_three_pursuer_apollonius_assessment.md`.

**Status:** Design diagnostic only. No training, validation, controller, or physics code changed. Production DeepReach training remains blocked by P8.

## 2026-11-15 — Correction after locating the prior three-pursuer fleet

**Confirmed repository finding:** The separate `/mnt/newvolume/apollonius-nmpc-fleet/ros2_ws/mpc_apolonius/` tree already implements and has run three pursuers against one NMPC evader. Its default pursuer policy is an Apollonius-inspired surround/hunt/maintenance velocity law with heuristic inter-pursuer repulsion; the evader solves a rudder-only MMG-based NMPC problem against constant-velocity pursuer forecasts. Existing runs are valuable behavior data and a baseline. They are not direct HJI value/control labels for the frozen Fossen thruster game in this project. The prior handoff's statement that the implementation was not located applies only to the HJB-PINN1 tree and is superseded for the wider workspace.

**Evidence and limitations:** `COLLABORATION/messages/20261115_1156_codex_existing_three_pursuer_fleet_review.md`. In one retained N=3, 15-trial goal-seeking sweep, 6 ended in capture and 9 reached the goal; the recorded analytical capture/escape prediction agreed with 8/15 outcomes. The sweep is diagnostic for those scenarios, not an independent solution of the game. All logged point-center P-P clearances in those 15 trials exceeded 3.3 m, but that is neither swept-hull clearance nor a general safety certificate.

**Status:** Read-only review of external fleet code and saved runs; no training or controller changes.

## 2026-11-21 — Do not claim the current 3 s checkpoint learned a validated capture boundary

**Decision:** Treat the completed 3 s MPC-guided checkpoint as a diagnostic
controller with partial demonstrated behavior. Do not use its sign as a
validated inevitable-capture/guaranteed-escape boundary, and do not proceed to
real-vessel autonomous pursuit-evasion deployment from this checkpoint.

**Evidence:** Valid single MAVSIM trials show useful mirrored turning response
at 5 m / 178--182 and 161--199 degree geometries, but exact 180 degrees has
zero raw yaw and captures. Frozen-dynamics branch diagnostics show feasible
left and right evader turn prefixes avoid capture against the saved responding
neural pursuer, demonstrating a missed action opportunity. All final 3 s
screening evaluations are failed. See
`experiments/mavsim_madr_3s_diagnostic_20261108/REPORT.md`,
`experiments/exact_headon_branch_20261109/REPORT.md`, and
`experiments/madr_3s_20261108/runs/diagnostic_001/final_evaluations.json`.

**Technical interpretation:** The reflection-averaged smooth value function
has zero odd costates at the exact port/starboard symmetry fixed point. The
raw closed-form value-gradient controller therefore cannot choose either of
the equally valuable nonzero yaw branches.

**Required next evidence:** A versioned discrete branch-selection or policy
head diagnostic must retain the raw policy as baseline, be tested against
stronger pursuer responses, and then be evaluated with repeated matched
simulator and calibrated wave-basin trials. Longer horizon alone is not an
accepted remedy.

## 2026-11-15 — Speed-independent geometric interface for the 3P1E plan

**Proposal:** Use pairwise arrival-time difference `g_i(x)=||x-p_i||/v_Pi-||x-p_E||/v_E` as the idealized geometric interface. Its zero set is a circle for unequal positive speeds and a perpendicular bisector for equal speeds; classify the evader-favored side with the sign of `g_i`, since circle interior/exterior changes when the speed ordering flips. Do not clip faster-pursuer or equal-speed cases into the existing evader-faster formulas. This geometry conditions sampling and baselines, while joint, safety-constrained adversarial rollouts provide approximate targets for the full HJI game.

**Evidence:** `/mnt/newvolume/apollonius-nmpc-fleet/ros2_ws/mpc_apolonius/pe_game_geometry.py` and `fleet_simulation.py` currently clamp speed ratios below one; full proposed protocol in `experiments/three_pursuer_plan_20261115/PLAN.md`. Primary faster-pursuer Apollonius work: https://arxiv.org/abs/2111.09205 .

**Status:** Design only. No new data, training, validation, physics or deployment changes. Production P8 block remains.

## 2026-11-21 — SB1: head-on tie handled by a labelled hybrid layer; judge evaders vs strong pursuers

**Decision (Claude, owner-requested fix):** the exact reflection-fixed-point zero-yaw tie is handled outside the value network by the SB1 symmetry branch commit layer, disabled by default and logged per decision. It is never raw-HJI evidence or a training label. Evader "escape" claims must be checked against a receding-MPC and a multi-seed best-response pursuer, not only the neural pursuer: in SB1 the neural pursuer missed captures that both stronger pursuers found.

**Evidence:** `experiments/symmetry_branch_commit_20261121/REPORT.md`, `results.json`, `followup_p3.json`.

## 2026-12-08 — DR1 radii for the 2P1E game

**Decision (owner):** capture radius R_c = 1.0 m and pursuer–pursuer clearance R_PP = 1.5 m, centre to centre, for simulation only (boat length 1.0 m). Swept-hull checks remain a later step.

**Evidence:** `experiments/three_vessel_derivation_20261207/DERIVATION.md` §3, §11.

**Status:** Design only. No training. Production P8 block remains.

## 2026-12-08 — Target game for 3 pursuers + 1 evader: encirclement escape (owner)

**Decision (owner):** the evader starts at the centre of an equilateral triangle whose corners are the three pursuers.
- Escape means leaving the triangle formed by the pursuers' **current** positions (moving triangle), before capture.
- If the horizon ends with the evader still inside, uncaught and the pursuers clear, the **pursuers win** (containment).
- All four boats are identical (frozen plant).
- Starting scenarios sweep the triangle side over roughly 3–8 m.
- Capture R_c = 1.0 m and pursuer clearance R_PP = 1.5 m are unchanged; a pursuer collision is still a team loss.

**Consequence:** escape enters the avoid function g = max(g_PP, g_esc), and the terminal condition becomes V(·,0) = g.
Derivation and checks: `experiments/encirclement_game_20261208/` (task DR3).

**Status:** Design only. No training.

## 2026-12-12 — LG1 O1 resolved: 0.1 s block knots accepted for the 21D label search (owner)

**Decision (owner, 2026-12-12: "Accept 0.1 s knots"):**

- The 21D generator uses block knots of b = 5 steps (0.1 s) for both the team and the evader search.
- This is despite the pre-registered G5 check failing. G5 compares knots with per-step search: the median was
  0.043 m (limit ≤ 0.05) and the p95 was 0.177 m (limit ≤ 0.15).

**Evidence:**

- The knot labels were the better ones at 72/96 start-sides (higher y^E, lower y^P).
- 40 search iterations left the p95 unchanged.
- So the disagreement is mainly the 300-number per-step search under-optimising, not the knots losing plans.
- Source: `experiments/lg1_generator_20261212/RESULTS.md`.

**Recorded as an owner override of a failed check.** G5's verdict stays FAIL in the record and is not re-scored.

**Status:** generator only. No training. P8 and the exploitability gate are unchanged.

## 2026-12-12 — 21D label starts: containment-targeted share added (owner)

**Decision (owner, 2026-12-12: "yes add the evader inside triangle starts to sampler"):**

- 21D label starts are 70% "T" (E inside the triangle, pursuers clear, not captured) and 30% unchanged SD1.
- Reason: 82% of SD1 starts were already decided at t = 0.
- SD1 is not modified. The mix lives in `experiments/lg1_generator_20261212/sampler_contained.py`.

**Checks:** C1–C6 pass. In the mix, 24.5% of starts are decided at t = 0. In the rung-0 trial, 17/64 starts were
decided at t = 0, against 52/64 with SD1 alone.

**Notes:** the 70/30 split is a default chosen by Claude, not by the owner. No training.
