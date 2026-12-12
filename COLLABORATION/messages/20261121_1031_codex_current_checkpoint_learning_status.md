# Current 3 s MPC-guided checkpoint: learning-status handoff

## Claim

The completed `madr_3s_20261108` seed-1 checkpoint has learned useful,
reflection-consistent feedback behavior for several non-symmetric encounter
geometries. It has not learned the two-vessel differential game correctly
enough to support a capture-boundary, safety, production, or hardware-deployment
claim.

## Evidence

- In valid 15 s MAVSIM diagnostics using rolling 3 s queries, the 5 m / 178
  degree and 182 degree mirror cases had no sampled capture and minima of
  1.434213 m and 1.436858 m, respectively. Their initial yaw moments were
  exactly sign mirrored. The 5 m / 161 degree and 199 degree cases also had
  no sampled capture, with minima 1.730470 m and 1.709845 m. These are one
  moving rollout per geometry, not statistical evidence.
- At the exact 5 m / 180 degree symmetry state, the same controller produced
  essentially zero initial yaw for both vessels and sampled capture at 10.3 s
  in MAVSIM. In frozen training dynamics, neural self-play captured at 4.825 s.
- The exact-head-on diagnostic found that either feasible signed two-second
  evader turn prefix avoided capture against the responding neural pursuer for
  15 s, while the unmodified neural evader did not. At exact symmetry the two
  signed branches have equal outcome under the reflected model.
- All 15 final retained numerical/response evaluations of the completed 3 s
  diagnostic were recorded as failed. The checkpoint is explicitly
  non-deployment.

## Interpretation

The positive result is local: the learned gradient creates sensible, mirrored
turning feedback when the state supplies a nonzero left/right cue. The failed
exact-180-degree case is structural for the current raw controller. The value
network is explicitly averaged over port/starboard reflections; at that fixed
point, the relevant odd value gradients vanish. The closed-form gradient policy
therefore returns zero yaw despite two equally good, nonzero turning branches.

This is not evidence that a longer training horizon alone will solve the issue:
the feasible turn prefix already improves the minimum separation over the
network's initial 3 s evaluation window. It is also not a proof that either
prefix defeats an optimal pursuer; it only defeats the saved neural pursuer in
the frozen dynamics.

## Consequence

Describe the checkpoint as a diagnostic controller with partial learned
behavior. Do not describe `V_theta <= 0` as a validated inevitable-capture
boundary or `V_theta > 0` as an escape guarantee. Before real-vessel
pursuit-evasion deployment, a separately versioned branch-selection controller
or policy head must be tested against stronger pursuer responses, then against
calibrated vessel dynamics and repeated matched wave-basin trials.

## Evidence paths

- `experiments/mavsim_madr_3s_diagnostic_20261108/REPORT.md`
- `experiments/mavsim_madr_3s_diagnostic_20261108/WHY_MIRRORS_MATCH.md`
- `experiments/exact_headon_branch_20261109/REPORT.md`
- `experiments/madr_3s_20261108/runs/diagnostic_001/madr_full_seed1/result.json`
- `experiments/madr_3s_20261108/runs/diagnostic_001/final_evaluations.json`

## Files changed

- `COLLABORATION/STATUS.md`
- `COLLABORATION/DECISIONS.md`
- `COLLABORATION/TASKS.md`
- this handoff

## Recommended next action

Specify and evaluate a versioned exact-symmetry branch-selection diagnostic;
retain the raw controller as the baseline and use repeated, matched geometries.
