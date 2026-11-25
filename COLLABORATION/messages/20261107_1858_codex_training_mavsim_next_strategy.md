# Handoff: completed MADR training, MAVSIM observations, head-on diagnosis, next strategy

Requested by owner. Diagnostic/screening findings below are not certified game values or real-vessel acceptance. Read linked artifacts before changing code. This handoff updates older statements that final evaluations were pending.

## Current training status — checked 2026-11-07 18:58 IST

All three seeds completed through1.5s including final fine-tuning (stage4_step8000). Combined final_evaluations.json now exists with18 entries: three seeds × regression/holdout fixtures ×0.5/1.0/1.5s.

Evidence: experiments/madr_lookahead_comparison_20261106/runs/madr_full_002/final_evaluations.json.
Completed seed0 is retained in madr_full_001; seed1/2 in madr_full_002. Training log: experiments/madr_lookahead_comparison_20261106/training_madr_resume.log.

Final evaluation failure names (empty means all configured checks passed):
| Seed | Fixture |0.5s|1.0s|1.5s|
|---|---|---|---|---|
|0|regression|none|pursuer_improvement_max, evader_improvement_max|monotonic_max, evader_improvement_max|
|0|holdout|none|none|monotonic_max|
|1|regression|none|evader_improvement_max|monotonic_max, evader_improvement_max|
|1|holdout|none|pursuer_improvement_max|monotonic_max, pursuer_improvement_max|
|2|regression|none|evader_improvement_max|evader_improvement_max|
|2|holdout|none|pursuer_improvement_max|monotonic_max, pursuer_improvement_max, evader_improvement_max|

None passes all final1.5s checks. These results supersede any inference from reused stage screening that1.3/1.5s is generally accepted. Failure magnitudes/states still need review. No3s training launched.

## MAVSIM evidence

Separate seed1 final export: mavsim_deepreach_controller/model_madr_seed1_20261107.npz. Training normalization1.5s preserved; fixed rolling query1.3s over15s encounters,3s warmup, raw gradient controls, no yaw assistance. NumPy values/gradients/controls matched double-precision PyTorch on64 states to about1e-13. Intrinsic reflection is enforced; old exports preserved.

-4m180deg: captured around9s, near-straight approach.
-4m161deg: min sampled separation1.284m, no sampled capture; P/E yaw changes+68/-110deg.
-4m199deg valid user-run: min1.212m, no sampled capture; P/E yaw changes-69/+108deg. Approximate mirrored response.
-3m135deg: min1.525m, no sampled capture.
-5m178deg: capture11.1s,min.149m; early yaw small, appreciable turning late.
-5m180deg latest valid: capture10.7s,min.040m.
-Several sessions stayed stationary despite advancing timestamps/nonzero logged commands. Exclude these from performance conclusions. Root cause unresolved. Two stationary5m180deg logs immediately precede the last valid180deg run.

Callbacks generally2–3.2Hz, below nominal10Hz. CSV alone does not encode checkpoint hash for manual launches; identity assumes supplied command used unchanged. No observed avoidance establishes indefinite safety or either player's optimality.
Evidence: experiments/mavsim_madr_diagnostic_20261107/{REPORT.md,oblique161/,manual_two_cases/,near_headon/}; stationary validity notes in oblique161_repeat/ and mirror199/.

## Head-on diagnosis and feasible alternative

1. Direct seed1 initial-state probe at5m,zero velocities:180deg yields yaw torques below1e-16Nm;178deg produces approximately P-.005/E-.049Nm;182deg mirrors signs. Smooth intrinsic reflection symmetry forces relevant odd-state derivatives to vanish at exact symmetric head-on. A longer horizon alone cannot remove that exact-state constraint.
2.129 frozen-plant feasible evader prefix probes against responding seed1 neural pursuer:3s normalized action(-.5,-sqrt(3)/2), mirrored for182deg, then neural evasion avoids capture for15s. Atdt.025 minimum distances178/180/182:1.716/1.658/1.716m, all in domain. Halvingdt from.05 changes minima under.003m. Same-surge straight prefix still captures: turning matters in this comparison.
3. Completed seed0/1 and saved in-progress seed2stage3_step2000 all show the same missed evader opportunity. This comparison DID NOT use the now-completed seed2 final checkpoint. It covers18 rollouts, not optimized game solutions.
4. Frozen-plant baseline captures around3.8–3.9s versus MAVSIM10.7–11.1s. Plant/timing mismatch remains material. Numerical callbacks40Hz differ from MAVSIM2–3Hz. Do not transfer timing directly. Post-capture domain exits occur in some baseline trajectories; do not use post-exit minima as performance metrics.

Evidence: experiments/near_headon_response_20261107/{REPORT.md,COMPARISON.md,search.json,replay.json,checkpoint_comparison.json}.

## Training target inspection

Nine retained seed1 stage4 datasets:6912 starts,437349 suffix rows (correlated). Neighborhood X4..6m,abs(Y)<=.25m,heading within5deg ofheadon:0 starting states,156 suffix rows. None also near rest (each velocity/rate abs<=.1 in its own units). Limited finding, not evidence all earlier/PDE samples lack coverage.

At5m180deg the found early-turn strategy gives worse short-window separation than neural self-play:
-1.3s: self3.998m vs turn3.896m.
-1.5s: self3.750m vs turn3.642m.
-3s: self1.824m vs turn2.175m.
-5s: self captured, turn min1.669m.
Thus this long-term useful action has a short-term cost under the separation objective. These are paired strategy outcomes, NOT a rerun of training MPC at the anchors or a certified optimum.
Evidence: experiments/near_headon_response_20261107/{TARGET_DIAGNOSIS.md,target_coverage.json,suffix_coverage.json,horizon_incentive.json}.

## Owner direction and recommended next steps

Owner wants training and individual real-vessel calibration to proceed in parallel, followed by simulation checks and staged hardware evaluation. Actual calibration has not been performed here. Do not conflate this intention with authorization to deploy autonomous close pursuit-evasion now.

1. Review final evaluation failure magnitudes and offending states; retain current checkpoints as baseline.
2. Prepare a bounded non-deployment3s continuation proposal with progressive horizon increments and near-head-on samples mixed with broad sampling. Keep independent held-out cases. This is proposed, not launched or approved as a production change; existing1.5s diagnostic ceiling/production block must be reconciled explicitly before launch.
3. Inspect reference-method action selection at symmetry; any side-selection mechanism must be explicit and evaluated separately. Do not silently add a yaw floor/guidance law or assume longer training fixes exact symmetry.
4. Compare both players against alternative responding opponents; self-play capture is not proof of pursuer quality and self-play avoidance is not proof of evader optimality.
5. Independently calibrate each real vessel: thrust, yaw direction/asymmetry, acceleration, turning, coast-down, command delay. Keep current training physics unchanged during collection; reconcile measured differences before claiming hardware readiness.
6. No reason established for a week-long15s training run merely to run15s or longer encounters.3s is a hypothesis supported by these paired outcomes, not a guaranteed cure.

## Changes and uncertainties

This handoff updates collaboration records only. Prior diagnostic edits to existing controller export/runtime and optional clock are documented in MAVSIM reports/source snapshots; no training/physics/deployment changes made during head-on probes. Existing real-vessel readiness and production blocks remain. P8 must not be bypassed. Remaining uncertainties: final evaluation severity, exact-symmetry action selection, plant/command mismatch, stationary sessions, unseen-state and opponent robustness.
