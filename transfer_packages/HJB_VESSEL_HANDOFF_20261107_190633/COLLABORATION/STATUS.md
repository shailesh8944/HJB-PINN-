# Current status

## 2026-11-05 addendum: plain baseline closed as failed diagnostic

The 15-second plain DeepReach run completed all 60000 updates but failed. Its
best screening MAE was 1.4099 m and its 5 m heading span was 0.1707 m versus a
4.127 m restricted-strategy estimate. The final uniform residual passed, but
head-on/oblique residual, obstacle, monotonicity, and collision-disk false-safe
gates failed. The reference table is not ground truth; it is explicitly based
on restricted pure-pursuit/fixed-angle strategies. Full audit:
`experiments/frozen_plant_baseline15_20261104/AUDIT.md`.

Do not repeat the unchanged plain-residual recipe at a longer horizon.

Updated 2026-11-04 by Claude. Work continues in ChatGPT/Codex.
Full detail: `messages/20261104_0030_claude_handover_restart_from_baseline.md`

## No accepted checkpoint

The value function in every run so far is approximately the terminal cost.

| V at 5 m, T=10 | costate run | nonneg run | truth (simulated) |
|---|---:|---:|---:|
| h=0 tail chase | +4.002 | +4.000 | +4.000 exact |
| h=180 head-on | +3.639 | +3.537 | **about -0.09** |
| heading span | 0.363 m | 0.463 m | **about 4.1 m** |

Head-on is false-safe by ~3.5 m. Yesterday's yaw results (SNR 0.39 -> 1.91,
chattering 53 -> 7) are real but are properties of the gradient of a
nearly-trivial value function.

## Tracking metric: turn-direction test, currently 78.6%

`experiments/full9d_dynamics_foundation_20261103/turn_direction_test.py` -
pursuer commits +/- max yaw, evader best-responds, pursuer prefers the smaller
minimum separation; compare with the commanded sign. Chance = 50%.

**costate seed 0: 22/28 = 78.6%.** All 6 failures are at bearing 0 with mean
commanded magnitude 0.159 N.m against a 2.650 limit - the policy is weak and
wrong-signed near the symmetry set, which is where V is flattest.

Use this, NOT "toward-LOS", which read 95.8% on the same checkpoint and
flattered it by 17 points. B1 and every B3 ablation are scored against 78.6%.

## Formulation VERIFIED correct

Our VI matches DeepReach exactly: `min{D_t V + H, l - V} = 0`, `V(x,T) = l(x)`,
same curriculum, correct Hamiltonian min/max ordering. We enforce the terminal
condition exactly rather than by penalty, which is strictly stronger.
**The formulation is not the bug. Do not re-litigate it.**

## Root cause of two lost days

No reference solution. Everything was judged against structural properties
(symmetry, residual, monotonicity, terminal) and never against a known value.

## The analytic tail-chase term is harmful - drop it

At h=0 the correct answer is also the degenerate answer, so it rewards
`V == ell` everywhere. The network reached span 2.668 at step 20k and was then
dragged back to 0.418 by step 30k as the tail-chase error closed to 0.001.
`frozen_plant_nonneg_20261103/run/seed0_exact_boundary/joint_20000.pt` is the
best value function produced so far.

## Solid, do not redo

Frozen plant (hash a868286c...c12c02, three implementations agree to 1.066e-14);
Coriolis double-count resolved; full 34-coefficient parity audit; propeller
mechanism identified; physics_source.py; snr_log.py.

## Next

1. Baseline plain DeepReach on the frozen plant - nothing is attributable without it.
2. Build reference values via exploitability_audit.py at 15-20 states.
3. Ablate each addition against 1 and 2.
4. Merz 3D validation - still unused, and the only place correctness can be proven.

## Rules going forward

- Ground truth before conclusions: no value claim without an error in metres.
- One change at a time against a baseline.

## 2026-11-05 addendum: pretraining with equivariance + nonneg + targeted sampling

Supervised pretraining alone now reaches screening MAE 0.330 m and 5 m heading
span 4.462 (restricted-strategy estimate 4.127) at 20000 updates, against
0.468 / 2.612 for the pretrain without those three additions. Both value gates
clear BEFORE the PDE term switches on, so the open question is now whether the
curriculum destroys it, not whether the network can represent it.

Gradient-norm-balanced value weighting is NOT the fix: lambda settled at ~1.06
and the solution still collapsed (0.468 -> 1.568 m by step 10000). The VI
residual is degenerate at achievable accuracy - satisfied to 0.017 by a
function wrong by 1.4 m - so the labels must lead by about a decade.

Neither result is a certificate. B2 (bounded exploitability) and B4 (Merz 3D,
still unused) remain the only paths to correctness.

See `messages/20261105_1130_claude_ladder_gpu_runs_and_weight_warning.md`.

## 2026-11-05 result: 6-network value ensemble passes all three gates

err 0.253 m, span 4.396, turn direction 91.5% CI [88.6, 93.7] on a grid used
for no selection decision. Baseline this morning: 78.6% on a V = ell function.

TWO THINGS EVERY FUTURE RUN MUST HONOUR:

1. Seed variance is 16 points. No single-seed comparison in this project is
   reliable. The ensemble passes; single seeds (mean 80.6%) do not.
2. The value metrics are BLIND to the policy - one seed had better value error
   and a 16-point worse policy. Score the gradient with --yaw-oracle.

Not certified: all instruments share the restricted-strategy teacher family.
Bounded exploitability (B2/B4b) is still what certifies a checkpoint.

See `messages/20261105_1800_claude_ensemble_passes_gates.md`.

## 2026-11-05 full session handover

See `messages/20261105_1930_claude_full_session_handover.md` - supersedes the
2026-11-04 restart handover. Headline: a 6-network VALUE ENSEMBLE passes all
three gates (err 0.253 m, span 4.396, turn 91.5% CI [88.6, 93.7]) on a grid used
for no selection decision, and MAVSIM head-on closed-loop value error is now
-0.016 m (was false-safe by ~3.5 m).

Two rules for all future runs: (1) seed variance is 16 points, so no
single-seed comparison is reliable and only the ensemble passes; (2) the value
metrics are BLIND to the policy - score the gradient with --yaw-oracle.

Top open item: the MAVSIM loop runs at ~1 Hz although --rate 10 is passed, so
every MAVSIM conclusion to date is rate-limited. Not compute (2.36 ms/call).

## 2026-11-05 evening: MAVSIM rate root-caused; head-on NOT solved

RETRACTION: "head-on now works" (after run 8LRN0H) is not supported. A second
run of the SAME geometry gave the opposite engagement - cumulative pursuer yaw
+4.93 vs -0.24 N.m, toward-LOS 0.75 vs 0.42. This is the bearing-0 symmetry-set
weakness in closed loop. Treat closed-loop runs like seeds: one sample is not a
result. The VALUE function is sound in both runs; the commanded BRANCH is not.

Control rate root-caused: the framework loop is timer-driven with no sleep on
the success path, so cycle time = blocking HTTPS dispatch. Proof: while
control_loop was raising, dispatch was skipped and the loop ran at ~8-10 Hz.
Pooled requests.Session added -> 1.00 to 1.42 Hz. Remaining cost is WAN
round-trip; client side is exhausted. Next step: run the backend LOCALLY.

A NameError in control_loop burned three session codes because base_controller
CATCHES control-loop exceptions - a broken controller looks exactly like a dead
session. preflight_check.py now guards run_scenario.sh (exit 3).

See `messages/20261105_2130_claude_mavsim_rate_and_headon_instability.md`.


## 2026-11-06: fresh production launch is not ready after code audit

The new readiness audit supersedes claims that the prepared launcher is ready once CUDA and teacher files exist. It reproduces a pretraining checkpoint crash without `--reference`, identifies a learning-rate flag not reset per seed, absent enabled value/policy selection, pursuer-only policy scoring, ungated rung advancement and teacher validation accepting empty data/NaN metrics. Six retained MAVSIM ensemble replays match raw commands within 3.2e-8 N m; exact symmetric head-on still returns zero yaw by architecture. Production remains blocked. Old P8 DONE text refers to historical training, not permission for a fresh run. Full evidence and remediation sequence: `experiments/pretraining_readiness_audit_20261106/REPORT.md`.


## 2026-11-06: literature alignment clarification

The owner requests minimal deviation from published DeepReach/ExactBC. Primary-paper review confirms neither requires independently solved interior teacher labels: terminal-boundary/correction pretraining differs from our proposed supervised 15 s pretraining. The prepared hybrid experiment remains blocked under its own gates. A literature-faithful alternative would be a distinct documented method/pilot, not a bypass. See `messages/20261106_1324_codex_literature_training_correction.md`.

## 2026-11-06 — Authorized short-horizon pilot underway

`experiments/madr_pilot_20261106/` implements a versioned PDE/MADR comparison with full model persistence, finite/domain/time target validation, per-run optimizer state and mandatory both-player stage acceptance. CUDA is available in its isolated runtime. Physics hashes match the old snapshot; independent global/relative rollouts agree within 1.4e-10, and checkpoint value/gradient/control round trips are exact. Initial implementation run stopped on an unwrapped 181-degree evaluation input; the fixed complete evaluation path now passes preflight. The corrected run is `runs/comparison_002`, starting at 0.5 s with three paired seeds. Production remains blocked.

## 2026-11-06 — Section III both-player implementation launched

The owner approved the fuller MPC dataset/curriculum adaptation. `experiments/madr_section3_20261106/` now implements per-step policy-initialized Gaussian search, intermediate trajectory labels, continuous times and gated .2 s terminal-value bootstrapping for both players. All preflight tests passed and `runs/section3_001` started, with internal stages .2/.4/.5 and three seeds. Fixed data weight retained; optional gradient balancing/fine tuning disabled pending separate ablation. Production remains blocked. The preceding hold05 experiment is complete: MPC seeds0/2 passed reused validation, seed1 failed; seed0 failed fresh-state screening. No accepted production checkpoint.

## Section III fresh-state outcome
All three seeds passed reused screening through .5 s. New64-state screening: seed0 pass, seed1 evader-improvement fail (.14406m), seed2 pursuer-improvement fail (.10075m); zero margin-defined false-safe cases. Fine-step response search exposes surge-selection errors. Horizon extension held. Evidence: experiments/madr_section3_20261106/FRESH_SCREENING.md.

## Owner-authorized lookahead experiment running
T7 paired lookahead comparison launched after all inherited and new comparison tests passed. Six continuations use matched per-seed weights and Adam state; explicit plant lookahead .2 vs .5 s; fixed2000 updates per stage at .7,.9,1.1,1.3,1.5. Diagnostic screening failures are recorded and do not imply acceptance or halt this horizon hypothesis test. Numerical/data invalidity still halts. Final regression and newly frozen holdout evaluations are automatic after all training. Production remains blocked. Evidence and limitations: experiments/madr_lookahead_comparison_20261106/README.md. Log: experiments/madr_lookahead_comparison_20261106/training.log. Source/checkpoint integrity and test outputs retained. Next: inspect outcomes and both-player policy errors before any further extension.

## T7 stopped on target validation
The first arm (lookahead .2, seed0) stopped at stage .7 s, dataset refresh1500, after1499 optimizer updates. No stage evaluation or full comparison result was produced. The .5 s arm and remaining seeds did not run. Log ends in validate_rows: ValueError invalid payoff range. Failed run preserved unchanged.

Independent range probe of the frozen initial terminal network: 1 of81920 sampled states/times predicted below the mathematical -1 payoff floor. Minimum observed -1.00084972 at remainingtime .0913343, distance margin-.98793429. Evidence terminal_range_probe.json. This demonstrates terminal-model range violation but does not replay or identify the exact failed target. No numerical explosion has been demonstrated.

The payoff is min(distance-1), so exact values cannot be below-1. Existing model architecture enforces the upper obstacle bound but not this lower bound. Screening floor tolerance .01 is looser than dataset tolerance .00002; passing screening does not ensure bootstrap eligibility. This needs explicit treatment before rerun. Do not simply relax the target check or call the experiment a policy failure. Next: exact refresh replay with captured RNG/invalid-row evidence, then a documented payoff-bound treatment in a versioned successor, tested for both arms. No restart made during this status inspection.

Owner steered next work to careful MADR two-player paper/code review. Official robust_DeepReach_MPC cloned and pinned78ba2725b9513d99205dfbede6d5f0a45e22482e. Review identifies fixed loss weighting, terminal snapshot/stage schedule, disabled fine-tuning, custom model constraints and label checks as departures; released-code opponent query-time behavior and example parameters require reconciliation with paper. Evidence experiments/madr_official_review_20261106/REVIEW.md. No training started. Prioritize official two-player benchmark configuration over single-player reproduction or bespoke lookahead fixes.

## Direct MADR vessel continuation
Owner requested direct edits to existing vessel code and immediate continuation, superseding benchmark reproduction. T8 implementation/preflight DONE, training RUNNING at runs/madr_full_001. Existing dynamics unchanged. Final MPC targets now from full physical trajectories after short warm refinement; mean-absolute gradient balancing, curriculum mask, uniform suffix-row weighting and policy-based final fine tuning enabled. Three saved .5s seed networks/optimizers continue through1.5s,32000 added steps/seed. Config/physics/architecture differences are explicit in MADR_UPDATE.md; not an exact reproduction. Pre-edit source/config retained before_madr_edit; failed comparison and log preserved. New log training_madr.log. Physical payoff lower-bound regression passed even with forced invalid neural warm cost. Source/config integrity preflight passed. Saved RNG before each refresh enables exact replay. No production or MAVSIM launch.

T9 replay mismatch reproduced and corrected: batch16 vs1600 payoff delta7.176399e-5m. Strict replay retained, regression suite and saved-failure-state test pass. madr_full_002 continuation launched; reuse completed seed0, resume seed1 stage3 afterupdate2000, then seed2. See experiments/madr_lookahead_comparison_20261106/REPLAY_FIX.md.

H1 horizon investigation complete. Existing frozen-plant maneuver sweep: best constant-control45deg times1.53/1.75/2.45s at initialsurge0/.4/.8;90deg2.99/4.12/5.48s. Historical restricted240-state sweep has0 capture-sign discrepancies between3 and15s but material margin differences. New648 exploratory15s rollouts compare3 short query horizons, rolling/countdown and cross-play; zero domain exits, dt.04/.02 capture classifications agree. No optimal horizon proven. Recommend3s as next bounded candidate and5s conditional;15s not justified solely by encounter duration. No training/deployment changes. Report experiments/horizon_selection_20261107/REPORT.md. Paper correction:500s experiments were3s-trained Dubins, not1s drone; arena/follow-policy differences matter.

2026-11-07 MAVSIM diagnostic completed: saved MADR seed1 final, 4m exact head-on, rolling1.3s query over15s encounter. Capture sampled9.0s; min separation0.00367m at10.5s,0 domain exits,3.20Hz callbacks. Both initially near-straight. No assistance. Export/gradient/control parity passed; report experiments/mavsim_madr_diagnostic_20261107/REPORT.md. Not acceptance; symmetry, horizon and simulator mismatch remain unresolved. Need repeat and mirrored-offset cases.

Second MADR MAVSIM diagnostic: actual geometry4m,Y0,relative heading161deg (not lateral offset). Same seed1 rolling1.3s/15s. No sampled capture,min1.283913m; both turn (P+67.96deg,E-110.17deg),0 domain exits,3.07Hz. Evidence experiments/mavsim_madr_diagnostic_20261107/oblique161/REPORT.md. Next mirror199deg. No general optimality conclusion.

Subsequent repeat161deg and mirror199deg sessions are INCONCLUSIVE: timestamps advance and nonzero RPM logged but vessels remain stationary4m apart. Do not count as evasion success. Artifacts in experiments/mavsim_madr_diagnostic_20261107/{oblique161_repeat,mirror199}/; see VALIDITY.md. Both vessel handshakes succeeded. Controllers stopped. Investigate actuation/command application before more performance runs.

Two user-launched MAVSIM cases checked: moving4m199deg min1.212296m and3m135deg min1.525017m, no sampled capture, zero domain exits, constant1.3s query, no assistance flags.199deg turning approximately mirrors prior161deg: P-69.23/E+108.11 vsP+67.96/E-110.17deg. Earlier stationary-session cause unresolved; exactheadon capture still outstanding. Evidence experiments/mavsim_madr_diagnostic_20261107/manual_two_cases/REPORT.md.

Near-headon logs checked: valid178deg5m captures11.1s,min.148852m; latest180deg5m captures10.7s,min.039941m. Two preceding180deg sessions stationary/excluded. Saved-model initial-state probe reproduces zero yaw at180deg (<1e-16Nm), small torques178deg and mirrored182deg. Intrinsic smooth reflection symmetry forces odd costates zero at symmetric headon; short horizon is possible additional contributor, not proven cause. Evidence experiments/mavsim_madr_diagnostic_20261107/near_headon/REPORT.md.

NH1 complete: frozen-plant alternative evader prefix3s normalized(-.5,+/-sqrt(3)/2), then neural evader, avoids responding seed1 neural pursuer15s at5m178/180/182deg. dt.025 min distances1.71553/1.65843/1.71553m, no domain exits; dt.05 agrees within.003m. Neural baseline captures3.9/3.8/3.9s; matched-surge straight prefix captures3.175s. Missed evader opportunity demonstrated against current pursuer, not optimal-pursuer escape guarantee. Plant timing differs materially from MAVSIM. Report experiments/near_headon_response_20261107/REPORT.md.

NH2 saved-checkpoint comparison complete: completed seed0/1 and seed2stage3step2000 all capture in self-play at5m178/180/182deg; same3s evader turning prefix avoids all three pursuers15s within domain. Shared weakness across checked snapshots. Evidence experiments/near_headon_response_20261107/COMPARISON.md. Seed2 training continues; final evaluations absent at check.

NH3 complete: nine retained seed1 stage4 datasets6912 starts/437349 suffix rows; within X4..6,Y±.25,heading±5deg ofheadon:0 starts,156 suffix rows,0 suffix rows also near rest(all velocity/rate abs<=.1). Restricted coverage finding only. Paired short-window rollout shows early-turn prefix worse separation at1.3/1.5s but better at3s; long-term escape benefit not rewarded by short window in this pair. Evidence experiments/near_headon_response_20261107/TARGET_DIAGNOSIS.md. No production/real-vessel deployment; mismatch and exact symmetry unresolved.

## 2026-11-07 18:58 IST consolidated handoff
All seeds now complete through1.5s and final_evaluations.json exists (18 entries). All pass0.5s on both fixtures; none passes every1.5s check. Final holdout1.5s failures: seed0 monotonic_max; seed1 monotonic_max+pursuer_improvement_max; seed2 monotonic_max+pursuer_improvement_max+evader_improvement_max. See messages/20261107_1858_codex_training_mavsim_next_strategy.md for full table, MAVSIM outcomes, head-on feasible escape counterexamples, target coverage/incentive findings and proposed3s strategy. Earlier evaluation-pending statuses are superseded. No3s training or real-vessel autonomous deployment started. Owner plans individual vessel calibration in parallel; not yet performed here.
