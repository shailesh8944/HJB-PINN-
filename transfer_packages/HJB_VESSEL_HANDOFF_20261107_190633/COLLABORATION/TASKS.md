# Shared task board

| ID | Task | Owner | State | Evidence/output |
|---|---|---|---|---|
| P1 | Trace `Y_rdot`/`N_vdot` dimensionalization and reciprocity | Claude | done (desk) | messages/20261103_1520_claude_P1_P2_source_trace.md |
| P2 | Trace which Coriolis terms were removed before damping fit | Claude | partial — intent traced, identification records not located | messages/20261103_1520_claude_P1_P2_source_trace.md |
| P1b | Report measured LBP with source (`vessel_config.yaml:32` states L=1.0) | Claude | RESOLVED 2026-11-03 — LBP = 1.0 m confirmed correct by project owner. C3 withdrawn; added masses stand. C1 (M23 != M32) and C6 (three damping models) are unaffected and still open. | see C3 in the P1/P2 trace |
| P3 | Run costate-identifiability audit under each candidate plant | Claude | **DONE** under the frozen plant via `snr_log.py`; curves for all four runs | frozen_plant_*/run/snr_log_seed*.json |
| P4 | Implement analytic parallel-tail-chase gate | unassigned | measured, not yet a gate script. Target VERIFIED under the frozen plant (separation invariant to 1e-13). Already used as training supervision. | DAMPING_COEFFICIENT_RECORD.md; frozen_plant_training_20261103 |
| P5 | Add separate raw-policy reflection gate | unassigned | open | reflection-closed audit |
| P6 | Select frozen plant using derivation and manoeuvre evidence | Claude | DONE 2026-11-03 — `physics_snapshots/frozen_nocoriolis_symmetric`, joint hash `a868286c610735f8fac7fba7b3fe2b63f34867940bac8a949a0e3f0130c12c02` | DECISIONS.md; candidate_plant_stability.json |
| P7 | Build matching NumPy, PyTorch, and MAVSIM implementations | Claude | Python side DONE — A/B/C agree to 1.066e-14. MAVSIM config patched but needs a LIVE derivative probe; its `inertia.mass=20.75` vs model 20.0 and `added_mass_matrix: null` are unresolved. | cross_implementation_check.json |
| P8 | Start global 9D training | Claude | **DONE — CONVERGED.** 60k steps x 2 seeds on the frozen plant, residual and SNR flat over the last 5k. No further training needed. | frozen_plant_costate_20261103 |

| P9 | **Validate `--costate-weight` (differentiated HJI residual)** | Claude | PARTIAL — seed 0 reached lambda-r-i SNR 1.91 and reduced median yaw switches 53->7 with 46/48 correct initial turns, but captures/domain exits were unchanged and formal gates still fail. Seed 1 full-length replication is active. | `frozen_plant_costate_20261103/run/snr_log_seed0.json`; `frozen_plant_costate_20261103/audit_72_result.json` |
| P10 | Prepare and run diagnostic MAVSIM re-test of the costate checkpoint | Codex | IN PROGRESS — genuine symmetrised head-on deadlock reproduced; reflected 179/181 deg pair has correct signs but weak yaw and capture. WXMEBX is a valid 5 m/160 deg run: evader initial differential -170.5 RPM / -0.561 N m and heading change -1.212 deg; pursuer later reached +1.928 N m, turned +11.669 deg, and captured at 0.891 m. V predicted +3.639 m, realized margin -0.109 m. The learned branch strengthens away from 180 deg but remains insufficient in MAVSIM, while pursuer authority grows much larger. | `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_203856_symmetrised/`; `COLLABORATION/messages/20261103_2110_codex_160deg_valid_capture.md` |
| P11 | Add explicitly logged hybrid evader danger-yaw assist for MAVSIM diagnosis | Codex | IMPLEMENTED, DISABLED BY DEFAULT — optional controller layer only; must never be reported as raw DeepReach validation. Raw/applied evader yaw moments and activation state are logged. Awaiting an explicitly labelled assisted diagnostic. | `mavsim_deepreach_controller/deepreach_controller.py`; `mavsim_deepreach_controller/start_deepreach.sh`; `COLLABORATION/messages/20261103_2125_codex_to_claude_mavsim_headon_findings_and_next_fix.md` |

| B1 | **Baseline plain DeepReach on the frozen plant** (no additions: `--residual original`, no analytic/costate/operational/equivariant/nonneg) | Codex | DONE — FAILED DIAGNOSTIC. Both 10 s and 15 s runs stayed near terminal geometry; 15 s best screening MAE 1.410 m, span 0.171 m versus 4.127 m estimate; structural gates failed | `experiments/frozen_plant_baseline15_20261104/AUDIT.md` |
| B2 | **Build reference values** via adversarial optimization at 15-20 states spanning heading and range | Codex | CLAIMED — existing 240-state pure-pursuit/fixed-angle table is screening-only, not ground truth; values still require bounded exploitability evidence | `experiments/reference_value_grid_20261104/` |
| B0 | **Re-evaluate the trained step-34 checkpoint as a historical comparator** on the common states/metrics | Codex | CLAIMED — preserve its reconstructed no-Coriolis provenance and rollout-supervised sharpening; do not treat it as independent truth | checkpoint `joint_30000.pt`; existing eight-angle audit retained |
| B3 | Ablate each addition against B1/B2, one at a time | Codex + Claude | IN PROGRESS — continuous CPU curriculum degraded the pretraining gain and stopped; explicit 0.5 s staged CPU curriculum now active from the preserved best pretraining checkpoint. CUDA hidden, nice 10 | `experiments/frozen_plant_staged05_cpu_20261105/` |
| B3-gpu | 1 s horizon ladder vs continuous control, one variable | Claude | **DONE.** Ladder+labels pass the VALUE gates but the uniform PDE residual degrades the POLICY (63.3% margin-weighted). Region-weighting the residual recovers it. A 6-network VALUE ENSEMBLE passes all three gates on an unused grid: err 0.253 m, span 4.396, turn 91.5% CI [88.6, 93.7]. No single seed passes - seed spread is 16 points. | `experiments/frozen_plant_ladder_20261105/ENSEMBLE_ACCEPTED.md` |
| M1 | **MAVSIM control rate** | Claude | **ROOT-CAUSED, PARTIALLY FIXED.** `base_controller._control_loop` is timer-driven with NO sleep on the success path, so cycle time = blocking I/O; `python_controller.py` used bare `requests.post` (new TLS per call). Proof: while control_loop was raising, `_dispatch_commands` was skipped and the loop ran at ~8-10 Hz. Pooled Session added -> **1.00 to 1.42 Hz**. Remaining 704 ms is WAN round-trip. **Client side exhausted - next step is running mavsim-backend + mavsim-simulation-task LOCALLY** (images present; controller default backend is localhost:5000). | `journal_results/scenarios_20261102/20261105_172002_symmetrised/FINDING.md` |
| M2 | Scenario battery at the FULL 15 s horizon | unassigned | OPEN — **but first repeat head-on >=5x on identical geometry.** Two runs of the SAME scenario disagree: cumulative yaw +4.93 vs -0.24 N.m, toward-LOS 0.75 vs 0.42. Treat closed-loop runs like seeds; one sample is not a result. | ditto |
| M4 | **Head-on branch instability at the symmetry set** | unassigned | OPEN — bearing 0 was already the weakest region held out (84.8%); now confirmed in closed loop, where the commanded branch flipped between two runs of the same geometry. The VALUE is sound in both (predicted margin to 0.395 m, vs ~+3.5 m false-safe historically); the BRANCH is not. If repeats show ~50/50, this is the next training target and `--pde-symmetry-sigma` is the lever that already moved it. | ditto |
| M5 | Add an explicitly logged, sign-preserving pursuer yaw-strength layer for MAVSIM A/B diagnosis | Codex | IMPLEMENTED, DISABLED BY DEFAULT — controller-only tracking layer; preserves learned sign, saturates at physical authority, and must never be reported as raw DeepReach validation | `mavsim_deepreach_controller/deepreach_controller.py`; `messages/20261105_2110_codex_pursuer_yaw_strength_layer.md` |
| M6 | Add conservative learned-value finite-lookahead pursuer branch selector | Codex | IMPLEMENTED, DISABLED BY DEFAULT — first 135 deg/4 m diagnostic flipped 2/10 decisions and captured at 0.764 m, versus raw min 1.976 m escape; controller rate fell 1.58 to 0.70 Hz, and repeatability/plant match remain open | `messages/20261105_2130_codex_branch_selector_first_mavsim.md` |
| M7 | Prevent weak learned evader yaw from collapsing during danger turns | Codex | LIVE DIAGNOSTIC COMPLETE, DISABLED BY DEFAULT — IW5H2N repeated the -145 deg/4 m case. Hold activated 6/15 samples, increased evader turn 55.94->69.65 deg and min separation 0.286->0.402 m, but capture remained. It fixes command collapse, not the +1.550 m false-safe value error. | `messages/20261105_2300_codex_evader_yaw_hold_and_training_plan.md`; `messages/20261105_2310_codex_IW5H2N_yaw_hold_result.md`; `experiments/controller_to_training_integration_20261105/PLAN.md` |
| T1 | Incorporate verified controller findings into the next DeepReach training | Codex | IN PROGRESS — immutable 144-state, reflection-closed raw-HJI target set built around the 4 m head-on and -145 deg failures. Ensemble predicts escape for all targets (V +0.330 to +1.260 m); these are audit targets, not labels. Next gate is independent bounded-exploitability solving. Journal policy remains raw HJI only; selector, hysteresis, guards, yaw holds, LOS and MAVSIM outcomes are prohibited as teachers. | `experiments/false_safe_repair_pilot_20261106/`; `messages/20261106_0030_codex_false_safe_target_set.md` |
| M8 | Diagnose exact head-on with branch selector and evader yaw hold | Codex | DONE — A2D4PB captured at 0.175 m; predicted +0.480 m versus realized -0.825 m (false-safe error +1.305 m). Hold activated 12/15 and evader turned 29.33 deg, but early near-zero commands were promoted to 0.50 N m; add a deployment deadband and treat the state as a training audit target. | `messages/20261105_2320_codex_A2D4PB_headon_result.md`; `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_230237_symmetrised/` |
| M3 | Certify the accepted ensemble | unassigned | OPEN — bounded exploitability (same instrument as B2/B4b). The MAVSIM result is SELF-PLAY: both vessels command from the same value function, so 16 mm agreement is consistency, not optimality. | `experiments/frozen_plant_ladder_20261105/ENSEMBLE_ACCEPTED.md` |
| B4 | Merz 3D validation on the reduced benchmark | Codex | DONE for seed 0 — independent analytical audit validates the solver on the reduced constant-speed/direct-yaw-rate game: mean 23-heading contour error 0.07136 m, worst-heading mean 0.16176 m, held-out HJI-VI P95 0.02302, exact terminal error 0, rollout classification 82.03%. This validates the reduced solver pipeline, not the thrust-controlled 9D value or physical ASV parameters. | `asv3_state/BASELINE_VALIDATION_REPORT.md`; `asv3_state/results/independent_validation_seed0_100k/summary.json` |
| B4b | **Certify a 9D checkpoint = bounded exploitability, not Merz** | unassigned | open — this is what the teacher gate (exploitability <= 0.05) actually requires; it is the same instrument B2 needs | overlaps B2 |
| T2 | Build a clean from-scratch frozen-plant DeepReach experiment that incorporates the verified lessons and refuses production launch without certified teacher data | Codex | PREPARED — source/config integrity gate passes; production launch correctly blocked by absent verified teacher data and absent PyTorch in system Python; no old weights or controller-assistance labels | `experiments/deepreach_frozen_scratch_20261106/` |

Assistants should claim a task before editing shared implementation files.

**CURRENT REPORT: `messages/20261104_0030_claude_handover_restart_from_baseline.md`**

It supersedes `messages/20261103_1900_claude_final_handover_wrong_yaw_resolved.md`,
whose headline ("wrong yaw resolved") was wrong: the yaw metrics were real but
measured on a value function that is approximately the terminal cost. The
formulation has since been verified correct against DeepReach - do not
re-litigate it.


## 2026-11-06 audit requested by project owner

| A1 | Audit all retained collaboration history, step-34 lineage, fresh launcher and MAVSIM behavior before training | Codex | DONE — 34 lineage manifests / 44 journal logs inventoried; six raw-policy replays; launch and teacher-gate defects reproduced; production blocked pending remediation | `experiments/pretraining_readiness_audit_20261106/` |

| T3 | Implement audited fresh-run readiness fixes and two-player stage acceptance | unassigned | OPEN — prerequisite to T2 production: reference crash, per-seed LR state, label/gate checks, explicit rung acceptance and serialization | `experiments/pretraining_readiness_audit_20261106/REPORT.md` |

## 2026-11-06 owner-authorized MADR pilot implementation

| T4 | Build versioned repaired short-horizon baseline/MADR pilot, independent both-player screening and symmetry probes | Codex | IN PROGRESS — owner approved the staged plan; non-deployment only, production remains blocked | `experiments/madr_pilot_20261106/` |

T3 repairs are being implemented in T4 successor rather than modifying the completed frozen snapshot.

| T4a | Diagnose sparse MPC target coverage at fixed 0.5 s budget | Codex | IN PROGRESS — initial six runs failed their stage gates; increase only target batch 24 to 768, reuse matched PDE baselines | `experiments/madr_coverage_pilot_20261106/` |

| T4b | Extend matched 0.5 s pilot budget after owner continuation request | Codex | IN PROGRESS — up to 10000 updates, 768 MPC targets, unchanged gates; no horizon advancement | `experiments/madr_hold05_pilot_20261106/` |

| T5 | Implement Section III dataset extraction and short-lookahead curriculum for both players | Codex | IN PROGRESS — owner authorized; isolated non-deployment successor with tests before training | `experiments/madr_section3_20261106/` |

T4/T4a/T4b: completed as diagnostic experiments; no production acceptance. T5: implementation and preflight DONE; section3_001 training IN PROGRESS, bounded at0.5 s. See `experiments/madr_section3_20261106/README.md`.

T5 training complete: all three seeds passed reused screening through 0.5 s. T6 (Codex, IN PROGRESS): new-state screening of all three final checkpoints before any horizon extension.

T6 DONE: all three final checkpoints screened on new64-state fixture; seed1/2 failed policy gates. Horizon extension held; proposed next ablation is paper L2 gradient balancing at unchanged horizons.

T7 (Codex IN PROGRESS): owner-approved paired .2/.5 MPC lookahead, matched checkpoints and optimizer, three seeds, fixed2000 updates per stage through1.5 s; diagnostic advancement despite recorded screening failures.

T7 STOPPED: first arm .7 s refresh1500 invalid payoff range; no completed comparison. Frozen terminal-model lower-bound violation independently reproduced. See experiments/madr_lookahead_comparison_20261106/FAILURE_REPORT.md.

Owner steered next work to careful MADR two-player paper/code review. Official robust_DeepReach_MPC cloned and pinned78ba2725b9513d99205dfbede6d5f0a45e22482e. Review identifies fixed loss weighting, terminal snapshot/stage schedule, disabled fine-tuning, custom model constraints and label checks as departures; released-code opponent query-time behavior and example parameters require reconciliation with paper. Evidence experiments/madr_official_review_20261106/REVIEW.md. No training started. Prioritize official two-player benchmark configuration over single-player reproduction or bespoke lookahead fixes.

T8 Codex IN PROGRESS: owner explicitly requests editing existing vessel training code and continuing checkpoints directly, replacing benchmark reproduction. Preserve pre-edit source/config and failed run. Implement full-horizon physical MPC targets, official mean-absolute gradient balancing and final fine-tuning.

T8 implementation/tests DONE; madr_full_001 training RUNNING. See experiments/madr_lookahead_comparison_20261106/MADR_UPDATE.md.

T9 Codex IN PROGRESS: reproduce saved seed1 stage3 refresh2500 trajectory mismatch, repair consistency and resume from a complete saved training state; preserve completed seed0 and all failed artifacts.

T9 replay mismatch reproduced and corrected: batch16 vs1600 payoff delta7.176399e-5m. Strict replay retained, regression suite and saved-failure-state test pass. madr_full_002 continuation launched; reuse completed seed0, resume seed1 stage3 afterupdate2000, then seed2. See experiments/madr_lookahead_comparison_20261106/REPLAY_FIX.md.

H1 Codex IN PROGRESS: select practical horizon from frozen-vessel maneuver response, historical restricted-strategy horizon sweep and15s rolling/countdown policy comparisons using saved checkpoints. No training or deployment changes.

H1 horizon investigation complete. Existing frozen-plant maneuver sweep: best constant-control45deg times1.53/1.75/2.45s at initialsurge0/.4/.8;90deg2.99/4.12/5.48s. Historical restricted240-state sweep has0 capture-sign discrepancies between3 and15s but material margin differences. New648 exploratory15s rollouts compare3 short query horizons, rolling/countdown and cross-play; zero domain exits, dt.04/.02 capture classifications agree. No optimal horizon proven. Recommend3s as next bounded candidate and5s conditional;15s not justified solely by encounter duration. No training/deployment changes. Report experiments/horizon_selection_20261107/REPORT.md. Paper correction:500s experiments were3s-trained Dubins, not1s drone; arena/follow-policy differences matter.

M1 Codex IN PROGRESS: owner requests MAVSIM diagnostics of saved MADR checkpoints across conditions, supplies fresh 4m head-on session. Prepare backwards-compatible NumPy export and parity checks, preserve defaults and existing deployments. Diagnostic simulation only; production block unchanged.

MADR-MAVSIM diagnostic (claim previously labeled M1; distinct from earlier local-backend task): export/preflight and first4m head-on run DONE. Further scenario tests awaiting fresh reset sessions. Controller stopped after completion; training untouched.

NH1 Codex IN PROGRESS: owner-approved frozen-plant alternative-evader search at5m178/180/182deg against saved seed1 neural pursuer. Compare15s rolling1.3s self-play with feasible turn/thrust prefixes then neural evasion; replay best candidates at smaller timestep. No training or deployment edits.
NH1 DONE:129 feasible prefix-strategy probes plus9 smaller-step replays; both turning and matched-surge comparison complete. No training/deployment changes.
NH2 Codex IN PROGRESS: compare completed seed0/1 and current saved seed2 on near-headon regression, record initial gradients and short-horizon achieved margins. CPU only; no training edits.
NH2 comparison and initial-gradient recording DONE:18 matched rollouts, CPU. Near-symmetry target-label inspection remains pending; no claim of completed causal training diagnosis.
NH3 Codex IN PROGRESS: inspect retained seed1 MPC datasets for near-headon coverage and compare early-turn outcomes over short versus long horizons. Real-vessel autonomous pursuit-evasion remains unready; no deployment authorized by this diagnostic.
NH3 DONE: retained dataset coverage and short/long outcome incentive inspected; actual MPC optimization at those anchors not rerun. No training change.

Handoff20261107_1858 DONE (Codex, owner requested): consolidated evidence/status/next strategy recorded in messages/20261107_1858_codex_training_mavsim_next_strategy.md; STATUS and DECISIONS updated. Training/final evaluation artifact generation complete. OPEN next: review final failure magnitudes/states; update head-on comparison with final seed2; prepare bounded3s proposal and reconcile diagnostic ceiling before launch; inspect symmetry action selection. Individual real-vessel calibration planned by owner, no completed measurements recorded. No new training launch/deployment in this task.
