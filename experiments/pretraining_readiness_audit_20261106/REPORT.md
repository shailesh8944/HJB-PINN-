# Pretraining readiness and behavior audit — 6 November 2026

## Verdict

**Do not launch the prepared production run in its present form.** Source hashes passing proves snapshot integrity, not scientific readiness or executable correctness. The earlier handoff's statement that the source and launch configuration are ready was too strong. This audit finds reproducible launch defects, missing runtime acceptance gates, and unresolved policy/model issues.

The evidence does not establish that a value network is incapable of learning this game. Step-34 learned propagated geometry and the later six-network ensemble improved restricted-reference value and pursuer-action scores. It also does not establish that another long run will solve both players' feedback. Fix the acceptance machinery first, then establish short-horizon value AND action performance before extending time.

No training, deployment, or physics change was made during this audit. Tests below are offline diagnostics, not independent game certification.

## Scope and evidence

- Indexed 59 collaboration Markdown records (55 messages plus the four coordination files), reviewed the competing explanations and their later corrections.
- Parsed 34 retained `nocoriolis_recheck` manifests, including the step-34 ancestry and failed extension branches.
- Inventoried 44 retained `raw_controller_log.csv` files and their metadata. Thirteen have assistance activations in the active rows. No-activation logs alone do not prove assistance was disabled; requested configuration and runtime flags must also be checked.
- Re-evaluated six selected ensemble journals using their recorded nine-state inputs and remaining time. Maximum raw yaw discrepancy was 3.1311e-8 N m; value discrepancies were zero at the stored precision.
- Executed isolated source reproductions of pretraining checkpoint handling and teacher preflight. This does not substitute for executing the full PyTorch trainer; the current system environment has no PyTorch.
- Probed the retained ensemble at exact/reflected head-on and oblique states at zero and 0.8 m/s speeds.

Machine-readable evidence is in `collaboration_inventory.json`, `step34_lineage.json`, `journal_inventory.json`, `selected_raw_replay.json`, `ensemble_anchor_probes.json`, and `fresh_source_checks.json`. Reproduce with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 inspect_retained.py` from this directory. The script only reads retained artifacts and writes audit outputs beside itself.

Some cited historical evidence was deleted in cleanup: `experiments/frozen_plant_baseline15_20261104/AUDIT.md`, `experiments/step34_boundary_angle_rollout_audit_20261101/REPORT.md`, and the foundation-directory `exploitability_audit.py` are absent. Their numerical results below are attributed to surviving notes, not newly reproduced. The step-34 checkpoint and six accepted ensemble checkpoints are present.

## What the earlier experiments actually establish

| Attempt | Recorded outcome | Lesson to retain |
|---|---|---|
| Plain 15 s residual training | Screening MAE about 1.410 m; heading span 0.171 m; failed local/structural tests | Do not repeat unchanged or accept low average residual |
| Analytic tail-chase supervision | A partially learned heading span deteriorated as tail-chase error decreased | Keep this as an audit case; do not restore the harmful loss |
| Differentiated residual | Better costate diagnostic SNR and fewer switches, without resolving value/capture failure | Better smoothness or SNR is insufficient; no automatic return to this loss |
| Gradient-norm data balancing | Supervised value gains degraded during PDE training | Weight balancing alone did not solve this recipe |
| Discrete ladder + supervised labels | Better propagated value; uniform PDE weighting still harmed policy | Check action and value independently throughout the ladder |
| Region weighting + six-member averaging | Recorded MAE 0.253 m, span 4.396 m, pursuer turn 91.5%; bearing-zero score 84.8% | Useful screening baseline; biased teacher family and weak subgroups remain |
| Larger global data weight / wider label range / teacher union | Small, negative, or seed-noise-sized gains | Do not spend another long run on unsupported sweeps |
| Long pretraining / consolidation | Earlier notes report shorter pretraining winning and late holds degrading | 30k pretraining and 30k final hold are proposals, not validated necessities |
| Teacher continuation | Best recorded per-stage strong-search gaps around 0.053–0.067; cheap search severely understated stronger-search gaps | Local stationarity and a weak best-response search do not certify labels |
| Reduced 3D benchmark | Retained independent benchmark supports learning reduced dynamics | Preserve it as a numerical regression test; it does not solve 9D thrust dynamics |

Primary surviving evidence: `COLLABORATION/messages/20261104_0030_claude_handover_restart_from_baseline.md`, `20261105_1930_claude_full_session_handover.md`, `20261103_1530_claude_teacher_status_and_audit_bias.md`, and `experiments/frozen_plant_ladder_20261105/ENSEMBLE_ACCEPTED.md`.

Corrections matter: claims that wrong yaw was resolved, head-on was solved, and the value was sound were later qualified or contradicted by other conditions. The HJI equation is not pointwise evidence of nine independent missing equations: the global boundary-value problem can be well posed while finite sampled residuals poorly resolve individual derivatives. Do not repeat the earlier underdetermination argument.

## Why value learning and yaw learning differ

The terminal cost depends only on relative position. Yaw moment changes angular acceleration and coupled sway acceleration, then yaw rate, heading, velocity, and future separation. Those delayed effects must appear in derivatives of the value with respect to velocity states. Good terminal geometry or a small scalar value error does not guarantee those derivatives are accurate.

The implemented control-relevant combinations are

```
cP = (M22 * dV/dr_p - M23 * dV/dv_p) / Delta
cE = (M22 * dV/dr_e - M23 * dV/dv_e) / Delta
```

Pursuer yaw has the opposite sign of `cP`; evader yaw has the sign of `cE`. Their magnitudes also depend on surge derivatives and the thrust ellipse. Testing only yaw sign or requiring maximum yaw everywhere ignores the physical surge/turn tradeoff. A smaller or reversed yaw command can be correct braking; judge it using independent future outcome/action comparisons, not appearance or line-of-sight alignment.

The finite-tolerance VI loss can favor values close to the terminal obstacle over resolving localized continuation behavior. This is an optimization/coverage failure, not proof that `V=ell` solves the full game everywhere. Softplus ensures `V<=ell`; it does not alone enforce time monotonicity, the lower value floor, or prevent near-terminal collapse. Some copied source comments overstate these properties.

The fresh sampler puts approximately 80% of samples on targeted slices with zero sway and yaw rate; most targeted surge speeds are near 0.8 m/s. The remaining uniform samples cover the full box, but do not concentrate on zero-speed startup and transient turning states seen in the journals. The old supervised label table does contain broad velocity variation (6,000 distinct velocity rows); the issue is not complete absence of velocity data. Coverage and action tests for the operating regimes remain inadequate. The 144 repair targets must supplement broader coverage, not become the whole 9D training set.

## Exact symmetry is a separate representation issue

For a differentiable reflection-invariant, heading-periodic value, odd derivatives vanish on the exact head-on symmetry set. Both yaw switching functions then vanish. This is a consequence of the architecture; adding more updates cannot force nonzero yaw there while preserving those assumptions.

Fresh retained-ensemble evaluation at 4 m, both vessels initially stationary:

| Relative heading | V (m) | Pursuer yaw (N m) | Evader yaw (N m) |
|---|---:|---:|---:|
| 180 degrees | +0.45777 | approximately 0 | approximately 0 |
| 179 degrees | +0.45755 | -0.04885 | +0.00724 |
| 181 degrees | +0.45755 | +0.04885 | -0.00724 |
| 135 degrees | +1.30986 | +0.04651 | +0.61284 |
| -145 degrees | +0.91299 | +0.55090 | -0.44410 |

These are model outputs, not true game values or evidence of optimal sign. At 0.8 m/s the same 4 m head-on model value is -0.70451 m, illustrating why speed slices cannot be interchanged.

The Hamiltonian norm regularizer shrinks actions by less than about 9e-6 relative fraction at these tested anchors. It is not the main cause of their weak yaw; near terminal/other low-gradient states still deserve a sensitivity check.

Do not assert a cusp in the unknown true value solely from this result. First independently solve symmetric and nearby states, compare the straight response with one-sided branches, and refine spatial perturbations. If the correct solution requires nonzero branch selection at a nondifferentiable point, a smooth averaged gradient is insufficient there. A mathematically justified one-sided/generalized-gradient selection or branch representation must then be explicitly specified and audited. This is a research decision before production, not justification for adding an arbitrary yaw floor. The owner's raw-HJI-only journal requirement remains in force.

## What MAVSIM says about both vessels

1. **Pursuer:** the recorded strength-layer A/B raised mean applied yaw from 1.115 to 1.743 N m but minimum separation changed only 1.976 to 1.975 m. Increasing strength did not repair the chosen branch. Selector experiments improved some outcomes, but also changed policy and timing, so they are diagnostic evidence only.
2. **Evader:** replay of DJEGDI (-145 degrees, 4 m) confirms raw yaw +0.803 N m at policy time 3.6 s, then -0.032 at 4.6 s and -0.123 at 7.4 s; it subsequently rises to +2.648 at 10.3 s when separation is already 1.421 m. The selector changed some signs, but did not prevent the magnitude collapse. IW5H2N's 0.50 N m hold increased turn and minimum separation (about 0.286 to 0.402 m), yet still captured. These are assisted trajectories with late response, not proof of the optimal evader action.
3. **Timing:** the compared remote head-on journals have median simulation-time gaps of 1.1 and 0.7 s. The selected local journal has a median gap 0.2 s and the contemporaneous note reports 5.44 Hz overall. A requested 10 Hz is not a measured 10 Hz. Stateful effects, asynchronous application, stale telemetry and command latency must be measured before attributing every trajectory difference to training.
4. **Initial state:** the retained later MAVSIM runs commonly start at approximately zero speed. The fixed 0.8 m/s boundary and oracle slices are not the same encounters. Some journals have stationary vessels despite commands or wrong requested geometry; retain their original invalid classifications. Inventory counts are not counts of scientifically valid trials.
5. **Plant:** the current root `.mavsim` archive confirms mass 20 kg and Coriolis disabled, but both `added_mass_matrix` fields are null and buoyancy masses differ. Historical logs generally do not record the actual loaded plant hash. No current file proves which dynamics a past run executed. A live acceleration/derivative probe is still required.
6. **Reproducibility:** six offline replays match raw recorded actions almost exactly. That rules out a replay/export mismatch for those six logs. It does not establish correct plant response or game-optimal gradients.

Do not assess turning after capture as though escape remained possible. For a capture game the outcome is already decided; report pre-capture response separately. Likewise, zero yaw at zero remaining time is expected from a position-only terminal cost.

## Step-34 and the requested 0.5-second curriculum

The retained step-34 ancestry mainly progresses 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 8 -> 9 -> 10 seconds, with dedicated repair holds at 2 and 3 seconds, lower learning rates later, all-heading coverage, and final rollout-based sharpening. There are failed 3 -> 3.5 and 3 -> 4 branches. Thus a smaller time increment alone did not cure failure.

The explicit 0.5 -> 1 -> 1.5 -> ... -> 15 schedule is documented in the later CPU pilot. Both histories support cautious continuation. Neither proves that any direct 15 s solve must mathematically blow up; the observed failures include collapse to terminal geometry and policy degradation rather than only numerical divergence.

The fresh launcher schedules 4,000 PDE updates per 0.5 s rung. Rungs start at updates 1, 4001, 8001, ...; 15 s starts at 116001. Its last 30,000 updates are the nominal final hold. Validation every 2,500 updates misses most exact rung boundaries. Failed checks merely print a message and the run proceeds.

Furthermore, its 30,000-update supervised pretraining samples labels up to 15 seconds before the PDE ladder begins. Therefore it is not a wholly short-to-long training procedure. If the owner's intent is that every learning phase grows from 0.5 seconds, supervised labels and evaluation horizons must grow with the same ladder.

Preserve new weights only at the start of each seed, then carry that seed's accepted weights forward across stages. Restarting weights at every rung would discard continuation. Optimizer state and learning-rate policy across rungs must be explicit, reproducible and recorded.

## Confirmed fresh-run defects and omissions

| Priority | Finding | Evidence / required repair |
|---|---|---|
| Launch blocker | No `--reference`, but pretraining dereferences `rm['mean_abs_err_m']` | Extracted checkpoint block raises TypeError at first reporting interval, update 2500. Require/validate reference or handle absence; production must have evaluation data |
| Launch blocker | `_LR_DROPPED` is initialized once and never reset per seed | Seed 0 triggers the 7 s drop; seeds 1/2 skip it. Move schedule state into each seed |
| Launch blocker | No yaw oracle/reference/fail-fast flags in launcher | No value/policy checkpoint selection; policy scoring is itself nested inside reference availability |
| Scientific blocker | Existing policy metric uses `tau_p` only | Add independent evader evaluation, action magnitude/outcome regret and subgroup reporting |
| Scientific blocker | Ladder advancement ignores stage failures | Explicit stage-end acceptance, retain best accepted checkpoint, bounded repair/stop on failure |
| Data blocker | Labels can be used beyond the current rung | `label_batch` clamps eligible count to at least one. With old integer horizons the 0.5 s rung uses a 1 s label; with only 15 s labels it uses 15 s. Require sorted covered horizons and fail on missing eligible labels |
| Gate defect | Empty dataset passes teacher check | Reproduced `verified teacher gate passed for 0 states` |
| Gate defect | NaN evidence metrics bypass comparisons | Reproduced; require finite numeric metrics before threshold checks |
| Gate defect | No explicit horizon/domain/coverage or source-provenance enforcement | A single 15 s row passes; data hash and asserted booleans alone are insufficient evidence |
| Missing implementation | Acceptance thresholds live in JSON without full runtime enforcement | IoU, boundary errors, both-player success, topology and integration refinement are not implemented as production acceptance in this launcher |
| Reproducibility risk | Symmetry wrapper is absent from saved base state and config metadata | Current loader reconstructs plain ExactBoundaryValue unless separately wrapped. Record and restore wrapper explicitly; round-trip value/gradient/action checks required |
| Unsupported fixed budget | 30k pretraining, 150k PDE and long final hold | Early stopping and retention needed; history does not validate these durations |

The `experiment.json` configuration is not the trainer's single executed configuration: the shell duplicates flags. Source integrity hashes do not verify agreement of those flags with configuration or enforce the JSON acceptance criteria. Add a resolved run manifest with immutable hashes for source, configuration, datasets, split IDs and evaluator.

## Necessary audits, with limited scope at each stage

Audits should trigger decisions; repeatedly collecting large reports without stopping a failing run adds cost without protection.

1. **Before a pilot:** executable launcher/config checks; two-seed schedule/reset smoke test; label/split validation; saved-model round-trip and NumPy/PyTorch action agreement; reject empty/NaN/out-of-domain or unsupported-horizon teacher data. Independently verify a small anchor set at the relevant short horizons. Keep production blocked until its prescribed teacher gate is met.
2. **At each 0.5 s rung:** assess exact terminal/reflection, finite outputs, both VI branches and their active fractions, time monotonicity/floor, matched-horizon held-out values, false-safe errors, both players' action quality and frozen-plant rollouts. Retest previously accepted shorter horizons to catch forgetting. Use a bounded hold and retain the best accepted checkpoint; do not advance after failure. Tiny-horizon yaw can be genuinely indifferent: use verified action margins, not an arbitrary nonzero-yaw requirement.
3. **At major milestones and final selection:** independent best-response attacks on each player's feedback, boundary brackets/topology, worst subgroup performance, three-seed variation and ensemble evaluation; verify dt 0.05/0.02 consistency. Distinguish integration step from policy update interval and test the intended 0.1 s control hold as well as finer feedback. All acceptance thresholds and repair budgets should be prespecified, not lowered after seeing failures.
4. **Before MAVSIM claims:** fixed plant hash and derivative match, measured command/telemetry timing, initial-state and liveness assertion, disabled assistance verified at runtime, complete horizon, at least five repeated valid runs per condition. Include at-rest and moving starts, crossing/oblique/reflected head-on, pre-capture transients and independent opponent tests.

Train/selection/final sets must be split by scenario families and reflection pairs, with no trajectory-neighborhood leakage. Keep a final set untouched by model choice. Existing oracle agreement remains a screening regression metric until an independent reference is available; do not rename it ground truth.

## Teacher solver: do not overstate what a search certifies

A small gap found by local multi-start best responses means no larger improvement was found by those searches. It is not an upper bound on true exploitability unless best-response global errors are bounded. Stronger attacks can increase the measured gap, as the retained teacher notes demonstrate. Likewise a low-exploitability pair of open-loop control sequences does not automatically certify the feedback/nonanticipative game represented by the HJI equation.

Specify the admissible strategy class, information pattern, hard minimum-separation payoff, integration refinement, solver errors and physical/training-domain treatment. Do not silently forbid legitimate domain-exiting controls just to keep a teacher trajectory inside the network box; doing so changes the game. Provide a justified training buffer/boundary treatment or explicitly define a constrained game consistently everywhere.

Solve a few anchors and their neighborhood/horizon refinements before committing to all 144 states. Use value/costate labels only where independently supported. At switching points accept multiple equivalent actions or one-sided evidence; do not regress incompatible branch gradients to their zero average. Verified control-relevant derivative supervision is a candidate ablation, not yet an established fix. Build it only after distinguishing genuine branch indifference from weak erroneous gradients.

## Recommended next sequence

1. Correct the concrete launcher/data/schedule/serialization defects in a new versioned source snapshot and execute bounded smoke checks.
2. Build the two-player, matched-horizon validation harness, including exact/near symmetry, zero-speed startup and turning transients. Audit the retained ensemble with it as the comparison baseline.
3. Establish independent short-horizon anchor evidence and settle the exact-symmetry extraction question before promising raw-gradient turning there. Keep the frozen physics and correct VI convention.
4. Run a limited diagnostic 0.5 s stage, then 1.0, 1.5 and onward only after acceptance. No unsupported long pretraining or automatic full-horizon hold. Keep value weight/region weighting as measured starting hypotheses, and vary one ingredient at a time across at least three seeds for conclusions.
5. When that procedure and production teacher requirements pass, launch the fresh multi-seed production experiment. Certification and matched repeated raw-HJI MAVSIM testing follow.

No finite battery can promise zero future failures. This sequence makes known failures observable early and prevents a run from being declared successful merely because it reached its final update.

## External methodological checks

The original [DeepReach paper](https://arxiv.org/abs/2011.02082) supports neural value approximation in high dimensions. [ExactBC](https://arxiv.org/abs/2404.00814) supports exact terminal/boundary representation, not automatic policy correctness. [Lin and Bansal's verification work](https://proceedings.mlr.press/v242/lin24a.html) explicitly treats verification of learned reachable tubes as a separate problem with probabilistic assumptions. None certifies this vessel model or these checkpoints.
