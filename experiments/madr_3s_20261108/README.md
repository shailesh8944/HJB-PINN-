# Bounded3s MADR successor — 2026-11-08

Owner authorized moving ahead after final1.5s review. Non-deployment, seed1 first; original production/hardware blocks remain. Frozen vessel dynamics and smooth reflection architecture unchanged. Preserve all completed runs.

Plan: horizons1.8,2.1,2.4,2.7,3s;2000 updates per stage plus1000 final fine-tuning.768 MPC starting states/refresh,100 candidates, original full-trajectory targets and replay repair retained. Initial model/Adam from seed1 final1.5s. Reset loaded optimizer learning rate to configured2e-5 (otherwise inherited final fine-tuning1e-6 would silently persist). Original1.5 time normalization deliberately retained to preserve initial function/gradients exactly; learned horizon extends beyond original normalized-time training range. This is a numerical/model risk to monitor, not an assertion of safe extrapolation.

25% of PDE/MPC starting batches replaced by low-speed near-headon cases X3..7m,Y±.5m,heading180±8.59deg, surge0.. .2,other velocity/rates±.1. Remaining75% retain previous samples. Existing samplers have encounter-biased components; this is not75% uniform global coverage. Some extra random draws in wrapped target sampler do not change targeted fraction. New32-state independent seeded headon holdout plus prior regression/finalholdout fixtures evaluated at.5,1,1.5,2,3s after completion.

Baseline failures reviewed in baseline_failures.json. Seed1 final1.5 regression:monotonic.07942 vs.02 limit,evader gain.17423m vs.1. Holdout:monotonic.14226 vs.02,pursuer gain.13170m vs.1. These are material failures, not acceptance. Diagnostic advancement uses fixed budgets despite performance failures; nonfinite/data/domain/replay exceptions halt. Single-seed combined horizon+sampling intervention cannot identify their separate causal effects. Exact180deg smooth-symmetry zero steering remains unresolved. No guidance/yaw floor added.

Checks: inherited preflight and SectionIII regression suite; check_extension.py validates sampler/domain/finite3s derivatives and small both-player3s target generation. Its3s smoke uses1.5s warm lookahead to keep untrained initial terminal queries <=1.5s; actual training uses.3s warm increments with previously trained horizon. An initial smoke using.3s directly from1.5 to3s correctly hit the existing terminal-horizon guard; production schedule does not jump this way. Full-budget performance is not certified by smoke tests.

Launch from repository root using existing runtime:
experiments/madr_lookahead_comparison_20261106/runtime/bin/python experiments/madr_3s_20261108/source/train_section3.py --out experiments/madr_3s_20261108/runs/diagnostic_001 --device cuda

Live log training.log. No hardware/USB package update is implied by this new experiment.

Smoke setup note: a2-iteration mini-search exposed a zero warm-round count in the inherited scheduler (int(0.3*2)=0). The smoke now uses the actual10-iteration schedule, with fewer candidates only. Actual configured training uses10 iterations; no optimizer/replay guard was relaxed.
