# Two-player MPC lookahead comparison

Owner-authorized non-deployment diagnostic. No claim of accepted longer-horizon policy.

Six continuations: three seeds, each paired between .2 s and .5 s explicit nonlinear plant lookahead. Both arms load identical corresponding Section III .5 s checkpoint and Adam state. Network architecture, physics, time normalization, fixed data weight10, Gaussian100 candidates x10 iterations, dt<=.02,768 starting states/refresh and512 PDE samples/update are unchanged. Stochastic streams use matched seed initialization; different sequence lengths consume different random numbers, so later samples are not guaranteed identical.

Curriculum .7,.9,1.1,1.3,1.5 s, fixed2000 updates per stage per arm. First499 updates at each stage are PDE-only warmup as in the predecessor. Remaining-time samples include shorter horizons. Datasets refresh at500 and1500. Known failures are retained, and diagnostic stages advance even if response screening fails. Each previous stage provides a frozen terminal estimate; it is trained, not validated. Invalid labels, nonfinite values and time-coverage violations halt. No threshold is relaxed. Internal variable names inherited from the predecessor include `accepted`; in this experiment they track trained horizon coverage only, as recorded in output `trained_horizons`.

Each stage screens all previous horizons and its current horizon. After all six training runs, final checkpoints are evaluated at.5,1,1.5 s on the previous64-state regression fixture and a newly frozen64-state final fixture (32 independent encounters plus reflections). The latter is not used for training or stage selection. Saved reports include finite-response gains for both players, raw initial commands, margins and numerical consistency. These are finite-search diagnostics, not certified minimax bounds. Additional turn-specific matched-control investigation remains necessary if aggregate results are ambiguous.

Fixed updates provide a learning-budget comparison, not equal wall time. Per-refresh and per-run elapsed times are recorded. Longer lookahead also changes suffix-label count and variance, which are part of the method being compared. Equal parent-trajectory weighting is retained.

Verification: inherited independent physics/persistence and Section III dataset tests passed. `check_comparison.py` tests both lookaheads at times up to1.5 s, both players, actuator and target validity, and matching checkpoint initialization. Frozen physics and existing experiments were not modified.

Log: training.log. Run: runs/comparison_001. Results are incremental; final_evaluations.json appears only after final evaluation completes. No automatic extension beyond1.5 s.
