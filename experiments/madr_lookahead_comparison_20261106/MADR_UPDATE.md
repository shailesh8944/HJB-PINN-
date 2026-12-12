# Direct update of existing vessel training

Owner explicitly requested existing-code edits and continuation on vessel dynamics, superseding the proposed Dubins reproduction and two-lookahead comparison. Pre-edit source/config/verification are in before_madr_edit; original failed comparison_001 and training.log are preserved. New log training_madr.log, run runs/madr_full_001.

## Method implemented

Both players: current frozen model guides four short terminal-value refinements (0.2 s), followed by a full physical policy completion and seven full-horizon Gaussian search refinements (100 candidates each). The zero-noise incumbent is retained. The opponent is recomputed at each visited state using remaining rollout time, matching released RobustMPC time behavior rather than claiming equivalence to the paper's fixed-time wording. Final label margins use only full physical trajectories. Learned terminal estimates influence warm starts but cannot be copied into final labels. No payoff clamp or relaxed target-range tolerance was introduced.

Suffix rows strictly precede the first minimum, and have uniform row weights as in the official code. Initial-minimum trajectories no longer receive special rows. Data loss uses only rows inside the current time curriculum. The existing independent player losses are summed. Loss balancing now uses mean absolute parameter gradients, EMA .9/.1, epsilon1e-16 and cap1e5 with importance1. Final2000 steps use policy-rollout targets, false-positive weighting100 and LR1e-6.

Continue three existing .5 s seed checkpoints and their Adam states. Stages .7,.9,1.1,1.3,1.5;6000 updates per stage plus2000 final fine-tuning,32000 additional updates per seed. Time coverage ramps throughout each stage. Screening runs every2000 and checks earlier horizons. Diagnostic advancement is not validation acceptance. Nonfinite/invalid data halt. Target-generator RNG is saved BEFORE each refresh for exact failure reproduction. Final regression/held-out evaluations remain automatic after all seeds.

## Scope and remaining differences

This is a direct adaptation of released MADR mechanisms, not an exact paper reproduction. The existing vessel model, elliptical controls, RK4, SIREN architecture with softplus/reflection, initial weights, sampling mixture and state-domain validity rules remain. Dataset size768 starts/refresh is smaller than publication budgets. We retain explicit stage organization and fixed refresh cadence; original framework uses continuous curriculum-triggered refresh. Initial nominal is our learned policy, with extra constant candidates. Our generated trajectories all start at the stage horizon and supply earlier-time rows; we do not claim continuous uniformly random initial times. The previous short-lookahead comparison is superseded, so this combined change cannot isolate individual component effects.

Tests: original physics/persistence regression; both-player full1.5 s paths; force neural warm-terminal values to-2 and confirm physical labels remain>=-1 and equal trajectory minima; actuator bounds; full data extraction and uniform weighting; policy fine-tuning targets; curriculum mask; existing gradient/optional loss tests. Source/config hashes gate launch. Tests establish mechanics, not learned-policy quality. No MAVSIM deployment, follow filter or yaw floor is added.
