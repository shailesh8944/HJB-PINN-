# New-state screening after Section III pilot

All three training seeds passed reused screening at .2/.4/.5 s, each after 2000 updates per stage. A new fixture (seed731826405) was fixed before evaluation of all three final checkpoints: 32 independent encounters and their reflections, 64 states total. Source physics/training and thresholds were unchanged. Evaluation retains finite Sobol response searches, with winning responses replayed at .02 s. This is state generalization screening, not a minimax certificate.

| Seed | Result | Maximum pursuer improvement (m) | Maximum evader improvement (m) | False-safe count |
|---|---|---|---|---|
| 0 | pass | 0.080479 | 0.082392 | 0 |
| 1 | evader_improvement_max | 0.040649 | 0.144064 | 0 |
| 2 | pursuer_improvement_max | 0.100747 | 0.064201 | 0 |

The improvement limit remains .10 m. Seed2 fails narrowly; do not round it into a pass. False-safe uses the inherited margins V>.05 and pursuer fine-rollout payoff<-.05; zero does not exclude every sign disagreement.

## Action diagnosis
Seed1 near-capture encounter13: initial neural evader thrust30.4647 N, yaw-.0570 N m. The best tested response at .02 s is constant5.2276 N, zero yaw; payoff-.40575 versus coarse self-play-.55237. Seed2 encounter11: initial neural pursuer thrust5.3052 N, yaw-.2923 N m; best tested response is constant30.4686 N, zero yaw, payoff-.40300. Detailed sequences are saved in fresh_failure_controls.json. These counterexamples expose surge-selection errors; they do not isolate yaw as the cause or certify globally optimal actions.

## Decision
Do not extend the horizon yet. Preserve all checkpoints and failures. The next controlled experiment should test the already implemented paper-style gradient loss balancing at the same horizons and across the same seeds, against this fixed-weight baseline. False-safe-specific fine-tuning has no trigger in this fixture. This fixture becomes a regression set once used to guide changes; a future selected candidate needs a new final holdout. No claim that gradient balancing will solve the observed derivative/control errors is established.

Evidence: fresh_seed0.json, fresh_seed1.json, fresh_seed2.json, fresh_states_731826405.json, fresh_failure_controls.json. All final checkpoint and fixture hashes are in the per-seed reports. No new training or horizon extension was launched during this audit.
