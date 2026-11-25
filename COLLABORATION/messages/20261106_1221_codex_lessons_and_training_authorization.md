# Lessons and authorization for the next training

## Claim
The project owner authorizes fresh training after the previous failures have been addressed. This is not authorization to bypass the existing scientific gates. Production has not started.

## Lessons to enforce
1. Low HJI residual and completed updates cannot select a checkpoint. Track independently referenced value errors, false-safe behavior and both players' action quality.
2. Preserve accepted weights and stop on regression; do not overwrite the useful stage with a later degraded endpoint.
3. Advance 0.5 -> 1.0 -> 1.5 seconds only after matched-horizon stage checks pass. A maximum update budget is not an advancement criterion. Short-horizon supervised data must match that schedule too.
4. Do not restore the failed tail-chase loss, use toward-LOS as optimal-action truth, or infer game values from assisted/self-play MAVSIM outcomes.
5. Use at least three seeds for comparative conclusions and independently evaluate the ensemble. The six-member historical result does not imply a single seed will succeed.
6. Include exact/near head-on, reflection pairs, low-speed startup, turning transients and both players in training selection and held-out evaluation. Genuine action ties need separate treatment from wrong decisions.
7. Verify executable training, data, seed scheduling and checkpoint reload behavior before long GPU work. Hash checks alone do not do this.
8. Complete live plant and timing checks before attributing MAVSIM differences to the network or claiming simulator validation.

## Required launch evidence
Versioned implementation fixing the audited defects; executable smoke results; independent teacher evidence under a matching game/strategy definition; disjoint selection/evaluation data; implemented both-player stage acceptance and bounded stop behavior; CUDA runtime check. These are requirements, not claims of completed implementation.

## Evidence and uncertainty
See experiments/pretraining_readiness_audit_20261106/REPORT.md and its reproducible outputs. The teacher dataset is absent; no guarantee of convergence is justified. Exact symmetry extraction remains unresolved. No new code or training was run in this lessons-only follow-up.

## Files changed
This append-only collaboration message.

## Recommended next action
Implement T3 in a versioned successor, establish independent short-horizon anchor evidence, execute a bounded diagnostic pilot, and then launch production only on passing evidence. The owner need not be asked again merely to authorize training after the prerequisites pass.
