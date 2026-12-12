# Initial short-horizon pilot: failed screening

Non-deployment diagnostic. All six runs stopped at 0.5 seconds; none advanced. No checkpoint is accepted.

## Final checks after 2000 updates

| Variant | Seed | Held-out VI mean | Mean distance to sampled response interval (m) | Maximum pursuer response improvement (m) | Maximum evader response improvement (m) | False-safe anchors / 16 |
|---|---:|---:|---:|---:|---:|---:|
| pde | 0 | 0.0652 | 0.2540 | 0.1051 | 0.1338 | 5 |
| pde | 1 | 0.0801 | 0.3434 | 0.1051 | 0.1122 | 5 |
| pde | 2 | 0.0722 | 0.3179 | 0.0629 | 0.1239 | 5 |
| madr | 0 | 0.0831 | 0.3146 | 0.1015 | 0.1084 | 5 |
| madr | 1 | 0.0827 | 0.2972 | 0.1048 | 0.1159 | 5 |
| madr | 2 | 0.0885 | 0.3131 | 0.0681 | 0.1094 | 5 |

The sampled response interval is formed from finite searches against each current learned opponent, including self-play. It is not an independently certified value interval. A false-safe anchor means V > 0.05 m while a searched pursuer response against the learned evader achieves margin < -0.05 m at the finer time step. This demonstrates a policy/value inconsistency; it does not prove that an optimal evader could not escape.

Both variants passed exact terminal/reflection, payoff floor, sampled time monotonicity and selected-rollout domain checks. Maximum integration/control-rate refinement discrepancy across these final evaluations was below 0.007 m. Thus these numerical checks do not explain the approximately 0.3 m held-out discrepancy. Neither variant passed the VI or value screens; every run had five false-safe anchors.

## What this says about MPC

The small MPC arm did not improve mean held-out response-interval distance: 0.3083 m versus PDE 0.3051 m. Average maximum evader response improvement fell from 0.1233 to 0.1112 m, but remained above the 0.1 m gate; pursuer improvement was effectively unchanged. Three seeds and this tiny budget do not support a general claim about MADR.

Each MPC refresh contained only 24 states, eight at the full stage horizon. Final networks fitted the penultimate (1500-update) target datasets to 0.0021–0.0038 m mean absolute error. Poor held-out performance despite this fit suggests coverage/generalization deserves a controlled check. Targets refreshed at update 2000 received only one update; do not describe their fit as convergence. The follow-up changes only batch size to 768 (256 at full horizon), preserving optimizer, seeds, update budget and gates.

## Head-on evidence

An independent NumPy global-coordinate probe enumerated 25 two-segment strategies per player, including low, centre and full straight thrust plus both yaw extremes. At exact 4 m head-on, the evader chose minimum straight thrust in the restricted game at both zero and 0.8 m/s starts over 0.5, 1 and 1.5 s. Therefore the tested short-horizon strategy set does not establish that nonzero yaw is required. This is not a proof of feedback optimality or absence of a value cusp. See verification/anchor_audit.json.

## Implementation and provenance

A first implementation trial aborted at evaluation because the 181-degree anchor was outside the declared angular interval. It is retained as comparison_001/failure.json and is excluded from scientific comparisons. Corrected angle normalization and complete held-out evaluation were added to preflight. comparison_002 contains its exact source snapshot and passing preflight hash record. The independent global/relative state and payoff comparison errors were below 1.4e-10; model value/gradient/control checkpoint round trips were exact.

Production remains blocked. The old frozen source and launcher were preserved; the new diagnostic removes their reference-file dependency and uses per-run optimizers, explicit target checks and enforced stage gates. This does not authorize or repair the old production launcher.
