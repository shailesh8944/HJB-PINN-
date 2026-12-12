# Horizon selection for the frozen vessel game

## Recommendation

Do not launch a15-second value-function training campaign merely to run15-second encounters. Use1.5 s as the existing baseline;3 s is the next practical candidate, and5 s a conditional comparison if it improves evasive/pursuit decisions. No optimal horizon has been established. No new training launched, no current training/deployment modified.

## Literature correction

MADR2510.18845v1 uses3 s for the Dubins benchmark and1 s for the drone game. The up-to500 s hardware experiment belongs to Dubins; the drone hardware discussion includes3-minute trajectories. The paper distinguishes raw MADR from MADR-FOLLOW. These are empirical long-duration outcomes, not proof of infinite-horizon optimality. Source https://arxiv.org/html/2510.18845v1 sectionsIV-D/E,V-A/B. Exact hardware time-coordinate handling is not fully specified there; do not claim the experiments prove a particular constant-horizon querying scheme.

The pinned released Dubins6D code also includes arena escape in its boundary objective (official/dynamics/dynamics.py2162–2200 in madr_official_review_20261106). Our vessel payoff is distance minus1 m and does not include physical arena walls. Identical opponents in open water have different pursuit opportunities from robots cornering each other in an arena. Directly transferring the number of seconds or capture rates is not justified.

## 1. Physical maneuver time

Using the unchanged current frozen nine-state plant, integrate33 cases: initial surge0,.4,.8 m/s; eleven constant ellipse controls at15-degree intervals from15 through165 degrees. Initial sway/yaw rates0. Equal controls on the two vessels allow integrating each vessel's yaw while preserving a simple relative reference. Accumulate inertial heading from yaw rate. Compare RK4 dt.005 and.01 over15 s.

Best observed time among these constant commands:

| Initial surge(m/s) | 30-degree turn(s) | 45-degree turn(s) | 90-degree turn(s) |
|---|---|---|---|
| 0.0 | 1.13 | 1.53 | 2.99 |
| 0.4 | 1.18 | 1.75 | 4.12 |
| 0.8 | 1.38 | 2.45 | 5.48 |

Two step sizes agree within.005 s on these minima. These are feasible constant-control maneuvers, not time-optimal turning bounds or measurements of the real vessel. The thrust/yaw tradeoff matters: maximum yaw moment alone is not always the fastest way to complete a large turn because surge changes the nonlinear response. The initial six-case plant_response.json contains selected commands; turn_envelope_dt*.json is the broader sweep used for this table.

The model remains the frozen no-separate-Coriolis lineage already used in training. Real-vessel/MAVSIM dynamics mismatch remains unresolved; these horizon choices are conditional on that plant.

## 2. Existing240-state horizon evidence

Recomputed from frozen_plant_ladder_20261105/reference_frozen_multi.json, including its stated caveat: pursuer pure pursuit/full surge versus best fixed evader ellipse angle. This is a restricted-strategy screen, not the game value. Distances3,4,5,6,8 m.

| Horizon(s) | Mean margin difference from15 s(m) | States with >.1 m difference | Capture-sign disagreements with15 s |
|---|---|---|---|
| 1 | .922 | 70.0% | 6/240 |
| 2 | .569 | 62.1% | 2/240 |
| 3 | .384 | 55.0% | 0/240 |
| 5 | .244 | 50.0% | 0/240 |
| 10 | .106 | 32.1% | 0/240 |

Thus3 s captured the capture/noncapture classification of this restricted screen, but did NOT reproduce its15-second separation margins. The historical15-second choice can matter for numerical long-horizon values; it is not evidence that15 s is necessary for every useful feedback controller. Source hash and summary in historical_horizons.json. Once used to select horizons, these cases are development evidence, not untouched tests.

## 3. New15-second closed-loop experiments

324 scenarios per integration step size:18 starting encounters x3 query horizons(.5,1,1.5 s) x2 clock modes(rolling and countdown/reset) x3 pairings(self-play and two cross-play roles). Run again at dt.02 after dt.04:648 total rollouts. Stop at capture or domain exit; do not simulate through contact.

Primary network: seed0 final1.5s checkpoint stage4_step8000. Reference opponent: seed1 stage2_step4000 (screening pass through1.1s). Both model hashes are saved. The reference always queries1.1s; only primary player's horizon changes in cross-play. All three primary query horizons use the same trained network, isolating query-time choice, not separate training budgets. Geometry includes head-on at2/4/8m with0/.2m lateral offset and speeds.4/.8, four crossing and two same-heading encounters. Cases are exploratory, small and partly symmetric. No unseen-state or optimality claim.

Rolling query results, capture counts out of18:

| Primary query horizon | Primary pursuer vs reference evader(higher better for primary) | Reference pursuer vs primary evader(lower better for primary) |
|---|---|---|
| .5 s | 12 | 12 |
| 1.0 s | 14 | 12 |
| 1.5 s | 12 | 10 |

Self-play capture counts12,12,10 respectively cannot rank both players simultaneously. All countdown/reset groups had12 captures, despite differences in minimum margins. Zero domain exits across all scenarios. Capture classifications agree between dt.04 and.02; largest minimum-margin difference.05913 m, so detailed margins are less robust than the classifications. Captures in rolling cross-play occurred as late as8.42 s, directly illustrating short-horizon feedback acting beyond its query horizon.

This does not prove1 s or1.5 s is optimal: primary/reference policies have residual errors, the sample is small, and3/5-second policies were not available for a controlled comparison. It does show that short-horizon policies can run15-second encounters and that increasing query horizon need not improve both players monotonically.

## How to choose the horizon without weeks of training

1. Finish the ongoing bounded1.5s training and final evaluation.
2. Benchmark fixed-lookahead online use separately from countdown/reset; preserve original deadline-based evaluation for finite-time value accuracy. Do not deploy a clock change silently.
3. Make3 s the next candidate only after profiling and freezing a total training/refresh budget. Do not blindly replicate6000-step/.2s stages to15 s. Current architecture normalization ends at1.5s; any extension must explicitly handle time normalization and validate checkpoint behavior.
4. Evaluate held-out15–30s encounters using cross-play, capture/time-to-capture, closest approach, domain exits and controlled initial yaw-rate/sway perturbations. Include finite-response tests; short self-play agreement is insufficient.
5. Compare5 s only if3 s demonstrably misses early maneuvers. Select the smallest horizon with reproducible, practically useful outcome improvement across seeds; quantify uncertainty and report both player roles.
6. A15-second value solution becomes justified when the research claim requires15-second capture-set/value accuracy, or comparative tests show shorter horizons miss material anticipatory actions. A15-second experiment alone does not justify it.

For intuition only, head-on straight motion with both speeds.8m/s gives time to a1m capture radius approximately(d-1)/1.6:1.875s at4m and4.375s at8m. Turning/acceleration change those numbers. This shows why encounter scale and maneuver time, rather than experiment duration, should guide horizon choice.
