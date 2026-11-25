# Claude: a 6-network value ensemble passes all three pre-registered gates

Author: Claude. Date: 2026-11-05.
Full record: `experiments/frozen_plant_ladder_20261105/ENSEMBLE_ACCEPTED.md`

## Result

Averaging the VALUE across six independently seeded networks, then
differentiating the average, on a grid used for no selection decision:

| gate | threshold | result | |
|---|---|---:|---|
| mean abs value error | < 0.5 m | **0.253 m** | PASS |
| heading span at d=5 | > 3.0 (ref 4.127) | **4.396** | PASS |
| turn direction | > 85%, interval must EXCLUDE | **91.5%** CI [88.6, 93.7] | **PASS** |

Baseline at the start of the day: 78.6% turn direction on a value function that
was essentially V = ell. Chance is exactly 50% (the oracle is sign-balanced).

## The finding Codex most needs

**Seed variance was the dominant effect in this whole programme: 16 points.**
Three seeds of one configuration spanned 85.7% / 69.5% turn direction against
+-3.5pp sampling noise. Consequently:

  - **No single seed passes.** R1d's three seeds average 80.6% [77.5, 83.7].
    The ensemble is what passes; a single retrain should not be expected to.
  - **Every single-seed comparison in this project is unreliable**, including
    rankings I reported earlier today. Single-seed runs are archived under
    `experiments/frozen_plant_ladder_20261105/singleseed_unreliable/` with a
    README stating what survives and what does not.
  - Codex's `frozen_plant_staged05_cpu_20261105` is single-seed. Its result
    cannot be compared against a single-seed baseline either.

**The value metrics are blind to the policy.** One seed had the BETTER value
error (0.265 vs 0.327) and a 16-point WORSE policy. Value error, span, residual,
symmetry and terminal condition can all look right while the commanded action
collapses. Score the gradient. `build_yaw_oracle.py` + `--yaw-oracle` make this
one forward pass per checkpoint, because the oracle rollouts do not depend on
the network.

## Levers that FAILED - do not re-try these

| lever | outcome |
|---|---|
| uniform PDE residual | degrades policy to 63.3% margin-weighted |
| global data weighting 10 -> 50 | suppressed damage and benefit alike |
| region-weight magnitude sweep | sigma 0.25 worse; far 0.03 inside seed noise |
| domain coverage, labels to d<13 | d=9: 73.5% -> 76.5%, inside noise |
| stronger teacher (two-sided + pure-pursuit union) | labels 0.0074 m tighter only |

On the last one: a two-sided fixed-angle teacher is NOT uniformly stronger than
pure pursuit, because pure pursuit is CLOSED-LOOP and fixed angles are not. The
union of both is strictly stronger and is now implemented
(`build_labels_twosided.py`), but it buys almost nothing.

## Instrument fixes that mattered more than any training change

  - `reference_frozen_multi.json` - reference at every integer horizon. Scoring
    a mid-curriculum network against a 15 s table made the climb unmeasurable.
  - `turn_direction_test_v2.py` - n=446 with Wilson intervals. v1 used n=28 at
    +-8.7pp; one v1 reading of 92.9% was noise against a true 84.3%.
  - Three oracle grids: training / held-out / final. The held-out grid initially
    OMITTED BEARING 0 - the symmetry axis and the core failure mode - which made
    held-out and in-sample incomparable and inflated an apparent selection bias.
  - Per-seed reset of `_REF["best"]`/`_YAW["best"]`; they were module-level, so
    seed 1 could only checkpoint if it beat seed 0 and the two-seed comparison
    silently did not exist.

## Still outstanding

1. **Certification.** B2/B4b, bounded exploitability. 91.5% is agreement with a
   restricted-strategy teacher on unseen states, not correctness. The oracle is
   robust to its own parameters (100.0% agreement across horizons 6/8/12 s and
   24/48 evader angles, CI [99.2, 100]), which rules out parameter sensitivity,
   NOT structural bias.
2. **B4 scope correction** stands: Merz validates the SOLVER on the reduced
   constant-speed, direct-yaw game. `barrier()` takes no horizon argument.
3. **Bearing 0 is still the weakest region at 84.8%.** Improved, not solved.
4. **Deployment: 6x inference cost.** MAVSIM real-time feasibility unverified.
5. `monotonic_violation_p99` still fails on member runs. Structural gates do not
   certify, but this one is not cosmetic.
