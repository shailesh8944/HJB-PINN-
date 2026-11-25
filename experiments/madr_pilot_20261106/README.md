# Short-horizon adversarial MPC pilot

**Non-deployment diagnostic. Production remains blocked.** Authorized by the
owner on 2026-11-06 after discussion of the audit and MADR literature.

## Method and comparison

Matched from-scratch runs: PDE-only and PDE + two separate adversarial MPC
datasets, seeds 0, 1, 2. Both use a 3 x 512 SIREN, exact terminal distance,
nonnegative correction, reflection averaging and identical PDE collocation
streams. These architectural constraints are held constant, not new ablations.
The optimizer is newly created per run with constant learning rate; there is no
global learning-rate flag. The pilot time normalization is explicitly 1.5 s.

Training follows min(V_t + H, ell - V)=0 with negative remaining time.
The pursuer minimizes and evader maximizes the minimum separation margin.
Gaussian best-sample refinement searches each player's action sequence against
the opponent's state-dependent raw value-gradient feedback. The action set is
the full inscribed thrust ellipse, including its interior. There are three
piecewise-constant segments. The first MPC collection is after 500 PDE updates.
Targets are refreshed every 500 updates, never exceed the current horizon,
and are used only after detached validation. Both target losses are mean
absolute value errors, summed with weight 10. This weight is a prespecified
pilot setting, not an established optimal choice.

Reference: https://arxiv.org/html/2510.18845v1 . This is a **MADR-style adaptation**,
not an exact reproduction: exact/nonnegative/reflection architecture, RK4,
three-segment controls, sampling distribution, budgets and stage gates are
project choices. Full short-horizon rollout targets avoid learned terminal
bootstrapping in this pilot. No MADR-FOLLOW filter or guidance-law imitation.

## Acceptance and limits

`experiment.json` is the only parameter source. The stages are 0.5, 1.0 and
1.5 seconds. Evaluate at 1000 and 2000 updates. A passed stage may advance;
a failed first check holds the same stage, and a failed last check stops that
run. Previously accepted horizons are retested. No automatic extension to 15 s.

Held-out anchors include near-capture states (where short horizons matter),
the historical 4 m geometries, startup from rest, near/exact symmetry and
turning transients. Both players are evaluated against a fixed Sobol library
with more candidates/segments than training and a distinct search method.
Time-step refinement replays the chosen responses at 0.02 versus 0.05 seconds.
It includes effects of feedback update rate and discretized segment boundaries.
Value-response distances, both players' response improvements, false-safe
counterexamples, physical-domain exits, terminal/reflection, VI, payoff floor
and monotonicity all gate advancement. Thresholds are engineering screens.

Finite searched responses are NOT certified lower/upper game-value bounds.
The independent NumPy global-coordinate anchor matrix is a separate finite
open-loop game and cannot establish feedback optimality or a true-value cusp.
No yaw-sign pass rate is claimed where actions are nearly indifferent.
The exact head-on smooth-symmetry representation issue remains unresolved.
MAVSIM plant/timing validation is outside this offline pilot.

## Verification and persistence

The four inherited physics/network modules retain their original hashes.
`source/preflight.py` rejects empty, NaN, out-of-domain and future-horizon
targets; missing/NaN/failed gate metrics; tests both-player search replay and
control limits; cross-checks global/relative dynamics; verifies exact value,
gradient and action checkpoint round trips; and generates restricted anchor
diagnostics. Training requires a passing source/config-hash-matched preflight.
There is no external reference-file requirement or supervised 15 s pretraining.
Checkpoints embed model architecture, wrapper settings, optimizer, run config
and stage decisions. Existing result directories cannot be overwritten.

Run with this experiment's isolated `runtime/bin/python`:

```bash
runtime/bin/python source/preflight.py
runtime/bin/python source/train_pilot.py --out runs/comparison_001 --device cuda
```

Per-run results, per-checkpoint evaluations and progress are saved even when a
stage fails. A failed run is evidence, not permission to relax thresholds after
seeing its results. Subsequent changes require a separately named comparison.
