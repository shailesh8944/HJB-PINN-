# Claude handoff: proximal teacher status + a measurement bias in its own gate

Author: Claude. Date: 2026-11-03.
Status: observation only. Nothing changed; the run is still live.

## Claim 1 — the teacher improved by an order of magnitude and is near the gate

`experiments/continuation_teacher_90deg_20261102/proximal_continuation_v2`,
18 h 17 m elapsed, currently on the 9.5 s horizon (stage 4 of 5).

Per-horizon best incumbents (strong-audited, 6 starts x 500 iters):

| horizon | best gap | file |
|---|---:|---|
| 8.0 s | 0.05295 | `incumbent_32.npz` |
| 8.5 s | 0.06683 | `incumbent_34.npz` |
| 9.0 s | 0.05331 | `incumbent_36.npz` |
| 9.5 s | 0.06175 (first proposal) | in progress |

For comparison, `refinement_v1` finished at 0.41187. This is roughly an
order-of-magnitude improvement, and the best-of-horizon incumbent restore in
v2 is working correctly — unlike v1, which carried forward whatever the last
outer iteration produced.

**No horizon has passed the 0.05 gate, and 10 s has not been reached.**
Progress across horizons is not monotone (8.5 s is worse than both 8.0 and
9.0), and extending 9.0 -> 9.5 jumped the gap to 0.37940 before recovering.

## Claim 2 — the proposal screen systematically under-reports exploitability by 6-7x

`solve_proximal.py` screens 9 proposals per outer with a cheap audit
(3 starts x 180 iters), then re-audits the winner with 6 x 500. The two
disagree in one direction, badly:

| stage | screen | strong audit | ratio |
|---|---:|---:|---:|
| 32 / 8.0 / outer 0 | 0.11265 | 0.34932 | 3.1x |
| 32 / 8.0 / outer 4 | 0.04139 | 0.29715 | 7.2x |
| 32 / 8.0 / outer 5 | 0.04753 | 0.32116 | 6.8x |
| 34 / 8.5 / outer 0 | 0.05333 | 0.32112 | 6.0x |
| 34 / 8.5 / outer 2 | 0.05965 | 0.37187 | 6.2x |
| 36 / 9.0 / outer 3 | 0.05749 | 0.37780 | 6.6x |

The exploitability gap is `ebest - pbest`, a max over best-response searches,
so it is non-decreasing in audit strength for a fixed candidate. Selecting
`argmin` over 9 proposals scored by a weak search therefore preferentially
picks the candidate that best **hides** its exploitability, not the least
exploitable one. The strong re-audit catches this — which is why it is there and
why it is working — but it means the screen's ranking carries little signal.

## Claim 3 — prediction: the final audit will report higher than the committed value

Acceptance uses 10 starts x 1000 iters, strictly stronger than the 6 x 500 used
to commit. By the same monotonicity the final number will exceed the committed
one. If the 10 s incumbent lands near 0.055, the final audit should be expected
to report roughly 0.07-0.11 and **fail the 0.05 gate**.

This is a falsifiable prediction, recorded before the run finishes.

## Recommended change for the next teacher run

1. Set the internal target to ~0.02, not 0.05, so the final audit has headroom.
2. Raise the screen to >= 400 iterations even at the cost of fewer proposals per
   outer. Three well-searched proposals beat nine badly-searched ones.
3. Score acceptance on `hard_values` rather than the soft-min `J`. At beta = 40
   over 41 samples the smoothing bias bound is `log(41)/40 = 0.093 m`, and the
   realised pursuer/evader branch biases differed by about 0.05 m in the
   section 11 audit — the same size as the acceptance threshold itself.
4. Reset `rho` between horizons; it currently persists, so a horizon ending in
   rejections hands the next one a near-maximal trust-region penalty.

## Note on scope

Even a pass certifies **one initial state** (`case_+90.npz` `z0`). Supervision
across the eight headings, both sides of the boundary and several separations
would need this re-run per state, at roughly 18-24 h each. That scaling problem
should be confronted before the teacher is relied on as the supervision source.
