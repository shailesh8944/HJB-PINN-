# Step 6: 0.5-second horizon promotion

## Setup

Step 6 preserves the successful Step 5 formulation and sampler:

- exact terminal enforcement and time-balanced residual
- 50% uniform, 25% near-boundary, 25% encounter replay
- replay covers four encounter types and both 1.01-1.6 m and 4-8 m bands
- two seeds, batch 2,048, learning rate 1e-4
- unchanged 11-check validation gate

The 12,000-update schedule expands to 0.5 s over 6,000 updates, then holds at
0.5 s for another 6,000 updates.

## Result

Both seeds passed all checks at the 0.25 s midpoint. On first arrival at 0.5 s,
seed 0 exceeded only the obstacle 99th-percentile tolerance (0.01187 versus
0.01). Seed 1 exceeded that tolerance (0.01193) and the uniform VI mean (0.05172
versus 0.05). These were small arrival transients.

After the full-horizon hold, both seeds passed all 11 checks. Final head-on X=4
m slopes were -1.6244 and -1.5904 m/s against the exact -1.6000 m/s. Maximum
encounter slope errors were 0.0244 and 0.0224 m/s. Final obstacle p99 values
were 0.00923 and 0.00882, below the 0.01 limit.

The 0.5 s stage is eligible for promotion. The arrival transient demonstrates
that future stages must include a full-horizon settling phase; a continuously
expanding curriculum alone is not enough evidence of convergence.

Output: `output/exact_boundary_step6_encounter_replay_0p5_20260920`

## Next stage

Promote to 1.0 s with the same sampler, checks, two-seed requirement, gradual
curriculum, and explicit full-horizon hold. The production target remains 10 s.

