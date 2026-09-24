# Step 4: 0.2-second horizon results

## Question

Does the successful Step 3 recipe extend from a 0.1 s horizon to 0.2 s without
changing the HJI formulation, architecture, validation limits, or sampling
mixture?

## Setup

- exact terminal enforcement, `V=ell+t*N`
- time-balanced HJI-VI residual
- 50% uniform and 50% near-boundary training states
- batch 2,048, learning rate 1e-4, seeds 0 and 1
- unchanged 11-check validation gate

Two bounded runs were made. The first used 3,000 updates and reached 0.2 s at
update 1,500. The second used 6,000 updates, reached 0.2 s at update 3,000, and
held that horizon for another 3,000 updates.

## Results

The 3,000-update run failed two checks for both seeds: maximum encounter initial
slope error and its small-time finite-difference counterpart. Final maximum
errors were 0.436 m/s for seed 0 and 0.246 m/s for seed 1, above the 0.2 m/s
limit.

The slower 6,000-update curriculum showed that the issue is not fixed by more
updates alone. Seed 0 briefly passed all checks at update 3,000 with 0.199 m/s
maximum error, then regressed to 0.231 m/s at update 6,000. Seed 1 measured
0.244 m/s at update 3,000 and regressed to 0.346 m/s at update 6,000. Average
near-boundary slope error remained low, around 0.010-0.015 m/s, and the uniform
VI residual improved during the hold.

This means optimization is improving average residual while allowing a small
worst-case encounter region to drift. The pass is not stable across seeds or
training time.

## Decision

Do not promote beyond 0.2 s and do not begin production-length training yet.
The next controlled experiment should preserve the Step 3 formulation and add
stability for the held-out worst-case encounter region. A suitable test is a
small replay/anchor component drawn from the fixed encounter validation family,
used as residual samples rather than direct slope labels. Compare against the
same 0.2 s checkpoints and retain all unchanged validation limits.

Outputs:

- `output/exact_boundary_step4_horizon_0p2_20260920`
- `output/exact_boundary_step4b_horizon_0p2_hold_20260920`

