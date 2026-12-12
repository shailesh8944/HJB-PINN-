# Step 5: encounter replay at 0.2 seconds

## Why training was difficult

The nine-dimensional value function must represent position, relative heading,
two vessels' surge/sway velocities, two yaw rates, and time. Uniform sampling
spends very few points on the small encounter subsets that determine the
worst-case validation error. The previous near-boundary mixture emphasized
mostly head-on geometry, while the unstable worst-case probe was crossing at
1.1 m. More updates lowered average residual but allowed this sparse region to
drift.

States at 4-8 m are useful for learning approach dynamics, but at a 0.2 s
horizon they cannot reach the 1 m collision boundary. Training only at 4-8 m
would therefore make the task easier while removing the collision-critical
physics.

## Controlled change

The batch is now:

- 50% uniform over the full state domain
- 25% near-boundary head-on samples from 1.01-1.6 m
- 25% encounter replay across head-on, crossing, overtaking, and separating
  geometries, split between 1.01-1.6 m and the requested 4-8 m range

Replay states are ordinary HJI residual samples. No exact slope targets or
supervised slope penalty are used.

Everything else matches Step 4b: exact terminal enforcement, time-balanced
residual, 0.2 s horizon, 6,000 updates, batch 2,048, learning rate 1e-4, and two
seeds with the same unchanged 11-check gate.

## Result

Both seeds passed all 11 checks at 0.1 s, when first reaching 0.2 s, and after
the full 3,000-update hold at 0.2 s. Final X=4 m head-on slopes were -1.6019 and
-1.6068 m/s against the exact -1.6000 m/s. The final run is eligible for staged
horizon promotion.

Output: `output/exact_boundary_step5_encounter_replay_0p2_20260920`

## Horizon decision

The production target is reduced from 20 s to 10 s. Do not jump directly from
0.2 s to 10 s. Promote through bounded horizons while requiring both seeds to
pass at arrival and after a full-horizon hold. A reasonable next checkpoint is
0.5 s using the same replay mixture.

