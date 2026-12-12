# Step 7: 1-second horizon gate

## Setup

The successful encounter-replay method was promoted from 0.5 s to 1.0 s using
18,000 updates per seed: 9,000 curriculum updates and a 9,000-update hold. The
sampler, model, residual, optimizer, and 11 validation limits were unchanged.

## Result

Both seeds retained exact terminal geometry and accurate encounter derivatives.
Final X=4 m head-on slopes were -1.5908 and -1.5970 m/s, and maximum fixed
encounter slope errors were only 0.0397 and 0.0357 m/s.

Both seeds nevertheless failed the same four global checks after the complete
hold:

- uniform VI mean: 0.06391 and 0.06350, limit 0.05
- head-on VI mean: 0.05786 and 0.05289, limit 0.05
- obstacle violation p99: 0.02631 and 0.02565, limit 0.01
- monotonicity violation p99: 0.01821 and 0.01766, limit 0.01

This is reproducible across seeds and is not a sparse encounter-sampling issue.
The network learns terminal-time physics but does not yet represent the global
one-second VI accurately enough.

## Decision

The 1 s gate failed, so the requested 2 s experiment was not started. Starting
2 s after a failed 1 s gate would violate the staged protocol and make a later
10 s result difficult to trust.

Output: `output/exact_boundary_step7_encounter_replay_1s_20260920`

The separate 10 s offline package is implemented for future use, but remains
experimental and should not be treated as validated until this gate is fixed.

