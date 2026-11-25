# Saved-checkpoint comparison

18 diagnostic15s rollouts atdt.025, frozen plant, rolling1.3s, initial5m and178/180/182deg. Each seed controls both players; alternative evader uses the previously found3s feasible turning prefix then that seed's neural evader. Same prefix across seeds, no new optimization.

All three checked models capture in self-play at every tested heading. The alternative evader avoids capture through15s against all three responding pursuers and remains within domain.

180deg baseline capture / alternative minimum separation:
- Completed seed0:3.825s /1.807m.
- Completed seed1:3.800s /1.658m.
- In-progress seed2 saved stage3_step2000:4.025s /1.728m.

This is a shared weakness in the three checked snapshots, not merely seed1. It does not establish unavoidable capture, global optimality, or MAVSIM performance. Seed2 is not its final model. Initial values, complete spatial gradients and both controls are retained in checkpoint_comparison.json. Exact symmetric yaw remains essentially zero. Post-capture trajectory minima should not be used as performance metrics, especially after domain exit. Original head-on report documents timestep replay and plant/timing discrepancy.

Next unresolved work: inspect near-symmetry supervision and horizon incentives, rather than assuming selecting a different seed fixes the issue. No training/deployment changed.
