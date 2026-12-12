# Fresh full-9D dynamics foundation

This directory starts a new, independent physics lineage for the two-ASV 9D
differential game. It does not inherit a neural checkpoint and it does not
declare either historical Coriolis convention correct by assumption.

The audit compares:

1. rigid-body Coriolis from the identified force equations;
2. effective-mass Coriolis used by the historical DeepReach trainer; and
3. a symmetric effective-mass candidate required by the standard energy-based
   Fossen construction.

No HJI training may start from this directory until the model passes:

- symmetric positive-definite inertia;
- zero Coriolis power to numerical precision;
- exact port/starboard reflection equivariance;
- damping-power assessment over the declared velocity domain;
- actuator allocation and sign checks; and
- NumPy/PyTorch drift agreement.

The complete mandatory release sequence is recorded in
`PRETRAINING_ACCEPTANCE_GATE.md`. A failed gate blocks training rather than
being compensated by longer optimization.

The old no-Coriolis proximal run remains diagnostic evidence only.
