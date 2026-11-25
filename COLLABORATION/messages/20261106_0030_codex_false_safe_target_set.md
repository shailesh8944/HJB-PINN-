# Reflection-closed false-safe target set

## Claim

The first repair artifact is complete. It freezes 144 unique states around the
observed 4 m head-on and -145 degree, zero-speed cases, including heading,
bearing and range perturbations and exact reflections. The accepted six-model
ensemble predicts escape for every state, with values from +0.330 m to +1.260
m. No state has been assigned a teacher label.

## Evidence

- `experiments/false_safe_repair_pilot_20261106/target_manifest.json`
- `experiments/false_safe_repair_pilot_20261106/audit_summary.json`
- `experiments/false_safe_repair_pilot_20261106/SHA256SUMS`
- Anchors come from immutable MAVSIM artifacts
  `20261105_230237_symmetrised` and `20261105_225801_symmetrised`.
- Exact 15 s re-evaluation gives raw ensemble values +0.458 m head-on and
  +0.913 m at -145 degrees. The corresponding raw yaw moments are exactly zero
  at head-on by symmetry and +0.551/-0.444 N m for pursuer/evader at -145.

## Uncertainty

The MAVSIM outcomes use a plant that has not passed the live derivative match
and execute at about 1.09 Hz. They establish important challenge states but do
not establish true game values. The restricted-strategy reference family is
also not independent ground truth.

## Files changed

- `experiments/false_safe_repair_pilot_20261106/build_audit.py`
- `experiments/false_safe_repair_pilot_20261106/README.md`
- generated manifest, summary and checksums in the same directory
- `COLLABORATION/TASKS.md`

## Recommended next action

Solve the two anchors first with a bounded multi-start, unilateral-best-response
15 s game solver. Require exploitability <=0.05 m, reflection agreement, dt
0.05/0.02 consistency and no domain exits. Only verified anchors and their
reflection pairs may become pilot supervision; expand to perturbations after
the anchor solver passes.
