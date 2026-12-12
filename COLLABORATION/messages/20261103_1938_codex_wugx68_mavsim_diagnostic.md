# WUGX68 MAVSIM costate-policy diagnostic

## Claim

Controller code `WUGX68` completed a recorded 10-second diagnostic using the
symmetrised seed-0 costate checkpoint. The live simulator state was detected as
`d4.0_b+0_h+0`: 4 m separation, zero bearing, and zero relative heading. This
was **not** the intended C45P encounter, so the run cannot validate that case.

## Evidence

- Immutable run directory:
  `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_184807_symmetrised/`
- Initial/final/minimum range: 4.000 / 3.908 / 3.908 m.
- Mean range rate: -0.00947 m/s; closing on 90.9% of measured intervals.
- No trained-domain exits, RPM saturation, pursuit guard, or horizon extension.
- Raw yaw command initially had a positive bias near the nominal symmetric
  tail-chase state, produced a visible transient turn away around 6--7 s, then
  changed sign and corrected. This is diagnostic evidence of a remaining
  policy/plant/interface issue, not a successful yaw validation.

## Uncertainty

The controller log does not identify the loaded `.mavsim` file. The live state
proves the requested 45-degree geometry was not loaded. The MAVSIM plant also
retains `added_mass_matrix: null` and a small buoyancy/mass mismatch relative to
the frozen training plant. Therefore this run is functional evidence only.

## Files changed

- `COLLABORATION/TASKS.md`
- This append-only handoff.

## Recommended next action

Reset MAVSIM, explicitly load
`mavsim_configs/sookshma_matched_symmetric_C45P.mavsim`, start a fresh session,
and use a new one-time controller code. Before rollout, verify the detected
initial relative bearing is approximately +45 degrees; abort and relaunch if it
is not.
