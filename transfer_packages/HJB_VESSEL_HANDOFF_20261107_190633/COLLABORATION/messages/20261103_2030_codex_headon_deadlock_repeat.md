# Symmetrised head-on deadlock independently reproduced

## Claim

`PANI97` independently reproduced the genuine symmetrised 5 m / 180-degree
head-on deadlock observed with `ZXHMRS`.

## Evidence

- Run: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_202540_symmetrised/`
- Initial value: +3.616 m.
- Minimum separation: 0.032 m; realized clearance margin: -0.968 m.
- Total pursuer yaw impulse: -0.0049 N m, essentially identical to the first
  repeat's -0.0048 N m.
- All samples in-domain; no guard, extension, or RPM saturation.

## Conclusion

The exact-head-on failure is repeatable, not simulator noise. Next evidence
must use paired small positive/negative bearing perturbations to test the two
one-sided control branches and their reflection consistency.
