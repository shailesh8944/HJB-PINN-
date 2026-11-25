# Genuine symmetrised 179-degree branch test

## Claim

`55VMAK` tested 5 m / 179 degrees. The one-sided yaw branch exists, but its
evader command is far too weak to prevent capture.

## Evidence

- Run: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_203149_symmetrised/`
- Initial evader port-minus-starboard command: -10.17 RPM (-0.160 N).
- Evader heading change: -0.0642 degrees; maximum yaw rate 0.000754 rad/s.
- Pursuer heading change: +1.3317 degrees.
- Minimum separation: 0.043 m; captured.
- Initial V: +3.616 m; realized margin: -0.957 m.
- All samples in-domain; no guard, extension, or saturation.

## Conclusion

The exact 180-degree failure is not explained only by branch ambiguity. At 179
degrees the correct one-sided branch becomes nonzero, yet its magnitude is
operationally inadequate. Run the reflected 181-degree case to test sign and
trajectory reflection before diagnosing costate magnitude versus plant/control
allocation mismatch.
