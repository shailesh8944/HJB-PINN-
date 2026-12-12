# Original and symmetry-corrected maneuver comparison

Source reviewed: `Deep reachability/Documents/MANEUVER_AUDIT.md` and its
machine-readable `output/maneuver_audit/metrics.json`.

## Exact matches

| Quantity | Maneuver audit | Three-state setup |
|---|---:|---:|
| Straight equilibrium speed | 0.7780101948 m/s | 0.7780101948 m/s |
| Positive steady yaw rate | +0.5106944025 rad/s | +0.5106944025 rad/s |
| Negative steady yaw rate | -0.3623069899 rad/s | -0.3623069899 rad/s |

The three-state setup therefore copied these simulated values correctly.

## Quantity that does not match a maneuver radius

The audit reports actual simulated turning radii:

| Turn | Audit radius |
|---|---:|
| Positive moment | 1.8629646404 m |
| Negative moment | 2.5039091870 m |

The three-state setup constructed

`R = U_straight/min(abs(r_plus),abs(r_minus)) = 2.1473783738 m`.

This is 14.24% smaller than the larger audit turning radius. It is not an
observed turning radius because it combines the straight-run speed with the
negative-turn yaw rate. During the negative turn the audit instead reports
`u=0.898569 m/s`, `v=-0.124726 m/s`, so the resultant turn speed is larger than
the straight equilibrium speed.

Consequently, the constructed `beta=1/R=0.4656841` differs from the value
`1/2.5039092=0.3993755` obtained using the larger audit radius by 16.60%.

## Interpretation

The PINN parameters match the audit's simulated speed and yaw rates exactly,
but the reduced constant-speed Merz model does not match either simulated turn
as a complete maneuver. The audit explicitly concludes that the hydrodynamic
model is asymmetric and lacks physical validation against measured vessel
data. The current result is therefore a reproducible model-derived diagnostic,
not an independently validated ASV analytical benchmark.

## Symmetry-corrected verification model

The verification-only override sets `Dy_u_absv=0` and `Dn_u_absr=0`. With the
same 12 N surge force and opposite `+/-1.2356379 N m` yaw moments, it gives:

| Quantity | Positive turn | Negative turn |
|---|---:|---:|
| Surge velocity | 0.9338867475 m/s | 0.9338867475 m/s |
| Sway velocity | +0.0946086283 m/s | -0.0946086283 m/s |
| Yaw rate | +0.4550997087 rad/s | -0.4550997087 rad/s |
| Resultant speed | 0.9386667404 m/s | 0.9386667404 m/s |
| Turning radius | 2.0625518373 m | 2.0625518373 m |

All reflection errors are zero at machine precision. These values define the
reduced analytical/PINN problem in `asv_problem.py`. The production
`config/vessel_config.yaml` is not modified by this override.
