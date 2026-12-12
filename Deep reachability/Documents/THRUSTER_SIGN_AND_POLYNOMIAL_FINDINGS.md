# Thruster sign correction and polynomial asymmetry

## Corrected actuator convention

The documented body axes are x forward, y starboard, z down. The forward-facing port thruster is at y = −d and the starboard thruster at y = +d. From moment = position × force:

```
tau_u = F_port + F_stbd
tau_r = d * (F_port - F_stbd)
F_port = tau_u/2 + tau_r/(2*d)
F_stbd = tau_u/2 - tau_r/(2*d)
```

With d = 0.21 m, a 6 N port-only force produces +1.26 N m; a 6 N starboard-only force produces −1.26 N m. Positive yaw is bow-to-starboard.

The previous forward allocation reversed this moment. Several inverse allocators used the same reversed convention, so desired yaw commands could still produce the intended simulated yaw while reporting the wrong physical thruster. Both forward and inverse mappings are now corrected.

Changes cover the simulator allocator, waypoint controller, NumPy/Torch APF allocation, HJI force-limit checks, active standalone training checks, and maneuver command generation. Positive maneuver differential now means F_port − F_stbd. The root comparison script follows the same convention. Documentation sources have been updated. Historical graphs, archived snapshots, and previously generated PDFs have not been rewritten.

Deep reachability's Hamiltonian and drift use generalized surge force/yaw moment. Their equations do not need a sign reversal: the identical-thruster feasible set is unchanged by swapping physical port/starboard allocation. Coriolis settings and hydrodynamic coefficients were not changed by this correction. Existing generalized-moment maneuver curves retain their interpretation; their old physical thruster labels were reversed.

## Confirmed root cause of the polynomial asymmetry

For a port–starboard symmetric vessel, reflecting the motion requires

```
X_D(u,-v,-r) =  X_D(u,v,r)
Y_D(u,-v,-r) = -Y_D(u,v,r)
N_D(u,-v,-r) = -N_D(u,v,r)
```

Two current basis functions violate these requirements:

| Component | Fitted term in D | Why it violates symmetry |
|---|---|---|
| Sway | +5.81447 * u * abs(v) | Does not change sign when sway/yaw reverse |
| Yaw | −0.209728 * u * abs(r) | Does not change sign when sway/yaw reverse |

Since D is subtracted, at positive surge these produce a negative sway-force bias and positive yaw-moment bias in both reflected states. Both biases influence yaw through the coupled mass matrix. Setting reference speed U=0 does not remove them because the actual speed u remains nonzero.

The other implemented polynomial terms have the required reflection parity. For example, abs(v)*v and abs(r)*r do reverse sign; u*abs(v) and u*abs(r) do not. Coriolis itself preserves this reflection symmetry. The off-diagonal sway/yaw inertia entries also preserve it, so correcting the thruster sign cannot repair the polynomial's asymmetry.

## Evidence from coefficient-isolation runs

All tests use U=0, initial surge 0.8 m/s, total thrust 12 N, and yaw moments ±1.2356379 N m. Radius pairs below correspond to equal and opposite moments; both turns settle.

| Sandbox polynomial | Coriolis ON radii (m) | Coriolis OFF radii (m) |
|---|---:|---:|
| Original | 1.863 / 2.504 | 4.747 / 8.745 |
| Remove only u*abs(v) sway term | 2.020 / 2.107 | 6.040 / 6.234 |
| Remove only u*abs(r) yaw term | 1.897 / 2.441 | 4.829 / 8.628 |
| Remove both | 2.063 / 2.063 | 6.137 / 6.137 |

Removing both produces exactly mirrored full turning trajectories and zero reflection error over the tested random states, with Coriolis either ON or OFF. The sway term dominates the observed difference at this operating point.

This establishes the cause in the implemented polynomial. It does not establish why the original fit included those terms: the identification code/data are still needed to distinguish intentional vessel asymmetry, incorrect regressor mapping, or an unconstrained fit. The supplied equations (7)–(9) alone do not establish the provenance of these extra absolute-value terms.

No fitted coefficient has been deleted or changed. If a symmetric vessel model is intended, review and refit its basis under the reflection constraints. Simply replacing abs(v) by v or abs(r) by r is not a justified correction: uv and ur terms already exist and their coefficients would need reconciliation.

## Verification of the sign fix

- Six regression tests pass: geometric moment from r × F, isolated-thruster initial turn directions, inverse allocation including saturation, NumPy APF, Torch APF, and signed maneuver differential.
- 2,000 sampled HJI controls respect both force limits and reconstruct the requested yaw moment with the corrected allocation.
- Existing Deep reachability Isaacs checks: maximum sampled Hamiltonian error 5.93e-6, min–max discrepancy 3.56e-15, force-bound violation zero.
- One-second maneuver smoke test: positive differential (port 1.2 kgf, starboard 0.6 kgf) gives +14.27° heading; negative differential gives −14.05°. The residual magnitude difference is consistent with the unchanged polynomial asymmetry.

Run the regression tests from the repository root:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_thruster_mapping.py' -v
```
