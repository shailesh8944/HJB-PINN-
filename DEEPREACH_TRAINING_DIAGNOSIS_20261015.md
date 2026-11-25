# Diagnosis of repeated 1-second DeepReach failures

## Fixed problem definition

On 15 October 2026 the user confirmed `train_overnight.py` as the correct dynamics:
full theta_anneal damping, the coupled rigid-body-plus-added-mass matrix, and
effective-mass Coriolis. Those equations and constants were not changed.
Physics SHA256: `1974327de5f1c3b3b8a454d7d457cf3f39d0580c3a996130ab9328cc2dfea33c`.
Training and validation import the same module. The separate historical
no-Coriolis and rigid-body-only Coriolis implementations are not substitutes.

## Main finding

The strongest evidence is an objective/generalization imbalance. The average
uniform residual can improve while the operational low-yaw, approaching-state
residual worsens. This does not establish that uniform sampling is intrinsically
incapable of solving the problem, or that state dimension alone is the cause.

The failed 131,072-point checkpoint passed the uniform and oblique residual
gates, but failed head-on residual (0.05359 > 0.05) and obstacle p99
(0.01153 > 0.01). In 32,768 fresh opposite-heading states, the mean residual was
0.05270 (standard error about 0.00039), confirming that this was not solely an
unlucky original validation draw.

For opposite-heading states with separation at least 2 m:

| Diagnostic subset | Mean residual |
|---|---:|
| Approaching, X positive | 0.10307 |
| Separating, X negative | 0.00228 |

The failure persisted after perturbing heading, velocities, and yaw rates in
neighborhoods of those states. It is not confined to exactly psi=pi. These
are equation-residual diagnostics, not claims of collision or safe avoidance.

Across four fresh uniform batches, the uniform VI gradient had cosine
similarity -0.081 to -0.118 with the approaching-state residual gradient.
Thus an infinitesimal Euclidean step reducing the average VI loss would locally
increase the approaching-state error in each batch. Adam's actual update also
depends on its moments, so these cosines are diagnostic evidence, not an exact
prediction of each optimizer step.

## Additional contributors and limits of the diagnosis

- **Interior-time learning is incomplete.** Uniform residual rises from 0.01653
  in tau=[0,0.2) to 0.07335 in tau=[0.8,1.0), despite exact terminal values and
  passing initial-slope checks. The terminal condition is learned/enforced much
  better than its propagation through time.
- **Loss gradients do not track loss magnitudes.** In four diagnostic batches,
  the already-small weighted terminal-slope loss had gradient norms 75–92,
  versus 41–45 for the VI term. Slope/VI gradient alignment changed sign between
  batches. However obstacle/monotonic gradients at the final checkpoint mostly
  aligned with VI. The earlier single-checkpoint claim that structure penalties
  always oppose learning was too strong.
- **The VI loss can mask equation defects.** About 10.1% of fresh uniform points
  had V-ell < -0.01 but a more-negative V_tau-H; max() selected the smaller gap
  error. Their mean absolute PDE defect was about 0.331. This is conditioning of
  the residual objective, not an algebraic error in the VI or proof that every
  obstacle-active point must obey V_tau=H.
- **The correct dynamics are multiscale.** On the sampled state box, unforced
  yaw-acceleration magnitude had a 95th percentile around 17 rad/s^2. Matching
  the dimensionality of a published kinematic example does not match its
  function complexity. These accelerations are retained as part of the user's
  specified problem; their size alone does not prove training failure.
- **Hamiltonian sign/control implementation is not the identified defect.**
  On 100 independent double-precision probes, the closed-form Hamiltonian
  differed from the discretized ellipse search by at most 2.75e-5; the min/max
  ordering discrepancy was about 3.6e-15 and control-bound violation zero.

## Controlled interventions

The first screens used the same saved model, fresh Adam states, identical
uniform draw streams per comparison, and unchanged validation. The initial
four variants used 400 updates and 16,384 points; later conditioning screens
used 500 updates and 32,768 points. They are finite, single-initialization
experiments, not proof about asymptotic convergence or all random seeds.

Lower learning rate, output reparameterization, time-input reparameterization,
the historical near-terminal time-balanced VI, and a VI worst-tail term did
not pass every gate in their short screens. Reducing slope weight to 0.05
improved uniform residual to 0.03844 but worsened head-on to 0.06170. Smoothing
the slope/all residual losses, or adding a clipped-Hamiltonian evolution
auxiliary, also did not pass every check. None was silently promoted.

## Intervention with a passing 1-second screen

All states and times are still drawn uniformly, with the existing fixed
zero-time subset. Change only how the VI loss is aggregated:

1. Slow-yaw group: both |r_e| and |r_i| < 0.25 rad/s.
2. Other group: every remaining sampled state.
3. VI loss = 0.5 * mean(abs(residual) in slow group)
   + 0.5 * mean(abs(residual) in other group).

Under uniform yaw sampling in [-1.5,1.5]^2, the slow group occupies only
1/36 (2.78%) of the yaw-rate area. The original sample mean gives that group
about 2.78% of its weight; this experiment gives it 50%. All headings,
positions, and speeds remain uniformly sampled. No targeted state draws,
trajectory samples, or collision labels are introduced.

**This is a reweighted objective, not the unchanged published uniform-mean
DeepReach baseline.** It makes the relevant slow-yaw regime contribute enough
to learning while retaining the other states and the original validation.
Structure weight stays 0.1, slope weight 0.5, learning rate 5e-6, and tail
fraction 0.05. Collision radius, dynamics, and validation limits are unchanged.

After 500 matched updates:

| Metric | Original-loss control | Regime-balanced loss | Limit |
|---|---:|---:|---:|
| Uniform VI | 0.04759 | 0.04889 | 0.05 |
| Head-on VI | 0.05317 | 0.04856 | 0.05 |
| Oblique VI | 0.04164 | 0.04064 | 0.05 |
| Obstacle p99 | 0.00482 | 0.00716 | 0.01 |

The balanced candidate passed every existing check, and passed the same
validator on three fresh seeds 934701–934703. The unweighted control still
failed head-on. This supports the weighting intervention at 1 second; it does
not establish its reliability at longer horizons or across independent model
initializations. A separate 131,072-point, 2,000-source-point fixed-horizon hold
is used before promotion. Its outcome and final checkpoint are recorded below.

## Implementation and checks

- Added opt-in `--slow-yaw-weight` and `--slow-yaw-max` to gated and continuation
  trainers. Defaults retain the original objective. Empty groups fall back to
  the ordinary mean without resampling.
- Added configurable validation seed; default 81091 reproduces the saved
  candidate's metrics exactly. No limits, distributions, or operational
  encounter distances were changed.
- Corrected continuation metadata to record actual batch size, source count,
  learning rate, continuation source, and physics hash. Previously inherited
  metadata could claim 65k while the launch used 131,072 points.
- Checked weighted loss and gradient shares, default equivalence, empty-group
  behavior, compilation, and a two-step integration smoke. The deliberately
  undertrained smoke stopped at its failed gate as expected.

## Artifacts

- `outputs/deepreach_root_cause_audit_20261015/diagnosis.json`
- `outputs/deepreach_root_cause_audit_20261015/robustness.json`
- `outputs/deepreach_root_cause_audit_20261015/objective_alignment.json`
- `outputs/deepreach_root_cause_audit_20261015/failure_pattern.png`
- `outputs/deepreach_root_cause_audit_20261015/ablations.json`
- `outputs/deepreach_root_cause_audit_20261015/additional_ablations.json`
- `outputs/deepreach_slope_conditioning_screen_20261015/manifest.json`
- `outputs/deepreach_evolution_aux_screen_20261015/manifest.json`
- `outputs/deepreach_regime_balanced_screen_20261015/manifest.json`
- `outputs/deepreach_root_cause_audit_20261015/fresh_validation_screen.json`
- `outputs/deepreach_regime_balanced_confirm_hold_20261015/manifest.json`

The diagnostic scripts and all tested checkpoints are preserved alongside
these records. Operational encounter probes remain 2, 4, and 8 m. No 1.1/1.2 m
promotion checks were added.

## Confirmed outcome and progression

The separate 131,072-point hold passed every existing check at both update 250
and update 500. Its final checkpoint also passed every check on fresh seeds
945801, 945802, and 945803. This is replication of validation samples, not
independent neural-network initialization.

Accepted checkpoint:
`outputs/deepreach_regime_balanced_confirm_hold_20261015/regime_balanced/step00500.pt`.

| Original validation metric | Final held value | Limit |
|---|---:|---:|
| Uniform VI | 0.048224 | 0.05 |
| Head-on VI | 0.043807 | 0.05 |
| Oblique VI | 0.033357 | 0.05 |
| Obstacle p99 | 0.007131 | 0.01 |
| Initial slope uniform MAE | 0.011746 | 0.1 |

All remaining terminal, slope, periodicity, monotonicity, floor, disk and domain
edge checks passed. Full original/fresh results are in
`outputs/deepreach_root_cause_audit_20261015/fresh_validation_final_hold.json`.

The 1.5-second curriculum has started in
`hji9d-deepreach-regime-gated-1p0-to3.service`, using the same accepted physics,
uniform sampling, and regime weights. Its immutable output directory is
`outputs/hji_9d_deepreach_uniform_regime_balanced_gated_1p0_to3_seed0_20261015`.
The gated trainer can proceed through 0.5-second increments to 3 seconds only
when each final held checkpoint passes all existing checks. Source snapshots
and the launch arguments are saved there. The monitor
`monitor-regime-balanced-deepreach-to-3s` is active and stays quiet unless a gate
is accepted, training fails, or the run completes. Longer-horizon convergence
is not yet established.

## 1.5-second gate outcome — 2026-10-15 14:14 UTC

The run completed all 5,000 stage updates and stopped normally at the failed
1.5-second hold gate; it did not advance to 2 seconds. The last accepted
checkpoint in this regime-balanced progression remains the 1.0-second hold above.

| Metric | Arrival | Final hold | Limit | Hold result |
|---|---:|---:|---:|---|
| Uniform VI | 0.06593326 | 0.05924353 | 0.05 | Fail |
| Head-on VI | 0.05111185 | 0.04527145 | 0.05 | Pass |
| Oblique VI | 0.03936582 | 0.03631141 | 0.05 | Pass |
| Obstacle p99 | 0.00059433 | 0.00844255 | 0.01 | Pass |
| Monotonicity p99 | 0.00289315 | 0.00696153 | 0.01 | Pass |
| Periodic-heading maximum | 1.90735e-6 | 1.90735e-6 | 1e-5 | Pass |

All 14 other hold checks passed. Uniform VI improved by approximately 10.1%
during the hold but remains 18.5% above its acceptance limit. Head-on error
recovered to a passing value. This establishes incomplete HJI residual fitting
over the uniform domain as the immediate blocker; it does not establish a new
underlying cause or prove more updates would resolve it. Obstacle and
monotonicity errors increased while remaining within their original limits.

The service exited with status 0 and the manifest records `blocked_at_gate`.
The physics SHA256 still matches the confirmed value. No physics, sampling,
weights or validation limits were changed, and no recovery run was launched.
Arrival and hold checkpoints and their complete validation files remain in
the immutable run directory. The monitoring automation was deleted as instructed
for a failed hold gate.
