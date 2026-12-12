# Fixed-horizon HJI recovery audit — 16 October 2026

## Scope

The user requested diagnosis and an improvement that permits progress beyond
the failed 1.5-second gate. The confirmed full damping, coupled mass and
effective-mass Coriolis dynamics remain unchanged. Physics SHA256:
`1974327de5f1c3b3b8a454d7d457cf3f39d0580c3a996130ab9328cc2dfea33c`.
The original validator, all acceptance limits, and operational probes at 2, 4,
and 8 m remain unchanged. Training uses uniformly drawn states and times,
with a uniform-state zero-time source subset. Regime weighting changes the
objective, not the sampling distribution; this is an experimental extension
of DeepReach rather than the published uniform-mean objective.

## Fresh diagnosis of the saved 1.5-second hold

Three fresh validation seeds (946101–946103) each failed only uniform HJI VI.
Their uniform errors were 0.059343, 0.058461 and 0.057183 against the 0.05
limit. This is a repeatable failure, not just the original validation draw.

A separate 65,536-point uniform diagnostic sample gave:

| Group | Count | Mean absolute VI residual | Share of total residual |
|---|---:|---:|---:|
| Both yaw rates below 0.25 rad/s | 1,820 | 0.026668 | 1.27% |
| Remaining yaw states | 63,716 | 0.059409 | 98.73% |
| All states | 65,536 | 0.058500 | 100% |

The slow-turning group still receives half the VI training weight. That helped
the earlier encounter checks but does not ensure sufficient progress over the
rest of the domain at longer horizons. The time-bin residual means were
0.02664, 0.05194, 0.05722, 0.06850 and 0.08815 for successive 0.3-second bins
through 1.5 seconds. Later times are the harder part of this checkpoint's fit.

On three 16,384-point diagnostic training batches, the two yaw-group gradients
had cosines from -0.45 to -0.58. Weighted structure gradient norms were about
44 versus 14–18 for uniform VI; weighted slope norms were 50–107. The combined
loss gradient had cosine -0.42 to -0.53 with the uniform VI gradient. These
local probes support objective conflict and penalty conditioning as testable
hypotheses. They do not prove that every Adam step increases uniform error,
or that any particular intervention will converge.

## Bounded matched experiment

Two fixed-1.5-second arms start from the identical preserved hold checkpoint,
identical saved random-generator state, and fresh Adam moments. Each uses up
to 500 updates, 131,072 points, 2,000 source points, learning rate 5e-6,
structure weight 0.1, slope weight 0.5, slow-yaw weight 0.5, and worst-5% tails.
Validation runs every 250 updates. The existing continuation trainer stops an
arm early if it passes; comparisons must therefore use matching update counts
when an arm stops early.

- Control: original L1 auxiliary penalties.
- Smoothed auxiliaries: smooth L1 with beta 0.01 for positive obstacle and
  monotonicity errors, beta 0.05 for source-time slope error. The VI loss itself
  is unchanged. Penalties remain nonzero for nonzero errors; their gradients
  become smaller near zero. All validator measurements remain raw errors.

The new continuation options default to zero smoothing, preserving the old
behavior. Their values and the reason for the experiment are written to each
configuration and manifest. Source snapshots are preserved. No horizon
promotion occurs in the comparison. Any promising candidate requires further
fixed-horizon confirmation and fresh validation before proceeding.

Artifacts: `outputs/deepreach_1p5_recovery_audit_20261016/`, including
`diagnosis.json`, `smoothing_gradient_probe.json`, `comparison.json`, both
arm logs, checkpoints, raw validation results, and `source_snapshot/`.

## Results and selected continuation

All three screens completed 500 updates from the same source and RNG state.
The third screen changed only the slow-yaw VI loss weight to 0.25, retaining
the original nonsmoothed auxiliary losses. All screens used fresh Adam.

| Arm, 500 updates | Uniform VI | Head-on VI | Oblique VI | Obstacle p99 | Failed checks |
|---|---:|---:|---:|---:|---|
| Original L1 control | 0.059106 | 0.044775 | 0.035600 | 0.004439 | Uniform VI |
| Smoothed auxiliaries | 0.057718 | 0.047230 | 0.035724 | 0.008186 | Uniform VI |
| Slow-yaw weight 0.25 | 0.061181 | 0.057441 | 0.046207 | 0 | Uniform and head-on VI |

Smoothing modestly improved uniform VI against the matched control, while
head-on and structural errors increased but remained below all original
limits. The 0.25 weight arm initially improved uniform VI at update 250,
then deteriorated by update 500; it is rejected. No arm passed the full gate.

Three additional fresh validation seeds 946131–946133 were evaluated for all
three endpoints. The smoothed candidate had lower uniform VI than the control
on each matched seed (0.055940/0.060016/0.054898 versus
0.056845/0.061387/0.055982). It failed only uniform VI on every seed; all other
checks passed. The 0.25-weight candidate failed uniform and head-on VI on every
seed. Full measurements are in `fresh_screen_validation.json`.

These results justify a bounded continuation of the smoothed candidate, not a
claim that the long-horizon convergence problem is solved. The selected run is
fixed at 1.5 seconds, limited to 3,000 further updates, checked every 500, with
all settings matching the smoothed screen. It explicitly preserves Adam
moments and RNG state rather than restarting the optimizer again. The new
`--resume-optimizer` option rejects incompatible auxiliary/regime loss settings.

Service: `hji9d-deepreach-smooth-aux-1p5-recovery.service`.
Directory: `outputs/hji_9d_deepreach_smooth_aux_1p5_recovery_seed0_20261016/`.
`launch.json`, source hashes and snapshots record the exact implementation.
Monitor: `monitor-smoothed-deepreach-recovery`.

The monitor must inspect every checkpoint, preserve all failures, and stop
without further tuning if the 3,000-update recovery budget is exhausted.
Passing the existing validator is followed by fresh seeds 946201–946203;
every check must pass before starting the 2-second stage. Only then may a new
immutable gated run progress toward 3 seconds in 0.5-second increments, using
the same smoothed objective and original gates. At 3 seconds, fresh seeds
946301–946303 are required. A later held-gate failure stops progression.

## Implementation verification

The auxiliary smoothing implementation is shared between continuation and
gated trainers, with both smoothing defaults zero to preserve prior behavior.
All changed training modules compiled. A deliberately tiny CPU gated smoke
run saved both arrival/hold validations and stopped at its first failed gate;
it did not advance. A CUDA continuation smoke run verified that every saved
Adam step counter advanced exactly from 500 to 501. An initial attempt to run
that CUDA checkpoint on CPU failed because CUDA RNG state cannot be restored
to a CPU generator; that test record is preserved, and production continuation
uses CUDA. Smoke models are not training candidates.

Byte comparisons confirmed that physics and the validator are unchanged from
the initial audit snapshot. See `integration_verification.json` for the checks.

## Recovery outcome — 16 October 2026, 04:08 UTC

The service finished normally (exit status 0) after all 3,000 authorized extra
updates. No saved checkpoint passed all checks. The manifest is
`blocked_after_structured_hold`; there was no horizon promotion and no new
training run was launched. The last accepted horizon of this progression
remains 1.0 seconds.

| Extra updates | Uniform VI (limit 0.05) | Obstacle p99 (limit 0.01) | Monotonicity p99 (limit 0.01) | Failed checks |
|---|---:|---:|---:|---|
| 500 | 0.057095 | 0.007824 | 0.005928 | Uniform VI |
| 1,000 | 0.056065 | 0.017193 | 0.010630 | Uniform VI, obstacle, monotonicity |
| 1,500 | 0.054334 | 0.012019 | 0.008674 | Uniform VI, obstacle |
| 2,000 | 0.055627 | 0 | 0.002378 | Uniform VI |
| 2,500 | 0.053730 | 0.001240 | 0.004139 | Uniform VI |
| 3,000 | 0.052553 | 0.011840 | 0.008684 | Uniform VI, obstacle |

The final uniform error improved about 8.9% from the recovery source's
0.057718, but remains 5.1% above its limit. Final obstacle violation is 18.4%
above its limit. Head-on (0.040653), oblique (0.030763), and all other final
checks pass. The 2,500-update checkpoint passes every structural and encounter
check but still fails uniform VI, so it is also not an accepted model.

The experiment demonstrates continued HJI improvement with fluctuating
constraint violations, rather than convergence to a simultaneously passing
solution within the authorized budget. It does not establish that further
updates would succeed. All six checkpoints and full raw validations remain
in the run directory. The confirmed physics hash is unchanged. No fresh-seed
promotion validation is triggered because there is no passing checkpoint.
The monitoring automation was deleted under its explicit exhaustion rule;
no automatic extension, retuning, or physics change is authorized by this run.
