# Reduced three-state ASV baseline and independent validation

## Scope

This is a methodology benchmark. The neural network is trained only from the
HJI variational inequality, terminal condition, and reduced dynamics. The
analytical Merz solution is loaded only after training. The ASV constants are
derived from the symmetry-corrected numerical plant; they have not been
validated against independent sea-trial measurements.

## Frozen baseline

The seed-0, 100,000-step run is frozen at
`baselines/symmetry_corrected_3state_seed0_100k`. The directory contains:

- the final checkpoint;
- the training manifest and complete log;
- analytical comparison figures and numerical metrics;
- a snapshot of every source and calibration file needed to reproduce it;
- Python, PyTorch, CUDA and GPU metadata;
- SHA-256 hashes for corruption and accidental-change detection.

All recorded hashes were verified after the snapshot was created. The final
checkpoint SHA-256 is
`0900b24ed1b035b477a7666d1d022d39d71f0419a979cebe9bb29e241bc3df54`.

## Seed-0 independent results

The test uses 250,000 new HJI points, 100,000 structural points, 100,000
horizon-nesting points, 23 analytical heading slices, and 128 closed-loop
near-boundary rollouts. None of these points were used during training.

| Check | Result |
|---|---:|
| Held-out absolute HJI-VI residual, mean | 0.008996 |
| Held-out absolute HJI-VI residual, P95 | 0.02302 |
| Exact terminal condition, maximum error | 0 |
| 23-heading analytical contour error, mean | 0.07136 m |
| Worst heading mean contour error | 0.16176 m |
| Reflection capture-class disagreement | 0.603% |
| Heading-boundary capture-class disagreement | 3.168% |
| Capture-set nesting loss over all horizon pairs | 1.037% |
| Closed-loop inside-set capture fraction | 70.31% |
| Closed-loop outside-set capture fraction | 6.25% |
| Closed-loop classification accuracy | 82.03% |

The zero contour agrees well with the analytical barrier. The larger raw-value
reflection and periodicity errors occur mainly away from `V=0`: their capture
classification disagreement is 0.603% and 3.168%, respectively.

The horizon test also distinguishes two quantities. The unrestricted value
can rise at many points far from the zero level set, but only 1.037% of the
held-out states incorrectly leave the predicted capturable set as the horizon
increases. This is still a real consistency defect and should be addressed
before the full nine-state run.

The rollout test is the strictest result. It starts just inside and just outside
the learned boundary and applies bang-bang pursuer and evader controls obtained
from the learned gradient. The 82.03% classification accuracy supports the
learned policy, but the 70.31% capture rate for inside near-boundary states is
not yet strong enough to treat the network as a safety certificate.

## Provisional acceptance gates for seeds 1 and 2

These gates were fixed before inspecting either additional seed:

- exact terminal maximum error: 0;
- held-out HJI-VI P95: at most 0.03;
- mean analytical contour error over 23 headings: at most 0.10 m;
- worst-heading mean contour error: at most 0.20 m;
- reflection capture-class disagreement: at most 1%;
- heading-periodicity capture-class disagreement: at most 5%;
- capture-set nesting loss: at most 2%;
- closed-loop classification accuracy: at least 80%;
- inside capture fraction: at least 70%;
- outside capture fraction: at most 10%.

Passing all three seeds will establish repeatability of the three-state
methodology. It will not constitute physical validation of the ASV parameters.

## Reproduction

Run the seed-0 independent validation with:

```bash
../.kcs-verification-venv/bin/python validate_baseline.py \
  baselines/symmetry_corrected_3state_seed0_100k/seed0_step100000.pt \
  --out results/independent_validation_seed0_100k \
  --device cuda --heldout 250000 --structural 100000 \
  --nesting 100000 --rollouts-per-class 64
```

The remaining seeds are trained and evaluated by
`run_multiseed_validation.sh`.
