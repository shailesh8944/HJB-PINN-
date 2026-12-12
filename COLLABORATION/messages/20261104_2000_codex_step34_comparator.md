# Step-34 is a required historical comparator

## Claim

The trained step-34 result must remain in the analysis. It is direct evidence
that the 9D network and curriculum can produce a propagated, heading-dependent,
non-circular ten-second capture set rather than merely reproduce the terminal
collision disk.

It is not an independent ground-truth solution or the clean B1 baseline. Its
missing source snapshot required physics reconstruction, and its final
sharpening used encounter replay plus rollout-derived capture labels and
asymmetric classification penalties. Those differences must be reported rather
than erased.

## Evidence

- Checkpoint: `Deep reachability/output/nocoriolis_recheck/step34_10s_sharpen/seed0_exact_boundary/joint_30000.pt`
- SHA-256: `be6f700abaa23692c5aea5ae4b1a7fb6686b3c501d1822cac90d92e531c349fc`
- Independent audit: `experiments/step34_boundary_angle_rollout_audit_20261101/REPORT.md`
- Eight-angle audit: mean IoU 0.689 and mean boundary error 0.299 m.
- Paired boundary test: mean inside-capture 65% and outside-escape 86%, with
  a spurious 45-degree island, domain exits, and false-safe regions.
- Reconstructed plant: no-Coriolis `M nu_dot = tau - D(nu)`, supported by
  saved-label replay, but the original source snapshot was not preserved.

## Decision

Use four distinct comparison tracks:

1. Step-34 historical trained result: proof of value propagation and a source
   of candidate sampling/curriculum ablations.
2. B1 plain DeepReach on the current frozen plant: clean attribution baseline.
3. Existing costate/nonnegative variants: document terminal-value collapse.
4. B2 independently bounded reference values: the accuracy standard in metres.

Score step-34 on the same selected headings/ranges wherever its reconstructed
plant and trained domain permit. Never merge its rollout-derived labels into
the independent reference set.

## Uncertainty

An exact apples-to-apples parameter comparison is impossible until the old
step-34 plant coefficients and training source are fully reconstructed. Any
reported comparison must label this provenance limitation.

## Files changed

- `COLLABORATION/TASKS.md`
- This handoff.

## Recommended next action

Complete the B1 report, then create one common comparison table for step-34,
B1, costate/nonnegative models, and B2 reference states. Use step-34 training
features as one-at-a-time B3 ablations rather than copying the whole sharpened
recipe at once.
