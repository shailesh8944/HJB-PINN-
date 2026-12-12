# Batched dual branch selector

The dual selector now propagates the four pursuer/evader yaw combinations once
and evaluates all four values in one batched six-network call. It preserves the
audited sequential decision rule exactly: pursuer compares raw/flip against the
raw evader and minimizes V; the evader then compares raw/flip against the
selected pursuer and maximizes V. Threshold remains 0.20 m.

Batched value output matches scalar value output with maximum error 0.0 over
32 random in-domain states. Controller preflight passes. Six-call preflight
wall time was 0.20 s dual versus 0.16 s raw, so the selector adds roughly 7 ms
per call in this test. The earlier attribution of online rate falling from
1.58 to 0.51 Hz solely to selector compute was too strong; WAN dispatch and
run-to-run server timing dominate and require direct wall instrumentation.

Files changed: `mavsim_deepreach_controller/deepreach_policy.py`,
`mavsim_deepreach_controller/deepreach_controller.py`.
