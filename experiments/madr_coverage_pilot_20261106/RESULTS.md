# MPC coverage follow-up: improved values, failed action/VI screening

Non-deployment. All three runs stopped at 0.5 s after 2000 updates. No checkpoint accepted.

| Seed | Mean distance to sampled response interval (m) | VI mean | Maximum pursuer gain (m) | Maximum evader gain (m) | False-safe anchors / 16 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.0715 | 0.0723 | 0.1038 | 0.1053 | 0 |
| 1 | 0.1103 | 0.0717 | 0.1049 | 0.1052 | 0 |
| 2 | 0.1323 | 0.0648 | 0.1166 | 0.0879 | 3 |

Mean response-interval distance fell from 0.3083 m with 24 targets per refresh to 0.1047 m with 768. The unchanged PDE baseline was 0.3051 m. These are finite-response validation discrepancies, not certified value errors. False-safe counts fell from 5 in every initial run to 0, 0 and 3. Seed 2 also failed sampled time monotonicity.

All seeds still failed the VI gate and pursuer action-improvement gate. Better value fits have not yet delivered adequate policy quality. At exact or near 1.4 m head-on, seeds 0 and 1 initially command approximately 5.23 N pursuer thrust and 30.47 N evader thrust; finite adversarial response searches improve both outcomes by about 0.105 m. This is a control-relevant derivative problem broader than yaw alone. No prescribed yaw floor or guidance law has been added.

The batch-size change is the sole training change; the follow-up is restricted to 0.5 s and reuses the matched initial PDE baselines. Validation anchors have now informed experiment design and must not be described as untouched final test data. Any future pass requires new blind evaluation.

Owner requested continuation. A separate matched run extends the update budget to at most 10000, holding this target batch, physics, model, seeds and gates unchanged: ../madr_hold05_pilot_20261106/. No evidence yet supports a 1 s or 15 s launch.
