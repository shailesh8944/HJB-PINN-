# 90° encounter warmup comparison

Both runs started from the same logged state: pursuer at (0,0), heading 0°, and evader at (4,0), heading 90°, with 4.000 m separation. They used the same diagnostic checkpoint, 20 s two-cycle operation, and no pursuit guard.

- 3 s warmup: cycle-1 final 2.270 m; minimum 2.268 m; final 2.517 m; no capture.
- 1 s warmup: cycle-1 final 2.284 m; minimum 1.085 m at 19.5 s; final 1.088 m; no capture.

The first cycles agree within 1.4 cm, showing that both controllers acted similarly. The second cycles diverge substantially. Therefore, reducing warmup removed the visual delay but does not by itself explain the outcome. The result exposes sensitivity to the simulator/controller timing or state reached at the horizon reset. Neither run captured, and the better repeat missed the 1.0 m radius by 8.5 cm. This pair must be reported as repeatability evidence, not as a successful validation.

![Comparison](figure_warmup_comparison.png)

## Steering qualification

The pursuer remained almost straight in the 1 s run: its final heading differed from its initial heading by only 1.09°. The near-capture occurred mainly because the evader turned back toward the pursuer path. It is therefore not evidence of a correct 90° intercept policy. See `STEERING_DIAGNOSIS.md`.
