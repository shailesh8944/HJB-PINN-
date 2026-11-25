# Full-horizon head-on run: value function accurate to 16 mm

Code 8LRN0H, 2026-11-05. Scenario detected `d5.0_b+0_h+178` (5.00 m, bearing
+0.0 deg, relative heading +178.0 deg) - the head-on geometry that has been this
project's core failure mode.

Model: 6-network value ensemble, symmetrised, `horizon_s = 15.0`.

## The fix that mattered was the run length, not the model

`run_scenario.sh` hardcoded `DEEPREACH_RUN_S=10.0`, left over from the 10 s
step34 export. Against the 15 s ensemble that stopped the policy with
**remaining_s = 5.1 s still on the clock**, discarding the final third of the
learned horizon - the endgame, where `V -> ell` and the value is sharpest.

| | Y7JEC6, 10 s (truncated) | 8LRN0H, 15 s (full horizon) |
|---|---:|---:|
| policy samples | 9 | 14 |
| min separation | 2.757 m | 1.942 m |
| V predicted margin | 0.923 m | 0.926 m |
| actual margin | 1.757 m | 0.942 m |
| **value error** | **-0.835 m** | **-0.016 m** |
| cumulative pursuer yaw | +1.91 N.m | +4.93 N.m |

For context, the same head-on geometry two days ago: `V = +3.639` against a true
value near -0.09, i.e. **false-safe by about 3.5 m**, with a near-zero
0.159 N.m yaw dither and a deadlock.

`run_scenario.sh` now derives the run length from the model's own `horizon_s`,
so this cannot silently mismatch again.

## "No capture" is the CORRECT outcome here, and it was predicted

The value function said the evader escapes with ~0.93 m to spare; it escaped
with 0.942 m. The reference table's `V ~= -0.09` (marginal capture) is the
RESTRICTED-STRATEGY teacher's estimate, with a pursuer limited to a fixed yaw
sign and an evader to a fixed thrust angle. In closed-loop play the evader is
far stronger than that teacher and escapes. Treating the teacher as truth and
the network's disagreement as error was the wrong way round.

## Both players behave sensibly

    evader: sum tau_r -14.280 N.m, mean |tau_r| 1.079 of 2.650
    evader heading 178.0 -> 84.6 deg  (-93.4 deg evasive break)
    pursuer yaw 0 -> -17.8 -> +2.5 deg, cumulative +4.93 N.m, 5 switches
    separation 5.000 -> 1.947 m, then flat

The evader holds a sustained turn off the collision course; the pursuer
counter-turns to track; the gap stabilises. An earlier suspicion that the evader
was driving INTO the pursuer was an artefact of the truncated run, where its
break had not yet developed.

## Limits

1. **Self-consistency is not optimality.** Both vessels derive their commands
   from the same value function, so this is self-play. A weak pursuer paired
   with a correspondingly pessimistic value is also self-consistent. The 16 mm
   agreement shows the value is consistent with the play it induces - necessary,
   not sufficient. Bounded exploitability (board B2/B4b) still certifies.
2. **The loop runs at ~1.00 Hz despite `--rate 10`.** Prior runs: 1.5-2.2 Hz.
   Not compute - the 6-member ensemble costs 2.36 ms/call, 42x headroom at
   10 Hz. Every MAVSIM conclusion in this project is rate-limited, and with
   ~14 decisions per engagement the policy is effectively open-loop between
   updates. This is now the largest integration defect.
3. **One scenario, one run.** Do not generalise from it. A battery across
   geometries is needed.
