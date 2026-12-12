# Pursuer yaw-strength A/B result

The optional sign-preserving yaw-strength layer was tested in CKXR1L against
the same detected geometry as raw run V5LUPK: 4 m, bearing 0, relative heading
135 degrees, one 15 s horizon. Commands were active and all states remained in
domain.

| metric | raw V5LUPK | strengthened CKXR1L |
|---|---:|---:|
| minimum separation | 1.976 m | 1.975 m |
| mean absolute applied yaw | 1.115 N m | 1.743 N m |
| maximum applied yaw | 2.611 N m | 2.650 N m |
| final pursuer heading | +8.46 deg | +15.28 deg |
| initial wrong-side excursion | -32.35 deg | -37.30 deg |
| value-margin error | +0.365 m | +0.349 m |

The layer activated on all 22 policy samples and increased mean absolute yaw
by 56%, but minimum separation improved by only 1 mm. It strengthened both the
initial wrong branch and the later recovery. Therefore weak actuator magnitude
is not the limiting cause in this case; the learned branch/costate direction is.
Do not increase the gain further. Preserve this as a negative A/B diagnostic.

Artifacts:

- Raw: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_205326_symmetrised/`
- Strengthened: `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_210227_symmetrised/`
