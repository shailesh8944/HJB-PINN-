# 179/181-degree reflected branch pair

## Claim

The genuinely symmetrised policy selects correctly reflected yaw signs at 179
and 181 degrees, but both evader commands are far too weak and both runs
capture. The weakness is present in the commanded action, before simulator
dynamics, and is consistent with smoothing a nonsmooth branch near head-on.

## Evidence

| Metric | 179 deg (`55VMAK`) | 181 deg (`5P0E77`) |
|---|---:|---:|
| Initial evader port-starboard RPM | -10.17 | +9.34 |
| Mean absolute RPM difference | 2.90 | 2.78 |
| Evader heading change | -0.064 deg | +0.070 deg |
| Pursuer heading change | +1.332 deg | -1.172 deg |
| Minimum separation | 0.043 m | 0.290 m |
| Outcome | capture | capture |

Runs:

- `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_203149_symmetrised/`
- `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_203454_symmetrised/`

Both initial values were approximately +3.62 m. All states remained in-domain;
there was no guard, extension, or saturation.

## Interpretation

Reflection equivariance is working. The issue is magnitude: the initial evader
force differential is about 0.15 N, corresponding to roughly 0.03 N m yaw
moment, below 1% of the available differential-thrust yaw authority. A smooth
reflection-invariant network forces the odd yaw costate to zero at exactly 180
degrees and makes it grow continuously for small angular perturbations. If the
true viscosity solution has a cusp, its optimal bang-bang branch changes sign
discontinuously instead. The learned smooth costate rounds that cusp, producing
small actions near head-on and collision.

MAVSIM/training-plant mismatch may alter the achieved yaw response, but it
cannot explain why the requested differential thrust is already tiny.

## Recommended next action

Audit raw costates and Hamiltonian action margins versus relative heading on a
fine 170--190 degree sweep. Compare the network gradient with one-sided finite
differences of the value. Then implement a separately labelled set-valued
control extractor that selects one one-sided branch when the value is
nondifferentiable; do not hide it as ordinary gradient symmetrisation.
