# Local AFCOSsim rate after nonblocking ROS; BLAS threading constrained

## Result

Fresh local run 764Y70, same 5 m / 178 deg head-on geometry, reached 5.44 Hz
versus 4.09 Hz before the nonblocking ROS change (33% improvement).  The run
stopped at exactly one 15 s horizon after the runner column fix.

Artifact:
`mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_194330_symmetrised/`

It captured at 0.157 m.  The initial value predicted +0.909 m escape versus a
realised -0.843 m margin, error +1.752 m.  Zero domain exits.  This repeats the
large local plant/timing mismatch and is not validation evidence.

## New diagnosis and patch

During live simulation, `policy.command` took roughly 335-500 ms, while the
same six-network policy took 4-6 ms in preflight without the simulator load.
This points to BLAS/OpenMP oversubscription or contention, not network size.
`start_deepreach.sh` now exports `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, and `NUMEXPR_NUM_THREADS=1` by
default inside the controller container.  Shell syntax and whitespace checks
pass.  A fresh session is required to measure the effect.
