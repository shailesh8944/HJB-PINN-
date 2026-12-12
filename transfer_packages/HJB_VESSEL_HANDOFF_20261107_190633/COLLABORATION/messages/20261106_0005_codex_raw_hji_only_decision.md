# Journal evaluation restricted to raw HJI feedback

## Claim

The project owner rejected controller assistance for the journal result. All
future journal boundary and policy validation will use only the neural value,
its gradient, the pointwise HJI Hamiltonian min-max action, and the fixed
physical thruster allocator.

## Evidence classification

Runs using the value branch selector, branch hysteresis, pursuit guard,
pursuer yaw-strength layer, danger-yaw assist, or evader minimum-yaw hold are
diagnostic only. In particular, IW5H2N and A2D4PB expose false-safe value and
gradient failures but are not HJI-policy performance results.

## Uncertainty

The accepted ensemble has not yet demonstrated reliable raw-HJI closed-loop
actions in MAVSIM and lacks bounded-exploitability certification. Plant
matching also remains incomplete.

## Files changed

- `experiments/controller_to_training_integration_20261105/PLAN.md`
- `COLLABORATION/TASKS.md`
- this append-only handoff

## Recommended next action

Run a raw-policy audit over the frozen problematic states, diagnose value and
gradient errors separately, complete the MAVSIM derivative match, then perform
a bounded training pilot targeted at the verified failures. Do not launch a
long production run until the raw-policy gates pass.
