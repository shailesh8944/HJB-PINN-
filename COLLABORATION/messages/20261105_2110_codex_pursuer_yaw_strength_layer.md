# Sign-preserving pursuer yaw-strength layer

## Claim

The existing MAVSIM DeepReach controller now has an optional, explicitly
logged pursuer yaw-strength layer for controlled A/B diagnosis. It multiplies
the learned yaw-moment magnitude by a configurable gain, applies a configurable
minimum magnitude, preserves the learned sign exactly, and saturates at the
T200 differential-thrust yaw authority. It does not use line of sight and does
not repair a wrong learned branch.

## Configuration

- `DEEPREACH_PURSUER_YAW_STRENGTH=1` enables it.
- `DEEPREACH_PURSUER_YAW_GAIN=1.75` is the default gain.
- `DEEPREACH_PURSUER_MIN_YAW_NM=0.60` is the default active floor.
- Default operation remains disabled.

The CSV adds `pursuer_yaw_strength_active`. Raw and applied yaw moments remain
separately recorded.

## Evidence

Python compilation, shell syntax, the real controller preflight, sign
preservation, and yaw saturation checks pass. Preflight policy time was
6.31 ms for the six-network ensemble.

## Interpretation limit

Any enabled run is a tracking-layer diagnostic, not raw DeepReach validation.
If the learned yaw sign is wrong, this layer strengthens the wrong command.
Raw and strengthened runs must therefore be compared on identical geometry.

## Files changed

- `mavsim_deepreach_controller/deepreach_controller.py`
- `mavsim_deepreach_controller/start_deepreach.sh`
- `COLLABORATION/TASKS.md`

## Recommended next action

Repeat the same 45-degree, 4 m setup once with the layer enabled, then compare
minimum separation, applied yaw, commanded-sign switches, and domain exits
against AMHXC2. Do not change any other controller or plant setting.
