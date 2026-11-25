# Raw-HJI false-safe repair pilot

This immutable pilot begins the repair of the 4 m head-on and -145 degree
failures.  It freezes reflection-closed, low-speed states around both observed
MAVSIM initial conditions and records the accepted ensemble's raw value,
costate and Isaacs controls.

`target_manifest.json` deliberately contains no teacher labels.  Independent
finite-horizon game solutions must pass the registered exploitability,
reflection, time-step and domain gates before any state is admitted as value
or action supervision.

The branch selector, hysteresis, pursuit guard and yaw hold are excluded from
the raw-HJI validation path and are prohibited as teacher sources.

Run:

```bash
python3 build_audit.py
```
