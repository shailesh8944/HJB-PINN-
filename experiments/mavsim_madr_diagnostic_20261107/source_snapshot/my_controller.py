#!/usr/bin/env python3
"""Single-class MAVSim entry point selected by MAVSIM_CONTROLLER_MODE."""
import os

# --- HTTP connection reuse -------------------------------------------------
# The framework's control loop is TIMER-driven with NO sleep on the success
# path, so its cycle time is exactly the sum of its blocking I/O:
#
#     while self._running:
#         vessel_states = {...cached, non-blocking...}
#         result = self.control_loop(vessel_states)
#         self._dispatch_commands(result)     # synchronous HTTPS POST per vessel
#         self._session_ended()               # another request
#
# `python_controller.py` calls bare `requests.post(...)`, not a Session, so
# every call opens a NEW TLS connection to a remote backend. Measured against
# the real API host: ~0.23 s connect, 0.30-0.59 s total per request. Two or
# three of those per cycle gives the ~1.0 Hz we observe, against a requested
# 10 Hz and a simulator stepping at 0.1 s.
#
# Mounting a pooled Session and rebinding the module-level helpers makes the
# connection persist. `requests.post` is resolved from the module object at
# CALL time, so rebinding here takes effect inside the framework regardless of
# import order. Nothing about the protocol, payloads or auth changes - this is
# ordinary HTTP keep-alive.
#
# Disable with DEEPREACH_HTTP_KEEPALIVE=0 to A/B the effect.
if os.environ.get('DEEPREACH_HTTP_KEEPALIVE', '1') not in ('0', '', 'false', 'False'):
    try:
        import requests as _rq
        _sess = _rq.Session()
        _ad = _rq.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=16, max_retries=0)
        _sess.mount('https://', _ad)
        _sess.mount('http://', _ad)
        for _n in ('post', 'get', 'put', 'patch', 'delete', 'head'):
            setattr(_rq, _n, getattr(_sess, _n))
        print('[deepreach] HTTP keep-alive enabled (pooled requests.Session)', flush=True)
    except Exception as _e:
        print(f'[deepreach] keep-alive patch skipped: {_e}', flush=True)

mode = os.getenv('MAVSIM_CONTROLLER_MODE', 'deepreach').lower()
if mode == 'waypoint':
    from waypoint_controller import WaypointController

    class MyController(WaypointController):
        pass
elif mode == 'calibration':
    from calibration_controller import CalibrationController as _CalibrationController

    class MyController(_CalibrationController):
        pass
else:
    from deepreach_controller import DeepReachController as _DeepReachController

    class MyController(_DeepReachController):
        pass
