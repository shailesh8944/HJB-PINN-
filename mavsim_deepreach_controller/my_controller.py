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

# --- HTTP exchange log (diagnostic, read-only) -----------------------------
# Some sessions accept every command yet never move the vessels ("stationary
# sessions", 11 of 28 runs to 2026-11-22). The framework only reports non-200
# replies, so we record every request/response to logs/http_<t>.csv to see
# what the backend actually answers when that happens. Payload and protocol
# are untouched; tokens are never written (URL query strings are dropped and
# any key containing 'token' or 'secret' is removed from bodies).
# Disable with DEEPREACH_HTTP_LOG=0.
if os.environ.get('DEEPREACH_HTTP_LOG', '1') not in ('0', '', 'false', 'False'):
    try:
        import csv as _csv, json as _json, threading as _th, time as _time
        from pathlib import Path as _P
        from urllib.parse import urlsplit as _us
        import requests as _rq2

        _hdir = _P(os.getenv('DEEPREACH_LOG_DIR', '/tmp/deepreach_logs'))
        _hdir.mkdir(parents=True, exist_ok=True)
        _hfp = open(_hdir / f'http_{int(_time.time())}.csv', 'w', newline='', buffering=1)
        _hcsv = _csv.writer(_hfp)
        _hcsv.writerow(['wall_epoch_s', 'method', 'path', 'vessel', 'actuators', 'values',
                        'status', 'elapsed_ms', 'response', 'error'])
        _hlock = _th.Lock()

        def _scrub(o):
            if isinstance(o, dict):
                return {k: _scrub(v) for k, v in o.items()
                        if 'token' not in str(k).lower() and 'secret' not in str(k).lower()}
            if isinstance(o, list):
                return [_scrub(v) for v in o]
            if isinstance(o, str) and '?' in o and '://' in o:
                return o.split('?', 1)[0] + '?<redacted>'   # e.g. rosbridgeUrl ...?token=
            return o

        def _wrap(fn, method):
            def _call(url, *a, **kw):
                t0 = _time.time(); resp = err = None
                try:
                    resp = fn(url, *a, **kw)
                    return resp
                except Exception as e:
                    err = f'{type(e).__name__}: {e}'[:200]
                    raise
                finally:
                    try:
                        body = kw.get('json') if isinstance(kw.get('json'), dict) else {}
                        txt = ''
                        if resp is not None:
                            try:
                                txt = _json.dumps(_scrub(resp.json()), separators=(',', ':'))
                            except Exception:
                                txt = '<non-json %d bytes>' % len(resp.content or b'')
                        row = [f'{t0:.3f}', method, _us(str(url)).path, body.get('vesselName', ''),
                               '|'.join(map(str, body.get('actuatorNames', []) or [])),
                               '|'.join(f'{float(v):.1f}' for v in (body.get('actuatorValues', []) or [])),
                               '' if resp is None else resp.status_code,
                               f'{(_time.time()-t0)*1000:.1f}', txt[:400], err or '']
                        with _hlock:
                            _hcsv.writerow(row)
                    except Exception:
                        pass   # logging must never break control
            return _call

        for _n in ('post', 'get', 'put', 'patch', 'delete', 'head'):
            setattr(_rq2, _n, _wrap(getattr(_rq2, _n), _n.upper()))
        print(f'[deepreach] HTTP exchange log -> {_hfp.name}', flush=True)
    except Exception as _e:
        print(f'[deepreach] HTTP exchange log skipped: {_e}', flush=True)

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
