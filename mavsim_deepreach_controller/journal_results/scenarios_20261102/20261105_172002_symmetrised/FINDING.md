# Same head-on geometry, opposite engagement. And the rate root cause.

Code Z04QIT, 2026-11-05. Scenario `d5.0_b+0_h+178`, 6-network ensemble,
symmetrised, 15 s horizon, HTTP keep-alive ENABLED.

## 1. Head-on is NOT reliably solved - two runs of the same geometry disagree

| | 8LRN0H | Z04QIT |
|---|---:|---:|
| rate / samples | 1.00 Hz / 14 | 1.42 Hz / 20 |
| cumulative pursuer yaw | **+4.93 N.m** | **-0.24 N.m** |
| yaw switches | 5 | 7 |
| toward-LOS | 0.75 | **0.42** |
| min separation | 1.942 m | 2.320 m |
| value error | -0.016 m | -0.395 m |

In Z04QIT the pursuer dithered - 7 switches, near-zero net torque - and turned
AWAY: `p_yaw` reached -35.4 deg while the LOS swung to +79.4 deg, a 115 deg
error. Same nominal scenario, opposite behaviour.

This is the **bearing-0 weakness appearing in closed loop**. Held-out, bearing 0
scored 84.8%, the weakest region, and head-on IS the symmetry set, where the
correct turn is close to a coin flip. Small timing differences flip the branch
and the engagement then diverges.

**The claim "head-on now works", made after 8LRN0H, was based on one run and is
not supported.** The caveat attached to it - "one scenario, one run, do not
generalise" - is what actually happened. At least 5 repeats of an identical
geometry are needed to estimate how often each branch is taken. Treat closed-loop
runs like seeds: one sample is not a result.

## 2. The VALUE function is fine; the POLICY BRANCH is what is unreliable

V tracked the escape correctly, rising to 1.96 as the evader got away, and
predicted the margin to 0.395 m. Historically this geometry was false-safe by
about +3.5 m. The value is sound in both runs; only the commanded branch differs.

## 3. Control rate: root cause found, partially fixed

The framework loop (`base_controller._control_loop`) is TIMER-driven with **no
sleep on the success path**, so cycle time equals its blocking I/O:

    while self._running:
        vessel_states = {...cached, non-blocking...}
        result = self.control_loop(vessel_states)
        self._dispatch_commands(result)   # synchronous HTTPS POST per vessel
        self._session_ended()             # another request

`python_controller.py` uses bare `requests.post`, not a `Session`, so every call
opened a new TLS connection to the remote backend.

**Decisive evidence, obtained accidentally:** while `control_loop` was raising an
exception, `_dispatch_commands` was skipped and the loop immediately ran at
**~8-10 Hz** (error timestamps 10:55:44.518 .649 .756 .876 .985). So the
bottleneck is the command dispatch - not the simulator (0.1 s step), not state
publication, not the ensemble (2.2 ms/call).

Fix applied: pooled `requests.Session` mounted in `my_controller.py`, rebinding
the module-level helpers (resolved at call time, so import order is irrelevant).
Disable with `DEEPREACH_HTTP_KEEPALIVE=0`.

**Result: 1.00 -> 1.42 Hz.** Cycle 1000 ms -> 704 ms, a saving of ~300 ms, which
is almost exactly one TLS handshake. The remaining 704 ms is 2-3 POSTs at
~250-350 ms each - WAN round-trip to the origin backend, which no client-side
change can remove.

**Client-side options are exhausted.** Reaching 10 Hz requires running
`mavsim-backend` + `mavsim-simulation-task` locally (both images are present)
to remove the round trip.
