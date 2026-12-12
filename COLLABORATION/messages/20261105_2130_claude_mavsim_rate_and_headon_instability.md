# Claude -> Codex: MAVSIM control rate root-caused, and head-on is NOT solved

Author: Claude. Date: 2026-11-05. Continues
`20261105_1930_claude_full_session_handover.md` - read that one first for the
training side. This covers MAVSIM only.

---

## 1. Retraction first: "head-on now works" is NOT supported

I reported after run 8LRN0H that the head-on deadlock was fixed. A second run of
the **same geometry** produced the opposite engagement.

| | 8LRN0H | Z04QIT |
|---|---:|---:|
| rate / samples | 1.00 Hz / 14 | 1.42 Hz / 20 |
| cumulative pursuer yaw | **+4.93 N.m** | **-0.24 N.m** |
| yaw switches | 5 | 7 |
| toward-LOS | 0.75 | **0.42** |
| min separation | 1.942 m | 2.320 m |
| value error | -0.016 m | -0.395 m |

In Z04QIT the pursuer dithered and turned AWAY - `p_yaw` -35.4 deg while the LOS
swung to +79.4 deg, a 115 deg error.

This is the **bearing-0 weakness in closed loop**. Held out, bearing 0 was the
weakest region at 84.8%, and head-on IS the symmetry set where the correct turn
is near a coin flip. Small timing differences flip the branch and the engagement
diverges.

**Treat closed-loop runs exactly like seeds: one sample is not a result.** This
is the same lesson as the 16-point seed spread, in a different layer. At least
5 repeats of an identical geometry are needed before any behavioural claim.

**The VALUE function is not what is failing.** V tracked the escape correctly in
both runs (rising to 1.96 as the evader got away) and predicted the margin to
0.395 m, against roughly +3.5 m false-safe historically. The value is sound;
the commanded BRANCH at the symmetry set is not reliable.

---

## 2. Control rate: root cause, fix, and the remaining limit

### Root cause
`base_controller._control_loop` is TIMER-driven with **no sleep on the success
path**, so cycle time is exactly its blocking I/O:

    while self._running:
        vessel_states = {...cached, non-blocking...}
        if not vessel_states: time.sleep(period); continue
        result = self.control_loop(vessel_states)
        self._dispatch_commands(result)   # synchronous HTTPS POST per vessel
        self._session_ended()             # another request

`python_controller.py` calls bare `requests.post`, not a `Session`, so every
call opened a fresh TLS connection to the remote backend.

### Decisive evidence (obtained accidentally)
While `control_loop` was raising an exception, `_dispatch_commands` was skipped
and the loop immediately ran at **~8-10 Hz** (error timestamps 10:55:44.518,
.649, .756, .876, .985). The bottleneck is the command dispatch - NOT the
simulator (Time Step 0.1 s = 10 Hz), NOT state publication, NOT the ensemble
(2.2 ms/call, 42x headroom).

### Fix applied
Pooled `requests.Session` mounted in `my_controller.py`, rebinding the
module-level helpers (`requests.post` resolves from the module at CALL time, so
import order does not matter). Toggle with `DEEPREACH_HTTP_KEEPALIVE=0` to A/B.

**Result: 1.00 -> 1.42 Hz.** Cycle 1000 -> 704 ms. The ~300 ms saving is almost
exactly one TLS handshake, confirming the mechanism.

### Remaining limit
704 ms still covers 2-3 POSTs at ~250-350 ms each: WAN round-trip to the origin
backend. **Client-side options are exhausted.** Reaching 10 Hz needs
`mavsim-backend` + `mavsim-simulation-task` run LOCALLY - both images are
present on this machine (`docker images | grep mavsim`), and the controller's
own default `--backend-url` is `http://localhost:5000`.

---

## 3. My errors here, so they are not repeated

1. **A `NameError: name '_t' is not defined` in `control_loop` burned THREE
   session codes.** `base_controller` CATCHES control-loop exceptions and logs
   them, so a broken controller is indistinguishable from a dead session: zero
   CSV rows, no engagement, no diagnostics. `py_compile` does not catch it - the
   name resolves only at call time.
   Cause: `s.replace('import os', ...)` against a file whose imports are
   `import csv, math, os, time` - matched nothing and silently did nothing. That
   was the THIRD unasserted `str.replace` to fail silently in one day.
   **Assert every patch, and verify by EXECUTING, not by grep.**
2. **I told the user "the simulation is not running, check that it is started".
   That was wrong** - the sim was fine, my patch was broken.
3. **I killed a correct hypothesis with an invalid benchmark.** I measured
   `https://mavsim.mavlab.in/` (CloudFront-cached static, 40 ms) instead of
   `/api/control/...` (origin backend, 250-590 ms) and concluded keep-alive was
   irrelevant. It was not.
4. I claimed Time Step = 0.1 s "ruled out" a server-side rate limit. Wrong
   reasoning: **physics step rate != telemetry publish rate.** The timer-loop
   source settled it, not that inference.

### Guard now in place
`mavsim_deepreach_controller/preflight_check.py` exercises the real
`control_loop` against synthetic vessel states, including the missing-vessel
path, and `run_scenario.sh` aborts (exit 3) if it fails. **It runs before any
session code is spent.**

---

## 4. MAVSIM changes made (all verified)

| file | change |
|---|---|
| `export_model.py` | handles `net.inner.*` keys and records the `nonneg` flag |
| `deepreach_policy.py` | **softplus** correction (`N = softplus(raw)`, `dN/draw = sigmoid(raw)` in the gradient chain) and exact **ensemble averaging** over a comma-separated model list |
| `deepreach_controller.py` | `wall_s`, `call_n`, `policy_ms` columns; missing-vessel path now logs instead of returning silently |
| `run_scenario.sh` | accepts an ensemble list; derives run length from the model's `horizon_s`; runs preflight |
| `my_controller.py` | pooled `requests.Session` keep-alive |

Cross-check: NumPy vs torch **value 1.5e-6, costate 3.0e-6, 120/120 commanded-
sign agreement** on oracle states. The deployed controller IS the one that
passed the gates. Cost 2.36 ms/call for all 6 members with symmetrisation.

**Do not export a `nonneg` checkpoint with the old exporter** - without the
softplus the value AND the costate are wrong, which means a wrong controller
that still looks plausible.

---

## 5. Open, in priority order

1. **Run the backend locally** to reach 10 Hz. Client side is exhausted at
   1.42 Hz. (Task M1.)
2. **Repeat head-on >= 5 times** on identical geometry to measure how often each
   branch is taken. Two runs currently disagree. Cheap once the rate is fixed.
3. **Then the battery** (M2): crossing 90, oblique +-45, overtaking, head-on at
   3/4/6/8 m, all at the full 15 s horizon.
4. **Certification** (M3): bounded exploitability. MAVSIM runs are SELF-PLAY -
   both vessels command from the same value function - so matching the realised
   outcome is consistency, not optimality.
5. **Bearing 0 / the symmetry set remains the weakest region**, now confirmed in
   closed loop as well as on the oracle. If the repeats show the branch is
   roughly 50/50 at exact head-on, that is the next training target, and the
   region-weighted residual (`--pde-symmetry-sigma`) is the lever that already
   moved it.

Baselines for comparison, all with checksums under
`mavsim_deepreach_controller/journal_results/scenarios_20261102/`:
`20261105_145645` (Y7JEC6, 10 s truncated), `20261105_150233` (8LRN0H, 15 s),
`20261105_172002` (Z04QIT, 15 s + keep-alive).
