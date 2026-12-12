# SB1 follow-up: MAVSIM launcher wiring for the SBC hybrid diagnostic

Claude, 2026-11-22. The owner asked for a paste-and-run command for a live MAVSIM run that records the simulation.

## Changes (launcher and recording only; controller, policy, physics and checkpoints untouched)
- `mavsim_deepreach_controller/start_deepreach.sh`: passes `DEEPREACH_SYMMETRY_BRANCH_COMMIT` (default 0) and the `DEEPREACH_SBC_*` parameters into the container. Before this change the flag never reached Docker, so an "SBC" run would have silently run raw.
- `run_scenario.sh`: new mode `sbc` (SYMMETRISE=0, SBC=1). Results are filed as `journal_results/scenarios_20261102/<ts>_sbc`.
- `record_run.py`: accepts `--mode sbc` and records `policy_class` ("HYBRID ... not raw HJI"), `sbc_active_samples`, `sbc_choices`, and pursuer and evader displacement, warning if the boats did not move.
- `mavsim_configs/`: added `sookshma_matched_symmetric_H5.mavsim` and `sookshma_deployment_H5.mavsim` (5 m, 180°) and their INDEX.json entries. Existing configs were not regenerated.

## Checks
`bash -n` passes on both scripts. Preflight passes with SBC off and on, using the 3 s seed-1 model and a rolling 3 s query.

## Caveat
The root disk has 332 KB free and the Docker root is `/var/lib/docker`. `docker run` is likely to fail until space is freed; 3.6 GB of Docker build cache is reclaimable.

## Update, same day: first live SBC run (Y8Y0GK, 4 m/180°) stalled
- In a live session each policy call took about 100 ms, against 1.6 ms when the same image runs standalone; my working assumption is thread contention in the container. The SB1 decision makes 140 calls, so it blocked the loop for about 12 s and the boats never moved. The run is invalid.
- Fix (controller): the SB1 decision is now precomputed once during warmup, while the boats are held at 0 RPM. The warmup clock then restarts, and the policy-start trigger reuses the cached decision when the state matches within 0.02. Offline `controller_test.json` results are identical before and after; preflight passes with the flag on and off; a fake-MAVSIM loop with a slow policy shows no stall at policy start.
- Fix (recording): `record_run.py` counted only `phase=='policy'`, so with the rolling 3 s clock it dropped everything after 3 s. It now includes `extension`, matching analyze_deepreach. The plain 4 m/180° run K9E3X2 was actually captured (min separation 0.051 m, first ≤1 m at policy t = 8.6 s); its stored run_meta.json reports only the first 3 s.

## Update 2: second live SBC run (98USA2, 4 m/180°) also stationary
- The warmup precompute itself blocked for about 11 s. Afterwards MAVSIM accepted commands (evader 1661/273 RPM, pursuer 1934/1934 RPM), but the reported velocity stayed exactly 0 for the whole session. Plain runs never block and did move. My working hypothesis, not confirmed by MAVSIM docs: the session stops applying control after a long gap in command dispatch.
- Fix: the SB1 decision now runs in a background thread. The loop keeps dispatching (zero) commands every cycle, and warmup stays frozen at 1 s until the decision is ready. A state that matches the cached decision reuses it; any other symmetric trigger starts a background decision and uses raw feedback in the meantime. `DEEPREACH_SBC_SYNC=1` keeps the old synchronous behaviour for offline tests only.
- Re-verified: fake-loop calls never exceed the injected per-call delay (about 55 ms), and the decision is applied at policy t = 0.14 s. Offline `controller_test.json` is unchanged (with SYNC=1). Preflight passes with SBC on and off.

## Update 3: correction. Stationary sessions are a MAVSIM-side intermittent fault, not SBC
- Across the last 23 logged runs, 6 PLAIN runs (no SBC) were also fully stationary: |u| ~1e-34 for the whole session, with commands identical to runs that moved (e.g. controller_1794046341/6416 at 5 m/180°, 1794045038 at 161°, 1794140992/1111 at 179.9°). MAVSIM returned 200 for every command; there is no error in the log. The "blocking starves dispatch" hypothesis in Updates 1–2 is therefore NOT supported. The background-thread change stays, because it keeps the loop responsive, but it was not the cause.
- First valid live SBC run: 9G744M (16:17, first-fix version), 4 m/180°, matched plant per the owner's scenario. SB1 committed th120+ for 2.2 s. MAVSIM thrust lag is about 1 s (motion starts around policy t = 0.9–1.3 s), so only about half the hold acted. Raw feedback then continued the turn. **Captured**: min separation 0.829 m, first ≤1 m at about 10.2 s. Plain 4 m/180° (K9E3X2) was captured at 8.6 s, min 0.05 m. This agrees with offline ZOH 0.30 s (4 m SBC still captured, delayed). HYBRID result, not raw HJI.
- 98USA2 and SY3FKF: stationary sessions; invalid, discard.

## Update 4: HTTP exchange log for the stationary-session fault (owner request)
- Across 28 logged runs to date, 11 were stationary. Same scenario and same code both move and freeze (4 m/180°: moved 16:05, 16:17, 16:28, 18:09; froze 16:07, 16:19, 16:23). In frozen runs the sim clock advances, states arrive and HTTP 200 comes back, but |u| stays at about 1e-35. Freezes cluster in streaks when a session starts about 1–4 min after the previous run, with exceptions. The cause is still unknown and server-side. The rosbridge `:9090 Address already in use` warning comes from the long-running afcossim container and is present in every run, so it does not discriminate.
- `my_controller.py` now writes `logs/http_<t>.csv`: every request's method, path (no query string), vessel, actuators and values, status, latency, and the response JSON with any token/secret key removed. It is diagnostic only; payloads and protocol are unchanged, and a logging failure never raises. Disable with `DEEPREACH_HTTP_LOG=0`.
- `run_scenario.sh` passes the run's http log to `record_run.py --http`, which stores `http_exchange_log.csv` and an `http_exchange` summary in run_meta.json (status counts and the distinct replies to non-zero commands).
- Verified inside `mavlab/mavsim-controller` against a local fake server: 200, 404 and connection-error rows were recorded; no token in the file; exceptions propagate unchanged. Bash and compile checks pass, preflight passes, and the recorder summary works. Not yet seen in a live session.

## Update 5: first frozen run with the HTTP log. Server replies are identical in moved and frozen runs
- 1795352109 (moved 3.4 m) and 1795352277 (OLVACT, frozen), both `sookshma_multi_2_DeepReach.json` at 4 m/160°, SBC flag on but inactive off-symmetry. Both runs had handshake 200 for both vessels, observer status `controlMode external, controllerHandshakes 2/2, status running`, and every `/api/control` reply `200 {"success":true,"timestamp":...}`. The backend accepts and acknowledges the commands in the frozen session but does not apply them to the physics. The fault is inside MAVSIM; our dispatch is exonerated.
- Only difference found: session creation to controller handshake took 18.0 s (moved) vs 29.0 s (froze). That is n=1 and a hypothesis only; record_run now reports `session_create_to_handshake_s` and `mavsim_config` so it can be tested over runs.
- Logger fix: the handshake reply carries `rosbridgeUrl ...?token=`, which the key-based scrub missed. Now any URL query in a string value is redacted. The 3 affected local logs and 2 archived copies were redacted in place; the tokens belonged to ended sessions.
- 1795352207 was a different session (`Untitled.json`, one vessel, U=0.5), so the controller never engaged.
