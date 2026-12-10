# REPORT - gate-inflight-check

The release gate's "quiet" check cut answers under `--batch` (12-10 08:31 / 09:10: 4 + 3 production answers cut -
`tools/release_gate.py`'s mangonel stop waited 20 s with no write to production Qwen4's log (17f53ff4a) and Paul's
check read the last request line's age (ba0e2e878), but under `--batch` decoding the engine writes no per-second
progress, so the log can be quiet while answers are running).  The plan (PLAN-gate-inflight-check.md, required for
the 1.3.6 gate): wait on the server's OWN state instead - `GET <server>/metrics` -> `live.active == 0` and
`live.queued == 0` - after the agents' hold, up to 10 min, then AWAY (never stop with answers running); keep the
log check only as the fallback when /metrics does not answer (not loaded = nothing in flight).

## 1. What changed

**tools/release_gate.py** (commit 283226b443):

- `_inflight_wait(host, a)` - the new block between each host's hold and its stop in the prod-clear: a
  `gate_metrics_idle()` function (curl the /metrics URL - `x-api-key` when `--key-file` gave one - the beta
  install's own python parses `live.active` / `live.queued`; it prints `idle`, `busy <n> <n>` or `down` - a read
  that fails for any reason, including a missing python, is `down`, never a false idle) and a poll loop
  (`seq 1 120` x `sleep 5` = the plan's 10 min): `idle` -> proceed to the stop; `down` -> the host's log quiet
  check as the fallback; still busy after 10 min -> `AWAY` (the step's exit 254, `run_host` records it AWAY with
  the script's reason - the last line names what the last /metrics said).
- `_stop_block(host, a)` per host, the plan's endpoints:
  - **mangonel**: through llama-swap's `/upstream/<model id>/metrics` - default
    `http://127.0.0.1:8080/upstream/qwen4-35b-a3b/metrics` (`MANGONEL_METRICS`: llama-swap's default port, the
    model's llama-swap id as serve/test_wrong_model.py and tools/card_tests/p40_repeatability.py record it);
    fallback = the old log quiet check (20 s, `find -newermt`), kept verbatim inside the `down` arm.  Then
    `sudo -n systemctl stop llama-swap` as before.
  - **mortar**: the service's `/metrics` - default `http://127.0.0.1:8080/metrics` (`MORTAR_METRICS`, the setup's
    default port), only when the service is active (as before).  The plan names no log for mortar, so a dead
    /metrics there proceeds with a NOTE (the service's stop is graceful: SAGUARO_ENGINE_WRAP_S wraps an in-flight
    request); busy 10 min -> AWAY like the others.
  - **Paul's box**: his server's own port's /metrics, read-only - the script reads the port from the production
    config (`/opt/llm/saguaro/$P40_CFG`'s `"port"`, the same one-liner `_server_up` uses for the beta config;
    8080 when the config does not say or cannot be read), GETs `http://127.0.0.1:$P40_PORT/metrics`.  Fallback =
    the old last-REQUEST-line age check (5 min), kept verbatim inside the `down` arm.  Then `p40_stop` (SIGTERM,
    wait, -9) exactly as before.
- The gate's key handling: `--key-file F` (the page_check.py / page_load.py convention - a file holding the key,
  never printed) - `main()` reads it once (a missing file is a usage error, exit 2), the key is embedded in the
  step's scripts (`GATE_KEY=...`, shlex-quoted) and travels over ssh's stdin; the poll sends it as `x-api-key`;
  `--dry-run` prints it masked (`GATE_KEY='***'`, `_mask_key`).  `--metrics-url URL` overrides any default.
- The module docstring, the `steps_for`/`_prod_wrap` docstrings and the `--dry-run` prod-clear text say the wait
  (what the old text did not: Paul's stop is no longer described as "once its own log shows no request for 5 min"
  - the log is now the fallback).
- Unchanged: the claim / trap / hold order (the wait sits after the hold, as the plan says), the VRAM fail-fast,
  Paul's GPU-1 recheck, the step scripts themselves, the table / release plan / run_host.

**tools/test_release_gate.py** (commit bdfbe8006d):

- New `InflightWait` class (7 tests): every wrapped host reads `live.active` / `live.queued` before its stop (and
  on every model step, not only served-smoke); the wait is 10 min then AWAY with the stop after it; the log checks
  live only in the `down` arm (mangonel's `find`, Paul's REQUEST-line regex kept; mortar names no log and says so
  in its NOTE); the endpoints are the hosts' facts (Paul's URL from the production config's port); `--metrics-url`
  beats the default (and replaces Paul's config read); the key goes out as `x-api-key` quoted, never into a
  comment/echo/exit line; the Mac is never wrapped.
- Updated: `knobs()` carries `metrics_url` / `prod_key`; `test_paul_waits_for_a_quiet_log_as_the_fallback`;
  `test_paul_s_clear_names_only_the_plans_production_paths` (Paul's clear now names two production paths the plans
  give: the log - the fallback - and the config - the port of his server's /metrics); the dry-run test asserts the
  wait's text and mangonel's endpoint; `SyntaxOfTheGeneratedScripts` gains a `prod_key`/`metrics_url` variant that
  needs quoting; two new MainModes tests: `--dry-run` masks the key (the key string appears nowhere in the output)
  and a missing key file is refused (exit 2).

## 2. Files

- tools/release_gate.py (283226b443)
- tools/test_release_gate.py (bdfbe8006d)
- scratch/inflight_smoke.py - the off-card functional exercise of the generated bash (NOT committed: scratch/ is
  the house temp folder; it stubs every outside-the-wait line - the claim's /tmp lines, the trap's systemctl, the
  stops' sudo, the step's cd and tool runs, the production log/config paths - and runs the wait against a fake
  /metrics)
- This report (force-added past .git/info/exclude, the house way)

## 3. Tests run and their results (all CPU-only, no GPU, no ssh, no engine)

- `python3 -m unittest tools.test_release_gate -v` - **76 tests, OK** (0.7 s), including the 7 new InflightWait
  tests, the 2 new MainModes tests and the 4 updated ones above.  This is the plan's named module, run once.
- `python3 -u scratch/inflight_smoke.py` - **10/10 OK**: busy-twice-then-idle proceeds to the (stubbed) stop; the
  key is sent as `x-api-key` and never printed; always-busy -> exit 254 AWAY with no stop; /metrics 503 -> the log
  fallback proceeds; a junk body -> down, not a crash; mortar with the service inactive skips the wait entirely;
  mortar active + /metrics down -> NOTE + graceful proceed; Paul builds the URL from the production config's port;
  Paul with no config -> 8080 -> down -> the log fallback proceeds.
- `bash -n` over every generated script (every host x every knob set the tests cover, including the quoting
  variant) - all valid (the SyntaxOfTheGeneratedScripts test, plus a manual sweep before the first commit).
- CLI: `tools/release_gate.py mangonel v1.3.6-rc1 --dry-run --key-file scratch/key.txt` - rc 0, the key appears
  0 times in the output, `GATE_KEY='***'` printed; a missing key file -> rc 2 "cannot read the key file".

## 4. GPU tests left to the manager (none run here - the change is pure command generation)

- The first real gate run per host (the 1.3.6 rc): confirm the in-flight wait reads the right endpoint - mangonel's
  llama-swap port and the model's swap id (defaults 8080 / `qwen4-35b-a3b`), mortar's service port (default 8080),
  Paul's production config's `"port"` - and pass `--metrics-url` (and `--key-file` where production has a key)
  where a default is not the host's fact.  Until then a wrong default degrades to today's behaviour (the log
  fallback), never to a cut.
- A live busy/idle exercise on one host (an answer running while the gate's model step starts): the wait holds,
  the stop follows at 0 / 0; and the AWAY path (production busy for 10 min) records the host AWAY with the reason.
- The gate's model steps themselves (served-smoke / monitor / page / restart-saves / load) need the cards - they
  are the manager's runs, unchanged by this plan except that production is now waited on.

## 5. Open questions

1. **The default endpoints are the hosts' facts this tree does not record.**  mangonel: llama-swap's port (8080 is
   llama-swap's default and the house's SWAP_URL default in tools/card_tests/p40_repeatability.py) and the model's
   swap id (`qwen4-35b-a3b`, as serve/test_wrong_model.py and p40_repeatability.py record).  mortar: the service's
   port (8080 is the setup's default).  Paul: read from the production config at run time (no default to get
   wrong).  If a host differs, `--metrics-url` fixes it for that run; the manager may want the corrected values
   baked in as constants after the first real run.
2. **The mangonel route can load an unloaded model.**  A GET to llama-swap's `/upstream/<id>/...` is exactly the
   request llama-swap loads a model on (the P125n finding, serve/test_dashboard.py) - the plan chose this route,
   so when production is idle-and-unloaded at the wait's first poll, the poll triggers a load; the wait then falls
   back (the log check) and the trap restores llama-swap as always.  A `/running`-first guard (never asks the
   model, says "not loaded = nothing in flight" outright) would avoid the churn - not in the plan, left out.
3. **The key in the curl argv on the host** while a poll runs (visible in that host's own `ps` for the moment):
   inherent to sending it from the gate machine without writing it to the host; the plan's "never printed, never
   written to the host" holds (ssh stdin, `--dry-run` masked, no file on either side).
4. **docs/RELEASE-CHECKS.md's gate section still describes the log-based wait** ("once its own log shows no
   request for 5 min").  House precedent for this tool is code + its test module only (ae9037b389, 17f53ff4a,
   ba0e2e878 all touched exactly those two files) and the plan names only the tool and its tests, so the doc was
   left alone - the module docstring and `--dry-run` carry the current truth; the manager may want the doc row
   updated at the 1.3.6 release.
5. **mortar's fallback is proceed-with-a-NOTE**, not fail-closed (the plan names no log for mortar, and the
   service's stop wraps an in-flight request).  If the manager wants mortar AWAY when /metrics never answers, it
   is a one-line change in `_inflight_wait`.
6. **Paul's config port read** assumes the production config carries `"port"` (else 8080 -> llama-swap -> down ->
   the log fallback: safe, but the in-flight read then does nothing until `--metrics-url` says the port).

## 6. Disclosures

- **An early scratch run stat'ed a path outside the worktree, accidentally.**  The first runs of
  scratch/inflight_smoke.py (before its `PLOG` stub was added) executed the generated fallback's
  `find /opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log -newermt "-20 seconds"` - a metadata stat of the
  production log on this host (no content read, no write; this is also why those runs "hung": the live log kept
  the fallback busy).  Fixed before the final smoke run (the path is stubbed to a nonexistent one) and the
  leftover loop processes expired on their own; the final committed state was never run against that path.  Noted
  here because the run brief forbids paths outside the worktree.
- `serve/qfn_engine.py` untouched (the change is in tools/ only; the generated-file rule never engaged).
- No GPU, no engine, no nvidia-smi load, no ssh, no systemctl: everything above ran on the CPU, one test module at
  a time (the plan's), temp files under scratch/ only.
- Commits: 283226b443 (the gate), bdfbe8006d (the tests), this report's commit - no attribution lines, the PLAN
  left uncommitted per the house rule.