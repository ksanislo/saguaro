# REPORT-p3-exit-kit-defaults.md

PLAN-p3-exit-kit-defaults.md, carried out on base ac3ceceec (saguaro/q1-gate-clean-marker). The plan: the two
P3 exit kit gaps found on 12-19/20, tools only, no card time. Both items done: `tools/p3_exit.py` +
`tools/test_p3_exit.py`; never run on cards (the GPU runs are listed in section 3).

## 1. What changed

### Item 1 - step-overhead picks its build dir itself

- **tools/p3_exit.py**
  - New constants `BUILD_DIR_BY_BACKEND` / `BUILD_DIR_DEFAULT`: the install's OWN engine build, the way
    saguaro.sh's setup builds it - the install config's `backend` key maps to the engine's build folder
    (CUDA `build/qfn`, HIP `build-hip/qfn`, Metal `build-metal` - the plan's wording); `--build-dir` still
    overrides (and then no config pick runs at all).
  - `_step_overhead_script`: the default is no longer `build/` (12-19/20: wrong on mortar, whose HIP install
    builds into `build-hip` and needed `--build-dir /opt/llm/saguaro-beta/build-hip/qfn` - now the default
    pick). The script picks the config (release_gate's own pick), reads its `backend` with the install's own
    python, maps it, names the dir it picked in the output, and runs `ctest -R '^step_overhead$'` there.
    The missing-build refusal and the rc-8 path are unchanged (both name `--build-dir` - a budget the tree
    cannot show is not a pass).
- **tools/test_p3_exit.py** - `StepOverheadBuildDir`: the plan's "test both picks with a fake tree". The
  generated script runs locally (bash) against a fake install under scratch/ - a config, the engine build
  folders it may pick, a `.venv/bin/python` stand-in, and a fake `ctest` on PATH that records the dir it was
  called with. Six tests: a HIP install picks `build-hip/qfn` (mortar's shape), a CUDA install (no backend
  key) picks `build/qfn`, Metal picks `build-metal`, `--build-dir` overrides (with no config on the tree at
  all - the pick is skipped), a missing build fails naming `--build-dir` and the missing dir, and a build
  without the Release-only target fails rc 8 naming the fix. The existing CardProtocol step-overhead test is
  updated to the new pick.

### Item 2 - g3-metrics measures the BETA it is testing, not production

- **tools/p3_exit.py**
  - `_metrics_script` rewritten: 12-19/20 the check read the config's port - 8080, production's on the card
    boxes (v1.3.12, 401 without a key) - and measured the production install, so it could not run. The beta
    server is now the kit's own, on the kit's own port (`--port`, 8091 by default - never production's): the
    check USES the beta server when it already answers on that port and STARTS it when it does not (the
    install's own `serve/server.py`, its config, its own process group - release_gate's `_server_up` pattern,
    bounded by the new `--start-timeout`), reads its `/metrics`, and stops what it started (`_server_down` -
    a server that was already up is never touched). The config's own api_key is still sent as x-api-key and
    never printed (the soak step's key handling). `--metrics-url` still names a server elsewhere: no config
    pick, no start, no key.
  - Because starting the beta server loads a model, the check now carries the model steps' card protocol
    (wrap "full": the claim, the hold, production stopped once its own /metrics says nothing is in flight,
    the VRAM check, the trap's restore); `--metrics-url` naming a server elsewhere keeps wrap "none" (it
    loads nothing, as before). Paul's hold rides it accordingly (7 model checks, 14 hold calls).
  - The /metrics body is now printed AFTER the marker - the shape `parse_measured` reads (the gate's result
    file's shape). The old script printed it BEFORE the marker, so a valid body parsed as empty and never
    reached `metrics_verdict` ("no engine section"): a second latent defect behind "it could not run",
    exposed by the first end-to-end run of the fake-endpoint tests and fixed here.
  - New knob `--start-timeout` (default 600, release_gate's); `--port`, `--metrics-url` and `--build-dir`
    help texts updated; the module docstring's g3-metrics and step-overhead rows updated.
- **tools/test_p3_exit.py**
  - `MetricsEndpoint`: the plan's "test with a fake metrics endpoint". The generated script runs locally
    (bash) through `run_host` against a beta install built in scratch/ - a config on production's 8080 (to
    prove the config's port is never read any more), a `.venv/bin/python` stand-in, and the claim's card log
    as the test's own file (RG.STATUS_FILE patched for the script's generation, restored after). Four tests:
    the check reads the beta off its own port with the endpoint up (the use path - starts nothing); a counted
    stall (7) fails the verdict off a real 200 (a 200 curl is not a pass when the counter says otherwise);
    the start path (nothing on the port) starts the install's `serve/server.py` stand-in, reads it and stops
    it - the port answers nothing after the check; `--metrics-url` still points elsewhere (no claim, the
    kit's port untouched).
  - `CardProtocol.test_g3_metrics_reads_the_betas_own_server_and_carries_the_model_protocol`: the wrap per
    host, the kit's port and URL, the server start/stop, the config's port never read (except Paul's
    in-flight wait, which reads the PRODUCTION config's port by design), and the `--metrics-url` variant
    unwrapped and start-free.
  - `RunHost`: Paul's hold count 12 -> 14 (g3-metrics is now a model check) and back to 12 with
    `--metrics-url`; the refused-timing test's clock interceptor tightened to the fact read exactly (the new
    wrap carries the clock re-lock line too, which must not answer as the fact).

## 2. Tests run and their results (CPU only)

Run with /opt/llm/saguaro/.venv/bin/python (Python 3.13.5), one module, one at a time:

| Module | Result |
|---|---|
| tools.test_p3_exit | 48 tests, **OK** (the base's 37 plus 11 new; 0 failures, 0 errors) |

Plus `py_compile` on both files and the suite's own `bash -n` seat over every generated script (4 hosts x
knob sets, 0 bad), and `--dry-run` exercised by hand for both checks. No GPU, no engine, no CUDA/HIP test
binary, no nvidia-smi load anywhere in this job. The HIP syntax check and the CUDA build check are not owed:
the plan is tools-only and the diff is pure Python - no HIP/CUDA source is touched.

## 3. GPU / card tests owed to the manager (none run here)

- The full P3 exit per host (the commands in REPORT-p3-exit-gate-kit.md section 3). g3-metrics now stops
  production, starts the beta server on the kit's port (a model load), reads it and restores - card time.
- step-overhead on each host's install: the pick now lands on the install's engine build (`build/qfn`,
  `build-hip/qfn`, `build-metal`); on mortar the 12-19/20 `--build-dir .../build-hip/qfn` is the default.
  The installs are configured `MAYA_BUILD_TESTS=OFF`, so a stock install's build carries no step_overhead
  seat - the check fails rc 8 naming `--build-dir` until a Release test build is configured (open question
  2).
- The g3-metrics "use" path on a host whose beta server is already up on the kit's port (here it is
  exercised only against the fake endpoint).

## 4. Open questions

1. **Metal's build dir**: the plan names `build-metal`; the Mac's QFN engine folder is `build-metal/qfn`
   (saguaro.py's BUILD + the engine's qfn subfolder, as on the other backends). The plan's literal wording
   is implemented (Metal -> `build-metal`); if the Mac's step-overhead should point at the engine's own
   folder, it is a one-word change in `BUILD_DIR_BY_BACKEND`.
2. **The installs carry no step_overhead seat** (`MAYA_BUILD_TESTS=OFF` at configure, and the target is
   Release-only): the check rc-8-fails and names `--build-dir` on a stock install - the budget rides with
   the CI job unless the manager configures a Release test build per host (REPORT-p3-exit-gate-kit.md's
   open question 6, still open; this plan's pick makes the default the install's engine build).
3. **Which engine's stall counter the check reads**: when the check STARTS the beta server, the engine is
   fresh and `saguaro_grow_stall_total` counts only its own life - the "0 in G3" rule then proves the beta
   reports no stalls over its own load, not over the G3 run's (the G3 bench drives the engine directly, not
   a server, and leaves no server running). If the exit wants the post-G3 counter, the beta server must be
   the one that ran G3 (keep it up on the kit's port, or `--metrics-url` at it) - the manager's call.
4. **The body-before-marker print** (fixed here, section 1 item 2) means the check could never have passed
   even against a healthy server - the 12-19/20 failure had two defects, not one. Noted so the record shows
   the fix is not only the port.

## 5. Files

| File | What |
|---|---|
| tools/p3_exit.py | the two fixes (the build-dir pick; the beta server on the kit's own port with start/use/stop and the body-after-marker print) |
| tools/test_p3_exit.py | the fake-tree build-dir tests; the fake-endpoint g3-metrics tests; the wrap/hold updates |
| REPORT-p3-exit-kit-defaults.md | this report |

Commits: one per plan step (e3db3c54e the pick; 4f64cc893 the beta server), then this report - named paths,
no attribution lines; pushed (the plan's line). This report is tracked with `git add -f` (the shared exclude
lists REPORT-*.md - the house way, disclosed here as the only deviation).