# REPORT - p3-mu1-quiet-point: the Mac's MU-1 reconcile method, ported into the stock P3 exit tool

PLAN-p3-mu1-quiet-point.md, carried out. Base: `saguaro/q1-gate-clean-marker` (ac3ceceec). Tools only, no card
time: nothing here runs a GPU; the pure parts are pinned against fakes and the live scenario is left to the
manager (below). The work is two commits on `saguaro/q1-p3-mu1-quiet-point`:

  - cf21dc9a5  tools/mu1_quiet.py - the MU-1 quiet-point sampler (the method), in the tree.
  - 0862b96cd  tools/p3_exit.py + tools/test_p3_exit.py - mu1-reconcile becomes the tool's own generated
               quiet-point scenario, and the tests.

986 insertions, 27 deletions across the three files.

## What the plan asked, and what ruling it rests on

The plan: "put that method into tools/p3_exit.py's mu1-reconcile (and arena-regrow where it shares the sampler),
replacing the script-side instant comparison; tests with a fake metrics/footprint feed (quiet, moving,
disagreeing engine gap = FAIL)."  The method is the manager's ruling of 12-20 02:58 (recorded as a deviation in
the Mac's REPORT-mac-mu-fixes section 6, and live-accepted in ref/REPORT-mufix-live.md):

  * mu1-reconcile takes the EXTERNAL footprint at QUIET POINTS - the arena stable for N s with no give/regrow in
    flight (and the footprint steady within 64 MiB over 3 s, which catches a refill still reading past its log
    line) - not whenever the step happens to come;
  * during movement it checks the engine's SAME-INSTANT `saguaro_reconcile_footprint_gap_bytes` (the engine's
    own reconcile, taken at one instant in its report, sampled every 5 s through each long conversation);
  * at each quiet point it RECORDS that the engine's gap agrees with the external one (within 64 MiB), so the
    in-engine figure is itself verified;
  * the same bars at the quiet points as before (256 MiB).

The reason (the Mac's report, section 6): the ledger is the engine's 2 s report - up to ~2.75 s old when
/metrics serves it - while the arena moves GBs a second (a 14 GB regrow lands in 0.3 s), so the old script-side
instant comparison read a ledger from before a regrow against a refilled arena and failed on timing, not on a
real mismatch.

## What changed

### tools/mu1_quiet.py (new - the method)

The MU-1 quiet-point sampler, stdlib only (it runs on the Mac under the install's own venv python).  Two halves:

  * The PURE parts, every feed injected (the log text, the footprint figure, the ledger, the engine gap, sleep
    and now are callables/values), so they are pinned against fake metrics/footprint feeds with no server, no
    card, no ssh:
      - `quiet_wait` - p3lib-mufix.py's `quiet` in shape: wait for QUIET_S (8) with no movement line in the
        engine log AND the external footprint steady within 64 MiB over 3 s (the last movement unchanged across
        the window); bounded at 240 s; no quiet moment -> not quiet.
      - `point_verdict` - the quiet point's rule: quiet required; the ledger's total vs the external
        phys_footprint within 256 MiB; the engine's same-instant gap agrees with the external diff within
        64 MiB.  A missing gap is a missing agreement -> FAIL.
      - `moving_verdict` - the check during movement: EVERY engine-gap sample within 256 MiB, at least one.
      - `take_point` - one point end to end on the injected feeds (wait quiet, one more report, read the three
        figures, judge) -> the sample dict.
      - `parse_gap` / `parse_ledger` / `parse_step_facts` - the /metrics reads (the engine's gap by its key
        path; the ledger's mem section, then the gpu_map fallback; the P3 exit's metric reads), p3lib's shapes.
      - The bars and the timing are module constants - the one source the generated scenario names:
        MU1_TOL_MIB 256, MU1_AGREE_MIB 64, MU1_QUIET_S 8, MU1_MAXWAIT_S 240, MU1_MOVE_EVERY_S 5,
        MU1_STEADY_MIB 64, MU1_SETTLE_S 3.
  * The CLI, wiring the REAL feeds for the scenario tools/p3_exit.py generates: the install's /metrics over http
    with the config's key as x-api-key (read in-process, never printed), the host's `footprint` tool over the
    engine's pid, the engine's log.  Subcommands: up / chat / fresh / metrics / ledger / gap / clear / point /
    moving-verdict.  Each phase's exit code is its verdict and each prints its `SAMPLE <json>` for the run's
    results file.  A read that fails is the phase's FAIL, never a traceback.

### tools/p3_exit.py (mu1-reconcile is the tool's own)

`_mu1_scenario_script` generates the whole scenario (a plain @TOKENS@ template - the body carries awk/python
heredoc braces and bash's own `${VAR}`s an f-string would have to double): the install's own config copied to
the run's folder under the user cache (nothing written in the tree), the server started on the gate's own port
in its own process group (macOS has no setsid(1), so the install's python `os.setsid()`s it - the release_gate
`_server_up` pattern) with `SAGUARO_CACHE_CLEAR_API=1` for the drop, the port verified free before the start
(what holds it is not this run's: named, never killed), the engine's pid from the config's `exe`, the load as
one short chat + the arena's line + a settle, then the FOUR quiet points (at-load / after-100K /
after-give-way / after-drop) each taken by `mu1_quiet.py point` at a quiet moment, and the engine's gap watched
every 5 s during each ~100K conversation (`moving-verdict` over the watched file).  The claim line rides (the
gate's claim check reads it) and the trap stops the server's group and releases the claim.  The run's samples
ride after the marker into the results file.

  * `MAC_SCENARIOS` is now `(("arena-regrow", True),)` - mu1-reconcile is no longer a --mac-scenario check.  It
    runs the tool's generated scenario even when --mac-scenario is named.  --mac-scenario stays arena-regrow's.
  * arena-regrow did NOT get the sampler: the plan says "and arena-regrow where it shares the sampler", and it
    does not share it - arena-regrow's verdict is the arena growing back off the engine log (MU-2), not the
    reconcile.  It stays the manager's script, run as `bash <script> arena-regrow`, and is still NOT-RUN with
    its pointer without --mac-scenario.
  * The docstring, the `--mac-scenario` help and the dry-run example are updated to match.

### tools/test_p3_exit.py (the tests)

  * `Mu1Quiet` - the sampler on FAKE metrics/footprint feeds (the plan's ask), no server/card/ssh: a quiet
    point passes with the engine's gap agreeing; a point under movement never reaches quiet and FAILs; a
    disagreeing engine gap FAILs; a missing engine gap FAILs; a point past the 256 MiB bar FAILs; an
    unreadable footprint FAILs; the movement verdict needs every sample within the bar and at least one; the
    bars and the timing are the ruling's (256/64/8/240/5); the movement regex is the scenario's own (the Mac
    report's give/regrow/refill/give-way/K-V lines match, an ordinary INFO line does not); the /metrics reads
    (parse_gap walks the body, parse_ledger takes the mem section then the gpu_map fallback, parse_step_facts
    reads the P3 metrics); arena_now.
  * `CheckTable` - mu1-reconcile is the tool's own and needs no script on the host (the generated script carries
    the sampler, the claim line, the four points and the bars; it runs no p3-scenarios.sh); arena-regrow alone
    is NOT-RUN without --mac-scenario, with its pointer; with --mac-scenario arena-regrow runs the script and
    mu1-reconcile still runs the tool's own.  (The generated script is covered by the existing `bash -n` pin.)
  * `RunHost` - on mac, mu1-reconcile's samples ride after the marker into the results file and its exit code
    is the verdict.

## Tests run and their results (CPU only - no GPU, no engine, no nvidia-smi)

  * `python -m unittest tools.test_p3_exit` - **52 OK** (the module the plan's fake-feed tests live in; the
    17 new/changed tests above plus the 35 the kit already pinned).  Run one at a time, as the brief requires.
  * HIP syntax check (the brief names it runnable here, CPU-only, compile-only): `python tools/
    hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
    /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` - **97 of 97 HIP compiles clean for
    gfx1201**.  (This job is Python-only in tools/ and touches no HIP source; the check confirms the tree is
    healthy, not that this change compiles - there is nothing here for it to compile.)
  * `python tools/p3_exit.py <host> --dry-run` for mangonel / mortar / paul / mac - the check tables are
    intact (mac carries mu1-reconcile + arena-regrow; the other hosts unchanged); mu1-reconcile generates its
    scenario with no --mac-scenario, arena-regrow is NOT-RUN with its pointer without one.

## GPU / live tests left to the manager (this job ran none - the cards serve other work)

  * The mu1-reconcile SCENARIO itself, live on the Mac: `python tools/p3_exit.py mac` (mu1-reconcile is now the
    tool's own, so it needs no script on the host - just the Mac's beta install with a built
    build-metal/qfn/saguaro-qfn and a run config).  It starts the server, runs the two ~100K conversations,
    takes the four quiet points and watches the engine's gap through the movement.  This is the first live run
    of the generated scenario; the pure method inside it is pinned, but the scenario's bash (the server start,
    the engine-pid find, the point/moving phases) has only been `bash -n`'d and dry-run here.
  * arena-regrow is unchanged (still the manager's --mac-scenario script); its live run is as before.

## Open questions

  * The plan's closing "push" could not be done from this run - see BLOCKED.md (this run's permission config
    denies `git push*`).  The two commits are on the local branch `saguaro/q1-p3-mu1-quiet-point`; the branch
    has no upstream configured.
  * mu1-reconcile now ALWAYS runs the tool's generated scenario, even when --mac-scenario is named (the method
    is the tool's own, per the ruling).  If the manager would rather --mac-scenario could still override
    mu1-reconcile with a host-side script, that is a one-line change in `checks_for` - flagged, not decided
    here, since the plan puts the method in the tool.
  * The generated scenario's engine-pid match is `$1==exe || $2==exe` over `ps -axo pid=,command=` (the Mac's
    script matched `$2==exe`); the added `$1` arm is a harmless fallback.  Worth a glance on the first live
    run.