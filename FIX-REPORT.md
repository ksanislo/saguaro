# FIX-REPORT-long-soak-toy-144 - review fixes (1.4.4)

Base: 2b748d96a1 (the reviewed commit). This responds to REVIEW-RESULT.md (VERDICT: FIX-FIRST). One code commit
(62d87f3ad1: serve/server.py + serve/test_heap_trim.py) and this report. CPU build and the toy host only; nothing here
touches a GPU, starts an engine, or leaves a process running.

## Finding -> what I changed (or why not)

### HIGH - the fix never ran on the production start path (plan item 3 not done) - CHANGED

`start_heap_trim()` had one call site, inside `serve()`; production never calls `serve()` - `main()` serves through
`serve_loading()` / `take_over()` - so on the very path the 20,000-request soak measured, the trim thread never started
and the RSS growth was left unfixed.

- **serve/server.py**: `main()` now calls `start_heap_trim()` right after the first bind (`serve_loading()` succeeds,
  beside `load_state.port = ...`), so the one trim thread and its load line start for the whole life of the server,
  load included. `serve()` keeps its call (the test/scratch harness path); the singleton guard makes the two safe.
- **serve/test_heap_trim.py**: `test_production_start_starts_the_trim` runs the real entry point
  (`python -m serve.server --engine mock`) as a child and asserts the `[saguaro] heap trim is on` load line; it ends
  the wait on the child's `ready:` line so it fails fast when the wiring is missing.
- **Shown to fail before the fix, pass after**: against the base `server.py` (HEAD, no `main()` call) the new test
  fails in 1.6 s - "main() came up but the heap-trim load line never did", with the child's `ready:` line in the
  output; with the fix it passes in under 1 s. (Demonstrated by restoring the base file from git, running, then
  restoring the fix.)

### MEDIUM - no test covered the production path - CHANGED (with HIGH)

Nothing in the suite started the server the way production does (`main()`), which is why the gap went unnoticed. The
new `test_production_start_starts_the_trim` is exactly that test; it is the wiring check the review asked for.

### NIT 1 - serve/test_heap_trim.py had no newline at end of file - CHANGED

Added the trailing newline.

### NIT 2 - `start_heap_trim()` ran after the `serve_forever` thread in `serve()` - CHANGED

Moved the call above the `serve_forever` thread start, so the one load line is out before any request line can reach
stdout (the review noted a request log line could in principle precede it).

### NIT 3 - check-then-act race on the `_heap_trimmer` global - CHANGED

The check-and-set is now under a module-level `threading.Lock` (`_heap_trim_lock`), so two concurrent starts cannot
each spawn a trim thread - the same guard QFN puts around its `heap_trim_beside`
(engines/qfn/include/saguaro_qfn/core/idle_host_ram.hpp:125). The lock is held only for the check-and-set; the thread
start and the load line are outside it, and nothing re-enters it, so there is no deadlock path.

### NIT 4 - ref/RULES.md line 7 wants a change "OFF until measured"; the switch ships ON by default - NOT CHANGED (decision)

Left ON by default. Why:

- The change **is** measured: the soak ran it on vs off back to back (12,000 requests each, scratch/soak-fix-on.log /
  soak-fix-off.log) - RSS flat over the last 3k with the trim on against +3.3 MB with it off, rps unmoved. "OFF until
  measured" is satisfied by that measurement.
- The review itself rules it "noted, not required to change."
- Shipping it OFF by default would make the plan's growth fix (item 3, "fix what grows or slows") inert by default -
  the unbounded RSS growth would continue unless every operator opts in - which is the opposite of what this branch is
  for.
- If the manager prefers OFF until its own card-run measurement, it is a one-line default flip
  (`SAGUARO_SERVER_HEAP_TRIM` default `"1"` -> `"0"` in `start_heap_trim()`); the switch and the load-line machinery
  already support it. This is a preference the review flagged, not a required change, so it is decided here and said,
  not deferred.

## What I ran (CPU-only, one module at a time; no GPU, no engine, no model start)

- `python -m unittest serve.test_heap_trim` - **5 tests, 1.0 s, OK** (the four existing plus the new production-path
  test; the plan's test for this fix, well under 15 s).
- `python -m unittest serve.test_cut_tail` - 3 tests, OK (regression; the review's set).
- `python -m unittest serve.test_conversations` - 40 tests, OK (regression; the review's set - both start servers
  through `serve()`, which this branch's reorder touches).
- `python -m unittest serve.test_starting` - 24 tests, OK (due diligence: this module runs `main()` as a child, the
  path this branch changes; its assertions are substring/HTTP/exit-code, so the one extra load line and the daemon
  trim thread - whose first trim is 20 s out - do not affect it). The ResourceWarnings shown are pre-existing
  (`serve/telemetry.py` reading `/proc`), not from this change.

No process was left running: the test children are stopped by pid in cleanup (verified - no `serve.server` process of
this worktree remains).

## HIP / CUDA

The change touches only `serve/server.py` and `serve/test_heap_trim.py` - both Python. **No changed file has a HIP
part, so no HIP syntax check is needed** (and none was run); **no CUDA target is touched, so there is nothing to
build** - not deferred, there is simply no GPU code in this diff. The branch adds no C++/CUDA/HIP file.

## GPU tests left to the manager (none run here, per the plan's CPU-only scope)

Now that the wiring is fixed, the manager's card run with the real engine must show:

1. The load line `[saguaro] heap trim is on: malloc_trim(0) every 20 s on its own thread ...` **once at start** -
   now on the production `main()` path (before this branch it did not appear there at all).
2. Over a long card run, **no unbounded server RSS growth** - the shape to beat is the flat tail of the report's
   on-run; the trim walk costs about 0.5 s per GiB (QFN's figure, idle_host_ram.hpp:123) and holds one arena's lock at
   a time.
3. **Output bit-identical** between a run with the trim on and the same run with `SAGUARO_SERVER_HEAP_TRIM=0`.

## Rules

- ref/RULES.md: the change stays behind its own switch (`SAGUARO_SERVER_HEAP_TRIM`) with its one load line; "OFF until
  measured" is addressed under nit 4 above. QFN is the reference throughout (the trim is its `heap_trim_beside` port;
  the new mutex is its guard).
- D-069: no decision by a card's product name anywhere in the diff.
- No push - the branch carries the commits locally; pushing is the manager's job.