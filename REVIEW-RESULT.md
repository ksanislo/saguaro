# REVIEW-RESULT - CI4 (1.2.5): make the python test job's "Server tests" step faster without losing coverage

**Verdict: MERGE-WITH-NITS.** No correctness bug found: the one production hot path (serve/server.py:3305-3332) and the
two poll-interval lines (:9794, :10260) are behaviour-preserving under an independent re-derivation, the generated
`serve/qfn_engine.py` was correctly left alone and still re-derives byte-identically, no test was removed or weakened,
and the step's speed-up reproduces here. Findings below are test-margin risks and latent edges, none blocking.

Range `git diff eb16f5657a27349f05abb3a5f92e49e87a3f7d44..HEAD` (5 commits, 6 files): `serve/server.py` (+32/-11),
`serve/test_read_rate_true.py`, `serve/test_priority.py`, `serve/test_telemetry.py`, `serve/test_switch.py`,
`REPORT-ci4-test-speed.md`.

## Re-verified independently (all on this host, CPU only, foreground)

| check | how | result |
|---|---|---|
| `ByteTokenizer.encode` byte-identical to the pre-CI4 scan | `scratch/review_tok_diff.py`: 40 k random strings x random `plain` ranges x 3 tokenizer classes x parse_special off/on, incl. a class whose specials are **prefixes of each other** (`<a>`, `<a>b`, `<a>b<c>`) and one with a **duplicate** special | **0 mismatches** (240 k encodes) |
| generated file not hand-edited, nothing owed | `scratch/review_gen_check.py`: ran `tools/saguaro/extract_qfn_engine.py` with `OUT` into `scratch/qfn_engine.regen.py` | `identical: True` (153 definitions). Its source `engines/qfn/serve/server.py` is unchanged in the range, and `serve()`/`serve_loading()` are not in the extractor's ROOTS, so no regeneration was owed - the rule "change the source, run the generator" was respected by not touching it |
| nothing removed or merged | `git grep -c "def test_"` at both ends | **1352 test defs in 56 modules at eb16f5657 and at HEAD**; no `skip` line added or removed anywhere in the diff |
| the step's own totals | the CI command verbatim (`scratch/review_run_server_tests.py`, `.github/workflows/tests.yml:59-70`): `python -X faulthandler` + `discover -s serve -p "test_*.py" -t . -v` | `Ran 1363 tests in 543.037s / OK (skipped=16)` (report: 588.3 / 580.2 after, 1082.8 / 1094.2 before) |
| per-module numbers | one process each, `-X faulthandler` | read_rate_true 1.62 (18 OK, report 1.6) - ds4_restore_points 2.45 (9 OK, report 2.4) - telemetry 5.50 (23 OK, 5.5) - switch 9.80 (13 OK, 9.8) - priority 107.18 (95 OK, 108.0) - server 73.77 (214 OK, report 63.3; this box ran busier) - loop_guard 10.76, logprobs 1.74, mcp 8.42 (its "before" 14.0), detok 3/3 skipped. Every module rc=0, logs in `scratch/rev_*.log` |
| the `plain` fallback branch really runs in the suite | `scratch/review_cover_probe.py` wraps `encode` with a counter, one module per process | `test_ds41_conformance`: `{'whole': 0, 'fast': 482, 'fallback': 8, 'fallback_chars': 4834}` - the rare path is exercised, so a change to it is testable. `test_loop_guard`/`test_tools`/`test_inkling2_nothink` never enter it (1466/357/630 fast) |
| paths, secrets, GPU | diff grep for absolute paths and secret words: nothing but prose; the only writes stay under the repo's own state note (`ROOT / models_mod.LAST_GOOD`, `serve/test_switch.py:119`) | clean. No CUDA/HIP binary, no engine, no GPU probe run or needed: the 16 skips are pack tokenizer / DeepSeek+Hy4 packs / optional OpenAI SDK / transformers / Windows job objects - none GPU |

## "Behaviour with the feature OFF must be unchanged"

- **parse_special off** (serve/server.py:3306-3307): the old loop's `if parse_special and ...` short-circuited before
  any `startswith`, so with it off it was a per-character `text[i].encode("utf-8")` walk - byte-identical to
  `list(text.encode("utf-8"))`, including with a non-empty `plain` (`plain` was only ever tested inside the same
  `and`, so ignoring it off-path is not a change). Confirmed by the differential above over all three classes.
- **parse_special on**: `rx.finditer` is leftmost-first, which is the old loop's "first special in list order at this
  offset", so prefix-overlapping and duplicated SPECIALS keep their old winner (`256 + SPECIALS.index(...)` returns the
  lowest index, as `enumerate` + `break` did). A match inside `plain` hands the rest of the text back to the old
  one-character walk from the last emitted special (:3317-3327), which is exactly the old scan from that offset.
- **`answer_delay`** (serve/test_priority.py:109,147): default `None` leaves `time.sleep(self.delay)` for every other
  engine; only `QuickRead` (:2034) sets it, and only the answer loop is affected - the read's pace (:138) is the tested
  shape and is untouched.
- **poll_interval 0.5 -> 0.05** (:9794, :10260): across the 53 `shutdown()` sites in `serve/test_*.py` no test asserts
  or sleeps on a shutdown duration (only `serve/test_server.py:962` matches `sleep|assert*Less|assert*Greater` within
  3 lines, on unrelated data). `ThreadingHTTPServer.service_actions()` is a thread-GC prune, so 10x more selector
  wake-ups cost nothing; the load page is taken over on the same socket by `take_over()` (:10264-10271), so the shorter
  poll cannot open a port gap. `stop_signals` (:10476-10479) is untouched.
- No lock is added or re-acquired anywhere in the diff (nothing nested); no new `print`/stdout writer, so the suite's
  existing interleaving of server lines with `-v` output is unchanged.

## Findings

1. **Low-medium - `serve/test_priority.py:2280` narrows a race the test depends on.** `every_turn` now runs its mock
   at 120 tok/s, so the blocker's answer (80 tokens, `blk`) holds the engine ~0.67 s instead of ~1.33 s, and both row
   turns must reach the queue inside it (`:2298`'s 10 s deadline then fails at `:2302`). Three repeats here are stable
   (7.669 / 7.666 / 7.640 s) and the margin is ~100x in the quiet case, but the report itself describes a box shared
   with the live server and another agent's runs. Cheaper shape that keeps the speed: keep 120 tok/s and lengthen only
   the blocker's answer (e.g. `[blk * 2, LONG]`) so the queueing window stays 1.3 s.
2. **Low - `serve/test_telemetry.py:149-151`: absolute slack halved along with the ratio.** The per-op deadline is real
   (`serve/telemetry.py:127-130` re-arms it per `@op` line), so 0.5 s sleeps against `TIMEOUT = 0.75` keeps the old
   1.5x ratio - but the absolute slack went 0.5 s -> 0.25 s, and the assertion at `:154` (`r.skip == set()`) fails on a
   sleep that overshoots. Same loaded-box class as 1.
3. **Low (latent) - `serve/server.py:3308-3311` with an empty `SPECIALS`.** `"|".join([])` compiles to the empty
   pattern, which matches at every offset, so `self.SPECIALS.index(m.group())` at :3329 raises `ValueError: '' is not
   in list` where the old scan returned bytes (checked directly). Nothing in the repo has an empty specials list (every
   subclass appends to the 6 base ones), so this is a trap for a future tokenizer, not a live bug; `if not
   self.SPECIALS: return list(text.encode("utf-8"))` closes it.
4. **Low (perf only, no regression) - the `plain` fallback gives up the rest of the prompt.** One protected literal
   anywhere sends everything from the previous special to the end through the one-character walk (:3317-3327) and
   returns, so a quoted `</think>` late in a 100 K-token history loses the fast path for the tail. It can only ever be
   faster than the pre-CI4 scan, and the fallback is rare and covered (8 of 490 encodes in `test_ds41_conformance`);
   resuming `finditer` after the protected span instead of returning would keep the win.
5. **Info - the beat clock patches a module global, not a local.** `serve/test_read_rate_true.py:107` swaps
   `serve.qfn_engine.time` for the duration of each `step()`. It is correct as written: the pump's only monotonic use
   inside `_admission_wait` is its own beat (`serve/qfn_engine.py:2411,2420-2432`), the Service hooks it calls come from
   `serve/server.py:10917-10990` and read `serve/server.py`'s own `time` (mocked as `time.time` at
   `serve/test_read_rate_true.py:123`), `RHB`'s stamp uses `time.time` (`serve/qfn_engine.py:1387`) which `BeatClock.__getattr__`
   passes through, and the harness has no threads (only `threading.local`/`Event` at `:83,:102`). But the patch is
   process-wide while it is on: a future test that drives a pump from a thread while another thread uses the driver
   would silently read the walking clock. Worth one line in the class docstring.
6. **Info - the harness change (`serve/test_read_rate_true.py:34-61,107`) keeps every tested branch alive; one
   incidental branch stops being taken.**
   With `NowQueue` + `BeatClock` the empty-queue poll answers at once and the beat always reads as elapsed, so
   `_admission_wait`'s "empty, beat not due yet -> keep polling" branch (serve/qfn_engine.py:2420-2423) is no longer
   exercised by these 18 tests. Nothing asserted it (the old runs took it ~19 times per BRP purely as waiting), so no
   assertion was weakened - just a branch the module used to cover incidentally and now does not.
7. **Low - two in-suite servers still pay the 0.5 s poll.** `serve/mcp_fake_server.py:165` and `serve/test_turbo.py:213`
   still call `serve_forever()` with the default, so their per-test `shutdown()` teardowns keep costing 0.5 s each
   (`test_mcp` fell 14.0 s -> 8.42 s here from the other change alone). The CI "Installer and tools tests" step has seven
   more of them (`tools/test_setup_dash.py:777`, `tools/test_card_tools.py:36`, `tools/card_tests/test_park_build.py:146`,
   `tools/card_tests/test_park_beside.py:374`, `tools/test_concurrent_check.py:85`, `tools/test_setup_tui.py:353`,
   `tools/test_ds4_vision_pack.py:116`) - outside this plan's step, listed for the next one.
8. **Nit - report citations sit a few lines low.** The two poll sites are `serve/server.py:9794` and `:10260` (report:
   9777, 10243), `stop_signals` is `:10476-10479` (report: 10473), `encode` is `:3305` (report: 3302). `_closed_as_rendered`
   at `:6239` and `serve/test_server.py:1076` are right. Also `c08bf74f7`'s "the per-char scan of the six specials ran
   over every prompt" overstates the off-path cost (the old test short-circuited before any `startswith`); the win is
   still real and reproduces (`test_ds4_restore_points` 21.1 -> 2.45 s here).

## Steps 1-3, judged

Step 1's table matches this box within load noise, and its nohup lesson is code-true (`stop_signals`
serve/server.py:10476-10479 keeps an inherited-ignored signal ignored) - my runs were foreground with SIGHUP/SIGINT at
default, which is why the stop tests behaved. Step 2's five changes are each the wait, not the assertion, and every
module re-ran green here. Step 3 was correctly not taken, and the reason is verifiable rather than asserted:
`serve/test_starting.py:34`, `serve/test_load_crash.py:32` and `serve/test_switch.py:119` all read and delete the same
repo note (`ROOT / models_mod.LAST_GOOD`), so parallel lanes would interleave it on top of the SIGHUP problem.
Open question 1 (`ScreenStops.test_maya_killed`'s one-shot child count) is correctly left as the manager's call - it did
not reproduce in this review's full run.

## Not run here - left to the manager (GPU)

Nothing GPU-side was run or needed by this diff, per the brief. Per CONTRIBUTING/tests.yml and the report's own list,
the card-side work stays with the manager: the engine's CUDA build and its GPU ctests on the V100s; the
`qfn-hip-compile` job (manual `workflow_dispatch`, gfx1201 in the ROCm image) and the AMD parity ctests
(`tools/qfn/build_hip.sh`); the per-card runs (`scratch/card-test-lost-read.sh` and friends, the live-install page line
from W2); and the CI runner timing that would let the step's 25-minute ceiling drop (report open question 3).
