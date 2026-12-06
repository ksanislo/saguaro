# REPORT — qe2-engine-guards

Branch `saguaro/q1-qe2-engine-guards` (worktree `/data/llm/saguaro-q1-qe2-engine-guards`), base `afddfbab1`
(`F11: a model name no installed model has is answered by the loaded model (t8)`). Carried out
`PLAN-qe2-engine-guards.md`: the k5 QEngine survey's ideas 7, 8 and 9 for QFN (`engines/qfn`) as a shared piece
other engines can use later — a non-finite output guard, an engine-side step watchdog, and async logging — each
behind a setting with a sane default, each with a `docs/SETTINGS.md` row and a CPU unit test, committed per item.

All work was CPU-only in the sense the plan means: **no engine was executed, no test touched a device, no
`nvidia-smi` load**. The three new unit tests are header-only/CPU (no device, no CUDA context) — they were built and
run under the plan's own CUDA sm_75 tree at `nice -n 19` into `scratch/build-t4`, which is a build, not a run. Every
test run used the house venv `/opt/llm/saguaro/.venv/bin/python` (or a local `g++`), one module at a time. Only
worktree-relative paths were read or written, with the one exception the plan allows (the venv interpreter) and one
the plan's own text forced (the survey's source path is outside the worktree — see §2). Scratch went under
`scratch/` (gitignored). `serve/qfn_engine.py` was not edited. No sub-agents were used. No attribution lines.

---

## 1. The headline: the survey's "QFN has it? **No**" is wrong for two of the three

The plan asks for three guards. Two of them **already exist on this tree**, complete and wired; the survey's
"QFN has it?" answers for ideas 7 and 8 do not hold here. What was genuinely missing was the plan's *other* legs —
the pure, CPU-testable half extracted out of the engine, a unit test that pins it, and the `SETTINGS.md` rows.

| idea | survey's claim | this tree, at the base commit `afddfbab1` | what was actually missing |
|---|---|---|---|
| 7 — non-finite output guard | "QFN validates *inputs* … but nothing checks a forward's outputs" | **Already there** (#879): the kernel `logits_nonfinite_rows` (`engines/qfn/src/kernels/cuda/verify_kernels.cu:1018` — compiled for CUDA and, through the compat layer at `engines/qfn/CMakeLists.txt:74`, for HIP; Metal has a stub that reports missing) flags every window's rows beside the greedy pick; `Verifier::note_nonfinite` reads the flags; a hit ends the request with one log line and no tokens emitted; the server answers `EngineNonFinite` (`engines/qfn/serve/server.py:628`, `:669`) | the host half was inline in `verify.cpp` — extracted to a pure header, plus its test and rows |
| 8 — engine-side step watchdog | "**Server-side only** … no engine-side step timer" | **Already there** (issue #29): `--serve` runs a watchdog thread over the request's heartbeat (`engines/qfn/src/program/generate.cpp:13894`), `SAGUARO_WATCHDOG_S` (default 60) ends the engine with a bounded stall report and aborts; #1407's file-tier allowance and #31's report came with it | the thread's per-second decision was inline — extracted to a pure state machine, plus its test and rows |
| 9 — async logging | "QFN has it? **No**: the engine `fprintf`s to stderr synchronously" | **Correct** — nothing like it existed | all of it (this is the one genuinely new piece) |

Verified against the base, not assumed: `git show afddfbab1:…/verify_kernels.cu` already contains
`logits_nonfinite_rows`, `git show afddfbab1:…/generate.cpp` already contains `SAGUARO_WATCHDOG_S`, while
`strata/core/nonfinite.hpp` did not exist and `progress.hpp` had no `WatchdogState`.

So the work was: for 7 and 8, lift the decision logic out of the engine into header-only pure code and pin it with
a CPU test (the `batch_rows.hpp` pattern the tree already uses); for 9, build the machinery.

## 2. `SURVEY.md` — the plan's reference, restored from history (`49b5fefbe`)

The plan points at `/data/llm/logs/opencode-dev/plans/q1/k5-qengine-survey/REPORT-k5-qengine-survey.md`, which is
**outside the worktree** and off limits. The survey is in git history instead: `68d33f147` added it as
`REPORT-k5-qengine-survey.md` on `saguaro/q1-k5-qengine-survey`. Copied into the tree verbatim as `./SURVEY.md`
(496 lines added) so the plan's ideas 7/8/9 and their QEngine `file:line` references are readable from here. No
source touched.

## 3. Idea 7 — the non-finite output guard (`830712d8c`)

**New `engines/qfn/include/strata/core/nonfinite.hpp`** (41 lines, header-only, pure):

- `nonfinite_rows_mask(flags, rows, blocks)` (`:20`) — the kernel's per-row flags read into a mask, `rows` capped by
  the caller;
- `nonfinite_first_row(mask)` (`:29`) — the lowest flagged row, `-1` when clean;
- `nonfinite_row_pos(row, pos_b, base)` (`:37`) — the row's position in the window, `pos_b`'s per-row array or
  `base + row`.

**`engines/qfn/src/core/verify.cpp`** — `Verifier::note_nonfinite` (`:5019`) now reads through those three helpers:
same words, same order, `T` still capped at `kVerifyMaxT`. Nothing about the guard's behaviour changed; the words it
prints and the states it drops are the same.

**`engines/qfn/tests/core/nonfinite_scan_test.cpp`** (82 lines) — a clean window; one row's first and last slice;
several rows with the pick the lowest; rows past `T` unscanned; `pos_b` vs `base + row`; and the kernel's own 8×16
flag shape end to end.

**`docs/SETTINGS.md`** — two rows in the Qwen (`saguaro-qfn`) table: `SAGUARO_NAN_GUARD` (`:2257`, on — a clean run
pays no extra wait and the tokens are the same, a faulting request goes from garbage tokens to an error) and
`SAGUARO_NAN_INJECT` (`:2258`, unset — the debug hook that reports a window as non-finite without a GPU fault, so
the whole response is testable on a healthy card).

## 4. Idea 8 — the engine-side step watchdog (`5867929c2`)

**`engines/qfn/include/strata/core/progress.hpp`** (+63) — the watchdog thread's per-second decision, extracted:

- `WatchdogSample` (`:78`) — one second's worth: the clock, the heartbeat, busyness, the file tier's activity, the
  layer ticks, a blocking step's allowance;
- `WatchdogVerdict { Keep, NoteSlow, Fire }` (`:87`);
- `WatchdogState::tick(sample, limit_ms, io_limit_ms)` (`:102`) — the whole decision: the quiet limit, #1407's
  file-tier allowance (a tier still being read is *slow*, not stuck: `NoteSlow` once, then `Keep` to the allowance's
  end), the tier's +16-a-second busyness threshold and its 10 s staleness, and `progress_allow`'s hold;
- `WatchdogState::ticks_since(sample)` (`:128`) — the figure `stall_report` prints.

**`engines/qfn/src/program/generate.cpp`** — the watchdog thread (`:13894`) keeps only the sampling, the printing
and the abort; it switches on the verdict instead of carrying the arithmetic.

**`engines/qfn/tests/core/watchdog_test.cpp`** (180 lines) — idle never fires however long it is quiet; beats keep it
alive however slow the steps; at the limit, quiet fires; the tier reading gives `NoteSlow` once then `Keep` to the
allowance's end, a beat starts a new window and its note comes again; the tier idle 10 s inside the window ends the
allowance; `progress_allow` holds past its end; `io_limit` 0 buys nothing; +15 a second is not "the tier is being
read"; the quiet clock runs from the last beat or idle second, not the request's start; and `ticks_since`'s figure
across a beat.

**`docs/SETTINGS.md`** — `SAGUARO_WATCHDOG_S` (`:2259`, 60) and `SAGUARO_WATCHDOG_IO_S` (`:2260`, 10×) in the Qwen
table. The row is explicit that the Qwen engine defaults 60 while the **general table's** `SAGUARO_WATCHDOG_S` row
(`:239`) defaults 180 and belongs to the GLM engine — the two were one name with two defaults, which is exactly the
kind of thing a reader gets wrong.

## 5. Idea 9 — async logging (`eb7ca35e5`) — the genuinely new piece

**New `engines/qfn/include/strata/core/async_log.hpp`** (397 lines, header-only):

- `LogQueue` (`:49`) — the bounded queue and all of its logic: 1024 slots of 1 KiB, `push` **never blocks** (a full
  queue drops the *oldest* line and counts it), a line longer than its slot is cut to it and marked `~`, a line with
  no newline of its own is given one, `pop`/`size`/`drops`/`stats`. Pure — the test pins it without a device.
- `drain_loop` (`:195`) — the pipe's bytes into the queue, whole lines, splitting on `\n` and keeping the unfinished
  tail; it never touches the real stderr, so however stalled the reader is the pipe keeps being emptied.
- `writer_loop` (`:262`) — the queue to the real stderr, one line at a time **in order**, saying the drop count once
  a burst is through.
- `async_log_flush(deadline_ms)` (`:302`) — the exit paths' bounded flush; idempotent, safe from any thread.
- `async_log_install()` (`:318`) — `SAGUARO_LOG_ASYNC=0` leaves the synchronous stderr exactly as before; otherwise
  fd 2 goes through a pipe, the two threads come up and `atexit` registers the flush. False when off or when the
  pipe/`dup` fails — the engine keeps its synchronous log and nothing is lost by the attempt failing.

**`engines/qfn/src/program/generate.cpp`** (+24/-2):

- `async_log_install()` at the top of `main` (`:2942`), beside the existing `setvbuf(stdout, …, _IONBF, 0)` — the
  same reasoning the file already gives for unbuffered stdout ("the interesting output is the output before a
  crash"), applied to stderr.
- `saguaro_fatal_trace` (`:2923`) and `backtrace_symbols_fd` now write to `async_log_real_fd()` — **past** the
  queue. A crash's stack trace must not wait on a stalled reader, and the queue's threads may never run again.
- `async_log_flush()` before both watchdogs' `std::abort()` (`:13928`, `:26663`) — `abort` runs no `atexit`, and the
  stall report it just printed is sitting in the queue.
- `async_log_flush()` beside the `fflush(stderr)` at all five `std::_Exit(1)` sites (`:15780`, `:16582`, `:23793`,
  `:24046`, `:24881`) and the Metal `_Exit(0)` (`:25839`) — `_Exit` runs no `atexit` either.

**Why the protocol is safe.** `READY`/`DONE`/`BDONE`/`ERR`/`T`/`PP` are on **stdout**, which is unbuffered and never
enters the queue. The server's liveness and #1317 stall detection read stdout's lines: the pump is `for line in
proc.stdout:` (`engines/qfn/serve/server.py:1625`) feeding `lines.put(line)` (`:1717`), and `heard` — the clock
`_stall_check` measures silence against — is reset from those lines (`:3329`). Stderr goes elsewhere entirely, to the
log via `copy_lines` (`:1444`). So nothing the server *decides on* can be delayed by a stalled log reader; only the
log file's arrival time can be.

**`engines/qfn/tests/core/async_log_test.cpp`** (329 lines) — the queue on its own (FIFO, the missing newline, the
cut and its marker, drop-oldest with its count, the wrap three rounds over, the figures not moving while draining),
then the whole path with a pipe standing in for the journal: `SAGUARO_LOG_ASYNC=0` does not install and leaves fd 2
alone; `=1` installs and moves the real stderr behind another fd; three writers in lockstep put 3000 lines past the
queue behind a reader that is **not reading** — none of them waits, the oldest go and are counted, and the figure the
writer says is the queue's own; each stalled writer's survivors keep their order; then 200 more lines arrive whole
and in order once the reader reads; and the flush is bounded by its deadline.

**The test earned its keep.** It found a real bug in the first cut of `drain_loop`: the exit paths' last pass pushed
whatever the pipe still held as **one** line, so an exit flush collapsed the last batch of log lines into a single
cut line. It splits now, the unfinished tail included (`async_log.hpp:236`-`:256`).

**`docs/SETTINGS.md`** — `SAGUARO_LOG_ASYNC` (`:2261`, on), with the trade-off stated plainly: a full queue drops
the oldest line and says how many, the order is kept, a hard kill can lose the queue's last lines, and `0` is the
synchronous stderr exactly as before.

## 6. Tests run, and what they found

| what | how | result |
|---|---|---|
| `nonfinite_scan_test` | `g++ -std=c++20 -Werror -Wall -Wextra`, then the CMake target + ctest | ok |
| `watchdog_test` | same | ok |
| `async_log_test` | same | ok — and 20/20 over repeated runs of the CMake-built binary (it is threaded and timing-dependent) |
| all three under the real build | `cmake --build scratch/build-t4/qfn --target …` then `ctest -R "async_log_test\|watchdog_test\|nonfinite_scan_test"` | 3/3 passed (0.53 s) |
| `tools/test_settings_doc.py` | house venv, after each of the three commits and again at HEAD | 5 tests OK |
| `tools/check_hip_compat.py` | house venv | rc 0 — every CUDA name/header the HIP build compiles has a mapping, no inline PTX, no `void*` arithmetic |
| `tools/check_pre75.py` | house venv | rc 0 over 176 CUDA sources — every sm_70+ intrinsic sits in a guard the sm_61 pass does not compile |

The three new tests are registered in `engines/qfn/CMakeLists.txt` (`async_log_test` links `Threads::Threads`;
`find_package(Threads REQUIRED)` is already there at `:162`).

`tools/test_settings_doc.py`'s curated `ENGINE_CHECKED` list was deliberately **not** extended: it is the R3
audit's frozen set of 167 names (its own `test_engine_checked_list_is_stable` pins that), and the test only checks
that listed names are *documented* — the new rows are documentation, not new engine reads.

## 7. The build (the plan's own step)

`PATH=/usr/local/cuda-13.1/bin:$PATH nice -n 19 …/python tools/build.py scratch/build-t4` — CUDA 13.1, sm_75, no
GPU runs.

- **`saguaro-qfn` linked, 106 MB**, stamp `scratch/build-t4/QFN-BUILD.json` (`archs: [75]`, `targets:
  ["saguaro-qfn"]`, 2026-12-05 18:03).
- **0 errors.** `generate.cpp.o` — the file ideas 8 and 9 change — compiled clean, as did `verify.cpp.o` (idea 7).
- **9 warnings, all pre-existing, none from a changed line.** `layer.cpp` ×5, `conversation_file.cpp` ×2,
  `verify.cpp:3624` (`raise_flag`'s unused `f` — my hunks there are at `:2`, `:5021`, `:5032`) and
  `generate.cpp:16896` (an unused `w` — outside every hunk of my diff). No warning names `async_log.hpp`,
  `nonfinite.hpp` or the new `WatchdogState`.

One note on the build: the first attempt was killed mid-compile when the shell tool timed out; it was restarted
detached (`setsid`) and completed. The log `scratch/build-t4.log` shows both attempts.

## 8. GPU tests left to the manager

Nothing in this run touched a GPU. From `SURVEY.md`'s own list, the three that bear on this work:

1. **Idea 7 (output guard)** — the fault-injection test (`SAGUARO_NAN_INJECT` exists precisely for this: it reports a
   window as non-finite with no GPU fault, so the whole response — the request's error, the state drop, the server's
   retry — is testable on a healthy card), plus one T4 soak to confirm no false positives. QEngine ran its soak long
   enough to call non-finite fp16 "not seen in testing"; that claim was never re-measured here.
2. **Idea 8 (watchdog)** — a T4 injected stall (SIGSTOP a worker in a debug build), confirming the requests fail,
   the stall report lands, and the exit restarts cleanly under llama-swap. The report's *content* is CPU-testable
   (and `WatchdogState` is pinned), but whether 60 s is the right limit for a real wedged card is not.
3. **Idea 9 (async log)** — a soak with a slow stderr reader: confirm the drop count appears, the lines' order holds
   in the log file, and no step is stepped on. The CPU test pins the mechanism with a pipe nobody reads; the real
   reader is journald under a rate limit.

Also worth a card pass, though not in the survey's list: **the engine's startup log now goes through the queue**
(`async_log_install()` is at the top of `main`, so the load's lines are queued too). A start that prints thousands
of lines while the server's `copy_lines` thread is still coming up is the one place drops are most likely — worth
confirming on a real start that the log is whole.

## 9. Open questions

1. **The survey's "QFN has it?" answers were wrong for 2 of 3 ideas.** Ideas 1-6, 10-12 carry the same kind of
   claim ("QFN has it? No", with a `file:line`). They should be re-checked against this tree the same way before any
   of that work is scheduled — the survey was written against a QEngine-shaped picture of QFN, and at least two of
   its three "No"s here were already implemented.
2. **`SAGUARO_LOG_ASYNC` defaults on, and that is a behaviour change.** Before: a stalled log reader stalled the
   engine (bad, but the log was whole). After: the engine keeps stepping and the log can be missing lines, with one
   line saying how many. That is the right trade for an unattended product, but it is a trade — should it ship off
   until the soak in §8.3 confirms, or stay on?
3. **The queue's size.** 1024 lines of 1 KiB (1 MiB) was chosen to match the survey's description and the engine's
   line lengths, not measured. The 70 W-capped read runs the survey mentions as a motivation produce heavy trace
   volume; whether 1 MiB absorbs a real journald rate-limit window is a measurement, not a guess.
4. **Two watchdogs, one with an allowance.** The `--serve` watchdog (`:13894`) has #1407's file-tier allowance and
   `progress_allow`; the `SAGUARO_SPEC_WATCH` one (`:26646`) has neither. Idea 9's flush was added to both, but
   whether the spec watchdog should also get the tier allowance is a separate question this plan did not ask.
5. **`SAGUARO_WATCHDOG_S` means two things.** The general table's row (`:239`, 180) is the GLM engine's; the Qwen
   row (`:2259`, 60) is `saguaro-qfn`'s. The Qwen row now says so explicitly, but the name collision itself is
   worth resolving — a reader (or a script) that sets one gets the other engine's semantics.
6. **The plan's survey path is outside the worktree.** `SURVEY.md` was restored from git history (§2). If the
   manager wants the survey to stay a first-class reference, the copy in the tree is now the one to read; the
   original path was not touched.

## 10. Commits

| commit | what |
|---|---|
| `49b5fefbe` | `SURVEY.md`: the k5 survey copied into the tree verbatim from `68d33f147` (the plan's reference path is outside the worktree) |
| `830712d8c` | idea 7: `strata/core/nonfinite.hpp` + `note_nonfinite` reads through it + `nonfinite_scan_test` + the two `SETTINGS.md` rows |
| `5867929c2` | idea 8: `WatchdogState`/`WatchdogSample`/`WatchdogVerdict` in `progress.hpp` + the thread switches on the verdict + `watchdog_test` + the two `SETTINGS.md` rows |
| `eb7ca35e5` | idea 9: `strata/core/async_log.hpp` + the install/flush/real-fd wiring in `generate.cpp` + `async_log_test` + the `SETTINGS.md` row |

Diffstat vs base `afddfbab1`, the four work commits: **11 files changed, 1666 insertions(+), 47 deletions(-)** —
`SURVEY.md` 496, `async_log.hpp` 397, `async_log_test.cpp` 329, `watchdog_test.cpp` 180, `nonfinite_scan_test.cpp` 82,
`progress.hpp` +63, `generate.cpp` 92 (ideas 8 and 9 together), `CMakeLists.txt` +16, `nonfinite.hpp` 41,
`verify.cpp` 12, `SETTINGS.md` +5. With this report it is 12 files / 1909 insertions.

No QEngine code was copied — all three pieces are re-stated from this tree's own kernels and call sites — so no MIT
notice travels with them.

*This report is force-added: `REPORT-*.md` is excluded by repo convention (`.git/info/exclude:457`), and the plan
asks for this report to be committed (precedent: `883c5a463`, `3bcd9c2af`).*