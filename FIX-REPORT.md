# FIX-REPORT.md — ple-disk-stalls: the review's findings, fixed

Branch `saguaro/q1-ple-disk-stalls`, on top of the review commit `8bbfe36af` (REVIEW-RESULT.md, verdict FIX-FIRST).
Every finding is fixed — the one HIGH (H1) and all five nits (N1-N5); nothing was skipped. One commit per
finding, named paths, no attribution lines:

| finding | commit | file(s) |
|---|---|---|
| H1 | `0a958569c` | `tools/test_repeatable_switches.py` |
| N1 | `444fd031d` | `engines/qfn/include/strata/core/ple_auto.hpp`, `engines/qfn/include/strata/platform/io_prio.hpp` |
| N2 | `8e6f15369` | `engines/qfn/include/strata/platform/io_prio.hpp`, `engines/qfn/src/core/session_dir.cpp` |
| N3 | `4910bba07` | `engines/qfn/src/program/generate.cpp` |
| N4 | `69afbf644` | `engines/qfn/src/program/generate.cpp` |
| N5 | `dfc8daaa8` | `engines/qfn/src/core/session_dir.cpp` |

No GPU anything ran here (no CUDA/HIP binary, no engine, no `nvidia-smi`); the GPU list for the manager is at
the bottom.

## H1 — the unclassified env read (the review's one HIGH, blocks merge) — FIXED

**The finding:** step 2's new engine env read `SAGUARO_SESSION_IO_PRIO` (`session_dir.cpp`'s `session_io_prio()`)
was classified nowhere in `tools/test_repeatable_switches.py`, so `test_every_switch_read_is_classified` failed on
this branch; the test's own docstring requires the author of a new read to classify it, and the sibling tasks landed
their classifications with their switches (`549897e60`, `6dd3c282a`).

**What changed:** `"SAGUARO_SESSION_IO_PRIO"` added to the `NEUTRAL` frozenset, in the list's alphabetical place
(between `SAGUARO_SESSION_GOLDEN_PRINT` and `SAGUARO_SHORT_READS`). NEUTRAL rather than REVIEW, on the review's own
reasoning: `--repeatable` touches no I/O priority and the folder's bytes never change — the switch moves where the
folder's threads' requests queue in the drive's scheduler, never what they write, so level 1 neither forces it nor
is affected by it.

**Verification:** the test's own scan reproduced the review's way — `SRC`/`EXTS`/`READ` and both lists imported from
the module, recomputed against the worktree (`scratch/fix/scan_check.py`): 675 reads, `unclassified` empty, neither
list stale, no overlap; the read is still found at `engines/qfn/src/core/session_dir.cpp` (the N5 change keeps the
`getenv` in a read position the scan's regex matches). The `python -m unittest tools.test_repeatable_switches` run
itself is NOT run here — the plan names only the two CPU test modules, and the review's convention was to leave the
module run to whoever owns the brief; it is listed for the manager below (the scan above is the same check the test
makes).

## N1 — missing trailing newlines — FIXED

**The finding:** both new headers ended without a trailing newline ("\ No newline at end of file" in both diffs).

**What changed:** a newline appended to `ple_auto.hpp` and `io_prio.hpp`; no content change (the diff is one line
per file, the marker gone).

## N2 — the start line claims idle priority where there is no knob — FIXED

**The finding:** on Windows/macOS the folder's start line still says "the folder's writer, preloader and reader pool
run at idle I/O priority", but `set_thread_io_prio` is a no-op there (the non-Linux arm returns false for any
non-Normal class); the `docs/SETTINGS.md` row says "No knob on Windows/macOS", the engine's line did not.

**What changed:** the review's second arm — print the line only when the class was really set. `io_prio.hpp` gains
`thread_io_prio_available()` (`inline constexpr`: true on Linux, false elsewhere, with the doc comment pointing at
the docs row), and `session_dir.cpp`'s `open()` gates the `say()` on it. Windows/macOS now log nothing about a
priority that was never applied — consistent with the silent "normal" arm's design and with the docs row. The
threads' `set_thread_io_prio` calls are untouched (still a harmless no-op there).

**Verification:** `session_dir.cpp` `-fsyntax-only -Wall -Wextra -Werror` clean on this box (the Linux arm); the
non-Linux arm syntax-checked through a `-U__linux__ -U__unix__` TU of the header (`scratch/fix/io_prio_nonlinux.cpp`).

## N3 — provisional warnings contradict a later `ram` resolution — FIXED

**The finding:** under `--ple-io auto` on a slow drive, the slow-probe WARNING ("kept direct: pass --ple-io mmap or
--ple-io ram to change it") and the rotational-disk warning (#605) print BEFORE the auto resolution may pick `ram` —
the log can say both "kept direct" and "auto: ... ram". Cosmetic; the resolution line follows and is the one the
report points the manager at.

**What changed:** both warnings gated on `o.ple_io != "auto"` — under auto the resolution's one line
("--ple-io auto: <the rule's figures and choice>") is the line that speaks (it runs after the K/V pins and the
expert tier's capped budget, so it knows what the provisional warnings cannot). Explicit `direct`/`mmap`/`ram`
behaves exactly as before; the `auto_mmap` branch was already forced off for auto. The informational "(fine)" probe
line still prints under auto — a fact about the provisional open, no contradiction.

**Trade-off, disclosed:** when auto resolves to `direct` on a slow or rotational drive, the resolution line names
`direct` but the drive-slow advice (the stall-watchdog and #605 texts) is not repeated. Deferring the warnings to
after the resolution was considered and not done: it restructures a 28k-line file that cannot be compiled on this
box, for a line the review itself calls cosmetic and points the manager past.

**Verification:** `generate.cpp` cannot compile here — `capture_lock.hpp` includes `cuda_runtime.h` and the box has
no `nvcc`/`hipcc` (the review verified; re-confirmed, and the repo's HIP compat shim needs the HIP runtime, also
absent). The edited regions were extracted VERBATIM into a stub TU and compiled `-Wall -Wextra -Werror` clean
(`scratch/fix/gen_hunks.cpp`, the sibling tasks' extraction way — it checks syntax, brace balance and the fprintf
format/arg lists). Full-file compile is manager item 1 below.

## N4 — two provisional log lines vs the resolved mode — FIXED

**The finding:** (1) the NTFS note prints `--ple-io %s` with `o.ple_io` ("auto") rather than the resolved mode;
(2) the provisional Direct open's keep-alive line prints even when auto later reopens the table as `ram`, where
keep-alive is zeroed.

**What changed:** (1) the note now names the resolved mode: the explicit flag's value, or `auto (resolved to ram)` —
under auto the note's own condition (`ple_table.mode() == Mmap`) can only hold for a resolved ram, the provisional
open being Direct; the comment above it already said "The resolved mode is what counts". (2) the "kept awake" line is
silent under auto (the resolution's ram-lock line says what runs); an explicit mode's provisional open is its final
one and the line stands. The "keep-alive off" sibling is untouched: the review flagged only the "kept awake" line,
and under auto with the env's keep-alive off that line stays accurate for a direct resolution. Same verbatim-extraction
verification as N3 (the regions re-extracted after the final state, clean).

## N5 — the env re-read per call — FIXED

**The finding:** `session_io_prio()` re-reads `SAGUARO_SESSION_IO_PRIO` on every call — twice for the one `say()`
line, once per spawned thread. Harmless; a function-local static would keep the run's arm unambiguous by construction.

**What changed:** the read moved into a function-local static (IIFE init) — read once per run; the writer, the fetch
pool and the preloader all take the run's one arm even if the environment were to change underfoot. The init is
thread-safe (C++11 magic statics) and `open()` reads it before the threads are spawned anyway. No test manipulates
the variable (`session_dir_test` sets only `SAGUARO_CKPT_SPREAD` — checked), so caching cannot change any test's
view. `-fsyntax-only -Wall -Wextra -Werror` clean.

## Tests run in this pass (the plan's modules, one at a time)

The plan names two CPU test modules — the auto choice's and the pressure rule's. Exactly those were run, one at a
time, from the existing CMake tree (`scratch/build/ple-cpu`), `nice -n 19`, `TMPDIR` inside the worktree:

- `ple_auto_test`: **24/24 checks passed** (rebuilt after the N1 newline in `ple_auto.hpp`).
- `host_pressure_test`: **86/86 checks passed** (no source of its in this pass; built up to date).

Both match the review's counts. Plus, not test modules:

- H1's scan reproduction (`scratch/fix/scan_check.py`): SCAN-OK (above).
- `session_dir.cpp` syntax checks after N2/N5: clean; `io_prio.hpp`'s non-Linux arm: clean (above).
- `generate.cpp`'s N3/N4 hunks: verbatim-extraction TU, clean (above).

NOT run, and why: `tools/test_repeatable_switches` as a unittest module (the plan names only the two CPU modules;
its scan was reproduced instead — the green run is listed below); the two doc tests (the review read both — the
additive doc rows cannot fail them, and no docs changed in this pass); `session_dir_test` (the plan names none; the
previous run built it without running — the N2/N5 changes are syntax-checked here, and the card build's suite is
manager item 8).

## GPU tests left to the manager (none run here)

The review's list stands (REPORT-ple-disk-stalls.md:157-177; REVIEW-RESULT.md "GPU tests left to the manager"),
condensed, in its order:

1. **The full build**: `tools/qfn/build.sh` (or the setup's build) for CUDA and HIP — `generate.cpp` was not
   compiled on this box (no toolkit). The N3/N4 edits are log-line-only and extraction-verified, but the full file
   needs the toolkit. The CPU targets build clean here.
2. **The two CPU tests in the manager's build tree**: `ctest -R "ple_auto_test|host_pressure_test"` (both pass here,
   from the coder's CMake build, after these fixes).
3. **The plan's measurement**: `CFG=<the Qwen4 config> ./scratch/ple-disk/run.sh` — the max all-slot gap, `after`
   vs `before`. The script's log evidence is the `--ple-io auto` resolution line, which these fixes do not touch
   (checked: the script greps only that line; the measurement is client-side chunk timestamps).
4. **`ram` mode on the manager's box** (146 GB): `--ple-io auto` resolves to `ram` for Qwen4's 11.5 GB table (the
   log line's figures), the table locks at start, and a greedy run's tokens are identical to `--ple-io direct` (the
   exactness gate). With these fixes the auto log under ram is now contradiction-free: resolution line + ram-lock
   line, no provisional "kept direct"/keep-alive lines; the NTFS note, if it fires, names "auto (resolved to ram)".
5. **`auto` on a Flash-Next box** (96 GB): the resolution follows the rule there (the expert tier eats most of the
   RAM — `direct` with a sized cache is the likely answer) and the log line reads honestly. Note for the direct
   arm: N3's trade-off means a slow/rotational drive is not re-warned under auto — the resolution line is the line.
6. **The folder's priority under the real load**: the `idle` vs `normal` arms' effect on decode's row reads (item 3
   measures it; a `be` arm is one env var away). N2 changed only the log line (silent where the knob is absent);
   the card boxes are Linux, so the start line still prints there.
7. **The pressure bar on the box**: a single swap-in page no longer enters the ladder (watch the `RAM pressure
   stage` lines through a quiet minute; the 12-07 incident's "+1 pages" must not climb).
8. **The conversation test suite** on the card build (`session_dir_test`, `session_log_test`,
   `conversation_cache_test`, ... — CPU-only, out of this run's scope per the plan).

Plus, from H1: `python -m unittest tools.test_repeatable_switches` green (CPU-only — the scan it asserts was
reproduced here and is clean; the module run is the manager's or a future coder's).

## Process

Six named-path commits (`0a958569c`, `444fd031d`, `8e6f15369`, `4910bba07`, `69afbf644`, `dfc8daaa8`), one per
finding, no attribution lines; the working tree is clean but for `scratch/` (gitignored). N3 and N4 share
`generate.cpp` and are separate commits (the N4 edits were reverted, N3 committed, N4 re-applied and committed —
no `git stash`). No GPU run of any kind. Relative paths only; no `cd`, no `pkill -f`/`pgrep -f`; scratch files under
`scratch/fix/` only; nothing outside the worktree read, listed or written (the one `git check-ignore` metadata
check — the house way the review used — reports the shared exclude's path through git itself). `serve/qfn_engine.py`
untouched (and this tree carries no generator — `3b064de7d` made the file the source; the run brief's extract rule
predates that commit). This report is force-added past the shared `info/exclude` that names `FIX-REPORT.md`
(verified with `git check-ignore -v --no-index`), the house way per the REPORT/REVIEW precedent; disclosed in the
commit message. The PLAN stays uncommitted, as the branch left it.