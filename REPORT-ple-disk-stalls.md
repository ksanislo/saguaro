# REPORT - ple-disk-stalls (12-07)

The plan: PLAN-ple-disk-stalls.md - mangonel's decode stalls, third cause: decode's PLE row reads
wait in D (`__iomap_dio_rw`) behind the session folder's 2-3 GB writes and 5 GB conversation pre-reads
on the same NVMe (the 12-07 gdb captures, cap-120241 + cap-121825, finding E), and the RAM-pressure
ladder entered on a single swapped-in page (12-07 11:56:24, "swap-in +1 pages" on a box with 146 GB
available) and halved the PLE row cache for nothing. Base: saguaro/dev
(`saguaro/q1-ple-disk-stalls`, four commits). No GPU runs were made (the cards serve other work;
this box has no CUDA toolkit at all - `command -v nvcc` is empty); everything below was verified by
compiling and by CPU-only tests. All four items are exact (the same tokens): every change moves where
bytes are read from or which thread yields the drive, never what they are.

## What changed (4 commits, named paths, no attribution lines)

### 1. `--ple-io auto` - the new default (`6210bba5d`)

The PLE table (the n-gram embedding: 160,003,584 rows on Qwen4-35B-A3B, 320,001,536 on
Qwen3.8-Flash-Next) is read row by row from the SSD under `--ple-io direct`; `ram` locks the whole
table at start so no SSD read ever sits on the prompt or token path - when the RAM is there.

- **The rule is pure** (`engines/qfn/include/strata/core/ple_auto.hpp`, namespace
  `strata::core::pleauto`): the table fits the ROOM - MemAvailable less the expert tier's effective
  bytes (`--resident-budget-gib` after its cap), the committed K/V (`resident::committed_kv_bytes`)
  and the 4 GiB the host-RAM plan keeps beside every consumer (`hostram::kReserveBytes`) - then
  `ram`; else `direct` with the row cache sized from the room: `room / 8 / row_bytes` (the park free
  floor's share), clamped to [65536, 1<<26] rows - the floor is the pressure stage 3's (the cache
  keeps serving, small), the ceiling where a cache's hit rate has saturated. Unknown facts are never
  `ram`: unreadable table size, row size or MemAvailable keeps `direct` with the options' own cache.
  The old fixed 1,048,576 rows (~75-94 MB) ignored the machine.
- **The engine's half** (`generate.cpp`): the default is now `auto` (a new `ple_io_explicit` flag
  tells "the user said it" from "nobody said"); the decision runs at start AFTER the K/V is pinned and
  after the resident-budget cap, BEFORE the tier pins itself - the provisional Direct open is closed
  and reopened with the resolved options (the close-reopen pattern the resident path already uses).
  One line says the choice and its figures: `saguaro generate: --ple-io auto: <why>`. A hand-set
  `--ple-row-cache` is never resized by `auto` (a new `ple_row_cache_explicit` flag). The old
  `SAGUARO_PLE_AUTO_MMAP` knob (switch a slow direct to mmap) no longer switches `auto`'s provisional
  open - `auto` resolves itself; the knob still works behind an explicit `--ple-io direct`.
- **The setup** (`saguaro.py`): writes no `--ple-io` (the plan: "setup writes nothing unless the user
  overrides") - but `keep_args` now carries `--ple-io` over in BOTH config writers
  (`write_config_qfn`, `write_config_qwen4`), so a setup again keeps a hand-set value.
- **The test** (`engines/qfn/src/core/ple_auto_test.cpp`, CMake target `ple_auto_test`): 24 checks -
  the ram/direct boundary, the room's arithmetic (tier, K/V, margin, saturating), the row cache's
  clamp and the unknown-keeps-direct arm.

The plan's "90 B = 14.4 GB" figure for Qwen4's table is not this tree's: the table is 72 B a row
(IQ4_NL, 128 elements) = 11.5 GB, per `docs/MODELS.md` and `ngram.hpp`'s own row counts. The rule
reads the table file's geometry, so the figure it compares against is the file's, not a comment's.

### 2. The session folder's I/O gives way to decode's (`5f4119fc0`)

- **`engines/qfn/include/strata/platform/io_prio.hpp`** (new): `set_thread_io_prio` sets the CALLING
  thread's block-I/O priority - Linux `ioprio_set(IOPRIO_WHO_PROCESS, who=0, IOPRIO_CLASS_IDLE)` or
  BE level 7; a no-op elsewhere (Windows/macOS have no per-thread knob; never fails loudly). The
  semantics (which=1, who=0 means the calling thread; IDLE=class 3, BE-low=class 2 data 7) were
  verified against this box's kernel with a probe (`scratch/ioprio_probe.c`, not committed).
- **`session_dir.cpp`**: the writer thread, the reader pool (fetch threads) and the preloader all call
  it before their loops. `SAGUARO_SESSION_IO_PRIO`: `idle` (the default), `be` (the lowest
  best-effort) or `normal` (the old behaviour - the card script's A/B arm). One `say()` line at open
  when not normal, so the log says which arm a run was.
- **`ple_reader.cpp`**: comment only - the PLE reader's worker keeps the thread's own (normal)
  priority: the session I/O gives way, decode does not.

The tokens are untouched: the same writes and reads happen, their requests just queue behind decode's
on the drive. The measurement is the card script below (the plan's "max all-slot gap before/after").

### 3. The pressure ladder wants real pressure (`a933b562c`)

The 12-07 11:56:24 incident: ONE pswpin page entered the ladder and stage 3 halved the PLE row cache
on a box with 146 GB available - decode's reads went to the drive for nothing.

- **`host_pressure.hpp`**: `kSwapinBarPages = 256` (1 MiB at 4 KiB pages). The monitor samples at
  1 Hz (VramLive::beat), so the swap-in term now needs a RATE - at least 256 pages per sample - to
  count as pressure; a lone page is the box breathing (background reclaim, one process's page read
  back). PSI's (`kPsiBar`) and MemAvailable's (`kAvailableFloorBytes`) bars are unchanged.
- **`generate.cpp`**: the stage-change line's swap-in term shows the same bar, so an "entered"
  message never cites the noise that did not cause it.
- **`host_pressure_test.cpp`**: the boundary the incident turned on - +1 page is not pressure, +255
  is not, +256 is; the no-PSI arm's rising-pswpin case now rises over the bar. 86 checks.

The P124x park rule's swap-movement trigger (`generate.cpp`'s pswpin+pswpout rule) is a different
mechanism (where parks go, not what shrinks) and is untouched.

### 4. Docs (`9070d3de9`)

- **`docs/SETTINGS.md`** (the Qwen3.8-Flash-Next section - the Qwen4 section says every row of it
  applies as it is):
  - the engine-arguments table gains `--ple-io` (the four modes, what `auto` measures, the one log
    line, the setup writing no flag) and `--ple-row-cache`;
  - a paragraph after the table: **the n-gram table's RAM cost per model** - the sizes (Qwen4: 11.5 GB
    the UD ladder, 15.4 GB Q5, 21.8 GB Q6_K_XL/Q8_K_XL; Flash-Next: 28.8 GB IQ4_NL; the `engram/`
    swaps: BF16 41 GB, Q8_0 21.8 GB) and what each mode costs (`ram`: the table, locked; `direct`:
    the row cache, ~75 / ~94 MB at the default; `auto`: the room's eighth, [65536, 64 Mi] rows);
  - `SAGUARO_SESSION_IO_PRIO`'s row (the folder's threads at idle priority, the three values, no knob
    off Linux);
  - `SAGUARO_RAM_PRESSURE`'s row: the swap-in term is a rate now (256+ pages per sample; the incident).
- **`CHANGELOG.md`**: three entries under "Saguaro 1.3.5 (unreleased)" - the auto choice, the folder's
  I/O giving way, the pressure bar fix.
- `tools/test_settings_doc.py` (5 tests) and `tools/test_tuning_doc.py` (3 tests) pass; the checked
  list (`ENGINE_CHECKED`) is untouched, as the plan's scope asks.

## Files

| Commit | Files |
|---|---|
| `6210bba5d` (step 1) | `engines/qfn/include/strata/core/ple_auto.hpp` (new), `engines/qfn/src/core/ple_auto_test.cpp` (new), `engines/qfn/CMakeLists.txt` (the test target), `engines/qfn/src/program/generate.cpp` (the option, the parse, the validation, the usage, the resolution block, the keepalive/mapping notes), `saguaro.py` (the `--ple-io` carry-over in both config writers) |
| `5f4119fc0` (step 2) | `engines/qfn/include/strata/platform/io_prio.hpp` (new), `engines/qfn/src/core/session_dir.cpp` (the three threads, the env knob, the one line), `engines/qfn/src/ngram/ple_reader.cpp` (comment) |
| `a933b562c` (step 3) | `engines/qfn/include/strata/core/host_pressure.hpp` (`kSwapinBarPages`, the rule, the comments), `engines/qfn/src/program/generate.cpp` (the monitor's sig term), `engines/qfn/src/core/host_pressure_test.cpp` (the boundary) |
| `9070d3de9` (step 4) | `docs/SETTINGS.md`, `CHANGELOG.md` |

Not committed (per the plan and the house rule): `PLAN-ple-disk-stalls.md`, the card script
`scratch/ple-disk/run.sh`, the ioprio probe `scratch/ioprio_probe.c` and the build dirs under
`scratch/` (scratch/ is gitignored).

## Tests run (CPU-only, one at a time) and their results

| Test | Result |
|---|---|
| `ple_auto_test` (step 1's; standalone g++ and the CMake build) | **24 checks passed** |
| `host_pressure_test` (step 3's; standalone g++ and the CMake build, TMPDIR inside the worktree) | **86 checks passed** |
| `session_dir_test` (step 2's compile context) | **built clean** (CMake, Release); NOT run - the plan names the auto-choice and pressure-rule tests only |
| Compile checks (standalone, `g++ -std=c++20 -Wall -Wextra -Werror`) | `io_prio.hpp` (with a probe of its own), `session_dir.cpp`, `ple_reader.cpp`: clean |
| `saguaro.py` | `py_compile` clean; the `keep_args` carry-over sanity-checked in scratch |
| `tools/test_settings_doc.py`, `tools/test_tuning_doc.py` | 5 + 3 tests, OK |

CMake configure (`scratch/build/ple-cpu`, `nice -n 19`,
`-DCMAKE_BUILD_TYPE=Release -DSAGUARO_BUILD_CONVERSATION_TESTS=ON`, CUDA off) and the three targets
build clean. **`generate.cpp` could NOT be compiled here** - this box has no CUDA toolkit - its
changes were reviewed textually (the resolution block's scope, the close-reopen pattern, the flag
flow); the full build is the manager's first GPU-list test below.

## The card script (`scratch/ple-disk/run.sh`, for the manager)

The plan's measurement: a ~2 GB save + a ~5 GB pre-read beside 8 decoding slots - the max all-slot
gap (the longest stretch NO slot produces a token) before and after. Two arms in one invocation:
`after` (the branch's default - the folder's threads at idle priority) and `before`
(`SAGUARO_SESSION_IO_PRIO=normal`, the old behaviour, the A/B arm on the same binary). Per arm: a
test copy of the card model config on its own port with its own session dir, engine log and no
api_key, `"parallel"` set to 8 and `--session-dir-preload 5120` added; the preload's files copied
from `SESSIONS_SRC` (default: the live config's own `--session-dir` - the box's saved conversations,
READ ONLY) up to 5 GiB; conversation A (a `SAVE_TOKENS`-token prompt, default 130000 ~ 2 GB of
session file) asked once; then 8 streaming decode conversations start (every chunk's arrival time
recorded) and a moment later one more short conversation (B) arrives - no slot is left for it, so the
engine sets the idle A aside and its ~2 GB file is written WHILE the slots decode, with the pre-read
running beside them. The report: per-slot and all-slot max gaps, the engine log's evidence (the
`--ple-io auto` resolution line, the folder's I/O-priority line, the preload's and the write's lines
with their bytes and times), and the two arms' all-slot gaps side by side. No PASS/FAIL is printed -
the numbers are the deliverable, and a gap's cause is the drive's, the engine's or the box's.

Notes for the run: this branch has no stall detector (`SAGUARO_STALL_WARN_MS` / `BatchStallPhase` /
`tools/card_tests/stall_gate.py` are from an unmerged sibling task), so the measurement is
client-side chunk timestamps, not the engine's stall lines. The save's trigger (overflow -> park A ->
write) depends on the engine picking the idle A as the victim; if the box's config keeps A in a slot,
the save side may not fire - the script reports what the log shows rather than claiming a number.
Knobs: `CFG` (required), `ARMS`, `PORT` (8094), `SLOTS` (8), `PRELOAD_GIB` (5), `SAVE_TOKENS`
(130000), `DECODE_TOKENS` (2048), `SESSIONS_SRC`, `PYTHON`, `OUT`.

## GPU tests left to the manager (none run here)

1. **The full build**: `tools/qfn/build.sh` (or the setup's build) for CUDA and HIP - `generate.cpp`
   was not compiled on this box (no toolkit). The three CPU targets above build clean under CMake.
2. **The two CPU tests in the manager's build tree**: `ple_auto_test`, `host_pressure_test` (they
   pass here; confirm in the card build - `ctest -R "ple_auto_test|host_pressure_test"`).
3. **The plan's measurement**: `CFG=<the Qwen4 config> ./scratch/ple-disk/run.sh` - the max all-slot
   gap, `after` vs `before`. The numbers the plan asks for.
4. **`ram` mode on the manager's box** (146 GB): confirm `--ple-io auto` resolves to `ram` for
   Qwen4's 11.5 GB table (the log line's figures), the table locks at start, and a greedy run's
   tokens are identical to a `--ple-io direct` run's (the exactness gate).
5. **`auto` on a Flash-Next box** (96 GB): confirm the resolution follows the rule there (the expert
   tier eats most of the RAM, so `direct` with a sized cache is the likely answer) and the log line
   reads honestly.
6. **The folder's priority under the real load**: the `idle` vs `normal` arms' effect on decode's row
   reads (the 3 above measures it; a `be` arm is one env var away if the manager wants the middle).
7. **The pressure bar on the box**: a single swap-in page no longer enters the ladder (watch the
   `RAM pressure stage` lines through a quiet minute; the 12-07 incident's "+1 pages" must not climb).
8. **The conversation test suite** on the card build (`session_dir_test`, `session_log_test`,
   `conversation_cache_test`, ... - CPU-only, but part of the suite the plan's scope kept out of this
   run; `session_dir_test` built clean here).

## Open questions

1. **The plan's Qwen4 table figure** ("90 B = 14.4 GB") does not match this tree (72 B a row =
   11.5 GB, per MODELS.md and ngram.hpp). The rule reads the file's own geometry, so nothing hinges
   on it - but if the 14.4 GB came from a table format this tree does not build, the manager should
   say which.
2. **`serve/qfn_engine.py`**: the plan's header names it, but this tree made `generate.cpp` the
   source directly (commit `3b064de7d`; there is no `engines/qfn/serve/server.py` and no
   `tools/saguaro/extract_qfn_engine.py` here). No serve change was needed - the flag flows through
   the config's `"args"`, which the server passes through. If the manager's tree still carries a
   serve wrapper that whitelists engine flags, `--ple-io` must be added to it; that could not be
   checked here.
3. **The row cache's ceiling** (1<<26 rows, ~5.6 GiB at 90 B): chosen as "past it the hit rate has
   saturated"; the manager's card data may want a different one. The floor (65536) is tied to the
   pressure stage 3's floor and should move with it.
4. **`ioprio` under cgroup v2**: if a box limits the engine's block I/O through `io.max` /
   `io.weight`, the idle class still applies within that - untested here.
5. **The Metal engine** (`engines/qfn/metal`) has its own `--ple-io` (default `direct`), out of this
   plan's scope: Mac users keep the old behaviour until a follow-up.
6. **`SAGUARO_PLE_AUTO_MMAP`**: disabled for `auto` (its job - switch a slow direct to mmap - is
   replaced by auto's ram choice), but still honoured behind an explicit `--ple-io direct`. Remove it
   entirely after one release, or keep it as the escape hatch?
7. **The card script's write trigger** (overflow -> park A -> write) assumes the engine sets the idle
   A aside when B arrives with no slot free. If a config's slots keep A, the save side may not fire;
   the script reports the log's truth instead of a number. A `--conversation-cache-min-free-mib`-sized
   box may need A forced out (the manager's call on the card).