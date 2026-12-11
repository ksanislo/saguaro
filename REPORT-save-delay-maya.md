# REPORT-save-delay-maya - the Qwen engines' write-behind delay on the Maya engines

Task: PLAN-save-delay-maya.md - the same disk-write lever (`SAGUARO_TURN_SAVE_DELAY_S`) for the Maya engines
(GLM/DS4, Hy4, IK2, Ling, MM3), one engine family per commit, then the docs, then this report.
Base: `3e72339715` (Saguaro 1.3.6-rc5), branch `saguaro/q1-save-delay-maya`. No GPU runs (the plan's rule; the
card tests are the manager's, listed below). No attribution lines. The PLAN stays uncommitted; this report is
force-added past the shared `info/exclude` that names `REPORT-*.md` (the house way).

Commits (6 + this one):

| commit | what |
|---|---|
| `bc8520e8b1` | glm/ds4: the delay + the shared parse (`turn_save_delay_s()`), SlotWriterQ's due/urge/flush |
| `2be148a095` | hy4: the delay on the slot writer (2.0 s default -> the switch) |
| `500d283e22` | ik2: the delay via `ConvOpts::delay_s` (tests keep 0) |
| `69a4a8e78e` | ling: the delay + the drop-on-go-on Ling lacked (superseded points claimed) |
| `8a63ac16d4` | mm3: the delay on ParkQueue's file-write stage + the urge |
| `badc856664` | the docs: SETTINGS.md's row, USING.md's Disk writes, one CHANGELOG line under 1.3.6 |

## 1. What changed

### The shared read (one place, every engine)

`maya::program::turn_save_delay_s()` in `include/maya/program/bg_writer.hpp` - the engine-neutral home of these
rules: `getenv("SAGUARO_TURN_SAVE_DELAY_S")`, unset -> `120.0`; else `atoll`, and `s > 0 ? (double)s : 0.0`
(negative or garbage -> 0 -> due at once). The same parse as QFN's (`engines/qfn/src/core/session_dir.cpp:145-156`:
atoll, <=0 or garbage = 0), the same default the qfn-side flip picked (`d2cb779c4a`, sibling - see section 6).
The unit tests' Options keep their own 0, so no test's behaviour moves unless the test asks for it.

### Per engine

**GLM** (`src/core/glm_slot_writer.hpp`, `src/core/glm_fast_path.cu`) - `SlotWriterQ` gains `Job::due`, an
`explicit SlotWriterQ(double delay = 0.0)` (the class is non-movable, so `slot_writer()`'s static is built with the
constructor, not assigned), `push()` sets the due, `run()` waits the delay out unless `stop` or `flushing`,
`wait(path)` urges every queued job of that path to now, and `flush()` / the destructor set `flushing` so the exit
never waits a delay out. `glm_fast_path.cu`'s `slot_writer()` builds it from `turn_save_delay_s()`. Drop-on-go-on
is the engine's existing clean cancels - `slot_put`'s supersede loop and the cap's `slot_drop` cancel a queued
write whole, and the delay widens their window. A conversation coming back urges its write (`wait`): the file is
its only copy (the reader `slot_waits` the write then reads the file) - except `slot_ram` mode
(`SAGUARO_GLM_SLOT_RAM_GB`), which parks in RAM and never writes, so the delay never touches it.

**DS4** (`src/ds4/ds4_main.cpp`) - `bo.delay_s = maya::program::turn_save_delay_s()` beside the writer's other
options. Drop-on-go-on already existed: the slot keeps its RAM copy until the write's result is drained, and
`slot_take` claims the key - a queued write is dropped, a finished one commits (`ds4_main.cpp:1423-1467`). The
delay widens that window.

**Hy4** (`src/hy4/hy4_main.cpp:874-879`) - `bo.delay_s = maya::program::turn_save_delay_s()` beside
`max_held_bytes` (the BgWriter default was 2.0 s and was never set). `load()` already urges via `BgWriter::wait`:
a returning conversation writes now - the file is the copy a returning request needs, and it cannot be dropped
there without a memory-restore path (`Model::state_load` takes a `FILE*` only, `src/hy4/hy4_model.hpp:203`). The
held cap (`SAGUARO_HY4_SLOT_BG_GB`, 8 GB) still refuses a submit past it and falls back to the inline write, as
today.

**IK2** (`src/ik2/ik2_convs.hpp`, `src/ik2/ik2_main.cu`) - new `ConvOpts::delay_s` (default `0.0`, so the unit
tests keep today's behaviour - the qfn pattern), the `Table` ctor passes `.delay_s = o_.delay_s` (it does not read
the env itself: `tests/ik2_convs_test.cpp:66` sets `o.bg = true`), and `ik2_main.cu` sets
`copts.delay_s = maya::program::turn_save_delay_s()` after `copts.bg = slot_bg`. Drop-on-go-on already existed:
unpark -> `claim_writing` (`ik2_convs.hpp:502-509`) drops a queued write, the payload (shared_ptr) stays in RAM
and serves. The held cap (2x `SAGUARO_IK2_KEEP_GB`) is unchanged.

**Ling** (`src/ling/ling_main.cu`) - `bo.delay_s = turn_save_delay_s()`, and the drop-on-go-on Ling lacked (the
code's own note said "Ling never claims a queued write back"): a new `queued_snaps` map (key -> the queued
snapshot) and, in `push_snap`, a supersede loop after the insert - when a LONGER snapshot of the same conversation
is queued, a queued write of a SHORTER one is claimed and dropped, by the engine's own exit rule (the old
snapshot's tokens a strict prefix of the new ones, `ling::sys::pics_match_prefix` over the shared prefix, the same
rule `deepest_prefix_snap` uses: "a longer point of the same conversation stands: that one is its end"). Only
`State::queued` writes are claimed - a running write is never touched; the claimed key's `bg_errs` slot goes with
it, and `bg_drain` erases the key when the write lands. The snapshot also stays in the RAM snaps cache (byte
budget) until evicted, so a dropped point's data is not lost while the cache holds it.

**MM3** (`src/mm3/mm3_park.hpp`, `src/mm3/mm3_main.cpp`) - `ParkQueue` gains a public `delay_s` (the engine sets
it in `park_setup`, from `turn_save_delay_s()`, `mm3_main.cpp:608+`), `Entry::due` set at `post()`, and `run2()`
- the file-write stage - waits the delay out unless `stopped` or `flushing`. The COPY stage is never delayed: the
staging is what the next park's cache reuse waits for (`wait_cache_copy`). `wait(key)` urges a park's write to
now: a conversation coming back waits the whole park and then reads the file (there is no memory restore behind a
park), so its write cannot be dropped there. `flush()` / `stop()` / the destructor write every queued park past
the delay, as the exit's contract always did.

### The docs (`badc856664`)

`docs/SETTINGS.md`'s `SAGUARO_TURN_SAVE_DELAY_S` row: the default column reads "120 (the Maya engines); 0 (Qwen)"
and the description keeps QFN's drop/re-base text and adds the Maya engines' (one parse, whole files, dropped
where RAM serves - DS4/IK2/Ling, urged where the file is the only copy - GLM/Hy4/MM3, the exit never waits it
out). `docs/USING.md`'s Disk writes section: the intro's "all off by default" is scoped to the Qwen engines, and
the closing paragraph - which said the other engines' same switches would mean porting the folder's policy layer -
now says the delay is the one switch ported onto their own save paths and the other three (min tokens, write
budget, exit save off) stay Qwen-only. `CHANGELOG.md`: one line under Saguaro 1.3.6 in user words. The policy
table's replay figures stay QFN's - the replay harness measures the session folder.

## 2. How this differs from the source (the qfn save-tuning work)

- **No re-base needed, and none ported.** Every Maya write is a whole file - there are no delta saves and no
  `SessionTurnTrack` anywhere in `src/` (verified by grep, as save-tuning step 3 did) - so QFN's re-base
  (`engines/qfn/src/program/generate.cpp:12867-12924`: the keep mask capped at the last landed save) has nothing
  to re-base onto. A dropped save's conversation simply gets its next whole save, and each engine's own
  "older, shorter saves go" rules (Hy4's `poll()`, MM3's `commit()`, GLM's `slot_put` supersede loop, Ling's
  deepest-point rule) keep the folder consistent.
- **Drop vs urge, per engine.** QFN drops a save still queued when the conversation goes on in place (a delta
  only). The Maya engines drop only where a RAM copy can serve the conversation: DS4's `slot_take` claim, IK2's
  `claim_writing`, Ling's new supersede claim. GLM, Hy4 and MM3 urge instead - their returning conversation reads
  the FILE (Hy4's `state_load` is `FILE*`-only; MM3's `load()` waits the whole park then reads the file; GLM's
  reader `slot_waits` then reads), so dropping there would lose the conversation. For those three the delay
  defers and batches writes and widens the existing cancels' window; the byte saving needs a memory-restore path
  (a future item - said here so nobody reads "~30% of the writes" for GLM/Hy4/MM3).
- **Ling's drop is new machinery.** QFN's drop-on-go-on rides the session folder's track; Ling had no claim at
  all, so the supersede loop (queued-only, strict-prefix + pics rule, `bg_errs` slot cleared) is written here.
- **The other three qfn switches are not ported** (`SAGUARO_TURN_SAVE_MIN_TOKENS`, `SAGUARO_WRITE_BUDGET_GIB`,
  `SAGUARO_EXIT_SAVE`): they gate the session folder's turn saves; porting them means porting the folder's
  policy layer, which none of these engines shares. USING.md says so.
- **NOTICE.md untouched on purpose.** The ported policy is Saguaro's own QFN code (same repo, same license), not
  an external MIT source; the commit bodies credit the source (`session_dir.cpp:145-156`, `d2cb779c4a`).

## 3. Consequences and trade-offs

- **RAM held longer.** A delayed write holds its payload up to D s longer: DS4 has NO held cap (under churn the
  RAM budget can be overrun faster than before - the flagged risk); Hy4's 8 GB and IK2's 2x-`KEEP_GB` caps refuse
  a submit past them and fall back to the inline write, as today; MM3's pool block is held until reap (unchanged
  shape, just later); Ling's snapshot stays in the RAM cache until evicted (byte budget unchanged). IK2's
  `evict_for` can be left short by up to 2x `SAGUARO_IK2_KEEP_GB` while queued writes wait out the delay.
- **The crash window grows by the delay.** A conversation displaced and never returning has its file land D s
  later; an engine that dies in that window loses the turn (the conversation re-reads its prompt after a restart,
  or - Ling - restores an older point). QFN accepted the same trade on its replay: delay=120 lands 30% of the
  writes for ~150-200 s/day more crash window (209 vs 63 crash-s/day on the stand-in;
  `scratch/save-delay-maya/REPORT-save-tuning-ref.md`'s table).
- **Ling loses a fallback point.** A superseded shorter point's queued write is dropped, so a restore near that
  point falls back to an older saved point - the engine's own exit rule already says the shorter point is not
  needed once a longer one stands; the RAM cache holds the data while it can.
- **The exit never waits.** Every writer's flush/stop/destructor path bypasses the delay (GLM's `flushing`,
  DS4/Hy4/IK2's `flush_until`, Ling's exit save, MM3's `flush()`/`stop()`): an ending engine writes what is
  queued now, so `SAGUARO_EXIT_SAVE`-style shutdowns and the restart-after-crash shapes are unchanged.
- **`=0` is exactly rc5.** Every engine's due is then "now" and the writers behave as before the change (the
  tests pin this: the delay scenarios all run with a due in the past or assert the urge).

## 4. What was verified here (and what could not be)

CPU tests, built `g++ -std=c++20 -Wall -Wextra -Werror -pthread`, all rc 0:

- `tests/bg_writer_test.cpp` + scenario 13 (the parse: unset 120, "0"/"-5"/"junk" -> 0, "30" -> 30, "12.9" -> 12).
- `tests/glm_slot_writer_test.cpp` + scenarios 8/9/10 (a delayed write is urged by `wait` and lands; a cancel
  inside the delay drops it whole; `flush` and the destructor write past the delay).
- `tests/ik2_convs_test.cpp` + scenario 11 (the delay through `ConvOpts`, the claim drops the queued write).
- `tests/mm3_park_test.cpp` + `delay_rules()` (the copy lands while the write waits; `wait()` urges it now;
  `flush` and `stop` write every queued park past it).
- Ling's supersede claim has no CPU unit test (engine-internal; `ling_main.cu`'s change is host code around the
  writer) - it is compiled clean and the card scenario below covers it.

Compiles, this worktree:

- `g++ -fsyntax-only` clean: `ds4_main.cpp`, `hy4_main.cpp` (`-DMAYA_DS4_IQ_ONLY -DDS4_IQ_MIN_FORMS` + the target's
  includes), `mm3_main.cpp` (`-DMAYA_DS4_IQ_ONLY` + the target's includes).
- `nvcc -std=c++20 -c` full compiles rc 0: `src/ik2/ik2_main.cu`, `src/ling/ling_main.cu` (CUDA 13.1).
- `src/core/glm_fast_path.cu` CANNOT compile in this worktree: it includes `"ggml.h"` and there is no llama.cpp
  checkout (`third_party/ggml/` holds only `ggml-common.h`, LICENSE, patches, VERSION.txt);
  `tools/check_non_linux.py` skips the analogous `engines/qfn/src/core/mtp.cpp` for the same reason. The edit is
  four host lines calling the constructor the tests exercise - the normal build is the check.
- `python3 tools/check_non_linux.py`: 30 of 31 checked, 1 skipped (the ggml one above) - passes.
- Docs: `tools/test_settings_doc.py` (5), `tools/test_tuning_doc.py` (3), `tools/test_docs_new_engines.py` (7),
  `tools/test_repeatable_switches.py` (5) - all OK on the edited docs.
- NOT verified here: no GPU runs (the plan's rule), and no ROCm (`/opt/rocm` absent), so
  `tools/hip_syntax_check.py` could not run - both are the manager's.

## 5. The card tests for the manager (exact)

1. **Builds.** CUDA: all five engine families through the normal targets (this includes `glm_fast_path.cu`, the
   one file this worktree cannot compile). HIP: the AMD builds, then `tools/hip_syntax_check.py` (no `/opt/rocm`
   here).
2. **The default.** `SAGUARO_TURN_SAVE_DELAY_S` unset: a finished turn's file lands ~120 s later (each engine);
   a conversation returning inside the window has its write urged - first token no slower than rc5 (the qfn A/B's
   shape: 12 conversations x 3 turns, returning turns' first token median; qfn measured 1.23 s vs 1.48 s).
3. **The drop paths.** DS4: slot churn past `SAGUARO_DS4_SLOT_CAP` - a taken slot's queued write is dropped, the
   RAM copy serves, no error line. IK2: unpark inside the delay - the queued write is dropped, the payload
   serves. Ling: two points of one conversation, the conversation goes past the first - the first's queued write
   is dropped (a running write is never touched), restore stays consistent (deepest point stands).
4. **The exit.** Engine ends with saves queued: every queued write lands at once (no delay wait-out); a Ling
   exit save and an MM3 park drain as before.
5. **`=0` regression.** `SAGUARO_TURN_SAVE_DELAY_S=0`: every engine writes at once - rc5 behaviour, same tokens.
6. **The crash window, accepted.** Kill an engine inside the delay: the file lacks the unsaved turn (expected);
   the conversation re-reads its prompt (or, Ling, restores an older point).
7. **DS4's RAM under churn** (the flagged risk): watch held bytes with the delay on - no cap exists there, and a
   churn-heavy box is where it shows.

## 6. The docs' one open item for the manager

This tree's QFN default is 0 (base rc5; the qfn-side flip `d2cb779c4a` - "120 where the engine opens its session
folder" - is a SIBLING on `saguaro/q1-save-delay-default`, not merged here, so `engines/qfn/` is untouched). The
docs row therefore reads "120 (the Maya engines); 0 (Qwen)". When both land, that cell becomes a single 120 and
the row's Qwen sentence loses its "here" - a one-line docs fix at the merge, said so nobody is surprised by the
two defaults' coexistence in the interim.

## 7. Files (changed by the 6 commits)

`include/maya/program/bg_writer.hpp` (the parse), `src/core/glm_slot_writer.hpp`, `src/core/glm_fast_path.cu`,
`src/ds4/ds4_main.cpp`, `src/hy4/hy4_main.cpp`, `src/ik2/ik2_convs.hpp`, `src/ik2/ik2_main.cu`,
`src/ling/ling_main.cu`, `src/mm3/mm3_park.hpp`, `src/mm3/mm3_main.cpp`, `tests/bg_writer_test.cpp`,
`tests/glm_slot_writer_test.cpp`, `tests/ik2_convs_test.cpp`, `tests/mm3_park_test.cpp`, `docs/SETTINGS.md`,
`docs/USING.md`, `CHANGELOG.md`.

Uncommitted, as the plan says (copied in, not committed): `scratch/save-delay-maya/` - `MEASURE.md` (step 1's
measurement: the save paths, the volumes, the per-engine lever), `REPORT-save-tuning-ref.md` (the save-tuning
report the plan names), `qfn-default120.diff` + `qfn-default120-ref.txt` (`d2cb779c4a` for reference), the
built test binaries and `tmp/` (the tests' TMPDIR).