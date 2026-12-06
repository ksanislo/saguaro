# REPORT-bl14-ling-bg-saves

Task: `./PLAN-bl14-ling-bg-saves.md` (role: coder) - Ling's restore points (`.lingrp`) are written on a
background writer thread instead of the serve thread, so a follow-up request's first token never waits for
the disk write. Branch `saguaro/q1-bl14-ling-bg-saves`, base `4cb345952`. All five plan steps committed,
plus the plan-named test and this report.

## What changed

### Step 0 - the helper (merge `a4894a24d`)

The plan builds on `bg10`'s `BgWriter` helper, which was not yet merged into this branch's base. Merged
`saguaro/q1-bl10-bg-writer-helper` in first (`a4894a24d`): `include/maya/program/bg_writer.hpp` (the queue
helper - `submit` / `urge` / `wait` / `flush_until` / `drop_queued` / `drain_done`, `held_bytes`, the
`say` hook), its test `tests/bg_writer_test.cpp`, and the CMake/FEATURES wiring. Nothing else in the tree
touched.

### Step 1 - `snaps` shares its snapshots (commit `0b9b74a98`)

`src/ling/ling_main.cu:1097`: the cache is now
`std::deque<std::shared_ptr<const ling::Model::KdaSnapshot>> snaps;` so a write job can hold its own
reference to the snapshot it writes; evicting the cache entry frees only the cache's hold and the snapshot
lives until the job's write ends.

Every `snaps` use in `src/ling/ling_main.cu` (the plan asked for this list in the report), final line numbers:

- `1097` - the declaration.
- `1137-1140` - the startup disk load: each `load_restore_disk` result is wrapped with
  `std::make_shared<...>` before `push_back`; the "loaded N point(s)" line prints `snaps.size()`.
- `1216-1218` - `push_snap`'s dedup scan compares `s->tokens` / `s->pics` against the new point.
- `1269-1270`, `1273-1274` - the two eviction loops (count cap, RAM budget) read
  `restore_snapshot_ram_bytes(*snaps.front())` and `pop_front()`.
- `1277` - `snaps.push_back(sp)` (the `shared_ptr` built at the top of `push_snap`).
- `1423`, `1429-1431`, `1436` - multi's cancel-read path: `deepest_prefix_snap` result indexes
  `*snaps[keep_si]` for the restore, `cv.tokens`/`cv.pics`, and the error line's size.
- `1806`, `1810`, `1828-1830` - multi's admit reuse: same deref shape.
- `2140`, `2147`, `2163` - solo's reuse path.
- `2293`, `2297-2299`, `2307` - solo's keep-read path (`const KdaSnapshot& sp = *snaps[keep_si];`).

`src/ling/ling_restore.hpp:730`: `deepest_prefix_snap` now takes the `shared_ptr` deque
(`+ #include <memory>` at `:15`); its body is unchanged apart from the parameter type - it only reads
`snapshots`/`ids` and returns an index.

`tests/ling_unit_test.cpp`: the two parts that build a fake snapshot cache for `deepest_prefix_snap` now
build the `shared_ptr` shape (added `#include <memory>`).

### Step 2 - the write goes to the writer's queue (commit `44bd5ae0e`)

`src/ling/ling_main.cu`:

- `:26` - `#include "maya/program/bg_writer.hpp"`.
- `:1164-1171` - the writer: created when `!rdir.empty()`, `Options::say` prefixed `"ling restore: "` to
  stderr. **No held-bytes cap** (`max_held_bytes` left 0): the plan's over-budget rule ("a point over the RAM
  budget is written then not kept; the job holds the only reference until written") requires the submit to
  go through, and a cap would refuse exactly those jobs to the synchronous path. Queue depth is then what
  the cut marks' push rate and the write speed decide - the same trade QFN's SessionDir writer makes.
- `:1173` - `bg_errs`: `unordered_map<uint64_t, shared_ptr<string>>` keyed by the job's key. A drained
  `Result` carries no error text, so the write fn fills its slot and the serve thread reads it back.
- `:1177-1193` - `bg_drain()`: `drain_done(rs)` on the serve thread; a failed result prints today's message
  `"ling restore: skipping save: <err>"` (the text from the slot); a finished one just gives its slot back.
- `:1223-1252` - `push_snap`'s persist block now submits a `BgWriter::Job` instead of calling
  `model.save_restore_disk` inline:
  - key = `ling::sys::restore_snapshot_hash(*sp, model.restore_expect().key)` (`:1231`) - the file's own
    content hash, so the key names the snapshot uniquely;
  - the job captures `sp` (the shared_ptr), `serr`, `ling::Model* mp = &model`, and `dir = rdir` by value -
    no reference into the serve loop's state;
  - the write fn checks `cancel` first (a `drop_queued`'d job must not write), then
    `mp->save_restore_disk(*sp, dir, err)`, storing `err` into the slot on failure;
  - `queued = bgw->submit(...)`; on refusal (the helper's held cap - unreachable while serving, see Open
    questions) the synchronous write runs exactly as before bl14, message and all.
- `:1991` - `bg_drain()` at the top of the multi conversation loop; `:2055` - same at the top of the solo
  loop body. Draining on the serve thread keeps every user-visible message on one thread, in order.

**Thread-safety statement the plan asked for:** `Model::save_restore_disk` (`src/ling/ling_model.cu:6538`)
is `const` and its whole path - `sys::save_restore_file` (`src/ling/ling_restore.hpp:320`),
`enforce_restore_dir_cap` (`:265`), `restore_snapshot_hash` (`:153`), `validate_snapshot_against_expect` -
touches only the filesystem and `restore_expect_`. `restore_expect_` is written exactly once, inside the
`Model::Model` constructor (`src/ling/ling_model.cu:945-2428`, the fill at `:2281-2299`), before the engine
reaches READY; the writer is created after READY and never writes it again. No model or GPU state is read
or written on the writer thread.

### Step 3 - the ordering asserted in a comment (commit `82085f09d`)

`src/ling/ling_main.cu:1145-1158`: the comment above the writer states the ordering rule for anyone touching
the restore folder's cap: while serving, this writer thread is the ONLY one running
`enforce_restore_dir_cap` (every `.lingrp` write goes through it; the save's cap passes - before and after
the rename, `ling_restore.hpp:351` and `:424` - run there and nowhere else). The startup disk load's cap
pass (`load_restore_dir`, `ling_restore.hpp:661`, the third and only other caller) ran BEFORE the writer
existed, so the two never overlap - that ordering is what keeps the cap's delete-a-file pass from racing a
write's. A later lazy-restore task must claim/serialize through this same writer, not open a second one.

### Step 4 - the exits flush the writer (commit `f1720f45b`)

`src/ling/ling_main.cu:1198-1207` - `bg_exit(bool fault)`: no fault -> `flush_until(now + 45 s, "exit")`
(the queued writes go out; the 45 s bound is the helper's), `drop_queued()` on timeout so the drops are
noted via `say`; fault -> `drop_queued()` straight away (a faulting engine should not stall on the disk).
Then `bg_drain()` so whatever the flush finished says its failures on the serve thread too.

Call sites:

- `:2045` - the multi loop's common `return rc` (QUIT / bare STOP): `bg_exit(rc != 0)`.
- `:2280` - solo's `fatal_gpu` return 3: `bg_exit(true)`.
- `:2562` - solo's `GpuFaultError` handler, return 3: `bg_exit(true)`.
- `:2605` - the solo loop's end, before `return 0`: `bg_exit(false)`.

The watchdog's `::_exit(3)` path runs no destructors - the queue is lost with everything else in flight
(open question 3).

### Step 5 - the environment switch (commit `53cb92517`)

`src/ling/ling_main.cu:1160-1170`: `SAGUARO_LING_RESTORE_BG` read with `getenv` - unset or anything but
`"0"` means the writer is on (the default); `"0"` leaves `bgw` null and `push_snap`'s fallback runs the
synchronous write exactly as before bl14. On creation the writer prints
`"ling restore: disk writes run on the background writer (SAGUARO_LING_RESTORE_BG)"` - the line the plan's
card-batch timing check reads against.

`docs/SETTINGS.md:2555`: the new row in the Ling-3.2-air table, after `SAGUARO_LING_YARN_ELASTIC`, in the
table's voice. (The settings-doc test only checks `serve/saguaro.py` reads and `ENGINE_CHECKED` names -
engine C++ names are not its concern; `log_env_settings`' `kVars` carries no `SAGUARO_LING_*` names either,
so none was added there, following the existing convention for `SAGUARO_LING_READ_PIECE` and friends.)

### Tests - push-then-evict-while-writing (commit `f3a65100f`)

`tests/ling_unit_test.cpp:1055-1173` - part 14, `test_push_evict_while_writing()` (header comment item at
`:19`, include at `:30`, called from `main()` at `:1332`): the serve loop's cache + writer pattern at the
header level, with a fake write fn (no model, no disk, no GPU):

- a real `maya::program::BgWriter` and the real `restore_snapshot_hash` /
  `restore_snapshot_ram_bytes`;
- phase 1: a point pushed to the cache and submitted (key = the real hash), then evicted WHILE its write
  runs - the local and the cache's holds go, a `weak_ptr` proves the job's capture is the only reference
  left, the write reads its tokens/pictures intact off the write gate, and the drained `Result` reports
  `ok` under its key;
- phase 2: the over-budget shape - written then not kept, never cached, the job holds the only reference
  until written (`weak_ptr` expires only after the write ends and the writer is destroyed);
- phase 3: a failed write drains `ok=false` - what the serve thread's "ling restore: skipping save"
  message keys on;
- mechanics: each phase gates on its own `condition_variable` (a shared one would let phase 2's write slip
  past its check), `rs.clear()` before each phase (`drain_done` appends), the holds end with the writer
  (the `weak_ptr`s expire once its scope ends).

## Files changed

- `src/ling/ling_main.cu` - steps 1, 2, 3, 4, 5.
- `src/ling/ling_restore.hpp` - step 1 (`deepest_prefix_snap` signature).
- `tests/ling_unit_test.cpp` - step 1 (the two cache-building parts) + the new test part.
- `docs/SETTINGS.md` - step 5 (the `SAGUARO_LING_RESTORE_BG` row).
- (via the step-0 merge `a4894a24d`: `include/maya/program/bg_writer.hpp`, `tests/bg_writer_test.cpp`,
  `CMakeLists.txt`, `docs/FEATURES.md` - bl10's own diff, unchanged by this task.)

`serve/qfn_engine.py` untouched (per the rule). `serve/test_ling_shared.py` no longer exists; nothing else
in the tree reads the new env var.

## Builds and tests run, with results

Environment: host mangonel, 40 CPUs, CUDA 13.1, g++ 14.2, cmake 3.31.6, ninja. Build dir
`scratch/build-bl14`, configured:

```
cmake -S . -B scratch/build-bl14 -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON -DMAYA_GGML_DIR=third_party/llama.cpp \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
```

(the pinned ggml dependency, llama.cpp `3cf03257f219afbe7334045ff7c6a06ac68c627d`, fetched as the zip the
build normally downloads into the gitignored `third_party/llama.cpp`, as `setup.py`'s `get_llama_cpp`
does; `src/ling/ling_parity.cpp` includes `<ggml-cpu.h>`).

- `saguaro-ling` (sm_75): built at the baseline and after every step, `rc=0` every time
  (`scratch/build-baseline.log`, `build-step1..5.log`; final state re-verified after the interruption -
  "ninja: no work to do"). No GPU code was RUN.
- `ling_unit_test`: built and run after every step - ALL PASSED each time
  (`scratch/test-baseline.log`, `test-step1..5.log`).
- The new test part: `PASS test_push_evict_while_writing`, full suite ALL PASSED, stable over 5
  consecutive runs (`scratch/test-run1..5.log`).
- The plan's "ctest -R ling green", CPU-only members, run one at a time via ctest (the GPU members are
  listed below for the manager):
  - `ling_unit_test`: 100% (1/1, 0.22 s)
  - `ling_mv_heads_test`: 100% (1/1, 0.03 s)
  - `ling_yarn_test`: 100% (1/1, 0.02 s)
  - `ling_gu_clamp_test`: 100% (1/1, 38.31 s)

## GPU tests left to the manager (not run here, per the no-GPU rule)

- `ling_kernels_test` - the CUDA kernel tests (needs a card).
- `ling_mixed_gu_test` - the ds4_iq GPU kernels against the double reference (needs a card).
- `ling_mv_heads_parity_test` - CMake notes the build only proves it compiles; the run needs a card.
- The plan's card batch itself: Ling on mangonel/mortar, a 40K-token prompt then a follow-up - the
  follow-up's first token must not wait for the `.lingrp` write (read the stderr timestamps against the
  `"ling restore: disk writes run on the background writer"` line), and a restart must read the point
  back. Suggested companion: the same prompt with `SAGUARO_LING_RESTORE_BG=0` vs `1`.

## Open questions / observations

1. **Queue depth is uncapped.** `max_held_bytes` is left 0 by design (the plan's over-budget rule needs
   the submit to go through), so a burst of cut marks during a slow write can queue several snapshots in
   RAM the cache budget would not have allowed. In practice the writer is serial and a write is fast
   relative to the read pieces, and QFN leaves the same trade to the disk. If the manager ever sees queue
   growth, setting `max_held_bytes` to the RAM budget would refuse over-cap submits to the synchronous
   path - which changes the plan's "the job holds the only reference" rule for exactly the over-budget
   snapshots, so it is not done here.
2. **The exit flush can outlast the 45 s bound by one write.** `flush_until`/`drop_queued` bound the queue,
   but a write already running finishes its file: `save_restore_file` has no cancel blocks, and the write
   fn checks `cancel` only before starting. The overrun is bounded by one snapshot's write time.
3. **The watchdog's `::_exit(3)` loses the writer queue** - no destructors run, so queued-but-unwritten
   points are lost, as everything else in flight is. The plan's exits (QUIT/STOP/fault returns) are
   covered; the watchdog is not, and cannot be without a handler-level flush.
4. **The synchronous fallback in `push_snap` is effectively unreachable while serving** - with no held cap,
   `submit` refuses only once the writer is being destroyed. It is kept because the helper's contract says
   a refused submit must not lose the write.
5. **`bg_errs` key collision:** a re-submit of the same key (the same snapshot written twice) while its
   older failure is still undrained would report the older failure against the newer, empty slot's text.
   Diagnostic-only; the serve thread's message is informational either way.
6. **The plan's line numbers drifted** slightly from the tree (e.g. `push_snap` at the plan's 1146-1182 vs
   the actual block); the code, not the numbers, was followed.
7. `log_env_settings`' `kVars` was deliberately NOT extended with `SAGUARO_LING_RESTORE_BG` - no
   `SAGUARO_LING_*` name is in there today, and `tools/test_settings_doc.py` does not check engine C++
   names (only `serve/saguaro.py` reads and `ENGINE_CHECKED`).