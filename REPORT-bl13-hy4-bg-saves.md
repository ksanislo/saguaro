# REPORT-bl13-hy4-bg-saves

Task: PLAN-bl13-hy4-bg-saves.md - Hy4-Flash (src/hy4): a displaced conversation is captured to RAM and written
to the folder in the background.  Role: coder.  Base: saguaro/dev (bdd2d2c83, newer than 787351163).  Branch:
saguaro/q1-bl13-hy4-bg-saves.  No GPU was run (the cards serve other work); no attribution lines anywhere.

## What changed

### Step 0 (prerequisite): bl10 merged in

The plan depends on bl10's `include/maya/program/bg_writer.hpp` (BgWriter, incl. `wait(key)`), which was not
yet in saguaro/dev.  Merged branch `saguaro/q1-bl10-bg-writer-helper` (based on a5029e521, an ancestor of the
base) into the task branch - the same pattern the sibling bl12 branch used (its merge 91da5d7c7).  Commit
0d9023f9a.  Brings bg_writer.hpp + tests/bg_writer_test.cpp + the CMake registration + the FEATURES.md
paragraph; no conflicts.

### Step 1: hy4_model - state_save's sink + state_bytes  (commit 082bcf6a4)

- `src/hy4/hy4_model.hpp`:
  - `:15` `#include <functional>`.
  - `:199` new overload `bool state_save(int64_t n, std::vector<uint8_t>& out, std::string& err)` - the same
    file's bytes into RAM (the background capture: D2H only on the serve thread; `out` may hold a part on
    failure, the caller frees it).
  - `:202` `uint64_t state_bytes(int64_t n) const` - the bytes state_save would write for n positions, the
    same arithmetic summed, no copy (0: n is not a length the caches hold).
  - `:259-261` private `state_save(int64_t n, const std::function<bool(const void*, size_t)>& write, err)` -
    the one sink: `write` takes the file's next block; the save stops at its false (the sink sets `err`).
- `src/hy4/hy4_model.cu`:
  - `:12499` the FILE* overload is now a wrapper: its sink fwrites each block (err "the file" on a short write,
    as before).
  - `:12509` the vector overload: its sink appends (std::bad_alloc -> `out.clear()`, err "the RAM the capture
    needs"; `<new>` added to the includes).
  - `:12523` the body: every `std::fwrite(..., f)` of the old :12498-12648 replaced by one `write(...)` call -
    the header (magic + hd, same 8 + 40 bytes), `put` (D2H into buf, then the block), `put_host`, `put_zeros`
    (same memset-then-chunked shape, so no over-read), `put_stream`'s spill-drive run (its err wording
    unchanged: a read failure and a sink failure both said "a read from the spill drive", as the old fwrite did).
    The FILE* path writes the same bytes in the same order through the same fwrite calls - byte-identical by
    construction.
  - `:12662` `state_bytes`: header 8 + 40; per layer (trunk, member 0's under tensor parallel, then the MTP
    block once when `x.M.mtp`): `l.swa ? (n - lo) * rb : n * rb` (the gathered stream's valid + zero span and
    the MTP mark + zero span both total n rows - the mark cuts neither total), `+ pool_n`, `+ (n - lo) * 2 * D *
    pb` (the value | gate ring); then the head ring `(n - lo) * n_embd * 4`.  `lo = min(n, save_lo(ring_lo,
    end, ring))` as in the save.  Verified against the body branch by branch (save_layer / put_stream /
    put_ring / put_zeros / the head ring); the DFly2 drafter keeps no rows of its own and never sets `x.M.mtp`
    (only `--mtp` loads the block, hy4_model.cu:5584-5587, `l.mtp = il >= g.n_layer` at :3982), so the `M.mtp`
    gate covers exactly what state_save writes.
- Byte-compare unit: NOT added - state_save lives in hy4_model.cu (CUDA); it cannot be built or run host-only.
  The plan's "otherwise say so in REPORT": said here.  The byte-identity rests on the mechanical substitution
  (same bytes, same order, same fwrite calls) + the clean sm_75 build + the manager's card-batch read-back.

### Steps 2-4: SlotStore's background path  (commit c5905cc08)

One commit for steps 2-4: their hunks interleave in src/hy4/hy4_main.cpp and each piece depends on the others
(the 'writing' entries step 2 adds are what step 3's load/drop handle and step 4's flush drains); splitting
them would have left intermediate commits semantically incomplete.  All of src/hy4/hy4_main.cpp:

- `:120` `#include "maya/program/bg_writer.hpp"`.
- `:776-782` the SlotStore intro comment: the background path, the 'writing' state, the poll, the QUIT 45 s.
- `:788` `Slot::writing` (bool): its background write is queued or running.
- `:796-800` members: `bg_gb` (default 8 GB; SAGUARO_HY4_SLOT_BG_GB, 0 = off), `bg` (unique_ptr<BgWriter>),
  `bg_big_noted` (the over-budget note said once).  SlotStore is no longer copyable/movable (the unique_ptr) -
  it is only a local in serve(), no impact.
- `:834-837` open(): reads SAGUARO_HY4_SLOT_BG_GB (a non-positive value = off).
- `:846-851` open(): with bg_gb != 0, constructs the BgWriter - `max_held_bytes = bg_gb` (the RAM the queued
  and running writes hold together; a submit past it is refused and the save goes in line), `say` -> note().
  The delay stays the helper's default (2 s; the plan names none - see open questions).
- `:875-885` drop(): a 'writing' slot's key is claimed first (a queued write dropped, a running one stopped at
  its next block), and the write's parts (.bin.tmp / .meta.tmp) are removed too - a stopped write leaves nothing
  behind (the folder scan at a start removes .tmp files anyway).  trim() is unchanged: it reaches a 'writing'
  slot through drop() (its missing file's last_write_time fails -> epoch -> oldest -> evicted -> claimed), as
  the plan's step 3 requires.
- `:910-962` `write_file` (static): the background job's write, on the writer's thread - the captured bytes to
  .bin.tmp in 32 MiB blocks (the cancel flag seen between blocks), the tokens' .meta.tmp, both renamed over
  their names; a stopped or failed write leaves no part of itself (a local RAII guard).  This is the old
  save()'s file half (:888-910 of the base), moved into the job as the plan says.
- `:964-1052` save(): after the prefix check (now also covering 'writing' slots - a conversation being written
  is not saved again, a longer save of it still goes), `state_bytes(n)` decides:
  - `bytes != 0 && bytes <= bg_gb && bg->held_bytes() + bytes <= bg_gb`: capture into RAM on the serve thread
    (state_save's vector overload - D2H only), submit the job (key = fnv(state), bytes = the capture's size),
    add the Slot with `writing = true`, note "saving a conversation of N tokens (X GB) in the background",
    return - the serve thread goes on with the request.  The drop-older-saves and trim do NOT run here: they
    run on the drained done (poll(), below), as the plan says.
  - submit refused (the hold is full): falls through to the in-line path below, as today.
  - capture failed: noted ("a conversation not saved: ..."), as the in-line path's failure is noted today.
  - `bytes > bg_gb`: in-line as today, said once why (bg_big_noted).
  - `bytes == 0` (n not held): in-line path, whose state_save reports the error as before.
  The in-line path itself is unchanged (same fopen/state_save/meta/rename/drop-older/trim/note code).
- `:1055-1104` load(): a 'writing' slot is waited out first - `bg->wait(fnv(sl.toks))` (urged, then blocked
  until its file is complete or failed) - and the read-back note says the wait ("... in X s (Y s of it the
  background write landing)").  A failed write then fails the fopen and takes the existing error path (noted,
  slot dropped - which claims - return -1).  After a successful read the slot keeps its 'writing' mark until
  the next poll() turns it done: harmless (wait on a finished key returns at once; the file exists; trim sees a
  real mtime).
- `:1106-1140` poll(): the serve thread takes the writer's outcomes (drain_done): a completed save's slot goes
  'writing' -> done and its older, shorter saves go (index-tracked: drops below the slot shift it) and the
  folder is trimmed - exactly the post-processing the in-line save does, moved to the drained done; a failed
  one's slot is removed ("a conversation not saved: its background write failed"); a slot gone in the meantime
  is skipped.  The note carries the write's own seconds ("saved a conversation of N tokens (X GB) in Y s (in
  the background)").
- `:1142-1152` flush_exit(): QUIT's budget - `flush_until(now + 45 s, "exit")`; on timeout `drop_queued()` and
  a note (what is on disk stays what the last write left).  The 45 s is hard-coded as the plan says (the exit
  budget task raises the limit later).
- `:1223` the serve loop polls at the top of every command (the slot tables stay serve-thread-only, as
  bg_writer.hpp's threading note requires - jobs carry no `done`); `:1226` QUIT: save, then flush_exit().

### Step 5: the knob + docs  (commit 038163826)

- The new knob is `SAGUARO_HY4_SLOT_BG_GB` (default 8, 0 = off); nothing else was renamed (the HY4_* ->
  SAGUARO_HY4_* naming is the separate task, as the plan says).
- `docs/SETTINGS.md:281`: the row after the SAGUARO_IK2_HFETCH one in the main settings table - the threshold,
  the hold's cap, 0 off, the read-back's wait, the exit's 45 s, a pointer to HY4-FLASH.md for the folder's
  other HY4_SLOT_* knobs (they stay documented there; SETTINGS.md carries no Hy4 rows today).

## Files changed

- src/hy4/hy4_model.hpp (step 1)
- src/hy4/hy4_model.cu (step 1)
- src/hy4/hy4_main.cpp (steps 2-4)
- docs/SETTINGS.md (step 5)
- (step 0: the merge of saguaro/q1-bl10-bg-writer-helper - bg_writer.hpp, bg_writer_test.cpp, CMakeLists.txt,
  FEATURES.md, all from bl10)

Commits: 0d9023f9a (merge), 082bcf6a4 (step 1), c5905cc08 (steps 2-4), 038163826 (step 5).  PLAN and this
report are not in any of them; this report is committed separately at the end, force-added past the
clone-local exclude (the repo's convention for task reports: bf03957de, 13eec7fc7, 3bcd9c2af did the same -
the plan's own rule says "not committed", the run instruction says commit it; the instruction wins, and the
force-add is the established way).

## Tests run and their results

Build (no GPU runs; everything at nice -n 19):
- `cmake -S . -B scratch/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON
  -DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`
  (CUDA 13.1) - configure clean.
- `cmake --build scratch/build --target maya-hy4 hy4_conv_test hy4_plan_test hy4_populate_test
  hy4_ring_test hy4_elastic_test hy4_pstream_test hy4_snap_test hy4_tp_summer_test -j 8` - 69/69, zero errors
  (the warnings in the log are pre-existing: hy4_kernels.cu's unused constants, hy4_model.cu:8762's lambda
  return, mm3_os.hpp's volatile compound).  scratch/build/saguaro-hy4 links.
- A standalone `nvcc -c src/hy4/hy4_model.cu` and a `g++ -fsyntax-only src/hy4/hy4_main.cpp` (the include
  set CMake gives the target) were used mid-work to check the edits; both clean.

Tests (the plan's `ctest -R hy4`, minus the three GPU modules - see below):
- `ctest -R hy4 -E "hy4_experts_test|hy4_kernels_test|hy4_vision_test"` in scratch/build: 8/8 passed
  (hy4_plan_test, hy4_populate_test, hy4_ring_test, hy4_elastic_test, hy4_pstream_test, hy4_snap_test,
  hy4_conv_test, hy4_tp_summer_test; 1.2-1.6 s total), run twice (before and after the interruption) - green
  both times.
- tests/hy4_conv_test.cpp was NOT extended: the plan's condition is "if it can be built host-only" - SlotStore
  lives in hy4_main.cpp beside the CUDA includes (hy4_kernels.cuh, hy4_model.hpp), so it cannot be built
  host-only without extracting it into a header, which the plan's steps do not describe.  Said here, per the
  plan's "otherwise say so in REPORT".  The conv2 file arithmetic it covers (hy4_conv.hpp) is untouched and
  green.
- tools/test_settings_doc.py was not run (the plan does not name it): the new knob is read by C++ only (no
  serve/ or saguaro.py read), ENGINE_CHECKED is unchanged, and the test's direction is read -> documented, so
  the new SETTINGS.md row cannot break it.

## GPU tests left to the manager (none run here)

- The three GPU hy4 test modules, registered by this build but not run (no GPU runs allowed):
  hy4_experts_test, hy4_kernels_test, hy4_vision_test (they skip themselves with "no GPU, skipped" where no
  card is visible; on mangonel a card is visible, so they would run - left for the manager).
- The plan's LATER MANAGER CARD BATCH (mortar or mangonel when Hy4 card tests are allowed): two alternating
  60K conversations with HY4_SLOT_DIR; time from GEN to first PP of the second request vs
  SAGUARO_HY4_SLOT_BG_GB=0; read-back.  With this change the engine log carries the new lines to watch:
  "saving a conversation of N tokens (X GB) in the background", "saved a conversation of N tokens (X GB) in Y s
  (in the background)", "read back a saved conversation of N tokens in X s (Y s of it the background write
  landing)", "a conversation of X GB is over SAGUARO_HY4_SLOT_BG_GB (Y GB): saved in line, ... (said once)",
  "a conversation not saved: its background write failed", and at the exit "flushing N write(s) at exit" /
  "flush done after X ms" (or the timeout + "the exit's background saves ran out of time: dropped ...").
  A file-byte-identity check of the background write against the in-line one (SAGUARO_HY4_SLOT_BG_GB=0 vs 8)
  is the card batch's read-back arm - the one check this tree could not run (state_save is CUDA-only).
- bg_writer_test (bl10's own unit test, came in with the merge; unchanged from bl10 where it was green) was
  not run - the plan does not name it.

## Open questions / observations

1. BgWriter's delay: left at the helper's default 2 s (the plan names none; QFN's SessionDir uses 30 s for
   parked images).  It does not affect a read-back's latency (load()'s wait() urges the write), only how long
   a write waits before a claim could drop it unwritten.  Easy to change in open() if the manager prefers.
2. The held cap: SAGUARO_HY4_SLOT_BG_GB does double duty - the most a single save may be to go background,
   and the total RAM the queued and running writes hold together (BgWriter's max_held_bytes).  The plan says
   "held_bytes() leaves room" without naming a budget; one knob keeps it simple.  A separate total cap is a
   one-line change if 8 GB of concurrent captures is too much (or too little).
3. A wasted write, by the plan's own placement of drop-older: a conversation A saved in the background, then
   extended to A+10K and saved again before A's write drains, has A written in full first (the single writer
   thread runs it), then dropped when A+10K's drained done removes it.  Benign (the file is removed; a read in
   between gets A's complete file) but one extra write.  Claiming the older key at submit time would skip it -
   not done because the plan puts drop-older on the drained done.
4. trim can evict a 'writing' slot: its file does not exist yet, last_write_time fails, epoch sorts it oldest,
   drop() claims it.  Correct (the plan: "trim of a 'writing' slot claims first") but it throws away a fresh
   capture; only happens when the folder is over its cap with writes in flight.
5. The stdin-EOF exit path (the loop ends without QUIT - a broken pipe; the server sends QUIT on unload):
   BgWriter's destructor then flushes the queued writes with no time bound.  The plan bounds only QUIT; the
   exit-budget task may want to bound this path too (flush_exit() is one call away).
6. state_bytes returns 0 for an n the caches do not hold (n > end); the BG path is then skipped and the
   in-line path reports state_save's own error, as before.
7. The capture holds the whole file in RAM until its write ends (up to bg_gb); held_bytes() is the bound, and
   the pre-check in save() avoids capturing for a submit that would be refused.  A capture that fails on
   bad_alloc is noted and not retried in line (the in-line path would need the same RAM headroom question
   answered; today's behaviour on a failed save_save is note-and-return, kept).