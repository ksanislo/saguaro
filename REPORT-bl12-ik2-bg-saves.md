# REPORT - bl12: Inkling 2 Mini (src/ik2, solo path): a conversation leaving host memory is written to the folder in the background

Branch `saguaro/q1-bl12-ik2-bg-saves`, base `bdd2d2c83` (saguaro/dev). Plan: PLAN-bl12-ik2-bg-saves.md.
All work on mangonel, CPU-only; no GPU ran. The card batch is left to the manager (below).

## Dependency first: bl10 was not in the base

The plan depends on bl10 (`include/maya/program/bg_writer.hpp`), which was on branch
`saguaro/q1-bl10-bg-writer-helper` and not in the base. Merged it in first
(merge commit `91da5d7c7`): bg_writer.hpp + bg_writer_test.cpp + the FEATURES.md dev-state paragraph.
No conflicts; nothing of bl10 was edited.

## What changed

### Step 1 - the payload in a shared object, conv_write split (commit `fd58db599`)

New `src/ik2/ik2_convs.hpp` (host-only, lifted out of ik2_main.cu's serve block so a CPU test can run it):

- `Snap` (ik2_convs.hpp:44) - the struct moved verbatim from ik2_main.cu:14217 (its old home).
- `ConvPayload` (ik2_convs.hpp:57) - the snapshots and the `fk`/`fv` rows, with `bytes()`. A conversation's
  payload is now one `std::shared_ptr<ConvPayload>` (`Conv::payload`, ik2_convs.hpp:75): a write job owns it
  without copying GBs; the conversation keeps using it in RAM until the write's result is drained.
- `Conv` (ik2_convs.hpp:75) - as before plus `payload` and `writing`.
- `conv_hash` / `conv_path` (ik2_convs.hpp:103,109) - the file name (FNV-1a of the tokens), as before.
- `write_conv_file` (ik2_convs.hpp:120) - the pure write: "(hist, sig, payload, old file) to path" per the
  plan. Byte-for-byte the old conv_write's file (same fields, order, tmp name, rename); it polls the cancel
  flag between snapshot and row blocks and stops there (tmp removed, nothing renamed). The old file ("its
  shorter self") is removed after the rename here - see deviations.
- `read_conv` (ik2_convs.hpp:167) - the old conv_read (head, or the whole), parameterised on `ConvOpts`
  (ident, snap_h, n_visits).
- `ConvOpts` (ik2_convs.hpp:89) - the folder and engine settings.

ik2_main.cu: local `struct Snap` / `struct Conv` replaced by `using ik2::convs::Snap/Conv`
(:14219, :14305); the conv_write / conv_read / folder_trim / scan lambdas replaced by calls into the header;
`full_rows` works through `cv.payload` (:14356); `park_active` builds the payload (:14459); `unpark` and the
request loop read `payload->snaps` (:14504-14518, :15453, :15462). The success path that resets the payload
(now `Table::went_to_folder`, ik2_convs.hpp:465) is byte-for-byte the old one. Behaviour identical
(synchronous write, as today).

### Step 2 - the trim submits to a BgWriter (commit `80d34777f`)

`ik2::convs::Table` (ik2_convs.hpp:232) - the table plus the state machine, with the BgWriter created in its
constructor where the folder is set up (the plan's ~:14485-14495 site): `delay_s = 0`, `max_held_bytes =
SAGUARO_IK2_KEEP_GB` (at most twice the keep budget in RAM during writes; over that a submit is refused and
the caller writes synchronously, as today), the engine's `say` as its log.

- `load_folder` (ik2_convs.hpp:261) - the start scan that stood at ik2_main.cu:14484-14513 (tmp files, old /
  foreign files, heads, then folder_trim).
- `trim_parked` (ik2_convs.hpp:351) - drains first; the LRU entry that leaves is submitted to the writer
  (`submit`, ik2_convs.hpp:444: the job's key is the conversation's file hash, so a resubmit replaces the
  queued one and a claim reaches exactly this conversation's write) and becomes `writing` - no longer counted
  against keep_n/keep_gb, so the loop moves on. Refused submit or writer off: `write_conv` (ik2_convs.hpp:433),
  synchronous as today.
- `drain` (ik2_convs.hpp:321) - applies finished writes on the serve thread: success = today's path (points,
  payload cleared, `loaded = false`, "went to the folder"; the commit - `cv.file`, `dirty = false`), failure =
  dropped. Called at the top of each request (ik2_main.cu:15321) and inside trim_parked.
- ik2_main.cu: `slot_bg` read beside the other SLOT_* reads (:14321), `copts` + `Table tbl(copts, say)` +
  `parked` as a reference to `tbl.parked` (:14337-14347), `++conv_clock` -> `tbl.tick()` (:14463, :14531,
  :15464), `slot_on` -> `tbl.on()`.

### Step 3 - claims (commit `595d5748b`)

- `claim_writing` (ik2_convs.hpp:386): drops a queued write, cancels a running one and waits for it; the
  entry stops being `writing`, its payload stays in RAM; true when the file is complete (then the entry's
  file is named and marked clean).
- unpark of a `writing` Conv: claims and uses the payload still in RAM - no read (ik2_main.cu:14489).
- folder_trim claims before it touches a `writing` entry's file (ik2_convs.hpp:310).
- superseding park (park_active): an entry of the same hist - or of this hist's prefix - still on its way has
  its write claimed before the new entry takes over (ik2_main.cu:14468-14473). See deviations: I could not
  construct a path where park_active actually touches a writing entry's file; the claim is there as the plan
  asks, defensively.

### Step 4 - the engine end (commit `17057699b`)

`save_all` (ik2_convs.hpp:399): drains what finished, submits every conversation worth it (as the trim
does), `flush_until(deadline, "exit")` - on timeout `drop_queued()` so the exit is never blocked - drains
again and returns {written, dropped}; conversations below slot_min are neither (left as they are, as today).
ik2_main.cu:16002-16010: `park_active()`, `save_all(now + 45 s)` (the server's SAGUARO_ENGINE_QUIT_S is 50
by default, per the plan), `folder_trim()`, then the tally line ("N conversation(s) saved[, M dropped]"),
then `_Exit(0)` as before. The synchronous conv_write lambda is gone.

### Step 5 - the setting (env read in commit `80d34777f`, docs row in commit `bd2319f6e`)

`SAGUARO_IK2_SLOT_BG` (default 1; 0 = synchronous, as before bl12) read at ik2_main.cu:14321 beside the
other SLOT_* reads; docs/SETTINGS.md:281 row in the Inkling 2 table. The env read had to land with step 2
(the Table needs the flag); the plan groups it with step 5 - the docs row is step 5's commit.

### Tests (commit `e74f0e28f`)

`tests/ik2_convs_test.cpp` (pure C++, no GPU, tiny payloads, ~0.3 s): the file's round trip (write then head
and whole read back the same bytes; the shorter self goes; a cancelled write leaves nothing), ram -> writing
-> folder (the trim submits, the drain applies "went to the folder", the file reads back), unpark while
writing (the claim; the payload still in RAM; a claimed write reports nothing), trim while writing (with one
kept, the LRU one goes on its way and the other stays), the synchronous write over the held cap, `save_all`'s
tally (and a below-slot_min conversation counted as neither), `SAGUARO_IK2_SLOT_BG=0`. CMakeLists.txt:398-403,
beside bg_writer_test in the backend-independent CPU-only area - see deviations for why not beside ik2_off_test.

## Files

- `src/ik2/ik2_convs.hpp` (new, 484 lines)
- `src/ik2/ik2_main.cu` (serve block rewired; -239/+66 net)
- `tests/ik2_convs_test.cpp` (new), `CMakeLists.txt` (+7)
- `docs/SETTINGS.md` (+1 row)
- merged in: `include/maya/program/bg_writer.hpp`, `tests/bg_writer_test.cpp`, `docs/FEATURES.md` (bl10)

Commits, per plan step: `fd58db599` (1), `80d34777f` (2), `595d5748b` (3), `17057699b` (4), `bd2319f6e` (5),
`e74f0e28f` (tests). No attribution lines. REPORT/PLAN not committed by the plan's rule - but the task
instruction says to commit this report, so it is force-added here as past reports were.

## Tests run and results (all CPU-only)

Environment: mangonel, CUDA 13.1 (/usr/local/cuda), g++ 14.2, cmake 3.31.6, ninja. Build dir `scratch/build`
(untracked): `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON`.

- `g++ -std=c++20 -fsyntax-only` on ik2_convs.hpp: clean.
- `ninja ... CMakeFiles/saguaro-ik2.dir/src/ik2/ik2_main.cu.o` (nice -n 19) after each of steps 1-4: green
  (only the file's pre-existing unused-variable warnings).
- Full build (nice -n 19, -j 16): `saguaro-ik2` (CUDA sm_75, Release) + `ik2_convs_test` + the four other
  `ctest -R ik2` targets: green (`[70/70] Linking CXX executable saguaro-ik2`).
- `./ik2_convs_test` run 11 times: green every time after one test-side fix (the test's poll drained with
  announce=false, so the "went to the folder" assertion could never fire - the test's bug, not the code's).
- `ctest -R ik2` (the plan's named module, run once): **5/5 passed** - ik2_convs_test 0.29 s, ik2_tier_test,
  ik2_metal_ref_test, ik2_gguf_ik2_test, ik2_metal_engine_test; total 0.64 s.

## GPU tests left to the manager (none run here)

1. The plan's card batch (~15 min, one card): Inkling on one T4 (or mortar 9070 XT) with `SAGUARO_IK2_KEEP=1`
   and a `SAGUARO_IK2_SLOT_DIR`: alternate three 20K conversations; the next request's PP must start before
   the "went to the folder" line; restart and read back each.
2. `ik2_kernels_test` / `ik2_off_test` (the CUDA-registered GPU tests; not in this build's ctest - run by hand
   on a card, e.g. tools/ik2/t4_check.sh): unaffected by this change (no kernel touched), but they are the
   card-side regression pair for ik2.
3. The HIP build of saguaro-ik2 shares ik2_main.cu: the new header is host-only (no CUDA/HIP tokens, no
   hipify, #ifdef paths unchanged) but was not compiled here (no ROCm on this PC).

## Deviations and open questions

1. **"Remove the shorter self"**: the plan puts it in the serve-thread commit and also gives the pure write
   fn the old file as an input. I kept the removal in `write_conv_file` (after the rename, exactly the old
   conv_write's order) so the pure fn is self-contained and the commit (Table::drain / write_conv) sets
   `cv.file` + `dirty = false`. Behaviour is identical to today; only which thread does the remove differs
   (the writer's, which is filesystem work safe off-thread).
2. **CMake placement**: the plan says "add_test beside ik2_off_test (CMakeLists.txt ~:186)" - that site is in
   the SYCL-only section, so a CUDA build would not build or run the test. The test is backend-independent
   host code, so it went beside bg_writer_test (:398-403), which every backend builds; `ctest -R ik2` picks
   it up in the CUDA build (verified: 5/5).
3. **park_active's prefix claim**: implemented as "the writing entry's hist equals or prefixes the new
   entry's hist". I could not find a reachable path where park_active touches a writing entry's file today
   (unpark and folder_trim cover the ones I could construct), so this is defensive per the plan's wording;
   if the manager's card batch shows a path I missed, the claim is the right hook for it.
4. **folder_trim vs a completing write**: if a claimed write had already finished ok onto the very file
   folder_trim is removing, the entry keeps a file name that no longer exists until its next trim (it is
   loaded, so `file.clear(), dirty = true` runs - the same as today's loaded path). Harmless; noted.
5. **RAM during writes**: a `writing` entry is not counted against keep_n/keep_gb (per the plan), so host
   RAM during writes is at most keep_gb (kept entries) + keep_gb (the writer's held cap) = twice the budget,
   which is what the plan specifies.
6. **`SAGUARO_IK2_SLOT_BG` default on**: the plan sets the default to 1; the synchronous path remains for
   `=0` (and for a refused submit). The SETTINGS.md row documents it.
7. The engine-end flush budget is 45 s per the plan ("the server's SAGUARO_ENGINE_QUIT_S default 50 - exit
   budget work will raise it"); if that work lands, the 45 could become a share of it.
8. `ik2_off_test`-style GPU registration: untouched. The plan's "Note the HIP build shares this file" is
   honoured (host code only), but see GPU item 3 - unverified by a HIP compile here.