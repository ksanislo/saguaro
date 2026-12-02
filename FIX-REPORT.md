# H5 fix round - the review's findings 1-5 (Hy4 saved conversations, Saguaro 1.2.7)

Plan: `./PLAN-h5-hy4-stream-saves.md`. Reviewed change: `git diff 473e4818c..2e3a422be`; verdict
`REVIEW-RESULT.md` (FIX-FIRST). Branch `saguaro/q1-h5-hy4-stream-saves`, fixing on top of the review
commit f693eb38f. Five findings, five fixes, five commits (60caed26a 086fd242d 546b14638 f527afd7c
765915cd9). Engine rebuilt with nvcc 13.1 after every commit (**compile only - no GPU was ever
touched, no server started, no nvidia-smi**); every test run CPU-only, one module at a time. Only
`src/hy4/hy4_conv.hpp`, `src/hy4/hy4_model.cu` and `tests/hy4_conv_test.cpp` changed;
`serve/qfn_engine.py` and `serve/server.py` are untouched (nothing they read or generate moved), so
the serve and tools suites were not re-run - they were green at f693eb38f and no commit since
touches a Python or serve file.

## Finding 1 (HIGH, FIX-FIRST) - drafter files refused every prefix restore, and the refusal deleted the file. **Fixed** (60caed26a).

Exactly as the review diagnosed: `conv::load_ok`'s `md <= n` ran against the *read-back* length while
`md` came from the saving end (`mtp_valid(mtp_done, n_save)`, and `mtp_done` tracks the end while the
drafter drafts), so a regenerate / edited turn / B-cut against a file saved mid-draft took the fatal
face and `SlotStore::load` removed the good file. Changed:

- `src/hy4/hy4_conv.hpp`: the gate is `md <= n_file` now - the save's own `mtp_valid` guarantees it,
  so the face stays reserved for damaged headers. The header comments say so.
- `src/hy4/hy4_model.cu` (state_load): `x.mtp_done = f_mtp ? std::min(md, n) : 0` - the block's rows
  below the clamp are the file's real rows (`put_stream` gathered `[0, md)`), and what the cut leaves
  out re-derives at the next draft step by the blockless file's own route (`mtp_catch_up`/`draft`'s
  `c0` clamps, fed by the head ring the file carries). The loaders already skipped/read the prefix's
  bytes correctly for all three block shapes - only the gate and the mark were wrong.
- `tests/hy4_conv_test.cpp`: md past the *file's* length still refused (damaged header), md at it
  taken, and the case the review said nothing caught - `md = 100` and `md = 90` over a 64-token read
  of a 100-token file - now expected-OK.
- The card gap the review named (spec=0 caps md at the prompt end, so no run ever set `md > n`) joins
  the owed matrix below; nothing on this box could catch it by construction.

## Finding 2 (LOW) - the blockless skip sized off a drafter Layer that was never loaded. **Fixed** (086fd242d), via the header bit.

`load_layer` takes `swa` from the pack's per-layer table (`hy4_model.cu:3987`, and the table covers
the MTP index - nothing forbids an swa drafter layer), but the blockless skip read `x.M.swa` of a
`Layer` that no start without a drafter ever loads: such a file's block span mis-sized, the head-ring
read behind it misaligned, and a good file was refused and removed. Of the review's two remedies I
took the header bit, not the assert: an assert would refuse to *save* (or read) exactly the packs the
file format can carry, and the file should describe itself anyway. Changed:

- `hy4_conv.hpp`: `kFlagMtpSwa = 2` joins the flags word; `load_ok` knows it and refuses the bit
  without `kFlagMtp` it describes.
- `state_save` sets the bit off the block's loaded layer; `state_load` sizes the blockless skip and
  picks the loaded-drafter branch from the file's own bit, and a loaded drafter whose `swa` disagrees
  with the file's is met with the nothing-touched "not a conversation of this model and length" (a
  pack that changed the block's swa-ness is foreign to the file, and the `.meta` identity cannot see
  it).
- Files of today's indexed-MTP packs set no new bit and read exactly as before - conv2's word count
  and every existing section are unchanged, so no conv1-style retirement is needed.
- The test's flags matrix gained both sides of the bit.

## Finding 3 (LOW) - krows' 64-floor could outrun the chunk buffer. **Fixed** (546b14638).

`max(64, min(4096, kStateChunk / rb))` then reads `T * rb` into the 32 MiB `buf`, and the floor
breaks `T * rb <= kStateChunk` for `rb > 512 KiB` (impossible for today's `kv_rb()`, but the bound
that holds for every pack is the `min()` alone). Now `max(1, min(4096, kStateChunk / rb))`: the
`min()` is the bound, the 1 only keeps the row loop moving should the `min()` ever reach 0. For every
row size that fit the buffer before, the chunking - hence behaviour - is unchanged. Engine-side only;
the CPU test drives the header's arithmetic, not this loop.

## Finding 4 (INFO) - put_stream read the spill mark outside the lock. **Fixed** (f527afd7c).

The `x.sp_done[l.region]` read moved inside the existing `sp_mu` guard in `put_stream`, where
`get_stream` writes the marks (now :12785 / :12831). Behavioural no-op where it runs today (serve
thread, engine idle; `spill_flush` reads the marks unlocked too, :2041) - the read now sits behind
the guard its write holds. No nesting introduced: `SpillFile` is lock-free positioned I/O.

## Finding 5 (NIT) - the load's grow order was not a forward's. **Fixed** (765915cd9).

`grow` runs host arena -> elastic rows -> pools, `attn_core`'s order (:6445), where it was rows ->
pools -> host. Nothing behaves differently (all three finish before any copy names a byte), but the
state_load header's "backing / pinning the elastic ranges first exactly as a forward would" is now
true of the order and not just the *before*.

## Accepted as designed - left alone, as the review left them

conv2 always carrying the head ring (report Q2), the dead upstream blob interface (report Q1), HIP
not compiled here (no hipcc on this box - fleet item below).

## Re-ran here (all CPU, one module at a time; engine built, never run)

- `cmake --build build --target maya-hy4` after each commit: clean, 0 errors; the only warnings are
  the pre-existing untouched-file pair the review names (`hy4_model.cu:8761`/`:8833` et al).
- The 8 hy4 CPU ctest set after all five fixes: `hy4_conv_test`, `hy4_ring_test`, `hy4_elastic_test`,
  `hy4_snap_test`, `hy4_plan_test`, `hy4_pstream_test`, `hy4_populate_test`,
  `hy4_tp_summer_test` - 8/8 ok.

## Left to the manager (cards - nothing here was run on a GPU)

The report's list 1-7 stands unchanged (slot_keep's seven scenarios plain / `--tp 2` /
`--kv-resident` / `--kv-resident --kv-spill-res`; the layout-conversion and drafter matrices; the
spec-on A,B,A exactness run; tp 2 with streaming; live-server `new_read=`/`read_ms=`; conv1
retirement; the HIP build + RX 9070 XT run and the sm_70/75 builds), and these fixes extend it:

1. **The spec-on prefix continuation** (review's matrix extension, and the one run that exercises
   fix 1): with drafting running, save a conversation, then resume it from a shorter point - B's
   cut-back or a regenerate - and check the file survives (no `not read ... removed` note), the
   answer matches the continued-in-place run, and the drafts go on from the last kept row (the
   acceptance rate is the tell that `mtp_done` came back clamped, not lost). Run it on a build that
   includes these five commits; the earlier H5 builds delete the file the run is testing.
2. Fix 2's card angle is a config audit, not a run (the review's item 3): does any pack declare its
   MTP layer swa? None does today, so the new bit reads as before everywhere; if one ever does, the
   file now round-trips it and disagrees-with-the-file starts refuse cleanly.
3. A plain save-with-drafter / load-without-drafter read-back on these commits (the bit's OFF path:
   blockless skip sized off the header) rides report item 2's drafter matrix.
