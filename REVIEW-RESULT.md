# H5 review round 2 (local agent, read-only) - conv2 with the five fixes applied

Verdict: **MERGE-WITH-NITS** - the round-1 finding 1 (FIX-FIRST) and findings 2-5 are fixed exactly as
prescribed and tested; the round-2 sweep found no correctness bug; three nits below, none blocking.
All CPU suites re-run green; the engine compiles clean; every card run of the report's list stays
owed to the manager.

Reviewed: `git diff 473e4818c8f8ebabe29f069e2a2c983eb433d7f9..c76f28934` (14 files, +1260/-100; the
H5 change, its report, round 1's `REVIEW-RESULT.md` and `FIX-REPORT.md`, the five fix commits) against
`PLAN-h5-hy4-stream-saves.md`, `REPORT-h5-hy4-stream-saves.md` and section 3 of
`ref/REPORT-a2-parity-127.md`. No code edited; no GPU touched (the engine was compiled, never run);
nothing outside this worktree read or written; `serve/qfn_engine.py` not touched or needed.

## The five round-1 findings - verified fixed

1. **HIGH (FIX-FIRST) - drafter files refused every prefix restore and the refusal deleted the file.
   Fixed (60caed26a), verified.** `conv::load_ok` now gates `md` at the file's own length
   (`src/hy4/hy4_conv.hpp:61` - `md >= 0 && md <= n_file`, with the header comment telling why the
   read-back length must not gate it), the call site keeps the `N == n_file` cross-check beside it
   (`src/hy4/hy4_model.cu:12651`), and the load restores `x.mtp_done = f_mtp ? std::min(md, n) : 0`
   (`src/hy4/hy4_model.cu:12900`): a mid-draft file's prefix keeps the rows the file really holds
   (`put_stream` gathered `[0, md)`, `:12589-12608`), the rest re-derives at the next draft step by
   the blockless file's own route (`mtp_apos/atok = -1` at `:12906-12907`, so `forward`'s anchor at
   `:12954` cannot claim stale rows). `tests/hy4_conv_test.cpp:53-55` carries exactly the case round
   1 said nothing caught - `md = 100` and `md = 90` over a 64-token read of a 100-token file now
   taken, `md = 101` over the file's own length still refused (`:51`). The fatal face stays reserved
   for damaged headers, so `SlotStore::load`'s delete-on-fatal (`src/hy4/hy4_main.cpp:941-944`) can
   no longer eat a healthy conversation.
2. **LOW - blockless skip sized off a never-loaded `x.M`. Fixed (086fd242d), verified.**
   `kFlagMtpSwa = 2` joins the header (`src/hy4/hy4_conv.hpp:34`), `load_ok` refuses the bit without
   the block it describes (`:59`), the save sets it off the block's *loaded* layer
   (`src/hy4/hy4_model.cu:12516`), and the load sizes the blockless skip and picks the
   loaded-drafter branch from the file's own words - a loaded drafter whose `swa` disagrees meets the
   nothing-touched face before anything is written (`:12662-12666`), and the skip
   `f_swa ? (N-lo)*rb : N*rb + (N/KP)*D*pb + (N-lo)*2*D*pb` (`:12880-12881`) matches what
   `save_layer`/`put_ring`/`put_stream` write for both block shapes whatever layout wrote them
   (verified against the save spans for streamed, plain and swa blocks - the file's byte layout does
   not depend on the writing start's layout, which is conv2's whole point). Today's indexed-MTP packs
   set no bit and read as before; the flags matrix tests both sides (`tests/hy4_conv_test.cpp:51-52`).
3. **LOW - krows' floor could outrun its buffer. Fixed (546b14638), verified.**
   `krows = max(1, min(4096, kStateChunk / rb))` (`src/hy4/hy4_model.cu:12783`) - the `min()` is the
   bound for every row size the buffer can hold; see nit 1 for the residue.
4. **INFO - sp_done read outside the lock. Fixed (f527afd7c), verified.** `put_stream` reads
   `x.sp_done[l.region]` inside the `sp_mu` guard (`src/hy4/hy4_model.cu:12587-12588`), where
   `get_stream` writes the marks (`:12787`, `:12833`). No nesting: inside the guard sit only
   lock-free `SpillFile` positioned I/O (`src/hy4/hy4_spill.hpp`), plain `memcpy`/`fread`/`fwrite`
   and `fseeko` - the pattern already at `src/hy4/hy4_model.cu:2007-2017`.
5. **NIT - grow order. Fixed (765915cd9), verified.** `grow` runs host arena (`kv_host_grow`,
   `:12691`) -> elastic rows -> pools (`:12692-12693`), `attn_core`'s order, all three before any
   copy names a byte; `kv_host_grow` (`:4268-4281`) pins exactly the span the scattered rows land in
   (ring form with spill, prefix without).

## Findings (round 2 - all nits)

1. **NIT - fix 3's floor of 1 still breaks `T * rb <= kStateChunk` for a latent row past 32 MiB.**
   `krows = max(1, min(4096, kStateChunk / rb))` (`src/hy4/hy4_model.cu:12783`) with `rb > kStateChunk`
   gives `krows = 1` and the `fread` of `T * rb = rb` bytes into the 32 MiB `buf` (`:12672`, `:12790`)
   overruns it. `kv_rb()` is an fp16/Q8 latent row (a few KB), so this needs a pack 6000x today's
   rows - strictly more theoretical than round 1's 512 KiB floor was, and the loop would be dead
   anyway; the airtight form is sizing `buf` to `max(kStateChunk, rb)` or refusing `rb > kStateChunk`
   at the load. Left as-is is acceptable; noted so the fix's "the bound that holds for every pack"
   claim reads exactly.
2. **NIT - `x.mtp_done` comes back clamped even for a start that loads no drafter.**
   `x.mtp_done = f_mtp ? std::min(md, n) : 0` (`src/hy4/hy4_model.cu:12900`) is not conditioned on
   `x.M.mtp`, so a save-with-drafter / load-without file leaves a non-zero mark in a drafter-less
   start. Harmless - every consumer is gated by the drafter being loaded (`forward`'s clamp at
   `:12956`, the draft paths behind `has_mtp()`), and the FIX-REPORT's own manager item 3 calls this
   "the bit's OFF path" - but the value is written, not "unused", so either gate it on
   `f_mtp && x.M.mtp` for tidiness or leave it as the file's restored fact. No behaviour change
   either way.
3. **NIT - the report's "three engine-list comments" is two.** `serve/server.py` names Hy4 in
   `_pp_read_fields`' docstring (`serve/server.py:2121-2122`) and the solo-path comment (`:2414`); the
   tagged path (`:2668`) says "same as the solo path" and names no engines. The diff is comments-only
   (3 added lines, stat `6 +-`) and the reader itself is unchanged and correct for hy4's tail - only
   the count overstates. Round 1's identical phrasing inherits this.

## What checked out (the brief's list, with file:line)

- **Correctness sweep of conv2's math** (beyond the five fixes): the file's sections are symmetric
  per block shape for all three layouts on both sides - latent rows `[0, n)` (gather by `row_src`
  runs capped at 64, `src/hy4/hy4_model.cu:12589-12608`, no tier/drive-run wrap because `sp_plan`
  rounds the tier to 64 (`:1811`) and `sp_off` blocks the drive by 64 (`:1789-1791`); scatter
  `:12788-12832` splits at 64, at the tier wrap and at the ring wrap); pooled `(N/KP)*D*pb` and the
  ivg/head rings `(N-lo)*2*D*pb` read back by position (`:12866-12871`, `:12892-12895`); the swa and
  head-ring reads use `max(n, lo)` (`:12736`, `:12761`) and `resume_ok` (`src/hy4/hy4_conv.hpp:67-69`)
  with `back >= 0` guarantees `n >= lo`, so no negative skip is reachable. `hring` is allocated for
  every start (`src/hy4/hy4_model.cu:5580`), so the head-ring section is written and read
  symmetrically whatever the drafter did. `put_zeros` zeroes the whole `buf` before its loop
  (`:12559-12568`). The streamed load's marks follow the blob loader's proven rules line for line
  (`hi = n`, tags, empty `fpos`/`fcur`, `sp_done` 0 -> rows -> `t0`, `:12833-12847` vs `:12352-12392`).
  A **mid-load failure with spill on** leaves each region's drive consistent with its own mark (the
  touched region at 0, untouched ones whole); the serve loop's `state.clear()` + read-from-0
  (`src/hy4/hy4_main.cpp:1083-1086`) then runs `spill_flush(0, ...)` before the first forward, which
  moves every mark down to 0 (`src/hy4/hy4_model.cu:2053`) - stale drive rows are never trusted, no
  cleanup needed (the blob loader's explicit zero-fill at `:12449` is the same rule taken earlier).
- **Feature OFF is the plan's own surface only:** without `HY4_SLOT_DIR` the store never opens
  (`src/hy4/hy4_main.cpp:985`) and `state_save`/`state_load` are never called; the only OFF-path
  change is the PP tail - five positional fields and their `t0` base byte-identical
  (`:1140-1141`; `a`, `from` are both `size_t` at `:1061`/`:1125`, the `%zu`s fit), `tr0` starts after
  the slot block (`:1091`), and every reader is `len(f) >=` based: `_pp_read_fields`
  (`serve/server.py:2126-2136`), solo `f[5:]` (`:2418`), tagged `f[7:]` (`:2670`),
  `serve/engine_stats.py:54-56` - the 11 serve modules re-ran green.
- **Locks/threads/stdout:** `sp_mu` is taken once per save/load helper and never re-acquired inside
  (drive I/O is lock-free positioned I/O, `src/hy4/hy4_spill.hpp:77-116`); save and load run on the
  serve thread after `mtp_settle()` + a `cudaDeviceSynchronize` sweep (`src/hy4/hy4_model.cu:12504-12511`,
  `:12674-12679`), so no engine thread races the caches; notes go to stderr from that one thread
  (`src/hy4/hy4_main.cpp:794`), PP lines stdout with `fflush` - no new interleaving. `spill_flush`'s
  unlocked mark access (`:2040-2053`) is its own pre-existing single-thread pattern, untouched.
- **Generated file:** `serve/qfn_engine.py` is absent from the diff and needs no regeneration - its
  generator extracts only from `engines/qfn/serve/server.py`, untouched; `serve/server.py` is
  comments-only.
- **Tests really exercise it:** `tests/hy4_conv_test.cpp` drives both sides of every fix - the
  load_ok matrix covers md-at/md-above the file's length, md above a prefix's n, both sides of
  `kFlagMtpSwa` and the bit-without-block refusal (`:44-57`); the streamed gather/scatter model runs
  2000 random layouts (stale rewind tags included, `:140-197`). The engine-side coverage is the
  re-aimed `tools/hy4/slot_keep_test.py`: its envs (`HY4_SLOT_DIR`/`HY4_SLOT_GB` - atof at
  `src/hy4/hy4_main.cpp:816`), `conv-<hash>` names (`:881`), the HY4STAT1 meta offsets the checker
  unpacks (`:898-903` vs its `meta_tokens`) and the three failure words (`not saved` `:891`, `not
  read` `:942`, `not usable` `:821`, all under the `saguaro hy4 sessions:` prefix `:794`) match the
  engine line for line; its `--kv-spill-res` wiring (`--kv-spill on`, `--kv-spill-dir`,
  `HY4_KV_SPILL_RES`, EXPECT `KV spill: the indexed layers' rows` vs the engine's INFO at
  `src/hy4/hy4_model.cu:1910`) is real. No CPU module executes it (it needs the pack and a card) -
  the plan's stated limit; `py_compile` clean.
- **Hygiene:** no out-of-repo path or secret in any added line (the reports only *name* the
  off-limits source path); `ref/REPORT-a2-parity-127.md` byte-identical to
  `ea56ad97d:REPORT-a2-parity-127.md` (`git diff` clean); no Co-Authored-By / Claude-Session /
  Assisted-by lines anywhere in the range; one commit per step; worktree clean; `scratch/` is
  gitignored, so review output there cannot leak into a commit.

## Re-ran here (all CPU, one module at a time; the engine was built, never run; no GPU touched)

- `cmake --build build --target maya-hy4` with `src/hy4/hy4_model.cu` touched to force a real
  compile (nvcc 13.1, arch 80): 0 errors; warnings only the pre-existing untouched ones
  (`hy4_model.cu:8761`/`:8833`, `mm3_os.hpp:159`) - none in the conv2 lines.
- hy4 CPU ctest set, one module per run: `hy4_conv_test` (forced rebuild, 0 warnings) plus
  `hy4_ring_test`, `hy4_elastic_test`, `hy4_snap_test`, `hy4_plan_test`, `hy4_pstream_test`,
  `hy4_populate_test`, `hy4_tp_summer_test` - **8/8 ok**.
- serve (re-ran all eleven, since this review covers the whole range): `test_server`, `test_read_rate`,
  `test_read_rate_true`, `test_slot_solo`, `test_savings`, `test_hy4_frontend` (3 skip),
  `test_lost_read`, `test_fair`, `test_priority`, `test_stop` (1 skip), `test_switch` - all OK
  (`PYTHONPATH=.`).
- tools: `test_docs_new_engines`, `test_rename_upstream`, `test_slot_keep`, `test_card_tools` - all
  OK; `py_compile` clean on `tools/hy4/slot_keep_test.py`.

## Left to the manager (cards - nothing here was run on a GPU; the report's list 1-7 stands unchanged)

1. `tools/hy4/slot_keep_test.py` seven scenarios, plain / `--tp 2` / `--kv-resident N` /
   `--kv-resident N --kv-spill-res M`, no `saguaro hy4 sessions: ... not saved / not read` lines.
2. The layout-conversion matrix (streaming/spill on each side of save and load) and the drafter
   matrix (save `--mtp` / load without - the blockless skip from the header's own bit; save without /
   load with - re-derivation).
3. Drafter-on exactness (spec-on A,B,A) **plus round 1's extension, still owed: the spec-on prefix
   continuation** - the one run that exercises fix 1 on the wire (run it on a build with the five fix
   commits; earlier H5 builds delete the file the run tests) - and fix 2's swa-MTP pack audit (a
   config question, not a card).
4. `--gpus 0,1 --tp 2` with streaming: shared host rows once, per-member ring/tags, member 0's regions
   on the drive.
5. Live-server PP lines: `new_read=`/`read_ms=` advancing; a streamed slot read-back adds to the
   positional `ms` but not to `read_ms`.
6. conv1 retirement (old files removed at open, `0 saved conversation(s)`).
7. The 1.2.7 fleet: HIP compile (no hipcc here) + RX 9070 XT slot_keep run, and the sm_70/75 CUDA
   builds; `maya-hy4` is the only GPU binary involved and it was compiled, never run, here.
