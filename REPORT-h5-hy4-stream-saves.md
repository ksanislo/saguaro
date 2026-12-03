# H5 - Hy4-Flash: saved conversations with KV streaming and with the drafter (Saguaro 1.2.7)

Plan: `./PLAN-h5-hy4-stream-saves.md`, section 3 of `ref/REPORT-a2-parity-127.md` (the parity re-audit).
Branch `saguaro/q1-h5-hy4-stream-saves`, base 473e4818c. Seven commits; engine built with nvcc 13.1
(compile only - **no GPU was ever touched, no server started**); every test run was CPU-only.

## What changed

**1. The refusal is gone; the file became the conversation, not the layout.**
`Model::state_ok()` (the gate that said "not with KV streaming or a drafter loaded") is removed; the serve
loop opens `HY4_SLOT_DIR` unconditionally now (src/hy4/hy4_main.cpp:983-985). `state_save` / `state_load`
write and read a new conv2 file ("HY4CONV2", header `{n_file, lo, n_layer, flags, md}`) whose indexed-layer
rows always stand in **position order [0, n)** - whether the writing start kept them in VRAM (plain), in the
pinned rows with the VRAM ring's newest copies (KV streaming), or across the spill tier's tagged slots and
the spill drive (KV spill). A save gathers by position (pinned rows directly; with spill the tier's `htag`
per slot or `sp_file.read` per position below the region's `sp_done` mark, runs capped at 64 positions so
neither the tier ring nor a drive run wraps); a load scatters into whatever layout **it** runs, in
chunks of up to 4096 rows: per-copy VRAM ring + slot tags + `hi = n`, the layer's shared pinned rows once,
and with spill the newest-tier slots + `htag` + `hidx`, the older rows written to the drive with the
region's `sp_done` set after the whole write. The elastic backing/pinning happens before any copy names
the bytes, exactly as a forward does: `kv_grow_rows` / `kv_grow_pool` (the 1.2.5 G3/G4 rows the plan cites)
plus the streamed arenas' `kv_host_grow` (which the old unused `slot_load` lacked - the conv2 loader is
the grow-disciplined one).

**2. The drafter's cache rides the file.** With `--mtp` loaded the save settles the async MTP pass, then
writes the MTP block as an extra layer between the trunk and the head ring - its rows valid for
[0, md) with `md = min(mtp_done, n)` (zeros past it: never written) - and the head ring's rows [lo, n)
(the block's first input), and the header's `flags` bit 0 says the block is there. A restore **puts the
drafter's state back** (`mtp_done = md`, rows stand, `mtp_apos/atok = -1` - no anchor across a restore,
the slot_load rule) or **re-derives it**: a file without the block loads with `mtp_done = 0` and the
block's first draft step rebuilds the rows it lacks from the head ring via the existing `c0` clamps
(draft.cpp's `draft()`/`mtp_catch_up` already do exactly this after a rewind; drafts only propose, the
target rescores, so the answer never depends on them). DFly2 keeps no rows of its own (and refuses KV
streaming anyway): `df.snap_p0 = -1, df.snap_T = 0` - the next forward re-snaps the trunk's picks.
Tensor-parallel keeps the 1.2.5 rule: member 0's copy saved, every copy written, the host rows shared
once; the MTP block is single-copy on the head's GPU either way.

**3. Prefix restore keeps both error faces.** A request continuing part of a file reads back the prefix
only when `conv::resume_ok` says the file's ring rows reach its window (same "its sliding-window rows do
not reach back" nothing-touched answer as conv1, which the serve loop treats as "read normally");
`conv::load_ok` covers the old header checks (layer count, lengths, `N - lo <= ring`, unknown flags,
`md <= n`) and the self-review added back conv1's header-vs-meta length cross-check (`N == n_file`).
A conv1 file stops matching `state_id()` ("hy4 conv2 ...") - it fails the `.meta` identity and is removed
at open, the house way for a retired format.

**4. `new_read=` / `read_ms=` on Hy4's PP lines** (a2 section 3's S gap, "the server infers its read
progress"). src/hy4/hy4_main.cpp:1136-1141: `new_read=` the tokens this read took from where it started
(the reused base never counts), `read_ms=` a second clock started after the slot save / read-back block
(parity 2, MiniMax's shape), so a streamed conversation's write and restore are not charged to the read
rate. The five positional fields and their base are unchanged - an old server reads them as before.
serve/server.py **already** took the pair from any engine's PP tail (`_pp_read_fields`, solo `f[5:]`,
tagged `f[7:]`), so it needed no logic change for hy4 - only its two engine-list comments now name Hy4
beside GLM / DS4 / MiniMax (the `_pp_read_fields` docstring :2121 and the solo-path comment :2414; the
tagged-path comment names no engines).

**5. The card test re-aimed.** `tools/hy4/slot_keep_test.py` had come over with the v1.1.84 merge in its
upstream `Slots` vocabulary - `SAGUARO_HY4_SLOT_KEEP/DIR/GB/CAP` envs, `slot-` files, a `UHY4MET1` meta
with sizes and picture fields, `hy4 slots:` stderr - none of which Saguaro's SlotStore engine ever wrote,
so as shipped it could not pass against this tree for reasons beyond this plan. It now speaks the engine's
real interface (`HY4_SLOT_DIR` names the folder = the switch, `HY4_SLOT_GB`, `conv-<hash>.bin/.meta`, the
`HY4STAT1` meta layout, the `saguaro hy4 sessions:` notes' failure lines). Its seven runs
(in-place reference, second process, switched, repeat, kept, restart, evict) are unchanged - and the
`--mtp` it has always passed plus its existing `--kv-resident` / `--kv-spill-res` switches are now real
coverage of exactly what H5 added.

## Files

| File | What |
|---|---|
| `ref/REPORT-a2-parity-127.md` | new (step 0): the plan's source path `/data/llm/saguaro-q1-a2-parity-127/` is off-limits from this worktree, so the re-audit was re-extracted from this repo's git history at ea56ad97d (the a2 commit) and force-added past the shared `ref/` exclude - the same trick the p2/M1/L7/L8/L7-step-0 commits used |
| `src/hy4/hy4_conv.hpp` | new: the conv2 file's GPU-free arithmetic (magic + header words, `save_lo`, `load_ok`, `resume_ok`, `vram_ring_start`, `host_tier_start`, `row_src`, `mtp_valid`) - used by the engine, not a parallel model |
| `tests/hy4_conv_test.cpp` | new CPU test driving all of it (random `save_lo`/`resume` edges, the header matrix, a streamed gather/scatter round trip over random tag states, whole and prefix) |
| `CMakeLists.txt` | `hy4_conv_test` registered with the hy4 CPU tests in the `MAYA_BUILD_TESTS` block |
| `src/hy4/hy4_model.cu` | conv2 `state_save` / `state_load` (streamed gather/scatter, spill, MTP block, head ring, `md`, TP copies, elastic + host grow), `state_ok` removed, `state_id` conv2, header comment |
| `src/hy4/hy4_model.hpp` | `state_ok` declaration gone; the `state_save`/`state_load` doc says what conv2 carries |
| `src/hy4/hy4_main.cpp` | the :983 refusal branch removed (open `HY4_SLOT_DIR` unconditionally), the SlotStore header comment, the PP `new_read=` / `read_ms=` pair + the `tr0` read clock |
| `serve/server.py` | comments only (its two engine lists now include Hy4; the tagged-path comment names no engines) |
| `tools/hy4/slot_keep_test.py` | re-aimed at the fork engine's env names, file names, meta format and note lines (see 5) |
| `CHANGELOG.md` | the 1.2.7 draft bullet |
| `docs/HY4-FLASH.md` | the `HY4_SLOT_DIR` limits bullet: streaming / spill / drafter now save too |

Commits: `c8cbf0884` (step 0), `2aaac1c3a` (step 1a: header + test), `7fdefa501` (step 1: the save/load
rewrite + refusal gone), `0825e2e63` (step 2: PP lines + server comments), `69a426af7` (step 3: docs),
`ebb6ce6c1` (step 2b: card test re-aimed), `0c76526cc` (step 1 fix: `N == n_file` cross-check).

## Tests run (all CPU, one module at a time; no GPU, no server)

- **Build**: `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DMAYA_BUILD_TESTS=ON` +
  `cmake --build --target maya-hy4`: clean (the 5 nvcc warnings are pre-existing ones at
  hy4_model.cu:8761/8833, far from this diff). Compiled only - the engine was never run.
- **New**: `hy4_conv_test` - also compiled standalone with `g++ -Wall -Wextra` - ok.
- **hy4 CPU ctest set**: `hy4_conv_test`, `hy4_ring_test`, `hy4_elastic_test`, `hy4_snap_test`,
  `hy4_plan_test`, `hy4_pstream_test`, `hy4_populate_test`, `hy4_tp_summer_test` - **8/8 passed**.
- **serve suite (the parts touched)**: `test_server` 216 ok, `test_read_rate` ok, `test_read_rate_true`
  ok, `test_slot_solo` ok, `test_savings` ok, `test_hy4_frontend` ok (3 skip), `test_lost_read` ok,
  `test_fair` ok, `test_priority` ok, `test_stop` ok (1 skip), `test_switch` ok.
- **tools suite**: `test_docs_new_engines` 7 ok, `test_rename_upstream` 37 ok, `test_slot_keep` ok,
  `test_card_tools` ok; `py_compile` clean on the re-aimed `tools/hy4/slot_keep_test.py`.
- `serve/engine_stats.py` and the server's PP readers tolerate the appended key=value fields (positioned
  parses are `len(f) >=` based) - checked, and the read-rate modules above passed.

## Left to the manager (cards; nothing here was run on one)

1. `tools/hy4/slot_keep_test.py` (now runnable against this engine): plain, `--tp 2`,
   `--kv-resident N`, and `--kv-resident N --kv-spill-res M` runs - all seven scenarios must pass with
   no `saguaro hy4 sessions: ... not saved / not read` lines; the `repeat` / `switched` checks are the
   bit-exactness proof of the streamed gather/scatter and the B-cut check exercises prefix restore.
2. The conversion matrix (each is a conv2 read into a different layout): save with `--kv-streaming on`,
   restart without it and read a conversation back; the reverse; with spill on one side and off the
   other; and the drafter matrix - save `--mtp` / load without (block skipped, `md` unused), save without
   / load with (`mtp_done = 0`, first draft step re-derives: watch the kept-N-of-M drafts line and the
   answer against the in-place run).
3. Drafter-on exactness: the test runs spec=0, so the MTP rows ride the file but do not steer the answer.
   One spec-on A,B,A-turn switch run (or the dashboard) comparing the resumed answer + draft acceptance
   with the continued-in-place run is the `md`-restore check.
4. `--gpus 0,1 --tp 2` with streaming: the shared host rows written once, every member's ring/tag/hidx
   tagged, spill drive regions owned by member 0.
5. PP lines in a live server: a long prompt read shows `new_read=`/`read_ms=` advancing and the read-rate
   rows take the engine's figures; a streamed conversation's slot read-back adds to the positional `ms`
   but not to `read_ms`.
6. conv1 retirement: a folder with old conv1 files should open saying `0 saved conversation(s)` and
   delete them.
7. The 1.2.7 build fleet: **HIP was not compiled here** (no hipcc on this box) - the touched code uses
   only the compat-mapped calls, but the AMD build + a slot_keep run on the RX 9070 XT is owed, plus the
   usual sm_70/75 (CUDA 12.x) builds.

## Open questions

1. Upstream's blob interface (`slot_save`/`slot_load` "HY4SLOT1", `slot_bytes`, `slot_identity`) is
   untouched and still **dead code** in this fork (no caller since the merge took SlotStore); its doc in
   hy4_model.hpp still advertises the HY4_SLOT_* wiring. Fold conv2 onto it, keep both, or delete it at a
   release? (The plan's file:line - state_save at :983 - chose this fork's path.)
2. conv2 always carries the head-ring block (~tens of MB even without a drafter) so a
   no-drafter-saved / drafter-loaded pair can re-derive. Gate it on `M.mtp` (flag + absent block) if the
   fleet cares about the size - the skip math is already there for the MTP block itself.
3. `state_load` leaves `HY4_HOT`'s routing stats and the Engram rows untouched across a swap (conv1 did
   too, and the card test pins `HY4_HOT=0`); if a keepread resume ever shows a placement-dependent last
   bit beside slots, those are the first suspects - not conversation state, but routing statistics and
   derived caches.
4. The a2 audit's Hy4 row still says "still not with KV streaming or a drafter (:983)" - true of its own
   tree; the next parity pass should flip the cell (this report is the evidence).
5. `tools/hy4/slot_keep_test.py`'s `--mtp` is unconditional; a pack without an MTP block fails its starts.
   Fine for the fleet's Hy4 packs? (It has always been so.)
