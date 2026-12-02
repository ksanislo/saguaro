# H5 review (local agent, read-only) - Hy4 saved conversations with KV streaming and the drafter

Verdict: **FIX-FIRST** - one real correctness bug in the drafter path (finding 1: every prefix
restore of a file saved while the drafter drafts gets the file rejected *and deleted*); the rest of
the change verifies out, the CPU suites re-run green, and the card list below extends the report's.

Reviewed: `git diff 473e4818c..2e3a422be` (12 files, +961/-100) against
`PLAN-h5-hy4-stream-saves.md` and `REPORT-h5-hy4-stream-saves.md`, section 3 of
`ref/REPORT-a2-parity-127.md` (the :983 refusal item and the PP `new_read=`/`read_ms=` item).
No code edited; no GPU touched; nothing outside this worktree read or written.

## Findings

1. **HIGH - a drafter file refuses every prefix restore, and the refusal deletes it.**
   `conv::load_ok` requires `md <= n` against the *read-back* length (`src/hy4/hy4_conv.hpp:51`,
   called with the prefix length at `src/hy4/hy4_model.cu:12647`), while `md` is the saving end's
   `mtp_valid(mtp_done, n_save)` (`src/hy4/hy4_model.cu:12512`). With an actively drafting drafter
   `mtp_done` tracks the conversation's end - the draft step sets `mtp_done = pos + 1`
   (`src/hy4/hy4_model.cu:9548`) and prompt chunks push it along (`:10411`, `:10415`) - so a
   conversation saved after drafted answers has `md = n_file`. Any request continuing it from
   before its end (regenerate, an edited turn, B's cut-back turn) shares `bl < md`
   (`src/hy4/hy4_main.cpp:930-931`), gets "not a conversation of this model and length" - the fatal
   face - and `SlotStore::load` then notes "not read ... removed", **drops the file** and the serve
   loop clears the caches and re-reads everything (`src/hy4/hy4_main.cpp:938-944`, `:1083-1086`).
   The whole conv2 write and the `resume_ok` prefix machinery it sells ("or an earlier point of it
   its ring rows still reach") are unreachable for exactly the files the H5 feature added, and a
   healthy saved conversation is deleted for being readable only in part. Nothing existing catches
   it: `tests/hy4_conv_test.cpp` pins the gate as written (`:49`), and the card test never drafts
   (spec=0 keeps `mtp_done` at the prompt end, so `md <= bl` just holds for the cut-back's CUT
   tokens) - the report's manager item 3 pairs spec-on only with a full continuation.
   Fix: gate `load_ok` on `md <= n_file` (the save side already guarantees it) and clamp on load -
   `x.mtp_done = f_mtp ? std::min(md, n) : 0` (`src/hy4/hy4_model.cu:12884`); the file's block rows
   below `min(md, n)` are the real rows (`put_stream` gathers exactly `[0, md)`,
   `src/hy4/hy4_model.cu:12537-12540`), and rows from there to `n` re-derive at the next draft step
   by the blockless file's own route (`mtp_catch_up`/`draft`'s `c0` clamps, `:9379-9381`,
   `:9521-9523`, fed by the head ring the file carries). Add the `md > n` prefix case to
   `tests/hy4_conv_test.cpp` when the gate moves.

2. **LOW - the blockless skip's size comes from a drafter Layer this start never loaded.** When the
   file carries the block but the start does not run the drafter, the loader skips
   `x.M.swa ? (N - lo) * rb : N*rb + pools + (N - lo) * 2*D*pb`
   (`src/hy4/hy4_model.cu:12863-12865`) - but without a drafter `x.M` never went through
   `load_layer`, so `swa` is the struct's default, not the layout that wrote the file;
   `load_layer` takes `swa` from the pack's per-layer config (`src/hy4/hy4_model.cu:3987`) and
   nothing rejects an swa MTP layer. A pack declaring one would mis-skip the block, misalign the
   head-ring read and fail the load of a perfectly good file (which is then removed). Today's packs
   (indexed MTP) are unaffected. A "block is swa" bit in the header, or asserting the MTP layer
   never is, removes the pack-layout dependency.

3. **LOW - `krows`' floor can outrun its own buffer bound.** `krows = max(64, min(4096,
   kStateChunk / rb))` (`src/hy4/hy4_model.cu:12770`) then reads `T * rb` bytes into `buf`
   (kStateChunk = 32 MiB, `:12660`, `fread` at `:12776`): the 64 floor breaks `T * rb <=
   kStateChunk` for `rb > 512 KiB`. `kv_rb()` is an fp16/Q8 latent row (a few KB,
   `src/hy4/hy4_model.cu:1727`), so it cannot happen today - but the `min(4096, ...)` alone is the
   bound that holds for every possible pack, and the floor adds one that does not.

4. **INFO - lock discipline holds, with one loose read to note.** `put_stream` reads
   `x.sp_done[l.region]` before taking `sp_mu` (`src/hy4/hy4_model.cu:12582-12584`) - harmless
   where it runs (the serve thread, engine idle, and `spill_flush` itself reads the marks unlocked
   at `:2041`), but `get_stream` writes them under the lock (`:12772`, `:12818`), so reading them
   inside the guard would match. No nested `sp_mu` anywhere: `SpillFile` is lock-free positioned
   I/O (`src/hy4/hy4_spill.hpp:77-116`) and every read/write inside the lock follows the pattern
   already at `src/hy4/hy4_model.cu:2007-2017` / `:12374-12381`. Save and load run single-threaded
   on the serve thread after `mtp_settle()` plus `cudaDeviceSynchronize` over all GPUs
   (`:12503-12509`), so the `note()` lines and PP lines share one stdout writer - no new
   interleaving.

5. **NIT - the load's grow order differs from a forward's.** `grow` runs rows -> pool -> host
   (`src/hy4/hy4_model.cu:12676-12681`) where the forward pins host first (`:6445`); all three are
   done before any copy names the bytes, so it is behaviourally fine - the "exactly as a forward
   would" comment is about the *before*, but the order reads like a match and is not one.

Accepted as designed (already the report's open questions, not findings): conv2 always carries the
head ring (~tens of MB without a drafter, report Q2); the upstream blob interface stays dead code
(`Model::slot_save/slot_load/slot_identity/slot_bytes` have no callers outside their own
definitions - verified, report Q1); HIP was not compiled here (no hipcc; the new header is pure
C++, the .cu changes use compat-mapped calls - the fleet owes the AMD build, report item 7).

## What checked out

- **Scope / generator**: `serve/qfn_engine.py` is not in the diff and needs no regeneration -
  `tools/saguaro/extract_qfn_engine.py` extracts only from `engines/qfn/serve/server.py`
  (`:8-9`), untouched. `serve/server.py` is comments-only; the three engine lists now name Hy4
  (`serve/server.py:2121-2122`, `:2414-2415`).
- **Step 0**: `ref/REPORT-a2-parity-127.md` is byte-identical to `ea56ad97d:REPORT-a2-parity-127.md`
  (`diff` clean); the force-add past the shared exclude follows the existing `ref/` precedent
  (`ref/glm.py`, `ref/ling.py`, `ref/load.py`).
- **Feature OFF**: without `HY4_SLOT_DIR` the store never opens (`src/hy4/hy4_main.cpp:985`) and
  `state_save`/`state_load` are never called - the only OFF-path change is the PP tail, which *is*
  the plan's parity item: the five positional fields and their `t0` base are unchanged
  (`src/hy4/hy4_main.cpp:1140-1141`; `a`, `from` are both `size_t` for the `%zu`s, `:1061`), and
  every reader is `len(f) >=` based: `_pp_read_fields` ignores bare tokens
  (`serve/server.py:2126-2136`), solo takes `f[5:]` (`:2419`), tagged `f[7:]` (`:2671`),
  `serve/engine_stats.py:54-56` reads `f[1..4]` only. The QFN line's shape (`new_read=`/`read_ms=`
  after the positional fields, `serve/qfn_engine.py:1314`) is the same house shape. `read_ms`'s
  clock starts after the slot block (`src/hy4/hy4_main.cpp:1088-1091`), as the report says.
- **conv1 retirement**: `state_id` says conv2 (`src/hy4/hy4_model.cu:12489-12495`), conv1 metas
  fail the identity in `meta_read` and are removed at open (`src/hy4/hy4_main.cpp:801-841`) - the
  house stale-entry way; the report's manager run for it stands.
- **The gate keeps conv1's faces**: header/length/ring/flag checks are conv1's plus flags+md
  (`src/hy4/hy4_conv.hpp:44-52`), the `N == n_file` cross-check restored (`src/hy4/hy4_model.cu:12647`,
  commit 0c76526cc), and the too-old-prefix face still returns before anything is touched
  (`:12650-12653`) so `SlotStore::load` keeps the file (`src/hy4/hy4_main.cpp:940`).
- **The streamed math**: `sp_plan` rounds the tier to 64 (`src/hy4/hy4_model.cu:1811`) and
  `sp_off` blocks the drive by 64 (`:1789-1791`), which is exactly what makes the 64-capped gather
  runs (`:12588-12601`) and scatter runs (`:12783-12797`) not wrap the tier or a drive run; ring
  copies split at their own wrap (`:12613-12620`, `:12805-12814`). Every load grows before naming
  bytes: elastic rows/pools plus `kv_host_grow` (`:12676-12685`), and the pinned spans cover
  exactly the touched slots (`:4268-4281`, `src/hy4/hy4_elastic.hpp:66-76`). The `Gone` face says
  bug and saves nothing partial (`:12590-12592`, caller removes the .tmp, `src/hy4/hy4_main.cpp:888-892`).
- **Restore state**: clears `end/ring_lo/mtp_done/tokens` before writing so a mid-load failure
  self-heals (`src/hy4/hy4_model.cu:12655-12659`), leaves an in-progress region's `sp_done` at 0
  (`:12772`, `:12818` - the blob loader's rule, `:12375-12381`), and restores the drafter exactly
  as `slot_load` does: `mtp_apos = mtp_atok = -1`, `df.snap_p0 = -1`, `df.snap_T = 0`
  (`:12884-12892` vs `:12456-12461`). The blockless re-derivation rides the engine's own
  post-rewind paths (report 2), and `spec=0` answer-exactness (rows proposed, target rescores) is
  the report's stated card item.
- **TP**: the host rows are one arena per layer (`:4229-4261`) and written once per layer, outside
  the copies loop (`:12781`, `:12792-12810`); the same file bytes go into every copy - MLA latent
  rows are replicated, the 1.2.5/blob-loader rule kept (`:12344-12391`), one save from member 0
  (`:12621-12628`), per-copy VRAM ring/tags/hidx/htag written (`:12816-12831`). The MTP block owns
  a spill region (`sp_nix` counts it, `:1792-1796`; `spill_layer` clamp `:4765`).
- **Tests really exercise it**: `hy4_conv_test` drives every new helper with random edges and
  models the gather/scatter slot by slot (`tests/hy4_conv_test.cpp`); the engine side is the
  re-aimed `tools/hy4/slot_keep_test.py`, whose interface claims all match the engine - envs
  `HY4_SLOT_DIR`/`HY4_SLOT_GB` (`src/hy4/hy4_main.cpp:816`, `:985`), `conv-<hash>` names (`:881`),
  the HY4STAT1 meta and the checker's offsets (`:784`, `:895-904` vs `meta_tokens`), the
  `saguaro hy4 sessions:` failure words (`:794`, `:821`, `:891`, `:942`), and `--kv-spill-res`
  wiring `--kv-spill on` + `--kv-spill-dir` + `HY4_KV_SPILL_RES` with the two INFO lines the engine
  really prints (`src/hy4/hy4_model.cu:1910`, `:4784`); it stays card-only.
- **Hygiene**: no out-of-repo paths in any code or test line (the report only *names* the
  off-limits source path), no secrets; the seven commits match the report's list, one per step;
  no Co-Authored-By / Claude-Session / Assisted-by lines in the range; worktree clean at HEAD.

## Re-ran here (all CPU, one module at a time; the engine was built, never run; no GPU touched)

- `cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DMAYA_BUILD_TESTS=ON` (nvcc 13.1) +
  `cmake --build --target maya-hy4`: clean; every warning is in an untouched file -
  `hy4_model.cu:8761`/`:8833` (the pre-existing pair the report names), `mm3_os.hpp:159`,
  `hy4_kernels.cu:1193` - none in the new lines.
- hy4 CPU ctest set: `hy4_conv_test`, `hy4_ring_test`, `hy4_elastic_test`, `hy4_snap_test`,
  `hy4_plan_test`, `hy4_pstream_test`, `hy4_populate_test`, `hy4_tp_summer_test` - 8/8 ok.
- serve: `test_server` OK; `test_read_rate` 24 OK; `test_read_rate_true` 18 OK; `test_slot_solo`
  OK; `test_savings` 34 OK; `test_hy4_frontend` OK (3 skip); `test_lost_read` 3 OK; `test_fair`
  14 OK; `test_priority` 96 OK; `test_stop` 20 OK (1 skip); `test_switch` 13 OK. (`test_slot_solo`
  and `test_hy4_frontend` need `PYTHONPATH=.` - they import `serve.*` as a package.)
- tools: `test_docs_new_engines` OK, `test_rename_upstream` OK, `test_slot_keep` OK,
  `test_card_tools` OK; `py_compile` clean on the re-aimed `tools/hy4/slot_keep_test.py`.

## Left to the manager (cards - on top of the report's list 1-7, unchanged and still all owed)

1. All seven `tools/hy4/slot_keep_test.py` runs plain / `--tp 2` / `--kv-resident N` /
   `--kv-resident N --kv-spill-res M`, as the report says.
2. **Extend the drafter matrix**: a spec-**on** prefix continuation (a turn shorter than the saved
   conversation, e.g. B's cut-back with drafting running) - the one scenario that exercises finding
   1, and the one the current matrix misses because spec=0 caps `md` at the prompt end.
3. The finding-2 pack question (is the MTP layer ever swa in any pack?) is a config audit, not a
   card run.
