# E1 (1.2.6) - ERNIE-5.5-Flash-Preview as a Saguaro model (upstream PR #1360, maya-ds4's `ernie55`)

Plan: `PLAN-e1-ernie55.md`. Branch: `saguaro/q1-e1-ernie55`, base `fba6d7e02` (today's dev:
saguaro/qfn-first; carries the v1.1.84 intake `82193cf5a`, so upstream v1.1.84 `de96dcbf6` is
this branch's ancestor and the merge-base with the PR).

## 1. The PR vs our tree (step 1)

The PR is one commit, `ed83c7f91` ("ds4: ERNIE-5.5-Flash-Preview (ernie55) ... (#1232)"), on
`de96dcbf6` = upstream v1.1.84. `git merge-tree` of `pr-1360` into this branch conflicts in nine
files and merges everything else cleanly.

### The PR's files vs ours

| PR file | ours | how it lands |
| --- | --- | --- |
| `src/ds4/ds4_model.cu` (+1555) | same lineage, 6.8k lines diverged (elastic KV, park, restore points, 1.2.5) | **CONFLICT** (the big one; 93 hunks, most clean) |
| `src/ds4/ds4_gguf.cu` (+132) | loader changed 457 lines since v1.1.84 (elastic start, profiles) | **CONFLICT** (contextual: `kFmtF8` FP8-E4M3 block scales, Q8_0 head) |
| `src/ds4/ds4_gguf.cuh` | same file | **CONFLICT** (`kFmtF8`, two lines) |
| `src/ds4/ds4_iq.cu` (+29) | changed 1075 lines since v1.1.84 (u84a's GEMV PRs #1292-#1315) | **CONFLICT** (contextual: `kActSitu`, `SetArgs::tu`/`graw` two-pass) |
| `src/ds4/ds4_kernels.cu/.cuh` (+624) | vha_mix, sigmoid_mul, mla_*, ix_*, head_ernie, chunk rows | clean |
| `src/ds4/ds4_iq_cpu.cpp`, `ds4_iq.cuh`, `ds4_gguf_cpu.hpp`, `ds4_main.cpp`, `ds4_model.hpp` | gate on `g.ernie` / defaults kept | clean |
| `src/ds4/ds4_ernie_rx.cu/.h`, `tools/ds4/build_ernie_rx.sh` | new (the AMD side card) | new |
| `serve/ernie55_encoding.py` (381), `serve/test_ernie55.py` (134) | new (Baidu's renderer, Apache-2.0; 8 offline tests) | new |
| `serve/frontend.py` (+113) | one shared frontend | **CONFLICT** (contextual drift, see below) |
| `serve/server.py` (7) | one shared server | **CONFLICT** (contextual drift, see below) |
| `tools/strata_tokenizer.py` (+19) | same file | clean (`ernie5` pre-tokenizer) |
| `tools/ds4/pack_ernie55.py` (363), `ref_ernie55.py` (533), `ernie55_chat_template.jinja` | new | new |
| `include/maya/kernels/exl3.hpp` (+2) | internal `maya` family kept as ours (rename_rules.py) | clean |
| `docs/ERNIE55.md` (98) | new; re-labelled in step 3 | new |
| `docs/MODELS.md` (+14), `docs/SETTINGS.md` (+6) | both heavily rewritten by us (1.2.x rows) | **CONFLICT** |
| `CHANGELOG.md` | ours is the 1.2.5 draft, upstream's is 1.1.x | **CONFLICT** - keep ours; ERNIE gets a 1.2.6 line |

### Upstream names -> ours

| upstream | ours |
| --- | --- |
| `maya-ds4` (engine program) | CMake target `maya-ds4`, `OUTPUT_NAME saguaro-ds4` (CMakeLists.txt:665-668) - one binary stays |
| `MAYA_DS4_SLOT_KEEP` | `SAGUARO_DS4_SLOT_KEEP` (src/ds4/ds4_main.cpp:883, serve/frontend.py:299) |
| `MAYA_DS4_RECENT_FIT`, `MAYA_DS4_PIN_BY_NEED`, `MAYA_DS4_PIN_GB` (SETTINGS rows around the new ones) | `SAGUARO_DS4_*` (docs/SETTINGS.md:914-915) |
| `DS4_ERNIE_CHUNKS` / `DS4_ERNIE_HEAD_Q8` / `DS4_ERNIE_SYNC` / `DS4_ERNIE_RX` / `DS4_ERNIE_RX_DEVICE` / `DS4_ERNIE_RX_MIB` | stay `DS4_*` (the engine's own env family, as every other `DS4_*`) |
| `libmaya_ds4_ernie_rx.so` | keeps the `libmaya_` name (the internal maya family is kept as ours; it is a dlopen'd path, not a setting) |
| upstream `serve/server.py` (the model's own server) | our one shared `serve/server.py` - the PR's three hunks land in `Service`'s template wiring (stop-id set at serve/server.py:3598-3603, `think_end_id` at :3617-3627, `new_parser` kwargs at :6688-6709) |
| "not in the setup yet, by hand" | step 2 gives it the setup entry, so "by hand, for now" wording goes |

### Where our 1.2.5 DS4 work touches the same code

- **Elastic K/V** (on by default; `4d1fba6c1`): `src/ds4/ds4_model.cu:1837-1851` (the
  conversation-cache pool `el`/`el_open`), `:5035-5038`, `:5376-5386`, `:10734-11118` (the
  take / give-back between turns; anchors as of the fix round), `src/ds4/ds4_elastic.hpp`. It reserves *every conversation's
  compressed KV and index keys* (`ckv`/`ik`) as growable reservations - the same per-position
  caches the PR's ERNIE path writes: the 6 MLA layers' latent rows (kv_lora 512 + rope 64, FP16)
  and the indexer's keys (64x128, FP16) at 43 layers. Both the elastic pool's per-position sizing
  and the PR's new `mla_slot()` save/restore must agree on the ernie geometry - the semantic
  check site while resolving the `ds4_model.cu` conflicts.
- **Slot keep / park** (`g8 ds4 slot keep`, merged): the serve loop's set-aside and take-back at
  `src/ds4/ds4_main.cpp:993-1143` (`slot_ram_bytes` :993, `slot_put` :1091, `slot_take` :1152,
budget line :1140), engine side `src/ds4/ds4_model.cu`: `slot_bytes` :11852, `slot_save`
   :11862, `slot_load` :11988, `slot_identity` :12257 (anchors as of the fix round). The PR's `MAYA_DS4_SLOT_KEEP` change is
  exactly here: `mla_slot()` (PR diff hunks 864-922) adds a per-MLA-layer section to the same
  `slot_bytes`/`slot_save`/`slot_load` trio - the PR says the V4.1 section stays a fixed 8 bytes
  a layer, so ours (the elastic-era checkpoint code inside these functions) is what conflicts.
- **Park off the serve thread is NOT in this base** - it is the separate
  `saguaro/q1-s8-ds4-park-offthread` branch (`f5c02d3e4`/`f08701fe6`: `src/ds4/ds4_park.hpp`,
  `slot_capture`, pooled `Slot::buf`). When it merges after this, its pooled buffers must size
  themselves by the new (bigger) slot bytes - noted, not acted on here.
- **s5 per-request read progress** (merged): `serve/server.py:2037-2048` (`new_read=`/`read_ms=`
  on PP lines), `:2330`, `:2584`, `:3415-3426`, `:5044-5062` (`_note_read`). The PR adds nothing
  to the PP protocol; the slot-keep continuation ("a 3091-token conversation re-read 18 tokens
  in 0.6 s") is exactly the `new_read=`/`read_ms=` pair the Monitor shows - no conflict, and
  nothing in the PR's three hunks (:3147/:3168/:5124 upstream = our :3598/:3617/:6688) is near
  the s5 regions; our conflict there is pure line drift from 6.9k diverged lines.
- **s9 per-API-key priority** (merged): `serve/server.py:381-433` (`priority_level` &c),
  `:1164-1177` (`priority_setting`, `request_priority`). Same story: the PR's hunks are all in
  the template wiring, far from the queue code; contextual conflict only.
- **u84a/u84c intakes**: the ds4 GEMV speed PRs sit in `ds4_iq.cu` (1075 diverged lines) where
  the PR's `kActSitu` two-pass (`SetArgs::tu`/`graw`) lands; resolve by keeping both sides.

## 2. The merge (step 2, `24a6decc6`) and its fix round

The nine conflicts resolved as the merge message says (one `saguaro-ds4`; `SAGUARO_DS4_*` kept,
the engine's `DS4_ERNIE_*` envs stay `DS4_*`; the PR's three server hunks ride our `Service`
wiring at :3598/:3617/:6688; our elastic accessors keep their names with the PR's new `ape` arg;
the part-rig, lane parity and the other options our fork does not carry stay out). The review
(`REVIEW-RESULT.md`) found four resolution slips, each fixed in its own commit:

- `read_mx_file`'s loop lost its closing brace in the conflict (`f46e07a8c`); the file was one
  `{` short and it is every pack's mover/prefetch/restore path, not just the ernie one.
- `layer_state()` - the PR's helper the ERNIE branch calls (its `continue` skips the inline
  state block) - came back above `load_dense` (`3a9f0067a`: call at :7957, helper at :7931).
- `ernie_supported`'s two-PC guard read `o.remote_part`/`o.part_from`, members of the part-rig
  that "stays out"; dropped (`f3f223edf`).
- `f32_to_bf16` (upstream's private static) is `maya::kernels::bf16_from_f32` here, the same
  round-to-nearest-even (`d46192e4b`; `include/maya/kernels/bf16_bits.hpp:31`).

With those four the engine builds for `compute_75,sm_75` clean (section 5). Two OFF-path notes
the review kept as INFO, recorded here since they touch existing packs: `compress_kernel`
(`src/ds4/ds4_kernels.cu:1035-1036`) now stores `score + (ape ? ape[..] : 0.0f)` for every pack,
so a `-0.0f` in a persisted compressor state reads back as `+0.0f` - softmax and values are
identical, only the state's sign bit moves; and the slot's new MLA section is
`8 + (l.mla ? pos * mla_row_b() : 0)` a layer (`:11856`, V4.1's fixed 8 bytes kept), with
`mla_layer_ids` absent from every existing pack at base (`:629`), so `l.mla` is false for all of
them and slots never cross versions anyway. Dense `F8_E4M3` routing to `mat_f8` (`:3503`) only
takes packs that were refused before (no `kFmtF8` at `fba6d7e02`).

## 2b. The model entry (step 2b, `35cc69a3e`)

`--model ERNIE-5.5-Flash` in the model list and the Models page, quant picks by RAM/VRAM
(Maya-XS IQ1_S 65 GB, Maya-S IQ2_XXS 81 GB, Maya-M IQ3_S 127 GB, no fixed default; drafter
skipped - the preview drafts nothing), pack/config steps on `saguaro-ds4` with
`tools/ds4/pack_ernie55.py` over the GGUFs in place, `tools/ds4/download_ernie55.json` for the
pinning day, `LICENSE.ernie55` (Apache 2.0, per the HF card), the `docs/MODELS.md` row +
section and the changelog line. The config the setup writes (`saguaro.py`'s `write_config_ernie`)
says `--tp 1` and no `--threads` after the fix round (`dbc76a089`, `ed606680a`): one GPU a layer
is what the engine takes - `ernie_supported` now turns any other `--tp` down at the preflight
with a line (`484977789`) instead of refusing per layer after the weights load - and
`--prefill-chunk 2048` stays because the chunked path is real here (`layer_chunk_ernie`,
`ds4_model.cu:20172`, dispatched at :20206; `DS4_ERNIE_CHUNKS=0` asks for windows instead -
upstream's "not in this build yet" note on the gate, stale before the merge, was corrected too).

## 3. No "experimental" wording (step 3, `60b855b12`)

`DS4_ERNIE_RX` is an opt-in with its figures everywhere it appears (docs, SETTINGS row,
changelog, the setup's closing line): an RX 6700's 10 GB held 2977 experts (9.7 GB, 44% of the
profile's picks) and decode went 17.3-20.4 -> 20.4-21.5 tok/s beside an RTX 5070. The review's
two naming nits are fixed: the kept-conversations row names `SAGUARO_DS4_SLOT_KEEP` (on by
default; `6d2e5288a`) and the doc cites PR #1360, not upstream's own #1232 trailer (`9a2f20199`).
The AMD story is now one story (review 8, `a89d51493`): the engine compiles for HIP as
DeepSeek's row says - the ERNIE path itself has not run on an AMD GPU - and the measured AMD
role is the side card.

## 4. What 1M would take on the ernie path (noted, not implemented)

Our rule is 1M + elastic memory on every engine; the PR stops at 128K. Per MLA layer the engine
allocates, at load and outside any pool, `m_cache` = (max_context + 64) x (kv_lora 512 + rope 64)
and `m_ik` = (max_context + 64) x ix_hd 128 - FP16 rows per position (`ds4_model.cu:24442-24443`,
into `d.caches`): 1152 + 256 = 1408 bytes a token, x 6 MLA layers (7, 14, ..., 42) = **8448 B a
token - 8.9 GB for a 1M context on the card, before the V4.1-style caches** the 37 compressed
layers keep through the elastic pool as DeepSeek's do. So 1M on this path means what it means
on V4.1's: the latent and indexer-key rows must live where ckv/ik live when a context outgrows
the card - RAM-tier and pool-managed - or 1M goes with a smaller geometry.

The agreement the step-1 map called for holds as merged, and this is where it was checked: the
elastic pool (:1837-1851, take/give-back :10734-11118) reserves *per conversation* ckv/ik
reservations for the compressed caches and touches the ernie layers only through the shared
accessors (`kv_ckv`/`kv_csc`, :2525/:2528, with the PR's `ape` arg); the MLA-latent and
indexer-key caches are per-layer whole-context buffers (`dalloc` into `d.caches`, :24442-24443),
sized by `max_context` at load and never by the pool - and `slot_keep` carries them in the new
MLA section of the same slot trio (`mla_slot` :11837, sizes :11856, restore check :12127), so a
kept conversation resumes its MLA rows without re-reading. Nothing double-counts a position:
the pool's unit stays V4.1's ckv/ik, and the MLA rows are a separate, larger, fixed budget the
placement pass sees through `d.caches`.

## 5. Builds and tests (step 5)

- **CUDA sm_75: `saguaro-ds4` built.** `scratch/c-sm75-e1` (this step's dir, `CMAKE_CUDA_ARCHITECTURES=75`)
  configured and built the support libs at the merge; after the four compile fixes
  `ninja saguaro-ds4` compiled `ds4_model.cu` clean for `compute_75,sm_75` (no diagnostics) and
  linked `scratch/c-sm75-e1/saguaro-ds4` - the first time this branch's engine binary existed
  (the review found no `ds4_model.cu.o` in any build dir). Log: `scratch/fix/build.log`.
- **HIP syntax check: done as far as this fence goes.** `hipcc` is not installed here and ROCm
  is not part of this environment, so `tools/ds4/build_ernie_rx.sh` cannot run. What can run:
  `src/ds4/ds4_ernie_rx.cu` - the one HIP-only source, in no CMake target - parsed under the
  build script's own defines (`MAYA_USE_HIP`, `MAYA_DS4_IQ_ONLY`) through the real
  `include/maya/hip_compat` name layer, with a host-declarations stub for `hip/hip_runtime.h`
  (`scratch/hipstub`, script `scratch/fix/hip_syntax_check.sh`): clean, rc=0. hipcc's device
  pass (and the engine-wide HIP build with the new kernels) still wants a ROCm box - noted for
  the manager's card run.
- **Tests, one at a time** (fix round, after every commit): `serve.test_ernie55` **8 OK**;
  `serve.test_server` **213 OK**; `ds4_iq_host_test` **ALL OK (0 failed)**;
  `ds4_cpu_prepare_stub_test` **OK**. `ds4_gguf_test` needs a GPU (it compiles `ds4_gguf.cu` /
  `ds4_iq.cu`, `CMakeLists.txt:756-758`) and stays for the card run. No GPU, no servers, no
  downloads. `tools/saguaro/extract_qfn_engine.py` re-run: `serve/qfn_engine.py` byte-identical.
- **1M rule note:** `serve/test_ernie55.py` covers the renderer/parser only and no C++ test
  touches the ERNIE path (the PR adds none); `IqCpu::act` stays 0 in the host tests, so the
  SiTU branch is not reached there either. The card run is the first real exercise of the path.
