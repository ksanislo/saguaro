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
| `MAYA_DS4_SLOT_KEEP` | `SAGUARO_DS4_SLOT_KEEP` (src/ds4/ds4_main.cpp:883, serve/frontend.py:282) |
| `MAYA_DS4_RECENT_FIT`, `MAYA_DS4_PIN_BY_NEED`, `MAYA_DS4_PIN_GB` (SETTINGS rows around the new ones) | `SAGUARO_DS4_*` (docs/SETTINGS.md:914-915) |
| `DS4_ERNIE_CHUNKS` / `DS4_ERNIE_HEAD_Q8` / `DS4_ERNIE_SYNC` / `DS4_ERNIE_RX` / `DS4_ERNIE_RX_DEVICE` / `DS4_ERNIE_RX_MIB` | stay `DS4_*` (the engine's own env family, as every other `DS4_*`) |
| `libmaya_ds4_ernie_rx.so` | keeps the `libmaya_` name (the internal maya family is kept as ours; it is a dlopen'd path, not a setting) |
| upstream `serve/server.py` (the model's own server) | our one shared `serve/server.py` - the PR's three hunks land in `Service`'s template wiring (stop-id set at serve/server.py:3598-3603, `think_end_id` at :3617-3627, `new_parser` kwargs at :6681-6702) |
| "not in the setup yet, by hand" | step 2 gives it the setup entry, so "by hand, for now" wording goes |

### Where our 1.2.5 DS4 work touches the same code

- **Elastic K/V** (on by default; `4d1fba6c1`): `src/ds4/ds4_model.cu:1733-1769` (the
  conversation-cache pool `el`/`el_open`), `:4808-4811`, `:5148-5158`, `:10466-10850` (the
  take / give-back between turns), `src/ds4/ds4_elastic.hpp`. It reserves *every conversation's
  compressed KV and index keys* (`ckv`/`ik`) as growable reservations - the same per-position
  caches the PR's ERNIE path writes: the 6 MLA layers' latent rows (kv_lora 512 + rope 64, FP16)
  and the indexer's keys (64x128, FP16) at 43 layers. Both the elastic pool's per-position sizing
  and the PR's new `mla_slot()` save/restore must agree on the ernie geometry - the semantic
  check site while resolving the `ds4_model.cu` conflicts.
- **Slot keep / park** (`g8 ds4 slot keep`, merged): the serve loop's set-aside and take-back at
  `src/ds4/ds4_main.cpp:993-1143` (`slot_ram_bytes` :993, `slot_put` :1091, `slot_take` :1152,
  budget line :1140), engine side `src/ds4/ds4_model.cu`: `slot_bytes` :11569, `slot_save`
  :11578, `slot_load` :11697, `slot_identity` :11949. The PR's `MAYA_DS4_SLOT_KEEP` change is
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
  nothing in the PR's three hunks (:3147/:3168/:5124 upstream = our :3598/:3617/:6681) is near
  the s5 regions; our conflict there is pure line drift from 6.9k diverged lines.
- **s9 per-API-key priority** (merged): `serve/server.py:381-433` (`priority_level` &c),
  `:1164-1177` (`priority_setting`, `request_priority`). Same story: the PR's hunks are all in
  the template wiring, far from the queue code; contextual conflict only.
- **u84a/u84c intakes**: the ds4 GEMV speed PRs sit in `ds4_iq.cu` (1075 diverged lines) where
  the PR's `kActSitu` two-pass (`SetArgs::tu`/`graw`) lands; resolve by keeping both sides.

(Step 2+ sections - the merge resolution, the model entry, the docs/licence, the builds and
tests - are appended below as they land.)
