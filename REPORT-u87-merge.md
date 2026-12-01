# U87 - upstream Project Maya v1.1.87 taken in

Coder role, 2026-12-01. Branch `saguaro/q1-u87-merge`, base `dev` at `6441c0771` (u85). Upstream tag
`v1.1.87` = `840462141`: 16 commits, 22 files, +650/-77, mostly `src/ik2` and `serve/`. No GPU was
touched here: everything below is a compile, a CPU-only test, or a read. The card list is at the end.

## The commits

| commit | what |
| --- | --- |
| `d04c7c13e` | the merge of `840462141` - 13 files conflicted, all resolved, upstream's history kept |
| `8513557e4` | `serve/test_new_engines_ui.py`: the INFO literal it pins gained the merge's `lane=` field |
| `fc3f79197` | `src/ik2/ik2_vmm.hpp`: the no-VMM HIP `Range` had no `resv.base` - found by the sm_75 build |
| `10caf7d6e` | CHANGELOG: the 1.2.5 draft's v1.1.87 lines and the intake section |
| `99b3a16d9` | CHANGELOG: that section also records the `ik2_vmm.hpp` break |

What came in, upstream's six groups: the update check no longer re-offering an installed release
(#1411), Inkling 2's short prompts on the multi-GPU split, its Monitor figures on the split, a Q8_0
drafter staying 8-bit on Volta, `--drafting auto` keyed per engine build, the quoted `</think>` in GLM
reasoning (#1407), the gcc-13 `std::length_error` at load (#1416), the ROCm device-allowlist doc
(#1408) and a DeepSeek arena-THP doc row (#1391).

## Every conflict, and how it went

- **`VERSION`** - ours: `1.2.5-dev`. Upstream's line is a Maya release number and does not apply.
- **`CHANGELOG.md`** - ours at the merge; our upstream history stops at v1.1.50, so upstream's
  `## v1.1.87` section is not imported. Our own lines are `10caf7d6e`.
- **`CMakeLists.txt`** - ours, plus upstream's five lines that hang `maya_build_id` on the Inkling
  target - addressed to our target's name, `saguaro-ik2`, which is what makes
  `ik2_draft_key.hpp`'s per-build key work here.
- **`docs/INKLING2.md`** - upstream's wording for the drafting key and the tool-result paragraph,
  with our launcher name kept (`saguaro.py --speed-calibration`).
- **`docs/SETTINGS.md`** - ours (the `SAGUARO_*` header) plus upstream's pointer to
  `docs/ROCM-DEVICE-ALLOWLIST.md`, which came in as a new file with its unit name (`saguaro-rocm`) and its
  three "Maya" mentions renamed. The `MAYA_DS4_ARENA_THP` row (#1391) is **not taken**: this engine asks the arena
  for huge pages through `DS4_COPY_THP` already, so the row would document a switch that does nothing
  here.
- **`serve/frontend.py`** - ours for the five adapter signatures (our `*_to_messages` have no
  `glm_dsa` parameter and this tree has no such template flag), upstream's `quoted_think_end`
  machinery in full: the `OutputParser` parameter, the `_reasoning` tail that keeps the two
  characters before the tag, and the final pass that hands a quoted tag back as reasoning.
- **`serve/server.py`** - ours at the five adapter call sites, plus
  `quoted_think_end=getattr(self.template, "glm_effort", False)` and upstream's INFO fix (a word
  after `INFO` that carries no `=` is not an engine fact).
- **`serve/test_glm_dsa_api.py`** - stays deleted by path (the glm-dsa serve path has been off since
  U84a), so its `lane=` note went with it.
- **`serve/test_inkling2_frontend.py`** - **ours**: upstream's 147 new lines are a second copy of the
  `ToolRoundTrip` / `ToolRoundTripHttp` classes the PR intake already landed here, differing in one
  case only - a `glm_dsa=True` our adapters do not accept. Keeping both would have failed at import.
- **`serve/test_server.py`** - ours plus upstream's `GlmQuotedReasoning`, kept: it drives our parser
  over the real HTTP path with a fake GLM engine, and it is the test for the #1407 half.
- **`serve/test_update.py`** - both sides: our 404 / rate-limit / label-by-commit tests, and
  upstream's "the `VERSION` file names the newest CHANGELOG entry" test, re-aimed at our convention -
  it reads `### Saguaro X.Y.Z` and strips our `-dev` suffix.
- **`serve/web/monitor.js`** - ours for the totals strip (fixed-width items rather than upstream's
  one sentence), with upstream's meaning kept as the two speeds' tooltips; upstream's other two
  changes went in whole: the Decode figure's ms from the engine's own STAT line while several chats
  answer, and the Inkling "no CPU lane in this mode" note (on our tile's tooltip).
- **`src/ik2/ik2_main.cu`** - both. Upstream: `VramParts` and `free_on()`, the `kv_vram()`
  accounting, the verify-window figure, `off_now()` folding the peers' and the part mode's own RAM
  fetches into GPU 0's counters, a STAT line every 32 tokens with drafting on too, `lane=` in INFO,
  and the drafting key through the new `ik2_draft_key.hpp`. Ours: no `starts=` / `think=` in INFO,
  `g_kv_q4` in the `kv=` figure, the `--tp` member choice (`g_tpn`) inside `kv_vram()`,
  `load_mem("plan")`, the elastic K/V `KVVRAM` line. Two of upstream's new figures name
  `g_draft_head16`, a copy this engine does not make - its drafter folds the model's own FP16 head,
  which the weights line already counts - so those two terms were dropped rather than subtracting a
  copy that is not there.
- **`tests/ik2_tier_test.cpp`** - upstream's new `ik2::dkey` block, ours' `SAGUARO_IK2_TIER_ORDER`
  comment.

## What was run here, and with what

Build: CUDA sm_75, nvcc 13.1, new folder `scratch/u87-sm75-cuda`, `-DSAGUARO_QFN=OFF`. Built with no
errors: `saguaro-ik2`, `saguaro-ds4`, `ik2_kernels_test`, `ik2_cpu_test`, `ik2_tier_test`,
`ds4_packinfo_test`, `ds4_cpu_prepare_rows_test`, `ds4_cpu_prepare_stub_test`, `ds4_iq_host_test` -
the known warnings only (`ik2_kernels` 177-D and friends). The first build failed on
`src/ik2/ik2_vmm.hpp`'s missing `resv.base`: not upstream's doing - `kv_take` has read that field
since the batch-6 give-way and no build we run reaches that branch - fixed in `fc3f79197`.

| check | result |
| --- | --- |
| `serve.test_server` | **OK, 214** |
| `serve.test_update` | **OK, 17** |
| `serve.test_inkling2_frontend` | **OK, 45** (1 skip, ours and pre-existing: upstream's `checked_config_effort` (#807) is not in our server) |
| `serve.test_new_engines_ui` (ran because the INFO literal changed) | **OK, 39** |
| `serve.test_dashboard` (ran because `monitor.js` changed) | **OK, 101** |
| `ik2_tier_test` on this host, no GPU - the test for the new per-build drafting key | **ok** |
| `tools/saguaro/rename_upstream.py --check` | **OK** (the 17 kept-aside exceptions aside) |
| `tools/check_hip_compat.py` | **OK** |
| `tools/hip_syntax_check.py`, gfx1201, the `rocm-7.1-syntax` toolchain | **81 of 86 compiles clean**; `src/ik2`'s three sources - the ones this intake touches - all clean |

One module per run; logs under `scratch/u87-*.log`. Nothing under `tools/` changed, so no tools test
module was named.

The five HIP compiles that fail are files this tree does not build, and they fail the same way at
`6441c0771`: `src/ling`'s three include `hy4_kernels.cuh` and need a `-Isrc/hy4` that no target here
passes (`src/ling` has no target), and `glmd_batch.cu` / `glmd_dec.cu` include glm-dsa headers that
M1 dropped - both verified absent at the base commit.

`src/ds4/ds4_lane_parity.cpp`, the #1416 fix's file, is reached only through `src/ling`, so it was
checked on its own: `g++ -fsyntax-only` both with and without `-DMAYA_LING_SWIGLU`, clean either
way. Upstream's own grep claim was checked too - no other range-for over a ternary
`std::initializer_list` anywhere in `src/`, `include/`, `tests/` or `engines/`; the
`cond ? std::vector{..} : std::vector{..}` form that appears in tests is not the bug, since that
temporary lives for the whole loop.

## Left for the manager (GPU)

1. **`ik2_kernels_test`** - upstream extended it and nothing here has run the new cases: `q8_tile` at
   5 **and 11** tokens, and "a window's tokens = a token a launch, to the bit". It also drops its old
   `arch_class() >= 75` gate, so it now exercises the **new Volta kernel** (`mma.m8n8k4`), which is
   the whole point of the drafter change. Run it on the T4s (sm_75) and, if a V100 is free, on sm_70.
2. **`ik2_off_test`** and **`ik2_mail_test`** - built here, unchanged code, but `off_now()` moves a
   peer's picks from *held* to *fetched*, so the offload tier's counters deserve a look on a two-card
   run.
3. **Inkling 2 on the split with short prompts** (`--gpus 3` and up): a 9-64 token prompt now takes
   the prefix-pass expert split. Same greedy tokens as before is the check, plus a before/after
   prompt figure - this is the change aimed at prompt latency (upstream: about 1.7 s of a 21-token
   prompt on three V100s).
4. **The same rig with `SAGUARO_IK2_PFX_SHORT=0`** - the old single-link path, to confirm the escape
   hatch works and that the difference is speed and not answers.
5. **The Monitor on the split**: VRAM hit and *From RAM* should no longer read 100% / 0, GPU 0's
   memory line should list its parts (`kv_ram`, `act`, `prompt`, `drafter`, `window`) with the
   drafter named, and an answer that drafts little should keep the tiers fresh instead of ageing a
   minute. The decode figure should not print a wild rate right after a drafting window.
6. **A Q8_0 drafter on Volta**: less VRAM and more experts resident, the same answers; and
   `--drafting auto` should measure once on the new build, then find its own line again (the key is
   per build now - the old build's line stays in the file).
7. **GLM whose tokenizer has no end-of-thinking token**: an answer that quotes `</think>` keeps the
   quote in its reasoning. `GlmQuotedReasoning` covers the parser over a fake engine; the live pack is
   the card test.
8. **DeepSeek loaded from a gcc-13-built binary**: `pick_form` used to throw `std::length_error` at
   load (#1416). A plain load with the CPU lane on is the check.

## Open questions

1. **`serve/test_inkling2_frontend.py` has now been resolved "ours" twice.** The next intake should
   take the *union* of the two classes, not one side: what differs is one `glm_dsa` case, and if the
   glm-dsa path is ever wired here, that case is worth having.
2. **What should gate the #1407 fix?** It is wired to our `glm_effort` template flag, because that is
   upstream's condition. What the fix actually needs is "this engine ends its thinking as text", i.e.
   `think_end_id is None`: a GLM pack with a template that is not `glm_effort` and a tokenizer with
   no think-end token would not get it. Say the word and the gate becomes that test.
3. **Our INFO line still ends `path=`** - now `path= lane=` - with upstream's `starts=1 think=1`
   dropped, because our serve reads neither (the U85 finding, still open). If `starts=` is ever
   implemented here, that decision has to be revisited and the literal in
   `serve/test_new_engines_ui.py` with it.
4. **The arena-THP doc row (#1391) was skipped rather than renamed.** If our users on a host whose
   THP defrag is `defer` or `never` want what upstream measured (faster prompts, the same decode, on
   one RX 7900 XTX with 128 GB), the honest path is a switch beside `DS4_COPY_THP` - upstream's is
   opt-in - not a row describing a switch this engine has not got.
5. **`docs/ROCM-DEVICE-ALLOWLIST.md` came in as upstream wrote it**, with only the unit name
   (`saguaro-rocm`) and the three "Maya" mentions renamed. Its example is a
   `systemd-run --unit=saguaro-rocm ... -- /absolute/path/to/foreground-launcher`: worth one glance
   from whoever runs the ROCm box that it matches how we launch there - we have no systemd unit in
   the tree to check it against.
6. **Two upstream figures were dropped, not ported** (the drafter's head copy in the window and
   drafter figures). If a future change makes `saguaro-ik2` hold a second head copy, those two
   subtractions should come back; the load's `window=` figure is currently a hair high for exactly
   that reason.
