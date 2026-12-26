# Fix report - glimmer-setup-mac-142 (REVIEW-RESULT.md, FIX-FIRST)

Every FIX-FIRST finding fixed, and both nits (cheap). One commit per finding, named-path
adds only; nothing pushed. REVIEW-RESULT.md itself was left as given (uncommitted).

## Findings

1. **--update stamp rebuild built the wrong engine on a Mac** - FIXED (`d3c5833597`).
   `rebuild_engine_target`'s Metal branch now dispatches on the target: `saguaro-model`
   goes to    `compile_engine_metal_modelhost`, everything else keeps `compile_engine_metal`
   (saguaro.py:4167-4170), mirroring `refresh_engine`. New test
   `test_rebuild_engine_target_metal_model_host` covers both arms. The docs/METAL.md
   checklist item 5 now names both the source-hash refresh and the stamp-clean rebuild
   through the model host's own build step.
2. **Modelhost build did not clear the GLM cache flag** - FIXED (`6051b6ccde`).
   `compile_engine_metal_modelhost` now configures with `-DMAYA_ENABLE_METAL=OFF`
   (and `compile_engine_metal` symmetrically `-DMAYA_KERNELS_METAL=OFF`). The
   `build_step` Metal shortcut no longer returns on a `src`/`targets` match alone for
   `saguaro-model`: new `cached_cache_value` helper requires the shared build-metal
   cache to be `MAYA_KERNELS_METAL=ON` and not `MAYA_ENABLE_METAL=ON`. The build-line
   test now asserts `MAYA_ENABLE_METAL=OFF` is present, and
   `test_build_step_metal_model_host_reconfigures_after_a_glm_build` covers both
   cache states.
3. **Failing test + stale `check_pc` refusal** - FIXED (`7598a95cb1`).
   `tools/test_setup_amd.py:121` now asserts the five-engine `NO_ENGINE` line.
   `check_pc`'s Metal refusal prints `family_unavailable(family, "metal")` (the
   `NO_ENGINE` line, now including Muse Glimmer) instead of its own four-engine
   list.
4. **Metal context cap and parallel 1 bypassable** - FIXED (`92e05e2916`).
   `choose_context` gained opt-in `cap_to_contexts`: an explicit `--context` not in
   the offered list takes the largest offered not above it (warning first), instead
   of being returned verbatim; only the Glimmer Metal paths pass it, so other
   families' explicit contexts are untouched. On a Mac `set_up_glimmer` ignores
   `prev`'s and `--parallel`'s values (warned if not 1) and `gl_reask` returns
   `METAL_DEFAULT_PARALLEL`. Tests: `--context 1048576` on 32 GB -> 262144,
   `--context 131072` + `prev parallel 4` on 16 GB -> 32768 / 1, `--parallel 4` -> 1.
5. **Metal fit gated only the context, not the pack; `menu_budget_bytes` double-counted**
   - FIXED (`e02f8366dc`). `families/glimmer.py`'s `metal_need_gib` / `metal_fit` /
   `metal_contexts` / `metal_context` take `pack=`: weights and drafter terms scale
   by the pack's catalog sizes against INT4 Q4_K (defaults unchanged). `set_up_glimmer`
   and `gl_reask` pass the chosen pack, so Q8_0 warns on a 32 GB Mac at every
   context. `menu_budget_bytes` on Metal returns the GPU working set only (unified
   memory: `vram_gb` is a share of RAM, not in addition to it), and the pack
   warning names "Metal's working set" there. Tests: pack-gated fit in
   `test_setup_glimmer`, Metal budget + warning in `test_setup_menus`.
6. **Real config path unexercised on Metal** - FIXED (`9f57f7e72d`).
   New `test_write_config_on_metal_omits_the_mmproj_without_a_reader` calls the real
   `write_config_glimmer` (Metal, default pack with mmproj, `vision_exe=None`) and
   asserts `backend: metal`, `parallel: 1`, and neither `mmproj` nor `vision_exe`
   in the written config.
7. **README M2 Max cell ticked before the manager's run** - FIXED (`9497c86124`).
   The cell is empty again (the table's footnote: empty means not verified yet).
   The plan's measured figures stay in docs/SPEEDS.md and docs/METAL.md, where the
   measurement provenance is stated.

## Tests run (one at a time, CPU only)

`tools.test_setup_glimmer` 45 OK, `tools.test_setup_menus` 18 OK,
`tools.test_family_descriptors` 20 OK, `tools.test_models_doc` 6 OK,
`tools.test_build_py` 19 OK, `tools.test_setup_qwen4` 131 OK,
`tools.test_setup_ik2` 76 OK, `tools.test_setup_nemochonk` 32 OK,
`tools.test_setup_amd` 39 OK (was 1 failure on HEAD), `tools.test_maya_metal` 28 OK,
`tools.test_build_stamp` 41 OK.

HIP / CUDA: not applicable - no `.cu`, `.cpp`, `.h` or CMake file changed in these
fixes (verified from `git diff a52814f43f..HEAD --stat`); no HIP `-fsyntax-only`
check and no CUDA target build, not deferred. No GPU work was run: no CUDA/HIP test
binary, no engine, no `nvidia-smi` load.

## Left to the manager (Mac run, docs/METAL.md checklist)

Setup on a Mac (`--setup --backend metal --model glimmer`, 16/32/64 GB), start,
one answer, a picture request's refusal, an update's rebuild - including the
real `MAYA_KERNELS_METAL` configure + `saguaro-model` build on macOS and the
stamp-clean `--update` rebuild of `saguaro-model` after a source change.
