# REPORT - Muse Glimmer's setup on a Mac (PLAN-glimmer-setup-mac-142)

Role: coder. Base: `saguaro/q1-glimmer-setup-mac-142` (HEAD `d4bdf7d066`). CPU only: no card run, no engine
start, no `nvidia-smi`/`rocm-smi` load; the Mac card checks below are the manager's.

## What changed, per step

1. **The Mac is offered** (commit `a6a7dae8e8`).
   - `families/glimmer.py`: `BACKENDS` gains `metal`; new Metal fit - `metal_need_gib` / `metal_fit` /
     `metal_contexts` / `metal_context`, the measured figures (17.4 of 17.8 GB at 256K on an M2 Max 32 GB; the
     resident 16.33 GB + K/V 4.06 GB/M + a ring per conversation), contexts capped at the measured 262144,
     `METAL_DEFAULT_PARALLEL = 1`.
   - `saguaro.py`: `compile_engine_metal_modelhost` - the root CMake with `-DMAYA_KERNELS_METAL=ON
     -DMETAL_CPP_DIR=<metal-cpp>` (metal-cpp via the existing `metal_cpp_step`), target `saguaro-model` in
     `build-metal`, its own stamp; routed through `build_step` and `refresh_engine` (an update recompiles the
     model host, not `maya-metal`); `set_up_glimmer`'s Metal branch (the contexts that fit, parallel 1, no
     picture reader - `compile_vision_glimmer` returns False on metal and the step says "pictures: not on the Mac
     yet"; the config carries `"backend": "metal"`); `NO_ENGINE["metal"]`'s line now names Muse Glimmer.
   - Qwen4 stays the Mac's default (`family_fit` untouched); NemoChonk and the other no-Mac models keep their
     refusal and reason (step 3 - nothing else changed).
2. **The menu line** (same commit): `tools/glimmer/setup.py`'s `about()` - the Mac's figures in one short
   factual sentence (17.4 of 17.8 GB, 28.4 / 54.3 tokens/s, 108 reading); `set_up_glimmer` says it again at the
   choices. A Mac with less GPU memory than the need gets a warning and a question, never a refusal.
3. **Other models' refusals**: unchanged (verified: they stay in `NO_ENGINE["metal"]` with the same reason).
4. **The texts** (commit `01247b2917`): `docs/METAL.md` (offer list + a Muse Glimmer Mac paragraph),
   `docs/SETUP.md`, `docs/MODELS.md` (intro, table cell, section), `docs/models/glimmer.md`, `docs/SPEEDS.md`
   (the M2 Max figures), `README.md`. The plan's named README line ("On the Mac, the setup menu does not offer
   Muse Glimmer yet.") is not on this HEAD - it is on `saguaro/next` (`71161b776b`); this HEAD's README instead
   gets the M2 Max cell ticked and the intro corrected.
5. **Tests** (commits `a6a7dae8e8`, `01247b2917`): `tools/test_setup_glimmer.py` gains `TestMacFit` and
   `TestMacSetup` (the measured need; contexts on 16 / 32 / 64 GB; `set_up_glimmer` end-to-end with the build,
   reader, model and config mocked - the config that comes out: `backend metal`, parallel 1, the fitting context,
   no vision exe; an update of it; the model host's build line; `refresh_engine`'s rebuild), plus the catalog
   module's Mac figures. `tools/test_family_descriptors.py` and `tools/test_models_doc.py` updated for the five
   Mac families.
6. **The checklist** (commit `046ef8b95c`): `docs/METAL.md`, "Muse Glimmer on a Mac: the checklist" - setup,
   start, one answer, a picture request's refusal, an update.

## Tests run (one at a time, venv python, all OK)

`tools.test_setup_glimmer` 40, `tools.test_setup_menus` 17, `tools.test_family_descriptors` 20,
`tools.test_models_doc` 6, `tools.test_build_py` 19, `tools.test_setup_qwen4` 131, `tools.test_setup_ik2` OK,
`tools.test_setup_nemochonk` OK.

## No HIP / CUDA part

No `.cu`, `.cpp`, HIP or CMake source changed (only Python, tests and markdown), so there is no HIP
`-fsyntax-only` part and no CUDA target to build - stated, not deferred.

## Left for the manager (needs a Mac or a card)

- The Mac card run per the checklist: setup, start, one answer (the measured 28.4 / 54.3 / 108 tokens/s,
  17.4 of 17.8 GB), the picture request's refusal, and an update's rebuild.
- The real `MAYA_KERNELS_METAL` configure + `saguaro-model` build on macOS (metal-cpp download, Xcode tools) -
  the CMake wiring (`cmake/metal_kernels.cmake`, `models/glimmer/CMakeLists.txt`, `CMakeLists.txt:3742-3745`)
  is already in the tree and was read, not compiled here (Linux, no Apple GPU).
- The measured 17.8 GB figure: the plan's number, taken as the working set the M2 Max run was at; the fit code
  derives the need from the catalog's section-3 figures (17.5 GB at 256K, the measured 17.4).
- Whether the `M2 Max` cell of the README's "Tested on" table should wait for the manager's run (this report
  ticks it per the plan's step 4, the model being measured on that machine).

## Rules

Worktree-contained; relative paths only; `scratch/` unused (no temp output needed); no `cd`, no `git stash`,
no `pkill -f`; no sub-agents; tests one at a time, the plan's own; named-path `git add`, no `git add -A`; no
`Co-Authored-By` / `Claude-Session` / `Assisted-by` lines; nothing pushed.
