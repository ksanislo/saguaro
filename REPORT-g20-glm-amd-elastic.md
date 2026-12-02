# G20 - GLM-5.3: elastic state and K/V on AMD (Saguaro 1.2.7) - report

Plan: `PLAN-g20-glm-amd-elastic.md`. Coder run, unattended, this worktree only. No GPU touched:
no CUDA/HIP binaries run, no engine, no nvidia-smi load. Everything built here was CPU-only; the
HIP compile itself is a manager build item (this box has no CUDA/HIP toolchain - the same
situation the L4 report names). No serve/ file changed, so `serve/qfn_engine.py` stays untouched
and no `tools/saguaro/extract_qfn_engine.py` run is owed.

## What changed

**Step 0 (9bf9e4db1)** - `ref/REPORT-a2-parity-127.md` copied in. The plan's source path
`/data/llm/saguaro-q1-a2-parity-127/` is off-limits from this worktree (the run's own rule: no
other /data/llm folders), so it was re-extracted from this repo's git history at `ea56ad97d` -
the same trick the a2 commit itself describes and p2/L8/M1 step-0 commits used. Added with `-f`
past the shared `ref/` exclude, the house way. Its section 6 GLM row (M item: elastic state
CUDA-only at `glm_model.cu:1838`, AMD configs write `SAGUARO_GLM_ELASTIC=0`; files:
`src/core/glm_model.cu`, `src/core/glm_multi.cu`, `saguaro.py` config writers) is the starting map.

**Step 1 (e9371337b)** - `src/core/glm_memory.hpp`: `glmfast::glm_hip_alloc_step(min_gran)` -
the grow's HIP allocation step (>= 2 MiB, a whole number of the driver's minimum granule),
copied as pure arithmetic from hy4's `el::hip_alloc_step` (1.2.6's G15 card fix), in the header
that `tests/glm_memory_test.cpp` drives without a card. New `check_hip_alloc_step` row there.

**Step 2 (2de558c44)** - the engine port, `src/core/glm_multi.cu` + gates:

- `Elastic` and `ElPool` (and `el_create` / `seq_activate` / `seq_grow` / `seq_can_grow` /
  `seq_reserve_all` / `seq_release` / `seq_backed` / `el_destroy` / `pool_give` / `pool_take_back`
  / `el_live` / `el_pool_*` / `el_held`) are now shared bodies over five per-platform primitives:
  `vmm_granule`, `vmm_reserve`, `vmm_back`, `vmm_unback`, `vmm_addr_free`. The gate is
  `GLM_VMM_HERE` = CUDA or HIP-with-VMM; a HIP build *without* the API keeps the 1.2.5 stubs and
  the static carve exactly.
- The CUDA primitives hold the old calls verbatim (runtime-taken `cuMem*`, per-granule creates in
  the pools/grows, span grants, one `cuMemUnmap` per give-back, no zeroing of grow spans) - the
  NVIDIA path's behaviour is unchanged.
- The HIP branch keeps the shapes the plan names, i.e. what the RX 9070 XT accepted for Hy4 in
  1.2.6 (its G15/G16 fixes) and the ik2/QFN card rows proved:
  * granule steps floored at 2 MiB (`vmm_granule`: the minimum is the support test, a
    power-of-two recommended above it wins, every answer floored at `glm_hip_alloc_step`);
  * the reservation taken at **alignment 0** (ik2's card row: a recommended-aligned reservation
    lands its offset-0 step and nothing past it);
  * **one hipMemCreate / hipMemMap per granule** mapped at its own offset, then ONE
    `hipMemSetAccess` over the freshly mapped run (ik2's `map_units`) - including the fixed part,
    so every allocation is one granule and the give-back's one-unmap-per-allocation walk matches
    the allocation units exactly (ik2 batch 6: a span across mappings is refused whole);
  * the grant form: **from the reservation's base over its whole backed prefix** where the grow
    extends that prefix (the fixed part at offset 0, `grow[0]` which abuts it, and expert-pool
    layer 0), and that grow's own **span** for regions behind gaps - a prefix grant may not name
    unmapped VA, and GLM's state reservation is multi-region, unlike hy4's single contiguous
    rows. hy4's form-learning retry (try the other form once, remember per process, say once) is
    kept. Handles are held until the give-back - QFN's proven pairing for run/span grants on this
    card (hy4's refused 12-02 abutting grant abutted a mapping whose handle was already released);
  * fresh granules zeroed (blocking `hipMemset` on the reservation's own GPU, hy4's rule: what a
    fresh page holds is nobody's promise) before any kernel names them;
  * every refusal names the HIP call and `hipGetErrorString` answer (`hip_why`, hy4's format) in
    the err that rides the engine's "could not reserve / could not back / is used up" lines, and
    a failed `el_create` prints the whole why before falling back to the static carve.
- `CMakeLists.txt`: new configure check on `maya_engine` (the target that compiles the GLM engine
  sources), same probe body as saguaro-hy4's, defining `SAGUARO_GLM_HIP_VMM=1`; the
  `Saguaro: saguaro-glm grows its state on HIP virtual memory` / `... keeps its state one carve`
  status lines.
- Gates flipped where the API is in the build: `glm_plan`'s `el_plan` prices the elastic split on
  HIP too (the 1M-carve pricing that contradicted the house rule goes away), and `load_pack`
  reads the default-ON `SAGUARO_GLM_ELASTIC` words there (explicit-ON reading stays for a ROCm
  build without the API). `include/maya/core/glm_model.hpp` and the `seq_release` comment now
  tell the truth.

**Step 3 (d08d62d47)** - the setup: `saguaro.py write_config`'s `hip_env` no longer writes
`SAGUARO_GLM_ELASTIC=0` (a comment names why not, and that `=0` still asks for the static
carve); `tools/test_maya_hip.py`'s r9700 defaults row drops the key and adds an explicit
`assertNotIn` pin; `docs/SETTINGS.md`'s `SAGUARO_GLM_ELASTIC` line states the HIP shape and the
no-API fallback; the CHANGELOG 1.2.7 draft gains the entry with the card runs named as owed.

**Nit (d1d627d39)** - `(void) dev` on both `vmm_reserve` versions (the device is taken at
create), for -Wextra cleanliness.

## Files

`ref/REPORT-a2-parity-127.md` (new, force-added) · `src/core/glm_memory.hpp` ·
`tests/glm_memory_test.cpp` · `src/core/glm_multi.cu` (the port) · `src/core/glm_model.cu`
(the two gates + comments) · `include/maya/core/glm_model.hpp` (comment) · `CMakeLists.txt`
(the probe) · `saguaro.py` (hip_env) · `tools/test_maya_hip.py` (the env pins) ·
`docs/SETTINGS.md` (one line) · `CHANGELOG.md` (1.2.7 draft entry).

## Tests run (one at a time, CPU only)

- `tests/glm_memory_test.cpp` on the tests.yml g++ line
  (`c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -Iinclude`): passed, twice (the new
  `check_hip_alloc_step` row included).
- `tools/test_maya_hip.py`: 64 tests OK.
- `tools/test_settings_doc.py`: 5 OK (the edited SETTINGS.md line).
- `tools/test_docs_new_engines.py`: 7 OK (the CHANGELOG edit).
- `tools/check_hip_compat.py`: green ("every CUDA name ... has a mapping, no void* arithmetic").
- full `python -m unittest discover -s tools -p "test_*.py"`: 1652 tests OK (skipped=84) -
  the whole tools suite, not just the parts touched.
- `tools/test_models_doc.py` 6 OK, `tools/test_readme_models.py` 1 OK, `tools/test_api_doc.py`
  4 OK, `tools/check_pre75.py` clean (152 files, all guarded) - the CI steps around the ones I
  touched, re-checked after the edits.
- `python -m py_compile saguaro.py tools/test_maya_hip.py`: clean.
- serve suite: nothing in `serve/` changed, so none of its modules were touched by this plan and
  none were run (the tools discover above and CI cover the shared helpers).

## GPU work left to the manager (nothing below ran here)

1. The HIP build itself: the configure line should print `Saguaro: saguaro-glm grows its state on
   HIP virtual memory` on the RX 9070 XT's ROCm 7.1; the engine compiles with
   `SAGUARO_GLM_HIP_VMM=1` (this box has no ROCm - the HIP compile of the ported file is unverified
   beyond source-level review and the hip_compat scan).
2. On an RX 9070 XT with a fresh AMD config (no `SAGUARO_GLM_ELASTIC` line now): the load prints
   `glm elastic: CUDA0 the state reserves <ctx> tokens ...` instead of the old
   `not on HIP ... - static state`; VRAM at the load no longer carves the context whole (compare
   the VRAM line's kv field / `mem_vs_ctx.py` rows at 32K vs 1M).
3. A long read crossing steps (2K -> 40K at a 32K ctx, and if the card affords it, a deep ctx):
   no refused-grow lines, no `took the ... grant` line (if the grant-form line appears, the card
   learned the other form - worth a log line in the card row); free VRAM follows the conversation
   and comes back when it ends or is parked (`seq_release`'s per-granule unmap - verify VRAM
   actually returns, ik2's merge-review rule).
4. The elastic expert pool on AMD: the `layer N gives K expert slots ... to the contexts` and
   take-back lines under pressure, and `SAGUARO_GLM_ELASTIC_POOL=0` / `SAGUARO_GLM_ELASTIC=0`
   fallbacks.
5. Multi-conversation `SAGUARO_GLM_SEQS>1`: `seq_activate`'s prefix-grant fixed-part backs per
   conversation (the budget words).
6. The NVIDIA side recompiled (behaviour unchanged by construction, but the bodies were reshaped):
   GLM's GPU self-tests on a T4 and, if cheap, the 1.2.5 "20K read at 1M" style row.
7. An ERNIE/none check: nothing else reads `SAGUARO_GLM_HIP_VMM`; hy4/ik2/qfn unchanged.

## Open questions

1. **GLM's span-grant legs are new to this card in this combination.** The prefix-from-base form
   the plan cites covers GLM's fixed part, grow[0] and pool layer 0 only - GLM's state
   reservation is multi-region, so the later regions' grows take the ik2/QFN span/run form (with
   handles held, the pairing QFN proved). Both forms are individually card-proven; the
   multi-region-with-gaps shape has not run on the 9070 XT. If the card refuses a span grant,
   the err now names the call and code and (per hy4) the retry tries the prefix form once.
2. **Zeroing is HIP-only.** The HIP branch memsets each fresh grow span (hy4's rule); the CUDA
   branch does not (its behaviour since 1.2.5 kept byte-for-byte). If the RDNA 4 driver ever
   handed dirty fresh pages, CUDA would already have shown it; the HIP memset is the belt.
3. **The fixed part is split into granule-sized allocations on HIP** (one on CUDA) - needed so
   the give-back matches allocation units; slightly more driver calls at the load (once per
   context, MBs / 2 MiB each). el_backed_ accounting is granule-based either way.
4. **The a2 M-item's "granule-pinned cache"** (the host latent arena) was already open on HIP
   since P125w (the registered-host-pointer probe); the CUDA-only half of that row was the VRAM
   elastic machinery, now ported. No P125g change was needed and none was made.
5. The Hy4 row in `docs/AMD_SAGUARO.md` still says "K/V reserved whole at the load" - pre-1.2.6
   drift the L7 report already left for the manager; not in this plan's file list, left alone.
6. The AMD context menu already reached 1048576 with the elastic comment (saguaro.py:135-138) -
   with `el_plan` pricing the elastic split on HIP now, the first card run should watch that the
   fit's expert placement at a 1M menu pick on a 16 GB card behaves as it does on NVIDIA.
