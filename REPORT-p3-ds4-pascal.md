# P3 - DeepSeek-V4.1 / ERNIE on Pascal 6.1 (Tesla P40), second class (Saguaro 1.2.8)

The a2 audit's section-1 gap "sm_61/Pascal not offered" (`DS4_MIN_CC`/`DS4_GGUF_MIN_CC` 70 at saguaro.py:583/639)
is closed: saguaro-ds4 is a Pascal-tier engine, the setup takes a compute-capability 6.1 card for DeepSeek and
ERNIE, and `tools/check_pre75.py` keeps it that way. 6.0 stays refused (no DP4A). No GPU was touched here; nothing
outside the worktree was read or written.

## What moved, step by step

**Step 0** (`3fd32baf4`): `ref/REPORT-a2-parity-127.md` copied in - re-extracted from this repo's git history at
ea56ad97d (the plan's source path `/data/llm/saguaro-q1-a2-parity-127/` is off-limits from this worktree), added
with `-f` past the shared `ref/` exclude.

**Step 1 - the audit** (`scratch/p3_audit_pre75.py`, added with `-f`): check_pre75's own machinery over the
`maya-ds4` CMake target's closure - its .cu sources, the libraries its link line pulls in (maya_kernels,
maya_kernels_cpu, maya_spec) and the `#include` closure: **64 CUDA sources read as a plain `__CUDA_ARCH__ = 610`
pass, 0 unguarded sm_70+ uses**; plus the two classes the checker's table does not hold - a BF16 sweep of every
compiled line (0 device hits: `bf16_rn` is software rounding, the BF16 compute paths sit inside `>= 800` CUDA
regions or HIP-only gfx12 ones) and every `asm` statement in the ds4 sources (mma.sync/ldmatrix inside guarded
regions, `%globaltimer`, optimizer barriers, `griddepcontrol` behind `>= 900`). The `.inc` files in the tree
(`ds4_mx_kern.inc`, `ds4_iq512_kern.inc`) are CPU-lane only. Every guard and the runtime gate that keeps it
off a Pascal device, by file:line:

| what | the guard | never launched on 6.x because |
|---|---|---|
| WMMA expert GEMM `set_tc_kernel` | src/ds4/ds4_iq.cu:1239 (`#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700` → `__trap()`) | `tc_ok()` src/ds4/ds4_iq.cu:1573: `major >= 7` per device (launch site :1800) |
| WMMA MXFP4 set `mx_set_tc_kernel` | src/ds4/ds4_gguf.cu:1011 (`< 700` → `__trap()`) | `tc_ok()` src/ds4/ds4_gguf.cu:1383 (`major >= 7`; launches :2187/:2252) |
| int8 indexer `mma.sync m16n8k32` / `m8n8k16 x4` | src/ds4/ds4_kernels.cu:1108 (region: CUDA, host or `>= 750`), asm at :1325/:1330-1336 under `>= 800` / 75x | gate src/ds4/ds4_kernels.cu:4359-4364: `(major >= 8 && DS4_INDEX_TC=1) || (major == 7.5 && DS4_INDEX_TC_SM75)` - opt-in, never 6.x |
| BF16 `mma m16n8k16` + `ldmatrix` (`sparse_attn_mma_kernel`) | src/ds4/ds4_kernels.cu:2375-2399 (`>= 800`) | `attn_mma_now()` :5077: `major >= 8` |
| FP16 WMMA v7 / v7t4 prompt attention | src/ds4/ds4_kernels.cu:4542, :4776 (CUDA, host or `>= 700`) | `attn_v7_now()` :5005 / `attn_v7t4_now()` :5030: `p.major == 7` (v7t4 also opt-in) |
| `__nanosleep` waits | src/ds4/ds4_gguf.cu:878, src/ds4/ds4_kernels.cu:2844/3259/3275/3366, src/ds4/ds4_pcie.cuh:56, src/kernels/cuda/exl3.cu:1501, glm_fast.cu:4640/6832 (`#if >= 700`, plain spin as the else) | the spin branch is the Pascal path |
| `__match_any_sync` | src/kernels/cuda/glm_dsa_indexer.cuh:447 (`< 700`: the same mask by shuffles) | the shuffle branch is the Pascal path |
| PDL `griddepcontrol` PTX | src/ds4/ds4_pdl.cuh:20-27 (`>= 900`) | `pdl_on()` src/ds4/ds4_kernels.cu:3929: `major >= 9` |
| FP8 / BF16 gfx12 WMMAs (MXFP4 prefill) | src/ds4/ds4_gguf.cu:1110-1352 (HIP builtins; `#if` HIP worlds) | `fp8_wmma_mode()` :1358: gfx1200/gfx1201 only |
| BF16 arithmetic | none compiled at 610: `bf16_rn` src/ds4/ds4_numerics.cuh:17 is bit rounding; vision's BF16 cuBLAS GEMMs take the FP16 conversion for `major < 8` (src/ds4/ds4_vision.cu:454-462) | Pascal rides the FP16 GEMMs (the Turing path) |
| `__dp4a` | not a violation - the Pascal path itself (src/ds4/ds4_iq.cu:511+, ds4_gguf.cu:467+); 6.0 has no DP4A, so the gate is 61, not 60 | - |

**Step 2** (`5d1d419d6`): with the audit clean there was no kernel left to guard - L3 (GLM Pascal) and L5 (the
shared lane) had put every guard there already. What was missing is the record: the maya-ds4 block in
CMakeLists.txt now states the sm_61 second-class tier, names the guards and their per-device gates, says an
sm_61 build needs CUDA 12.x (13 dropped Pascal) and points at check_pre75.py as the build gate. No kernel line
changed; the runtime already routes by compute capability per device (a 6.1 card beside newer ones keeps its
F32/DP4A kernels, `tc_ok` et al are per-device).

**Step 3** (`959d07f41`): the gate and the tier.

- `tools/check_pre75.py`: `WORLD_DS4 = {__CUDA_ARCH__: 610}` (maya-ds4 defines nothing on its Pascal pass) and
  `DS4_TARGETS = ("maya-ds4",)` added to the root-CMakeLists scan; docstring and the clean-tree line say so.
  167 sources scanned, rc 0.
- `tools/test_check_pre75.py`: `test_the_ds4_targets_are_read_from_the_cmakelists` (ds4_kernels.cu / ds4_iq.cu /
  ds4_gguf.cu / ds4_model.cu / ds4_vision.cu / ds4_pcie.cuh appear under WORLD_DS4) and
  `test_the_ds4_wmma_trap_guard_is_load_bearing` (strip the `< 700` `__trap()` leg of ds4_iq.cu's WMMA kernel and
  the check must name `wmma`) - the L5 pair's shape.
- `saguaro.py`: `DS4_MIN_CC` 70 → **61**, `DS4_GGUF_MIN_CC` 70 → **61**, comments in ling_fit.py's style
  (second class: FP32/DP4A, the TC kernels gated per device, 6.0 refused for want of DP4A, check_pre75 as the
  gate). `choose_gpus`' multi-GPU intro now keys on `family == "deepseek"` instead of `min_cc >= DS4_MIN_CC` -
  at 61 that predicate would have handed the Ling and QFN pickers the DeepSeek words (it only held while
  DS4's gate was the highest of them). ERNIE rides the same gate (`check_pc(a, "deepseek", gguf=True)`), so it
  is included with no separate switch. The reach lines the setup speaks were lifted with the constant: the
  model-list rows (DS4, ERNIE), `choose_ds4_quant`'s intro and comment, `set_up_ds4`/`set_up_ernie` docstrings,
  the DS4 block comments and the module header. The EXL3 offer follows `DS4_MIN_CC` (`exl3_ok` at :6655), so the
  EXL3 quants are offered on Pascal too - second class, unmeasured, which is exactly what the warning says.
  **The second-class warning is Ling's plain one**: `check_pc`'s `min(archs) < VALIDATED_CC` line (saguaro.py
  :1964-1969) fires by itself for any family whose gate is 61 and says the engines not measured on a Pascal
  card yet should be reported - no DS4-specific warning text was added.
- MiniMax decoupled (its gate stays 70 - a2 §2 keeps mm3's Pascal gap open): `MM3_MIN_CC`/`MM3_GGUF_MIN_CC`
  comments now call 70 MiniMax's own gate instead of "DeepSeek's reach", and `tools/test_setup_mm3.py`'s two
  asserts name 70 instead of `maya.DS4_MIN_CC`.
- `CHANGELOG.md`: the 1.2.8 entry beside Ling's.

## Files

saguaro.py, CMakeLists.txt, tools/check_pre75.py, tools/test_check_pre75.py, tools/test_setup_ds4.py,
tools/test_setup_mm3.py, CHANGELOG.md, ref/REPORT-a2-parity-127.md, scratch/p3_audit_pre75.py (audit harness, -f).
`serve/server.py` and `serve/qfn_engine.py` untouched - no engine list there reads these gates.

## Tests run (CPU, one at a time; the plan's named modules)

- `tools/check_pre75.py` (CLI): **rc 0**, "167 CUDA source(s) ... every sm_70+ intrinsic sits in a guard the
  sm_61 pass does not compile".
- `python -m unittest tools.test_check_pre75`: **9 OK** (the 7 existing + the 2 DS4 ones).
- `python -m unittest tools.test_setup_ds4`: **83 OK** (with the updated `test_offered_only_where_exl3_runs`:
  EXL3 rows offered at cc 61, refused at 60).
- py_compile clean: saguaro.py, check_pre75.py, all three touched test modules.
- `tools/test_setup_mm3.py` is **not plan-named and was not run** here; it was edited (two constant asserts)
  and py_compile'd - re-run it with the merge.

## Left to the manager (GPU - nothing was built or run here, and no GPU was touched)

1. **The sm_61 build itself** (needs CUDA 12.x, not 13): `-DCMAKE_CUDA_ARCHITECTURES=61 cmake -B build &&
   cmake --build build --target saguaro-ds4` on a Pascal box - the source audit cannot see ptxas-level limits:
   no kernel-parameter struct here may cross Pascal's 4 KB (exl3.cu carries its static_assert from #479; the
   ds4 structs were not sized), and the shared `-Xptxas -dlcm=ca` applies to this target as to every other.
2. **A P40 card run of the setup + a DS4 GGUF smoke** (`--model deepseek-maya-xs` or a UD quant): the load must
   print no tensor-core lines (tc_ok off), answer, and survive a picture (the vision FP16 path, `g_vis_sat`
   0); the second-class warning line appears once.
3. **An ERNIE Maya-quant run on the P40** (ernie-xs: IQ1_S - the DP4A rows are the point of this tier).
4. A mixed-card smoke (a P40 beside a V100): the per-device gates must keep the 6.1 card on its F32/DP4A
   kernels (this is the design, never measured).
5. If a DS4 EXL3 pack is ever offered to a real Pascal PC by a user, one run to price it (offered since this
   step, unmeasured).
6. After a measured row: docs - MODELS.md:41 ("V100 and newer"), docs/ERNIE55.md and docs/MODELS.md's glance
   table still say Volta for these two models; the plan named no docs files, so they were left alone.

## Open questions

1. **EXL3 on Pascal**: the plan lifts both constants, so the EXL3 quants are now offered at 6.1 (their dequant
   kernels - exl3.cu - are Pascal-proven via GLM, but the DS4 EXL3 lane was never run below Volta). If the
   answer is "GGUFs only on Pascal", `exl3_ok` (:6655) wants its own constant back and two lines of intro text
   with it - the tests at test_setup_ds4.py:142-143 are the pin either way.
2. **Mixed native builds**: CMakeLists' native-arch handling drops Pascal when a Volta+ card is present
   (CMakeLists.txt:121-127), so a P40+V100 PC builds saguaro-ds4 without sm_61 and the setup could still name
   the P40 - the same tolerated hazard Ling has (only QFN has the explicit mixed-list warning at :1975).
   Said here, not fixed here.
3. **4 KB kernel-parameter space**: unverifiable without a Pascal ptxas pass; if the sm_61 build trips it, the
   offender wants the exl3.cu:2086 static_assert + a slimmed struct, the #479 way.
4. **test_setup_mm3.py**: edited without a run (not plan-named) - two constant asserts; the merge review should
   run it once.
