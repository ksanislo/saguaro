# REPORT-kernel-names-143 - CPU stand-ins must never take a GPU kernel's name

Base: `f637beddfd` (saguaro/q1-merge-142d). CPU only: no card was run, no
engine was started, no `nvidia-smi`. Builds used nvcc 13.1 (sm_75) and the
HIP syntax toolchain for compile checks only.

## Step 1 - proof from the built libraries' symbol tables

Built `maya_kernels` (CUDA, nvcc 13.1, sm_75) and `maya_kernels_cpu` in one
build directory, then compared `nm -g --defined-only` output
(`scratch/symdup.py`). Strong (`T`) definitions in both archives: **20** -
exactly the "about 20" of `ref/GAP6.txt`:

| # | `maya::kernels::` name | CPU file | GPU file |
|---|---|---|---|
| 1 | `gemv` | `src/kernels/cpu/glimmer_linear.cpp` | `src/kernels/cuda/glimmer_linear.cu` |
| 2 | `gemv_q` | same | same |
| 3 | `gemv_q_reserve` | same | same |
| 4 | `quantize_q8_1` | same | same |
| 5 | `qkv_gate` | same | same |
| 6 | `swiglu` | same | same |
| 7 | `sandwich` | same | same |
| 8 | `rms_norm` | same | same |
| 9 | `silu_mul` | same | same |
| 10 | `embd_norm` | same | same |
| 11 | `quantize_act_i8` | same | same |
| 12 | `gemv_q_i8` | same | same |
| 13 | `mmq_i8` | same | same |
| 14 | `qkv_gate_i8` | same | same |
| 15 | `swiglu_i8` | same | same |
| 16 | `sandwich_i8` | same | same |
| 17 | `glimmer_qk_rms_norm` | `src/kernels/cpu/glimmer_attn.cpp` | `src/kernels/cuda/glimmer_attn.cu` |
| 18 | `glimmer_out_gate` | same | same |
| 19 | `glimmer_attn_decode_splitk` | same | same |
| 20 | `glimmer_attn_prefill` | `src/kernels/cpu/glimmer_prefill.cpp` | `src/kernels/cuda/glimmer_prefill.cu` |

`glm_mmvq_on` is GPU-only (the CPU backend has no counterpart, by design);
the remaining 30 "doubled" names in a raw `nm` diff were weak/runtime
symbols (`DW.ref.__gxx_personality_v0`, `std::thread` weak instantiations),
which the linker merges, not duplicates. Since static-archive members are
pulled only to satisfy an undefined symbol, a program linking both archives
took whichever archive came first - silently running Glimmer on the CPU.

**HIP.** The HIP `maya_kernels` is the same target and the same `.cu`
sources as CUDA (`CMakeLists.txt:1205-1250`; the HIP backend only changes
how the `.cu` files are compiled), so the HIP host-side symbol set is the
CUDA set by construction. The five `.cu` files that include the changed
headers were syntax-checked after the fix (below).

**Metal.** `src/kernels/metal/glimmer_linear.cpp` and
`src/kernels/metal/glimmer_attn.cpp` define 19 of the 20 names in
`maya::kernels` (all but `glimmer_attn_prefill`, which Metal does not
implement; `glm_mmvq_on` is also defined there). The one place a Metal
program co-links the CPU source, `glm_dflash2_metal_test`
(`cmake/metal_kernels.cmake`), already renames the CPU side with
`-Dmaya=maya_cpu -Dglimmer=glimmer_cpu`. Metal builds are macOS-only
(`cmake/metal_kernels.cmake` refuses other hosts), so this was proved by
source inspection, not by a symbol table.

**NemoChonk.** `nemochonk_kernels` compiles exactly one backend per build
(`models/nemochonk/CMakeLists.txt:24-32`: GPU sources `if`, CPU sources
`else`), and `nemochonk_moe`'s CPU lane (`nemochonk::moe::lane`) and GPU
half (`nemochonk::moe`) use different namespaces. Built CPU libraries
(`libmaya_kernels_cpu.a` vs `libnemochonk_kernels.a`) share no strong
symbol; the rebuilt CUDA and CPU libraries share none either.

**QFN.** `strata_kernels_cpu` already lives in `strata::kernels::cpu`
(`engines/qfn/src/kernels/cpu/*.cpp`) against the GPU `strata::kernels`
(`engines/qfn/src/kernels/cuda/*.cu`); no CPU/GPU name overlap exists in
the sources. (The QFN CUDA `strata_kernels` build was not produced here;
see "What still needs a card / integration".)

## Step 2 - the CPU ones get their own namespace; one explicit choice per backend

- `src/kernels/cpu/glimmer_{linear,attn,prefill}.cpp`: only the enclosing
  namespace changed, `maya::kernels` -> `maya::kernels::cpu` (plus a
  comment). No kernel code changes - the diff is two namespace lines per
  file. Every other `maya_kernels_cpu` file already used `::cpu`.
- `include/saguaro/kernels/glimmer_{linear,attn,prefill}.hpp`: the 20
  entry points are declared in `maya::kernels::cpu` and forwarded by
  inline `maya::kernels::*` wrappers **only** when the translation unit
  links the CPU library alone: `MAYA_KERNELS_CPU_IMPL` (PUBLIC on
  `maya_kernels_cpu`) without `MAYA_KERNELS_GPU_IMPL` (PUBLIC on
  `maya_kernels` and `maya_kernels_metal`). A TU linking both libraries
  takes the GPU names - the choice is now explicit and link-order
  independent. Call sites are unchanged. Inline helpers
  (`supported`, `weight_bytes`, ...) stay in `maya::kernels` on every
  backend, and `glm_mmvq_on` stays GPU-defined only.
- Metal reference tests: `cmake/metal_kernels.cmake`'s
  `glm_drafter_cpu_ref` gets `MAYA_KERNELS_CPU_IMPL=1` (so the headers
  declare `maya_cpu::kernels::cpu::*` under the existing rename), and
  `models/glimmer/tests/glm_attn_metal_ref.cpp` sets the same define
  around its renamed includes and defines its prefill stub in
  `maya_cpu::kernels::cpu`.
- After the change, the strong-symbol overlap between the built CUDA
  `libmaya_kernels.a` and `libmaya_kernels_cpu.a` is **0** (was 20).

## Step 3 - the symbol-duplicate test

`tools/kernel_symbol_dup.py` reads libraries with `nm -g --defined-only`
and fails (exit 1, demangled names listed) on any strong (`T`/`D`/`B`/`R`)
symbol defined in two or more of the given libraries; weak symbols are
ignored. Registered as `kernel_symbol_duplicates` for:

- `maya_kernels` + `maya_kernels_cpu` + `nemochonk_kernels` (CUDA/HIP
  builds), `maya_kernels_cpu` + `nemochonk_kernels` (CPU builds) -
  `CMakeLists.txt`, after the family subdirectories;
- `strata_kernels` + `strata_kernels_cpu` (CUDA/HIP, `SAGUARO_BUILD_TESTS`)
  - `engines/qfn/CMakeLists.txt`.

Registered only on ELF hosts (`UNIX AND NOT APPLE`) since it parses `nm`'s
ELF output.

## Tests run and results

All CPU-only (`CUDA_VISIBLE_DEVICES=`), `-j6`, `nice -n 10`.

- `kernel_symbol_duplicates`: **passed** in the CUDA build
  (maya_kernels + maya_kernels_cpu + nemochonk_kernels) and in the CPU
  build (maya_kernels_cpu + nemochonk_kernels). Negative check: passing a
  library twice exits 1 and lists its 781 strong symbols.
- Glimmer label, CPU build: **37/37 passed** (36 via `-L glimmer` plus
  `glm_draft_loop_test`), including `glimmer_linear/attn/prefill_parity`,
  `glimmer_linear_test`, `glimmer_act_int8_test`, `glm_ring_test`,
  `glm_rows_test`, `glimmer_model_test`, `glimmer_layout_test`.
- CUDA (nvcc 13.1, sm_75): `maya_kernels`, `maya_kernels_cpu` and
  `nemochonk_kernels` rebuilt clean; `exl3_test` (links both
  `maya_kernels` and `maya_kernels_cpu`) links clean - not run (needs a
  card).
- HIP `-fsyntax-only` (gfx1201, configured once with
  `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257`; the full 680-entry
  sweep was stopped as instructed): **5/5 clean** -
  `src/kernels/cuda/glimmer_{linear,attn,prefill}.cu`,
  `models/glimmer/kernels/glm_attn.cu`, `models/glimmer/glm_mem.cu` -
  the `.cu` files that include the changed headers.
- QFN: `engines/qfn` configured clean (CUDA off, so `strata_kernels` and
  the test are correctly absent). No QFN CUDA build was produced.

## What still needs a card (manager)

- Run `kernel_symbol_duplicates` in a HIP build (the registration exists;
  it was not run here because the HIP build produces no libraries without
  a device pipeline) and in a Metal build if an ELF `nm` variant is ever
  wired up - the Metal pair is currently covered by source inspection
  only.
- Build `strata_kernels` + `strata_kernels_cpu` on CUDA and run QFN's
  `kernel_symbol_duplicates`.
- Re-run the glimmer goldens / `glimmer_linear_fixture_test` family on a
  card to confirm the CPU-forwarder / GPU-name split did not change any
  device path's bits (the CUDA libraries rebuilt, but no device test ran
  here). Expected: identical - no device code changed.
- Build `glm_attn_metal_test` / `glm_dflash2_metal_test` on macOS to
  confirm the `MAYA_KERNELS_CPU_IMPL` edits to the renamed CPU-reference
  includes.

## Open questions

- `nemochonk_moe` (x86) compiles the same QFN CPU sources
  (`engines/qfn/src/kernels/cpu/iq_*.cpp`, `kq_*.cpp`) that
  `maya_kernels_cpu` compiles under `MAYA_NATIVE_EXPERTS`, so those two
  archives can share strong symbols when native experts are on. No
  program is known to need a symbol from both copies (linker pulls one
  object), and the test deliberately does not pair them, because the
  copies are byte-identical, not backend twins. Decide whether to
  de-duplicate the sources or pair them in the test once native experts
  are on by default.
- `glm_mmvq_on` remains declared in every backend's header but defined
  only by GPU/Metal builds; a CPU-only TU that called it would link-fail
  (pre-existing behaviour, documented in the header). It is not renamed.
