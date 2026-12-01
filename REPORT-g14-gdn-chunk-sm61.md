# REPORT-g14-gdn-chunk-sm61 - SAGUARO_GDN_CHUNK on a Tesla P40 (sm_61): "gdn_chunk kkt: invalid argument", 0 tokens

Branch `saguaro/q1-g14-gdn-chunk-sm61` off dev f5a1fee43. Two commits: 776675dfd (the fix + gate),
95afbc75a (the CPU arch-gate test). No GPU touched: every run here is nvcc/g++ compiling or a
host-only test; nothing called the CUDA runtime.

## 1. The kernel and why the launch was invalid on sm_61

The log line is `check()` in engines/qfn/src/prefill/gdn_chunk.cu:39-45 - a `cudaGetLastError()`
after the launch, printed as `gdn_chunk kkt: %s`, then `std::exit(1)`. That is the whole death
chain the night log shows: refused launch -> the printed line -> the engine exits (EngineDied,
exit code None) -> the request ends `done: 0 tokens ... (length)`.

The kernel is `gdn_chunk_kkt_kernel`, engines/qfn/src/prefill/gdn_chunk.cu (pre-fix lines 72-115;
the kkt stage of the cumsum/kkt/fwd chunked GDN recurrence). Pre-fix it took its shared-memory row
stride as `constexpr int SP = S + 1` (line 78) - the bank pad - and launched with
`2 * CH * (S + 1) * sizeof(float)` = 2 * 64 * 129 * 4 = **66048 B** of dynamic shared memory
(pre-fix line 606), after opting in via `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, 66048)`
(pre-fix lines 568-570, whose error `ek` is deliberately ignored at line 574: "a refused opt-in
leaves the FMA path's own launch to report it").

Why it is refused on sm_61: the dynamic shared memory a block may take with the opt-in
(`cudaDeviceProp::sharedMemPerBlockOptin`) is **64 KB = 65536 B for compute capability 6.0/6.1/6.2**
(CUDA guide, "max shared memory per block (opt-in)"; 48 KB without the opt-in). 66048 B > 65536 B,
so on the P40 the opt-in itself failed and the launch was `cudaErrorInvalidValue` - "invalid
argument". It is a shared-memory-size problem, not an instruction-path problem: the kkt/fwd/cumsum
kernels are plain FP32 CUDA (fmaf/expf only), which sm_61 runs fine. (The wmma kernel needs sm_70
instructions, but it is never selected on sm_61: `wmma_ok` requires cc == 70, gdn_chunk.cu:553
pre-fix.) The wmma tile (WMMA_SMEM = 86016 B, gdn_chunk.cu:35-37) does not fit sm_61 either -
correctly, since it is Volta-only.

The dispatch let the force outrun the arch gate: engines/qfn/src/prefill/kernels.cu:2705-2708
(pre-fix) - `SAGUARO_GDN_CHUNK=1` set `chunked` regardless of any capability check; only the
*default* respected `gdn_chunk_available()` (cc == 70, gdn_chunk.cu:523-529). A P40 user who sets
the switch went straight to the impossible launch.

## 2. The fix (both branches the plan offered, applied)

> **SUPERSEDED for sm_6x (round 2, 12-01)**: the manager re-ran the P40 on this branch and the kkt launch was
> refused again - compute capability 6.x has NO dynamic-shared-memory opt-in above the 48 KB per-block limit
> (it arrived with Volta), so the "Pascal opt-in ceiling" of 64 KB cited below was a guide-table belief and
> the 65536 B pack cannot launch on a P40/P100 either.  The round-2 fix REFUSES the switch on cc < 7.0 by
> reading the device's own cudaDevAttrMaxSharedMemoryPerBlockOptin; the Pascal parts of §2 and §4 below are
> dead, the cc-70 parts stand untouched.  See FIX-REPORT.md; the text below is the round-1 report as reviewed.

**Made the FMA path launchable on sm_60/61/62** - small and exact: `gdn_chunk_kkt_kernel` is now
templated on the row stride SP (engines/qfn/src/prefill/gdn_chunk.cu:80). SP = S + 1 (66048 B, the
bank pad) on cc 70, where Volta's 96 KB opt-in affords it; SP = S (exactly 65536 B) on sm_6x.
The layout choice is pure shared-memory placement: every element is written and read through the
same SP-strided index, so the two instantiations compute bit-identical A and P; the pad only ever
bought banks. Per-device selection: `kkt_sp[dev]` is set with the opt-in (gdn_chunk.cu:586-604) and
the launch site picks the matching instantiation and byte count (gdn_chunk.cu:633-640).

**Refused the switch where no path fits** - kernels.cu:2713-2721: the force now consults
`gdn_chunk_path()` per call, which maps the current device's cc through the pure rule
`gdn_chunk_path_of_cc` (include/strata/prefill/gdn_chunk.hpp:72-76): 1 = wmma (cc 70: sm_70+
instructions AND the 84 KB tile needs Volta's 96 KB), 2 = the FP32 FMA path (cc 70 and sm_6x - the
64 KB ceiling fits the packed tile; cc 72's 32 KB fits neither layout), 0 = refuse. On 0 a forced
`SAGUARO_GDN_CHUNK=1/2` prints exactly one line at the switch -
`SAGUARO_GDN_CHUNK is not available on sm_61: ignored` (the message names the device's own cc) -
and the default recurrence runs bit-for-bit as before; the force never reaches a refused launch.
`gdn_chunk_recurrence` carries the same rule as a second lock (gdn_chunk.cu:570: path 0 -> return,
not a launch), and `dev` is clamped before the per-device tables it indexes (gdn_chunk.cu:567).
`gdn_chunk_cc()` moved out of the anonymous namespace (gdn_chunk.cu:521) because the message names
the arch. No Python changed - the switch lives entirely in the CUDA prefill dispatch - so no
serve/server.py edit and no extract_qfn_engine run.

On sm_61 the forced switch therefore now runs the chunked FMA path (=1 and =2 alike; Pascal has no
tensor cores, so wmma stays cc-70-only). On cc 70 nothing changed: =1 wmma, =2 FMA with SP = S + 1.

## 3. What ran here (all CPU, per plan step 3)

- `gdn_chunk_arch_gate_test` (new, engines/qfn/tests/prefill/gdn_chunk_arch_gate_test.cpp,
  registered in engines/qfn/CMakeLists.txt:403-407 next to the other host-only prefill tests):
  the cc->path table, the two tile sizes (66048 B vs the 65536 B ceiling, 65536 B fits), and the
  failed-query/odd-cc refusals, with constexpr static_asserts. Ran twice, green: built with g++
  directly ("gdn_chunk_arch_gate_test: ok", rc 0) and via `ctest --test-dir scratch/b-qfn -R
  gdn_chunk_arch_gate_test` (1/1 Passed, test #33 of the 208-test suite the CMakeLists registered).
- Full CUDA QFN build per the plan: `tools/qfn/build.sh scratch/b-qfn` -> "QFN BUILD OK 776675dfd".
  The pinned llama.cpp (3cf03257f219afbe7334045ff7c6a06ac68c627d) was fetched into the ignored
  `third_party/llama.cpp/` (.gitignore:33), exactly as setup's fetch does. The build compiled the
  changed `gdn_chunk.cu` and `kernels.cu` (objects under scratch/b-qfn/CMakeFiles/strata_prefill.dir).
- Single-TU nvcc checks (compile-only, objects in scratch/): `gdn_chunk.cu` with
  `-DSAGUARO_PRE75_BUILD=1` at sm_75 and sm_90, without the define at sm_75, and a two-arch
  gencode at sm_75 - all rc 0 (both kkt<129>/kkt<128> instantiations compile); `kernels.cu` with
  and without the define at sm_75 - rc 0.
- **sm_61 compile: not possible on this box.** CUDA 13.1 is the only toolkit here
  (/usr/local/cuda-13.1, `nvcc --list-gpu-arch` starts at compute_75) and `nvcc -arch=sm_61` says
"Unsupported gpu architecture 'sm_61'" (scratch/sm61-nvcc-attempt.log) - CUDA 13 dropped
Pascal/Volta, which engines/qfn/CMakeLists.txt:244-245 already documents ("Those cards need a
CUDA 12.x toolkit"). The sm_61 build of the kernels goes to the manager.

## 4. Left for the manager (GPU)

1. Build the P40 tier on a CUDA 12.x host: `-DCMAKE_CUDA_ARCHITECTURES=61` (turns on
   `SAGUARO_PRE75_BUILD`) - confirm `gdn_chunk.cu` compiles at sm_61 (the kkt<S=S> instantiation;
   the fwd kernel's 42.5 KB of static smem is already under the 48 KB static limit).
2. P40 night, `SAGUARO_GDN_CHUNK=1` and `=2`: expect a normal answered request over the chunked
   FMA path - no "gdn_chunk kkt: invalid argument", no EngineDied - with the KL-vs-default check
   the sweep already prescribes (tools/card_tests/p40_sweep.sh:145-146, its KL row at :835).
3. V100: `ctest -R gdn_chunk_parity` (registered engines/qfn/CMakeLists.txt:1360-1364; skips
   without a card) - the cc-70 paths (SP = S + 1, wmma default) must be untouched; and
   `gdn_chunk_bench` A/B for the wmma timing regression check.
4. If any pre-sm_75-build card with cc neither 6x nor 70 (e.g. sm_72) is around: a forced switch
   should print exactly one `SAGUARO_GDN_CHUNK is not available on sm_72: ignored` and answer
   normally; on the P40 itself path 2 means no message is expected.
5. `tools/card_tests/p40_sweep.sh` full rerun (it already carries both switch rows).

## 5. Open questions

- **Speed of the pack on Pascal**: SP = S puts the kkt row at 128 floats = exactly 4 x 32 banks, so
  the dot loop's row-strided reads conflict again (bit-identical, just slower). Whether the
  chunked path beats the plain recurrence on a P40 at all is a night-bench question; the gate now
  makes the experiment safe either way.
- **Occupancy**: kkt<S> takes the whole 65536 B smem/SM of GP102 - one CTA per SM. The grid is
  (chunks x 48) blocks, so it is wide enough, but the night bench is the first look at it.
- `volta` at kernels.cu:2707 (`gdn_chunk_available()`, first-call static) still caches the first
  device's cc for the warp-recurrence gate in a layer split - pre-existing, untouched; the chunk
  gate itself is per-call/per-device.
- No CHANGELOG line was written (the house way: no invented wording) - the manager may want one
  for the switch's arch behavior.
- tools/card_tests/p40_sweep.sh:989's comment says "SAGUARO_GDN_CHUNK never" while the sweep list
  at :145-146 includes it - pre-existing inconsistency in GPU tooling, left as-is.
- cc 72 is deliberately refused (32 KB dynamic opt-in, neither tile fits). Chunked there would need
  a tile split; no such card is in the tier today.
