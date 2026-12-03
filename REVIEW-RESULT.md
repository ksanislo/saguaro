# REVIEW-RESULT.md - X11 (tuned Q6_K dense mat-vec + requant recipe), diff 63c8b66cc..95a8882d6

FIX-FIRST - the arithmetic, the switch and the recipe are right and every CPU module passes here, but both new
CMake targets fail to compile in any real build (the ctest the plan requires cannot build; neither can the
manager's bench), and the bench's timing maths misreports its numbers. Fix H1/H2/M1/M2; nothing else found blocks.

## Run here (CPU only; no GPU touched, no nvcc/hipcc in this sandbox)

- tests/ds4_q6k_mmv_test.cpp - g++ -std=c++17 and -std=c++20, -O2 -ffp-contract=off -Wall -Wextra -Iinclude: clean,
  **OK** - 1024 sub-blocks bit-identical (shifts 0/8/16/24 all seen), 2304 ggml-order values, 48 rows (tuned vs
  generic bit-exact, in tolerance of the double reference), lane invariants. (Needs -Iinclude: see H1.)
- tools/ds4/requant_q6k.py --self-test scratch/requant_q6k_self: **SELF-TEST PASS** (rms 2.838% plain, 2.479%
  imatrix, max 2.39% of absmax - the REPORT's numbers); py_compile clean.
- tools/check_hip_compat.py .: **exit 0**; output byte-identical to the same tool run against base 63c8b66cc (a
  scratch worktree) - the one `<string>` SyntaxWarning is proven pre-existing, the new header adds nothing.
- tools/check_pre75.py .: **exit 0**, 167 Pascal-tier sources.
- Diff review: OFF path, locks/threads/stdout, the generated-file rule, paths/secrets - see V and L below.
- GPU tests were not run and cannot be here; the manager's list stands (below).

## High

H1. CMakeLists.txt:976 - `add_executable(ds4_q6k_mmv_test tests/ds4_q6k_mmv_test.cpp)` gets no include path to the
    repo's `include/`: the test reaches `maya/kernels/f16_bits.hpp` through src/ds4/ds4_q6k_mmv.hpp:21 (an
    angle-include) and nothing supplies it - no target_include_directories, and no linked target (every sibling
    host test links `maya_kernels_cpu`, whose `PUBLIC include` is the mechanism - CMakeLists.txt:970 and :1961;
    this target links nothing). Reproduced: the target's own compile line minus -Iinclude fails with
    `fatal error: maya/kernels/f16_bits.hpp: No such file or directory`. The ctest cannot build in the real tree
    (the whole ds4 test block needs CUDA/HIP to configure - cmake was configured here in scratch/cmbuild and the
    block, including this target, only exists in a GPU configure; so this was never compile-tested). The plan's
    "CPU tests for the logic" deliverable is otherwise genuinely good (it passes here). One-line fix: link
    maya_kernels_cpu or add `include`.

H2. CMakeLists.txt:997-999 - `ds4_q6k_mmv_bench` cannot compile on CUDA or HIP. (a) tests/ds4_q6k_mmv_bench.cu:10
    `#include "ds4_iq.cuh"` is bare from tests/, and the target's include dirs (CMakeLists.txt:998: the toolkit
    dir + third_party/ggml) contain no src/ds4; nothing linked supplies it either (ds4_gguf_test at :990 links
    maya_kernels_cpu; maya_mmq's include dirs are PRIVATE - CMakeLists.txt:2216 - linking does not export them).
    (b) src/ds4/ds4_iq.cu compiled into the target needs `include/` for `<maya/kernels/lane_xor.hpp>`
    (ds4_iq.cu:8), the new `<maya/kernels/f16_bits.hpp>` (ds4_q6k_mmv.hpp:21) and the HIP arm's
    `<maya/prefill/moe_mmq.hpp>` (ds4_iq.cu:10). Compare ds4_multi_attn_test (CMakeLists.txt:1006-1008), which
    adds `include` explicitly. This is the REPORT's card-acceptance tool (items 2-3) - as shipped the manager
    stops at the first build. Fix like ds4_multi_attn_test: add `include src/ds4` to the target's
    target_include_directories (or link maya_kernels_cpu) and make the bench's include relative.

## Medium

M1. tests/ds4_q6k_mmv_bench.cu:143 and :161 - printed us and GiB/s are 1000x off: :143 already converts ms to us
    (`g0 += m0 / reps * 1000.0`), and :161 multiplies by 1000 again (`us0 = g0 * 1000.0 / ncol`). The bit compare
    and the relative % between the arms are unaffected, but every absolute us / GiB/s figure the manager would
    record into SETTINGS.md is wrong.
M2. tests/ds4_q6k_mmv_bench.cu:142 vs :147 - `if (r + 1 >= rounds / 2)` keeps 4 of the 5 rounds while the
    average divides by `rounds - rounds / 2` = 3: all times inflated by 4/3 (both arms alike, so the % survives).
    Fix either line, and drop one of the two x1000s from M1.

## Low / nits

L1. tools/ds4/requant_q6k.py:262 - metadata_bytes copies `len(g.metadata)` KVs (a dict): a GGUF with duplicate
    metadata keys (malformed, but) would silently truncate the copied KV region and desync the tensor directory;
    and _skip_value (:252/:254) KeyErrors on a nested array (array-of-arrays) or unknown type - after dst is
    opened at :297, leaving a partial .gguf. Validate against the header's n_kv and the value types before
    opening the output.
L2. tools/ds4/requant_q6k.py:326 - an imatrix entry whose length is neither n_in (shape[0]) nor the tensor's
    value count is silently ignored (that tensor requantizes unweighted, no note); the size mismatch that
    quantize_q6_k does reject (:171) surfaces mid-write. Fail fast before writing.
L3. src/ds4/ds4_iq.cu:1455 - `q6kmm::q6k_lane` is formed from block `lane >> 3` for every live row: with a short
    row (nsb < 8 - none exist in DS4) or the matrix's last row that forms addresses up to 3 superblocks past the
    allocation. Never dereferenced (the `kb < nsb` loop guards it), and CUDA code forms past-end pointers freely,
    but mv_kernel never does - the header's "reads' envelope unchanged" claim (:15-18) holds for reads only.
L4. src/ds4/ds4_q6k_mmv.hpp:41 - the tuned body converts the block scale with `f32_from_f16` while the device
    generic body uses `__half2float` (ds4_iq.cu:136): identical for every finite, subnormal, inf and quiet-NaN
    pattern; only an sNaN scale word could differ if the cvt quieted it, and the CPU test cannot see that
    divergence because both bodies share f32_f16. Unreachable for real data (d = F16(amax/63)); informational.
L5. src/ds4/ds4_iq.cu:1517 - q6k_mmv_take counts the launch before pdl_launch, so a failed launch still counts
    and logs. Trivial.
L6. The kernel's own frame (the kb loop, the live[] gate, the PK write in ds4_iq.cu:1438-1500) shares no code
    with the CPU-pinned header - only the same q6k_* helpers. That is the documented design, and the frame is
    line-for-line mv_kernel's (V below), but it means the card bench is the only pin of the frame, so H2 is
    load-bearing, not cosmetic.

## Verified good (V)

- Bit-exactness of the two bodies: q6k_codes is decode<kQ6_K>'s expression verbatim (ds4_iq.cu:430-441);
  q6k_sub_dot == sub_dot's Q6_K case (Ty<kQ6_K>::MIN = 0 - ds4_iq.cu:83, 511-533; `mul_rn` == fmul_no_fma's
  value, `fmaf` the same accumulator step); the lane walk starts at row + (lane>>3)*210 and steps 840 (kb =
  lane + 32t gives kb>>3 = 4t + (lane>>3) and 840 % 4 = 0, so quarter, funnel shift, windows, scale pair and d
  are loop-invariant - and the invariants test checks the carried state against per-kb recomputation at every
  lane/offset); q6k_row's butterfly reproduces warp_sum's xor order 16/8/4/2/1 with the same self-first add; the
  kernel body matches mv_kernel's (same `if (row0 >= b.n) return`, xp/xd addressing :1389 vs :1466, live[] ==
  the row0 + r < b.n guards, identical warp_sum_n/mv_held/write branches). Dropping the tab/__syncthreads is
  sound (Ty<kQ6_K>::TAB = 0).
- Switch OFF: q6k_mmv_take returns on one relaxed atomic load + static bool and MVL_ launches mv_kernel exactly
  as before - no added instruction on the off path beyond the branch; `break` inside the do-while is correct;
  `if constexpr` keeps other types untouched; mv() groups jobs by type (ds4_iq.cu:2700-2701) so a Q6_K launch
  can carry nothing else; env pattern (SAGUARO_DS4_Q6K_MMV first, DS4_Q6K_MMV alias, read once, set_q6k_mmv
  override) matches the house knob style (cf. persist, ds4_iq.cu:1772).
- Locks/threads/stdout: no mutex added, nothing nested; the counters are atomics and a function-local static
  (thread-safe init); the INFO lines are single fprintf(stderr) calls (house style), once + every 8192 with
  fetch_add-unique n so no duplicated/thundering lines.
- Generated file: serve/qfn_engine.py and engines/qfn are not in the diff - ds4 engine only, no
  extract_qfn_engine.py re-extraction owed (the REPORT's claim, confirmed against the diff's file list).
- requant_q6k.py: the Q6_K layout (ql nibble placement per quarter `4*(qt>>1)`, qh 2-bit placement `2*qt`,
  scale group order `8h + 2t + half`, d last) matches decode<kQ6_K> and ggml's dequantize_row_q6_K, checked
  against ds4_iq.cu:408-444 and the test's independent ggml_row; the recipe (d = F16(amax/63), s =
  ceil(group_absmax/(31 d)) clamped, q = round(x/(d s)) + 32) cannot clip (31 d s >= group absmax); the f16
  bit converters mirror f16_bits.hpp's rules; the GGUF rewrite re-emits header/KVs/tensor-info with an offsets
  walk identical to the write-and-pad walk; unchosen tensors stream byte-identically; self-test pins types,
  copied bytes and the metadata slice.
- No secrets, no URLs, no paths outside the repo in the diff; scratch default is in-repo. Commits are one per
  plan step with no Co-Authored-By / Claude-Session / Assisted-by lines.

## For the manager (GPU - unchanged from the REPORT, plus)

1-6 as REPORT-x11-ds4-q6k.md lists them: sm_75 + sm_61 CUDA builds, HIP build + hip_syntax_check/test_hip_compat;
ctest ds4_q6k_mmv_test; ds4_q6k_mmv_bench at 7168 2048, 2048 7168, 7168 7168, 1536 7168 on the T4 and the P40
("0 outputs differ", `mmv launches taken: > 0`); the ON/OFF identical-answer smoke on a Q6_K-dense pack; the
280 GB copy + requant (start --dry-run) + pack + KL/needle + tok/s; the exact-but-no-win flip rule.
Add: H1/H2 must be fixed before step 2-3 can even build, and M1/M2 before any us/GiB/s row is recorded.
