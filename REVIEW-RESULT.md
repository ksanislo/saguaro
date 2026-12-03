# REVIEW-RESULT.md - X11 round 2 (tuned Q6_K dense mat-vec + requant recipe), diff 63c8b66cc..6e338f393

MERGE-WITH-NITS - every FIX-FIRST finding of the first round (bf6eb1132) is fixed and re-verified here, both new
CMake targets now carry the include dirs they need, the bench's timings are the true times, all CPU modules pass
again, and the OFF path, the locks/threads/stdout and the generated-file rule check out; what is left is one
acceptance-coverage gap (the listed bench shapes never exercise the kernel's partial-row guard) and three small
nits, none blocking. The GPU gate (builds + bench) stays the manager's, as the plan has it.

## Run here (CPU only; no GPU touched, no nvcc/hipcc in this sandbox)

- `g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Iinclude tests/ds4_q6k_mmv_test.cpp` and the same with
  `-std=c++20`: clean builds, both run **OK** - 1024 sub-blocks bit-identical (shifts 0/8/16/24 each seen 384
  times), 2304 ggml-order values, 48 rows (tuned vs generic bit-exact, in tolerance of the double reference),
  lane invariants.
- Negative control for the H1 fix: the same compile **without** `-Iinclude` dies at
  `src/ds4/ds4_q6k_mmv.hpp:21: fatal error: maya/kernels/f16_bits.hpp` - the mechanism the first round named, and
  CMakeLists.txt:979 now supplies the dir.
- `tools/ds4/requant_q6k.py --self-test scratch/requant_q6k_self`: **SELF-TEST PASS** (rms 2.838% plain, 2.479%
  imatrix, max 2.39% of absmax; scratch removed on PASS); `py_compile` clean.
- `tools/check_hip_compat.py .`: **exit 0**. The `<string>` SyntaxWarning is not from this work: the same tool
  over `src/ds4` (which includes the new `ds4_q6k_mmv.hpp` and the touched `ds4_iq.cu`) prints the verdict line
  with no warning; the first round additionally proved it byte-identical at base.
- `tools/check_pre75.py .`: **exit 0**, 167 Pascal-tier sources.
- `cmake -S . -B scratch/cmbuild-review -G Ninja`: **exit 0** (43 s, CPU configure) - CMakeLists parses with both
  new `target_include_directories` lines; their real effect needs the manager's GPU configure.
- Diff review: OFF path, locks/threads/stdout, generated file, paths/secrets - see V below.

## First round -> this diff (all re-checked in code, not only in the FIX-REPORT)

- H1 fixed: `target_include_directories(ds4_q6k_mmv_test PRIVATE include)` - CMakeLists.txt:979.
- H2 fixed: the bench's include is now the relative `../src/ds4/ds4_iq.cuh` (tests/ds4_q6k_mmv_bench.cu:10) and
  the target gets `include src/ds4` (CMakeLists.txt:1003-1004), the ds4_multi_attn_test way; `maya_mmq` stays the
  HIP link (CMakeLists.txt:1006-1008), so `moe_mmq.cu` and `moe_fused_rdna4.cu` (CMakeLists.txt:2255-2256) resolve
  there. CUDA-side link closure of the standalone `ds4_iq.cu` TU cannot be proven without nvcc - it is the
  manager's build item, as before.
- M1/M2 fixed: one `* 1000` (tests/ds4_q6k_mmv_bench.cu:143), `us0 = g0 / ncol` with the comment (:161), gate
  `r >= rounds / 2` against divisor `rounds - rounds / 2` = 3 of 5 (:139-148). Replayed: correct us a launch and
  GiB/s = GiB per launch / (us/1e6).
- L1 fixed: `metadata_bytes` walks the header's `n_kv` (tools/ds4/requant_q6k.py:264-285), raises on a dict
  mismatch, and `_skip_value` names array-of-arrays / unknown types (:243-261); the slice resolves before
  `dst.open` (:316, :332).
- L2 fixed: imatrix entry lengths validated against exactly what `quantize_q6_k` accepts, before any write
  (:322-330, mirroring :163-171); the write loop passes an entry only when usable (:361).
- L3 fixed: the lane's first block clamps to the row's last (src/ds4/ds4_iq.cu:1458). Verified a no-op for live
  lanes: `mv()` requires `k % block_values(t) == 0` (ds4_iq.cu:2710, block_values(kQ6_K)=256 per ds4_iq.cuh:47),
  so `nsb % 8 == 0`, a live lane has `lane < nsb` hence `lane >> 3 <= (nsb >> 3) - 1 < nsb >> 3`, and only the
  dead lanes' never-read `ln[r]` state moves.
- L5 fixed: `q6k_mmv_on()` decides, `q6k_mmv_note(nj)` counts after `pdl_launch` (ds4_iq.cu:1511-1536,
  :2052-2062) - the off path is still one relaxed load of `g_q6k_mmv_set` plus the magic-static bool, and the
  fetch_add-unique `n` / INFO cadence are unchanged.
- L4 (sNaN-only `f32_from_f16` vs `__half2float`) and L6 (the kernel frame is pinned by the bench, not the CPU
  test) - the declined reasons are sound; both carry their line references (ds4_q6k_mmv.hpp:41, ds4_iq.cu:1437).

## Findings (this round; none blocking)

M1. tests/ds4_q6k_mmv_bench.cu (shapes) + src/ds4/ds4_iq.cu:1442/1450-1461/1493-1503 - the acceptance shapes the
    REPORT/FIX-REPORT list (7168 2048, 2048 7168, 7168 7168, 1536 7168) all have `n % (kWarps * R) == 0`
    (n divisible by 16), so on the card `row0 >= b.n` never fires and `live[r]` is never false: the new kernel's
    partial-row guard and early return - and with `k >= 1024` the dead-lane clamp at :1458 too - are never
    exercised, and by L6 the CPU test cannot cover the frame either. The guards read identical to mv_kernel's
    (:1374, :1386, :1404-1423) and I verified them by inspection, but one odd-n run closes it cheaply: add
    `ds4_q6k_mmv_bench 7168 2047` (R 2 then hits `live[1] == false` on the last row; expect "0 of ... outputs
    differ") to the manager's step 3, optionally a `512 256` run to drive the clamp.
L1. tools/ds4/requant_q6k.py:346-363 - the last partial-file window the L1/L2 fixes did not close: a *selected*
    tensor whose element count is not a multiple of 256 raises from `elem_bytes("Q6_K", ...)`/`quantize_q6_k`
    (:156-157) inside the write loop, after `dst.open` (:332) - `--match` makes it user-reachable (default DS4
    dims are all multiples of 7168/256, so the default path is safe, and `--dry-run` already trips on it at :304).
    A per-selected-tensor check next to the imatrix walk (:322-330) would match the other fail-fast cases.
L2. src/ds4/ds4_iq.cu:1482 - the step after the *last* sub-block still forms the lane's next pointers
    (`q6k_lane_step`: +840 a pointer), up to ~630 bytes past the row and, for the matrix's last row, past the
    allocation - never dereferenced, and CUDA traps nothing, but mv_kernel forms no such address, so the header's
    envelope paragraph (ds4_q6k_mmv.hpp:15-18) is honest for reads and the prologue (post-L3) but not for this
    trailing step. `if (kb + 32 < nsb) ... step` or a comment noting the never-dereferenced past-end pointer would
    finish what d415262ae started.
L3. src/ds4/ds4_q6k_mmv.hpp (design, = the REPORT's open question 3) - the tuned body always takes the
    funnel-shift window form; a `DS4_IQ_Q6_LD2` build's generic arm (ds4_iq.cu:420/437) reads no bytes before a
    block while the mmv arm may (align-4 windows). Same values, so the bit-identity is intact; the "reads'
    envelope unchanged" claim then describes the CUDA default only. Fine for the sm_61/sm_75 targets the feature
    is for - one sentence in the header's envelope paragraph would document it.
L4. tests/ds4_q6k_mmv_bench.cu:52 - `reps` from argv is not floored: `reps 0` divides by zero at :143 and prints
    inf. Bench-only, trivial.

## Verified good (V)

- Bit-exactness of the two bodies, re-checked line by line at these HEAD lines: `q6k_codes`
  (ds4_q6k_mmv.hpp:105-113) is decode<kQ6_K>'s expression verbatim (ds4_iq.cu:430-441, same
  `4*(qt>>1)` / `2*qt` shifts, same `0x0f0f0f0f`/`0x03030303` masks, same `v ^ 0x20.. | lo<<1 | lo<<2`);
  `q6k_sub_generic` (:118-137) the same addresses/shifts/loads/scales/d (the device `ld4w` is the generic body's
  plain word load, the host branch the memcpy for strict aliasing); `q6k_sub_dot` (:186-198) = `sub_dot`/
  `sub_dot_s`'s Q6_K case (`Ty<kQ6_K>::MIN = 0` at ds4_iq.cu:83 - no minimum term; `mul_rn` = `fmul_no_fma`'s
  `__fmul_rn`, dp4a chain in the same order, the same `(float)(s0*lo + s1*hi)`); the accumulator step is the same
  plain `fmaf` the generic kernel uses (:1478 vs :1393/:1399). Lane invariance math holds: `kb = lane + 32t` pins
  `kb & 7`, block `(lane >> 3) + 4t`, and a block's byte-3 residue is constant along a lane because the step is
  4 blocks = 840 bytes (210 % 4 = 2, 4t steps keep the parity), so the funnel shift, both window addresses, the
  scale pair and d never move - the invariants test checks exactly this against per-kb recomputation.
- Kernel frame vs mv_kernel: same `pdl_wait/pdl_trigger`, same `row0/lane/nsb` derivation, same
  `if (row0 >= b.n) return`, same xp/xd addressing (`b.xd[c * nsb + kb]`), same r/c order of the `fmaf`, same
  `PK && R*NC > 1` `warp_sum_n`/`mv_held`/write and the same non-PK `warp_sum`/`lane == 0` branches, and dropping
  `tab`/`__syncthreads` is sound (`Ty<kQ6_K>::TAB = 0`, load_tab is a no-op). The reduction the CPU test emulates
  (xor butterfly 16/8/4/2/1, self-first add, ds4_q6k_mmv.hpp:214-218) matches `warp_sum` (ds4_iq.cu:720-751)
  bit for bit.
- Switch OFF: `MVL_` (ds4_iq.cu:2052-2062) compiles the mmv branch out for every `T != kQ6_K`
  (`if constexpr`) and every `RR > 2`; with `T == kQ6_K, RR <= 2` and the switch off it is one relaxed load +
  the env-read-once static bool, then exactly the old `pdl_launch(mv_kernel<T, ...>, grid, kThreads, 0, s, J)`;
  `break` inside the `do { } while (0)` is correct, and `nj`/`grid`/`J` are mv_nc's own (macro used nowhere else,
  :2052-2080). `mv()` groups jobs by type and rejects `k % 256 != 0` (:2703-2710), so a tuned launch carries only
  Q6_K jobs with `nsb % 8 == 0`. Env style (SAGUARO_ first, short alias, read once, `set_q6k_mmv` override,
  :1511-1521/:2795-2797) matches the persist knob (:1772-1785).
- Locks/threads/stdout: no mutex anywhere in the diff (nothing to nest); the counters are relaxed atomics and a
  function-local magic static (thread-safe init); `q6k_mmv_note` is called after `pdl_launch` so a launch that
  failed to start does not count; the only new output is two single-call `fprintf(stderr, ...)` lines (once,
  every 8192, ds4_iq.cu:1530-1535) - the house pattern (:2621-2622), and no new stdout writes in src/.
- Generated file: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are not in the diff's 12-file list and
  hold no `q6k_mmv` reference - ds4-only change, no `tools/saguaro/extract_qfn_engine.py` re-extraction owed
  (the REPORT's claim confirmed).
- requant_q6k.py: the packer/dequantizer layout (`ql` byte `h*64 + (qt&1)*32 + l` with nibble shift `4*(qt>>1)`,
  `qh` byte `h*32 + l` with 2-bit shift `2*qt`, scale group `h*8 + 2*qt + half`, `d` last, `add.at` combining the
  nibble pairs) matches decode<kQ6_K> and ggml's dequantize_row_q6_K, and agrees with the test's independent
  `ggml_row` and the self-test's hand-decoded first value; the recipe cannot clip (`ceil` scale covers the group
  absmax at code 31); the f16 bit converters mirror f16_bits.hpp (the subnormal path included, IEEE ties-to-even
  overflow to inf checked at the 65520 corner); the GGUF rewrite emits a header/KV/directory byte length
  identical to the source's, the offsets walk equals the write-and-pad walk, unchosen tensors stream verbatim,
  and the self-test pins types, copied bytes and the metadata slice.
- No secrets, no URLs, no paths outside the repo in the diff (the only absolute-ish strings are in the report
  prose and test metadata names); scratch defaults stay in-repo. Commits: one per step/finding, staged files
  match each message, no Co-Authored-By / Claude-Session / Assisted-by lines anywhere in 63c8b66cc..HEAD.
- Docs: the SETTINGS row (docs/SETTINGS.md:780) states default-off, the alias, `R > 2` staying generic, and the
  proof lines; the CHANGELOG bullet (1.2.9 draft) matches the behaviour. `q6k_mmv_enabled()/taken()` are public
  but not yet called by the engine - additive, and the manager's step-4 smoke is the first caller.

## For the manager (GPU - the REPORT's 1-6 and FIX-REPORT's 0 unchanged, plus this round's M1)

1. sm_75 and sm_61 CUDA builds + the HIP build with hip_syntax_check / tools/test_hip_compat.py (ROCm, outside
   this worktree).
2. `ctest -R ds4_q6k_mmv_test` (the block exists only in a GPU configure; the binary is host code and passes
   here standalone).
3. `ds4_q6k_mmv_bench` at 7168 2048, 2048 7168, 7168 7168, 1536 7168 **and 7168 2047** (the odd n exercises the
   partial-row guard - this round's M1; optionally 512 256 for the dead-lane clamp) on the T4 and the P40:
   "0 of ... outputs differ", `mmv launches taken: > 0`; record the SETTINGS us/GiB/s rows only from a bench
   built at or after 5016b8765.
4. ON/OFF identical-answer smoke on a Q6_K-dense pack (`SAGUARO_DS4_Q6K_MMV=1` vs unset; the first-run INFO line
   and `iq::q6k_mmv_taken()` prove the arm ran), then the house card checks.
5. The 280 GB copy + `tools/ds4/requant_q6k.py` (start `--dry-run`) + pack + KL/needle + tok/s A/B.
6. Exact-but-no-win rule: default stays off, the row goes to FUTURE-IMPROVEMENTS' "may win on other cards"
   (the file is absent from this worktree - the REPORT's open question stands).
