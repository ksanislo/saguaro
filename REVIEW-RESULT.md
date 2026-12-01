# REVIEW-RESULT - L0 (Ling-3.2-air's engine builds in this tree), round 1

FIX-FIRST

The port's two recorded compile breaks are genuinely fixed and the branch is clean on every standing
check I could re-run here, but the one new symbol the engine needs - `iq::mv_heads` - is adapted with
the wrong stride units, and every head after the first writes its output into the previous heads'
memory. The engine would serve silently wrong answers, which is exactly what this branch exists to
enable, and nothing in the tree tests that symbol. Verdict: FIX-FIRST, on one finding.

Reviewed: `git diff 8ef6252c1c080a37963c6f09287c69c39261c5cd..HEAD` (6 commits, 13 files, +441/-65;
the code is 4 commits, 12 files, +203/-65 as REPORT-l0-ling-build.md says) against
PLAN-l0-ling-build.md and REPORT-l0-ling-build.md. My runs are in `scratch/r4-*` (logs, `r4_bytecheck.py`).

## Blocker - the mv_heads adapter's `y` heads advance in bytes; the stride is float elements

`src/ling/ling_ds4_compat.cu:29-30` offsets each head's output with byte arithmetic on `b.y`
(`(float*)(const uint8_t*)b.y + h * y_stride`), but `y_stride` is in **float elements**, not bytes:

- the kernel the engine's callers were written against adds it to a `float*`:
  `b.y += (size_t) blockIdx.y * y_st` (`v1.1.84:src/ds4/ds4_iq.cu:1553-1554`, same in this tree's
  `src/hy4/ds4/ds4_iq.cu:1360`);
- the tree's own equivalent jobs form does the same: `j.y = y + (size_t) h * ldyh` where the very
  same `ldyh` value is passed to `mv_heads` as `y_stride` two lines above
  (`src/hy4/hy4_model.cu:5543` vs `:5556`) - the two forms are kept bit-equal by `hy4_experts_test`;
- Ling's own jobs: `kb.y = gp.q_abs` with `ycs = KL` and `y_stride = KL` (`src/ling/ling_model.cu:2126-2127`),
  `vb` likewise (`:2140-2142`), and the W-token pair (`:4107-4108`, `:4129-4130`) - element counts throughout.

So head h lands at `b.y + h*y_stride/4` floats instead of `b.y + h*y_stride` floats: the write stays
inside the buffer (no crash) and each head's KL floats overlap the previous heads', so the MLA k_b /
v_b outputs - the attention KV every decode token reads (`gp.q_abs` into `mla_dec_wmma`,
`ling_model.cu:2132`) - are garbage from head 1 on. The adapter gets `xd` right (:28, float* +
element stride) while converting `y` to bytes (:29-30) - internally inconsistent. The claims that
hide it are wrong too: "the strides in bytes" (`ling_ds4_compat.cu:24`), the doc copied into
`src/ling/ds4_iq.cuh:12-15`, and the report's "the same kernels, the same bits"
(`REPORT-l0-ling-build.md:54-55`, `:214`); `v1.1.84:src/ds4/ds4_iq.cuh:166-167` qualifies only
`w_stride` with "(bytes)" - the kernel's per-member pointer arithmetic is the contract. Nothing catches
this: no test in `tests/` references `mv_heads` (grep clean over the four ling tests;
`hy4_experts_test` exercises the *nested* kernel, which `saguaro-ling` does not compile), and no
end-to-end Ling run was done (REPORT open question 5). One-token fix: `j.y = b.y + (size_t) (h0 + i) * y_stride;`
plus the comment correction (w/xq bytes, xd/y float elements). It cannot be proven by a build alone -
it needs the first real call compared against a reference (a host-side unit test of the adapter, or a
seam-parity run), which is the test this change should have landed with ("tests that really exercise
the change").

## Verified here - the rest of the port holds up

- **src/ds4 is byte-for-byte DeepSeek's**: `git diff 8ef6252c1..HEAD -- src/ds4` is empty; the only
  other source change is `src/hy4/ds4/ds4_iq_cpu.cpp`, and I re-checked the report's central claim
  independently: all 53 added lines are byte-equal to lines of `v1.1.84:src/ds4/ds4_iq_cpu.cpp`
  (0 misses, `scratch/r4_bytecheck.py`), all inside the four `#ifdef MAYA_LING_SWIGLU` regions
  (`src/hy4/ds4/ds4_iq_cpu.cpp:1600-1631`, `:1651-1657`, `:1666-1671`, `:1752-1758`), none removed,
  and `MAYA_LING_SWIGLU` is defined nowhere but `saguaro-ling`, `ling_mixed_gu_test` and
  `ling_gu_clamp_test` (`CMakeLists.txt:1172`, `:1194`, `:1722`) - so the ds4/hy4/mm3/ik2 objects are
  the same code with the feature off. (The report's 136,807-line preprocess check I verified
  structurally, not by rerunning -E.)
- **Header routing**: `src/hy4/hy4_lane.hpp:15` reads the nested copy through its own folder; the
  engine's files find `src/ling/ds4_gguf_cpu.hpp` / `src/ling/ds4_iq.cuh` in their own folder first;
  `src/ds4/ds4_iq.cu:3` keeps its own header; no TU of the ling target reaches both copies of the
  gguf header (grep of every `ds4_gguf_cpu`/`ds4_iq.cuh` include in the tree), so the base's
  redefinition break is genuinely gone, not papered. The two `ds4_par_exp.h` copies are identical
  (diff at base and HEAD: empty).
- **Tests, run one at a time at this HEAD** (binaries in `scratch/l0-cfg`, timestamps checked against
  each target's TU - no ling/DS4 target's compiled content changed after its build):
  `ling_unit_test` ALL PASSED; `ling_gu_clamp_test` 480 cases 0 differ (this test compiles the very
  file+define the engine links - the two extra defines the engine passes touch no line of that file,
  grep clean - so the CPU hooks really are exercised); `ling_kernels_test` ALL PASSED;
  `ling_mixed_gu_test` PASS (0 failures); `ds4_iq1_rows_test` 36/0 under both `DS4_IQ1_PDEP=0/1`;
  `ds4_mx_rows_test` 74,392 values 0 differ; `tools.test_setup_ling` 33 OK (1 skip);
  `tools.test_docs_new_engines` 7 OK. `saguaro-ling` prints its usage line. Every number matches the
  report.
- **The gate**: all five ling targets are in the CUDA config's `all` (`ninja -t query all`);
  the offer verified live - `family_unavailable("ling", …)` = None / None / `LING_HIP_PENDING` /
  NO_ENGINE-Metal for None/cuda/hip/metal (`saguaro.py:8989-8996`), `check_pc`'s arm kept
  (`saguaro.py:1834-1839`), docs consistent (docs test green).
- **Standing checks**: `serve/qfn_engine.py` and `engines/` absent from the diff, and
  `tools/saguaro/extract_qfn_engine.py` regenerates it byte-identical (153 definitions; the tree stays
  clean after my run). No new locks, threads or stdio in the diff (added state is `thread_local`
  buffers only); no path outside the repo and no secret in any added line (grep clean); no stale
  `LING_PORT_PENDING` reference in live code (records only); `saguaro.py:814`-area and
  `FIX-REPORT*.md`/`REVIEW-RESULT.md` round-3 records left as-is, as the report says.
- The HIP syntax check the plan names could not be run in this worktree (needs ROCm's clang outside
  it; `third_party/llama.cpp` absent), and the branch says so plainly and keeps AMD refused
  (`saguaro.py:812-820`) - honest, per the report's owed-run recipe.

## Nits

1. `REPORT-l0-ling-build.md:105-109`: "a plain configure's all holds no ling target … the whole block
   sits behind the GPU condition" - true of the five, but `ling_gu_clamp_test`
   (`CMakeLists.txt:1720-1724`) sits behind `MAYA_NATIVE_EXPERTS` (`:1592`) + `MAYA_CPU_X86`, not a
   GPU condition: a CPU-only x86 configure *with* `MAYA_BUILD_TESTS=ON` now builds and ctests a
   ling-named test (the reconfigure I checked only lacked it because tests are OFF by default). The
   test is CPU-only and green, so no harm - but the stated reason is wrong.
2. No test exercises `mv_heads` at all - see the blocker; the fix should land with one.
3. `src/ling/ling_ds4_compat.cu:15` hardcodes `kHeadBatch = 8` duplicating `kMaxJobs`
   (`src/ds4/ds4_iq.cu:1352`), which can drift silently; `mv()` batches internally anyway
   (`src/ds4/ds4_iq.cu:2579`), so the outer loop could go.
4. `tools/ling_fit.py:298/310/313/315/326/333` still say `maya-ling` in refusals that the lifted gate
   makes reachable on NVIDIA (report OQ4) - naming.
5. The Models page lists the three Ling sizes on AMD PCs (`serve/model_pull.py:44-53` reads no
   backend; report OQ2) - the setup still refuses before any download.
