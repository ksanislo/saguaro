VERDICT: MERGE

# REVIEW-RESULT - nc-n0-8 (NemoChonk N0.8: the CPU lane), at e069d8309

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (42 commits, all by Ken
Sanislo, no attribution trailers, no upstream, clean tree verified) against PLAN-nc-n0-8.md,
REPORT-nc-n0-8.md and the refs the plan names (ref/PLAN-nemochonk.md section 7 row N0.8 at :319, the
section-6 row at :195, DECISIONS-ken D-043, the plan's MANAGER NOTE and NC BAR). The range's first 39
commits are the already-reviewed n0-1 + n0-7 chains (the n0-8 step 0 merge 532041b25 takes exactly
16db01c3a + 81f7ea668, the ninth review's MERGE-WITH-NITS tip - parents verified). The job's own delta
is 532041b25..HEAD: 2 commits, 6 files +946/-1 - models/nemochonk/{CMakeLists.txt, moe/moe_cpu_lane.hpp,
moe/moe_cpu_lane.cpp, moe/moe_lane_kern.inc, tests/moe_cpu_lane_test.cpp} + REPORT-nc-n0-8.md.

## The change, checked

The lane (moe_cpu_lane.hpp/.cpp + moe_lane_kern.inc) is the CPU seat for the RAM experts' rows: MXFP4 /
Q2_K / IQ3_S over 1..8 activations and a row window, tiers scalar / avx1 / avx2 / avx512. The
bit-identity design holds up under reading: the tier-specific part is only the MXFP4 32-block exact int
dots (decode32's pshufb LUT is byte-identical to ggml-common.h:1126-1128's kvalues_fp4 -
0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12; the lo/hi nibble orientation matches moe.hpp's wcode32
:331-334 and the core's MXFP4 decode :279-282; |D| <= 32*12*127 = 48768, exact at every width), and
the f32 epilogue + block-order accumulation are one baseline noinline finish (finish_mx
moe_cpu_lane.cpp:48-56 - `(float)D[b] * (ad[b] * ws)` summed in f32 in block order == moe.hpp's
wblock32 :345-352 + qrow_dot :398-405 op for op, relu2_one :184-188 for the up). Q2_K / IQ3_S take the
core's qrow_dot on every tier (moe_cpu_lane.cpp:182-192), so their tier-invariance is by construction.
The reductions I hand-verified lane-by-lane (the tiers cannot execute here - this box is AVX1-only, the
test's own output says "this CPU's lane tiers: scalar avx1"): the NL_512 madd/shuffle-0xB1/0x4E tree
(4 group totals summed - exact ints, any order the same), the NL_256 two-madd + hadd-hadd + 128/128 add
(every product counted once - I traced the duplicate-half cancellation), the NL_128 4x8-chunk hadd tree,
the NL_512 decode's zero-extended upper lanes (harmless - only the low 32 B stored), the E8M0 byte at
blk[0] and the 17-byte block stride everywhere (kBlockBytes :33, row kernel, finish, the test's
34-byte known-answer row). No OOB: the last block's 16-byte decode load ends exactly at the weights
buffer's end; the activation loads end at the codes' end; Dstack is 8 KB with a heap fallback
(moe_cpu_lane.cpp:194-200) checked before use. The guards (:166-175) all fire before any dereference
(the test passes nullptr weights/activations into throwing cases). detect() (:83-119) is the standard
CPUID + XGETBV gate (leaf-0 bound, OSXSAVE+AVX+YMM for avx1, FMA+AVX2+XCR0 0xE6+F+BW bits for avx512;
the avx1 tier's SSSE3 gate matches the pshufb the kernel uses). No locks, no threads (the two function
statics are C++11 thread-safe), single-threaded test, no stdout-interleaving surface. maya_warnings is
-Wall/-Wextra only - no -march/-ffast-math anywhere near nemochonk_moe (CMakeLists.txt:256-264), so the
"baseline build gives the core's bits exactly" claim is structurally true here and the test's memcmps
are meaningful. The test (moe_cpu_lane_test.cpp) exercises the change for real: 1055 checks - every
tier the CPU runs vs scalar and vs the core's expert rows bit for bit (MXFP4/Q2_K/IQ3_S, nt 1..8, three
row windows, clamp 16/4, small/zeroed/negative-first-max activations, the down over the up's own
outputs), a known-answer MXFP4 row (orientation, E8M0 127 -> 0.5, the -384 * (2.0*0.5) step, the relu
of a negative, the clamp saturation), the default tier, 12 guard throws, and the tiny-mx blk.2 experts
through moe_forward's own picks with acc bit-exact in the (t, j) order (ids ascending == moe_forward's
(e, t, j) sum order - moe.hpp:520-530). CMake: one library target grows moe_cpu_lane.cpp, the test is
registered with FIXTURES_REQUIRED nemochonk_fixtures (models/nemochonk/CMakeLists.txt:55-59) - one
target + ctest, as the plan binds.

## Tests re-run myself (CPU only, CUDA_VISIBLE_DEVICES=, TMPDIR=$PWD/scratch/tmp, fresh build dir, logs scratch/n0-8-review-*)

- fresh configure + full build: rc 0, 275 steps, 0 warnings (the report's 270 was its tree's state;
  both clean).
- nemochonk_moe_cpu_lane_test: 1055 checks, 0 failed - the report's exact figure; tiers scalar + avx1.
- nemochonk_moe_parity_test: 11514/0 - the report's figure (the core's pinned numbers untouched).
- nemochonk_moe_fake_test 73/0, nemochonk_moe_ggml_test 325/0, nemochonk_ref_test 122/0,
  nemochonk_fixtures rc 0 - all the report's figures.
- CUDA: nvcc 13.1.115 -arch=sm_75 -std=c++17 -Xcompiler -Wall,-Wextra -I models -I third_party/ggml
  -I include -c models/nemochonk/moe/moe_gpu.cu: 0 warnings 0 errors, object 939,456 B - the report's
  exact figure (build only, no GPU run).
- HIP: tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16: 91 of 91 clean - the report's figure
  (the brief's sanctioned toolchain trees; the lane adds no HIP source).
- tools/check_env_ban.py: OK - 3116 reads, all in the allowlist (2263 pairs) - the report's figure;
  no SAGUARO_* read added (CFG-2; the only grep hit in models/nemochonk is the hpp:15 comment saying
  there is none).

## Findings

No correctness bugs, no FIX-FIRST item. Severity-ordered, all INFO:

- I1 (execution coverage, disclosed and owed): this host runs only the scalar + avx1 tiers, so the
  avx2 / avx512 bodies compiled but never executed here; their bit-identity rests on the structural
  argument above + my hand-verification of every reduction + the avx1 tier's bit-exact run. The report
  places it as card-check obligation 1 (re-run the lane test on mortar, no code change) - correct
  disposition, not a coder gap: no wider-ISA host exists in this worktree's reach.
- I2 (the IQ rows' vs-core check is constructive, disclosed): for Q2_K / IQ3_S the lane calls the
  core's qrow_dot directly (moe_cpu_lane.cpp:182-192), so the lane-vs-core memcmp there proves the
  dispatch / window / nt plumbing, not new arithmetic - the real IQ coverage is nemochonk_moe_parity_test
  against llama.cpp 3ea58b12 (11514/0, re-run green). The report says exactly this ("the lane's IQ path
  IS the core's arithmetic - vector IQ rows are a follow-up"); the row's "IQ rows" (ref/PLAN-nemochonk.md:319)
  are served - correct bits, all tiers - and the vector IQ kernels are N0.11 tuning per the report.
- I3 (comment volume vs the plan's "minimal comments"): the new files carry the family's dense
  policy-comment style (moe_cpu_lane.hpp:1-16, moe_lane_kern.inc:1-16), matching moe.hpp / DS4 throughout;
  read with the family, not a deviation. No behaviour surface.
- I4 (report's build-step count): the report's "270 steps" vs my fresh build's 275 - build-tree state,
  both rc 0 / 0 warnings; noted only so the figure's mismatch is on the record.

Feature OFF unchanged by construction: the job's delta is additive under models/nemochonk (one library
TU + one test target); over the whole range serve/ include/ src/ engines/ carry a 0-line diff (verified
git diff --stat), so the generated serve/qfn_engine.py is untouched and no generator run is owed;
nothing outside the family links nemochonk_moe (grep clean). No test weakened or inverted: the lane test
is a pure addition; no existing test file changed in 532041b25..HEAD. D-043 verified: src/nemochonk and
src/qwen4moe are absent from the tree and their commits are not ancestors of HEAD (5047a225e etc.
checked - not-ancestor); the lane's provenance is the repo's own DS4 pattern + third_party/ggml's MIT
grid (kvalues_fp4 re-read at source). No paths outside the repo in the code (grep clean; the report's
/opt/llm/models goldens path is the plan's own NC BAR citation, disclosed, not read here), no secrets.
Commit hygiene: 538c4dce5 (5 named files, all under models/nemochonk) + e069d8309 (the report) - plain
messages, no attribution lines, named-path adds, no push.

## Plan conformance

| # | item (PLAN-nc-n0-8.md + the refs it binds) | state |
|---|---|---|
| 1 | Base int-p3d; job per ref/PLAN-nemochonk.md:319's N0.8 row (DS4 ds4_mx_kern.inc tiers for the latent expert shape, no gate, relu^2, AVX1 / AVX2 / AVX-512, IQ rows, bit-identical across tiers) | done (538c4dce5) - tiers + relu^2 up + no gate + IQ rows + the shared-finish bit-identity; scalar/avx1 executed bit-exact here, avx2/avx512 hand-verified + owed execution on a wider-ISA host (I1) |
| 2 | LICENCE D-043: MIT sources only; never read/clone/copy/port Maya's nemochonk / qwen4moe paths | done - the lane is the repo's own DS4-pattern code + the tree's ggml grid; the Maya paths absent from the tree and not ancestors of HEAD (verified) |
| 3 | No Saguaro-made quants; the published GGUFs as offered, no requantizing | done - the lane consumes the published GGUF bytes as they are (E8M0 / f16 scales decoded, never re-rounded); activations arrive via the caller's act_quant (the golden's rules), the lane quantises nothing itself (moe_cpu_lane.hpp:8, REPORT:107-109's card check stands) |
| 4 | N0 = libraries with CPU parity tests and the fake backend; no runtime dependency, no GPU, no card time | done - static library + CPU tests only; no engine/serve/runtime surface (0-line diffs); no GPU touched by this review or the job |
| 5 | CUDA sources must compile (nvcc sm_75) | done - re-run by this review: 0 warnings 0 errors, object 939,456 B (the report's figure) |
| 6 | HIP -fsyntax-only for gfx1201 where you can | done - re-run by this review with the brief's sanctioned trees: 91 of 91 clean (the report's figure) |
| 7 | Code under the family's library location (models/nemochonk), one CMake target, tests in ctest | done - nemochonk_moe grows moe/moe_cpu_lane.cpp; nemochonk_moe_cpu_lane_test registered (FIXTURES_REQUIRED + LABELS) |
| 8 | No SAGUARO_* env knobs (CFG-2) | done - grep clean (one comment); check_env_ban re-run OK (3116 reads) |
| 9 | Minimal comments | done as the family reads it (I3) |
| 10 | REPORT-nc-n0-8.md: what was built, tests run with results, what the card checks later must prove | done (e069d8309) - all three sections present; every figure re-verified by this review |
| 11 | Commit named paths only, plain message, no attribution lines, no push | done - 538c4dce5 + e069d8309 verified; no upstream |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree - verified; the
job adds no runtime/engine/spec surface; the plan's own D-043 + CFG-2 + NC BAR rules verified directly
above). tools/review_lint.py run on this file: OK.

## GPU / manager buckets

No GPU tests exist for this job (the lane is CPU-only; no device source changed - the nvcc sm_75 record
stands as re-verified). What the manager owes, per the report's list, all re-affirmed by this review:
(1) the avx2 / avx512 bit-identity execution on a wider-ISA host (mortar); (2) the NC BAR real-weight
parity on the published files (the goldens live outside this worktree - /opt/llm/models/... per the
plan's NC BAR - the manager's fetch); (3) the no-requantize verification on a real file's expert
tensors; (4) the aarch64 scalar-build confirmation (this box is x86); (5) speed remains unclaimed -
N0.11 / N1.2's.