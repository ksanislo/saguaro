VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - nc-n0-fixes (the Mac's NemoChonk N0 review fixes), at c6194b667

Read-only review of `git diff c6823bbd27fa29cb0ed486c56b12f25f3c08cc26..HEAD` (eight commits: the seven
plan steps, one commit each, plus the report c6194b667) against PLAN-nc-n0-fixes.md and REPORT-nc-n0-fixes.md.
19 files, +350/-71: models/nemochonk/** (kernels, loader, moe, mtp, tests, CMakeLists) and two tools/
fixture writers. Nothing under serve/, engines/ or src/ moves, so the generated serve/qfn_engine.py and the
engine surface are untouched. All commits by Ken Sanislo, no attribution trailers (verified over the range),
no push, clean tree. Every check the plan names that is runnable here was re-run by this review first-hand
(CUDA sm_75 build with nvcc 13.1, the brief's HIP syntax check, the CPU test modules); nothing that touches
a GPU was run or built-then-executed.

## The fixes, checked in full context

1. **B1 (2aa06f0e1) - dsa.cu topk_kernel shared state.** `prefix`/`mask`/`remaining` (dsa.cu:138-143) are now
   `__shared__`, initialised by every thread with an unconditional `__syncthreads()` before the radix loop;
   thread 0's updates sit inside the pass's existing syncs (write at dsa.cu:152-164, the closing
   `__syncthreads()` at dsa.cu:165 orders the next pass's reads and the post-loop read at dsa.cu:167). The
   two early returns (dsa.cu:125, 131) are block-uniform (`t = blockIdx.x`), so no barrier is left dangling.
   Static shared use stays near 21 KB (hist 1 KB + five 1024-entry int arrays), inside the 48 KB limit. The
   new card test (tests/dsa_topk_launch_test.cu) drives `topk_device` through a real `<<<T, 1024>>>` launch
   against `select_picks` over n in {2047..65536}, ties and constant rows; the CMake seat
   (models/nemochonk/CMakeLists.txt:222-236) builds it only under a backend, labels it `nemochonk-device`,
   and the HIP arm sets LANGUAGE HIP like the family's other .cu. The blockDim=1 CPU test is kept and passes.
   The report's explanation of why the CPU harness cannot see the race is correct: tests/device/cuda_runtime.h
   defines `__shared__` to nothing (cuda_runtime.h:26) and runs one thread, where shared and local are the
   same object. The "fails before the fix" claim is a prediction only - no card run happened here or by the
   coder; it is the first item of the manager's card list.
2. **S7 (2629a0ce9) - router non-finite guards.** Device: the `wi < 0` fallback (moe_gpu.cu:467-472) runs in
   thread 0 after the warp reductions and before `taken[wi]`, reading the block-uniform shared `taken[]`;
   `wi` can only stay -1 if every expert is taken, which needs k > ne - and the device entry rejects that
   (moe_gpu.cu:673 `k > ne` throws), with k <= 16 for the `picks[16]` array. CPU: `bi = ne` sentinel plus the
   same lowest-untaken fallback (moe.hpp:215-226); the CPU layer is stricter still    (moe.hpp:719 rejects
   `k >= ne`), so `taken[bi]` is always in range on every shipped path. Normal rows are untouched: strict `>`
   picks the same maxima, ties to the lower index as before. The three new router_rules cases (all-NaN,
   all--inf, mixed; moe_parity_test.cpp:250-265) pin both ends' agreement.
3. **S8 (a35e5ef2a) - MQA np=0 row.** mqa_merge_kernel zero-fills and returns when `m == -HUGE_VAL`
   (mqa.cu:120-124), which happens exactly when no split contributed a finite max (empty prefix), matching
   the host entry's `n <= 0` zero-fill (mqa.cpp:47-50); a finite-max row takes the old path unchanged. The
   new np 0 / 5 / 8 case (mqa_device_test.cpp:159-163) runs the kernel one thread at a time against the host
   and prints its own line - 10 checks, 0 failed (re-run here).
4. **S6 (d9ed63f8d) - router renorm.** `RouterArgs` gains `renorm` at the struct's end and the launch fills
   it last (moe_gpu.cu:417, 699) - the aggregate initialiser order matches. The kernel divides only under
   `if (a.renorm)`, in route_weights' own order (moe.hpp:241-245: f64 sum, f32 clamp at 2^-14, divide, then
   scale), so renorm=false now yields probs*scale on device as on the CPU, and renorm=true is bit-identical
   to the old device path ((wv/den)*scale, same float ops in the same order). renorm defaults true
   (moe_types.hpp:72), so the default layer is unchanged. The renorm=false CHECK (moe_parity_test.cpp:279-280)
   pins the arithmetic; the kernel branch itself is compile-verified here and whole-layer card territory -
   the plan reserves card checks for the manager, and the report lists it.
5. **S1 (a34ce1243) - constexpr strncmp.** The 7-char compare is now an explicit loop (gdp_chunk.hpp:191-196),
   constexpr on every standard library. Semantics match strncmp(gcn, p, 7): all nine `p` are 7 non-null
   chars, so a short `gcn` meets its own '\0' against a non-null p[i] and breaks - no read past the
   terminator, same verdicts. The gate test's static_assert compiles and passes (re-run).
6. **S9 (4fff288ad) - expert index strides by type.** build_expert_index now takes each of up/down's stride
   from its own tensor type (gguf_loader.hpp:895-898, `quant_for(maya::ggml_type_name(...)).bytes(per)`),
   with
   per-type fit checks (899-906 - the down check now names down_name, a message improvement) and
   per-type `up_bytes`/`down_bytes` in every record. Same-quant files get byte-identical records to the old
   single-stride code. The new fixture is generated deterministically by the same seeded writer
   (goldens.py:307, tiny.py:96-99; down BF16 holds the MXFP4-decoded values, all exactly representable in
   BF16), and tiny_mixed() (loader_test.cpp:143-158) asserts the actual per-expert byte counts (up 3264 B,
   down 12288 B) - the report is right that expert_index_verify alone cannot catch a stride bug (it
   recomputes through the same builder). The pinned tiny files' sha256s are untouched (the write sits after
   the sha loop).
7. **Step 7 (38c9f352a) - check()/sync() throw.** gdp.cu, hc.cu, mm.cu, gdp_chunk.cu and mtp/mtp.cu's
   check()/sync() throw std::runtime_error with the same message instead of fprintf + std::exit(1), matching
   moe_gpu.cu's existing pattern. gdp_chunk.cu is not in the plan's list but carries the identical pattern -
   included and disclosed, reasonable. gdp_chunk.cu keeps <cstdio> for its workspace warning (the diff keeps
   the include). The only std::exit left in the family is describe_main.cpp:31, a main program (disclosed).

## Feature-OFF / unchanged-path check

No feature flags are involved; each change fires only on inputs the old code got wrong:
- dsa: blockDim=1 behaviour identical (shared == local at one thread); the fix is the multi-thread path.
- router: renorm=true (the default) bit-identical; finite rows pick identically; the fallbacks fire only on
  all-non-finite rows, where the old code wrote taken[-1] (device) or duplicated index 0 (CPU).
- mqa: the zero-fill fires only for an empty prefix, where the old code emitted NaN.
- loader: same-quant files get identical offsets/bytes; only mixed-quant files change.
- check/sync: the throw fires only on a CUDA error, the requested change itself.
The test diffs are pure additions (moe_parity_test +17, loader_test +18, mqa_device_test +6, the new card
test): no assertion weakened, no test turned from answered to refused.

## The checks re-run first-hand (logs under scratch/review-*)

Cards hidden throughout (CUDA_VISIBLE_DEVICES= for the CUDA build; no GPU program run, nothing executed that
could touch a card); nice -n 10, -j 16.

1. **HIP syntax check** - the brief's exact command (python3 tools/hip_syntax_check.py --rocm
   /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16):
   rc 0, "src/ 102 of 102, engines/qfn 82 of 82 HIP compiles clean for gfx1201", 0 FAIL. The tool's src/
   count spans src/ AND models/ (its file list rglobs both, tools/hip_syntax_check.py:139-141), so all eleven
   models/nemochonk .cu files - the eight the diff changes plus the new launch test - were syntax-checked
   through ROCm clang for gfx1201 in this run, beyond the coder's explicit five.
2. **CUDA build** - fresh configure (scratch/review-build-cuda: Ninja, Release, MAYA_ENABLE_CUDA=ON,
   CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, CMAKE_CUDA_ARCHITECTURES=75 - native detection refused
   with the cards hidden, the error names the fix) then nemochonk_kernels + nemochonk_moe + nemochonk_mtp +
   nemochonk_dsa_topk_launch_test: rc 0, 0 warnings; every changed .cu (dsa, gdp, gdp_chunk, hc, mm, mqa,
   moe_gpu, mtp) and the new card test compiled through nvcc 13.1; the test binary built and was never run.
3. **CPU build + the plan's test modules, one at a time** - fresh configure + build of the five modules and
   nemochonk_describe (scratch/review-build-cpu): rc 0, no warnings. Then, each run alone:
   - goldens fixtures (nemochonk_fixtures' own command): rc 0, writes tiny-mx-mixed.blk.gguf (4726880 B);
   - nemochonk_loader_test: 1810 checks, 0 failures - the report's figure to the digit;
   - nemochonk_moe_parity_test: 11605 checks, 0 failed - to the digit;
   - nemochonk_dsa_device_test: 31 checks, 0 failed - to the digit;
   - nemochonk_mqa_device_test: 10 checks, 0 failed, the np 0 / 5 / 8 line printed - to the digit;
   - nemochonk_gdp_chunk_gate_test: ok (the S1 constexpr gate).

## Findings, by severity

No correctness bug found; no weakened assertion; no answered-to-refused test; no lock, thread or stdout
hazard (the diff adds no threading or locking); no path outside the repo and no secret in the code (the
toolchain paths appear only as REPORT commands' arguments); commit hygiene clean (eight commits, named paths,
single author, no trailers, no push). Three nits, none blocking:

- **N1** (gdp_chunk.hpp:63): `<cstring>` is now unused - the removed std::strncmp was the file's only
  user. A leftover include; delete it whenever the file is next touched.
- **N2** (models/nemochonk/tests/dsa_topk_launch_test.cu:95): the new file has no trailing newline (git's
  "\ No newline at end of file"). Cosmetic.
- **N3** (moe.hpp:221-227, observation, unreachable): the new fallback leaves `bi == ne` when no untaken
  index exists, i.e. only when k > ne, and `taken[bi] = 1` would then write the vector past its end - where
  the old `bi = 0` default harmlessly re-picked index 0. Every shipped caller guards stricter (moe.hpp:719
  rejects k >= ne; moe_gpu.cu:673 rejects k > ne), so no path reaches it; worth a `bi < ne` guard if
  topk_row ever gains a caller without its own k guard.

## Plan conformance

| # | PLAN-nc-n0-fixes.md requirement | status |
|---|---|---|
| 1 | B1: dsa.cu topk_kernel's prefix/mask/remaining to __shared__ (thread 0 writes, __syncthreads, all read); a device test of the REAL launch shape as a CUDA test (ctest label nemochonk-device, the manager runs it), the blockDim=1 CPU test kept; REPORT explains why the CPU test could not see it (:3-7) | done (2aa06f0e1) - verified in context above; the card test builds under both backends (CMakeLists.txt:222-236, rc 0 through nvcc 13.1 here) and is registered under the plan's label; the CPU test kept and re-run (31/0); the explanation is in the REPORT and correct |
| 2 | S7: router -inf/NaN - device wi=-1 no longer writes taken[-1], CPU topk_row no longer re-picks index 0; guard both (skip non-finite, never a duplicate or OOB); tests (:8-9) | done (2629a0ce9) - both ends guarded (moe_gpu.cu:467-472, moe.hpp:215-226), no duplicate/OOB reachable (k guards at moe_gpu.cu:673 / moe.hpp:719; N3 is the unreachable residue), three new checks re-run green |
| 3 | S8: MQA device row with np=0 -> NaN; match the CPU's zero-fill; test (:10) | done (a35e5ef2a) - mqa.cu:120-124 matches mqa.cpp:47-50; the np 0/5/8 case re-run green (10/0) |
| 4 | S6: moe_gpu.cu router ignores renorm; honour it like moe.hpp:229; test with renorm=false (:11) | done (d9ed63f8d) - RouterArgs.renorm, divide-only-under-renorm in route_weights' own order, renorm=false CHECK re-run green (11605/0); the whole-layer device renorm=false run is card work the plan itself reserves for the manager, and the REPORT lists it |
| 5 | S1: gdp_chunk.hpp:191 std::strncmp in a constexpr fn - hand-roll the compare (:12) | done (a34ce1243) - explicit loop, semantics verified equal, gate test re-run ok |
| 6 | S9: loader assumes one expert quant and up==down stride; read t_up/t_down separately, size the sidecar offsets per type; test with a mixed fixture (:13-14) | done (4fff288ad) - per-type strides/fit-checks/records (gguf_loader.hpp:895-906), the mx-mixed fixture generated deterministically (goldens.py:307, tiny.py:96-99), tiny_mixed() asserts the real byte counts and re-ran green (1810/0); pinned shas untouched |
| 7 | Library check()/sync() throw instead of std::exit(1) (gdp/hc/mm/mtp.cu) (:15) | done (38c9f352a) - all four plus gdp_chunk.cu (same pattern, disclosed); describe_main's exit(2) left as a main program |
| 8 | The Metal-port items (B2-B4, S2-S5) are NOT this job: list them in REPORT as owed to the metal-unify NemoChonk step (:16) | done (c6194b667) - REPORT-nc-n0-fixes.md:100-124 lists all seven with the port order; none of them is touched by the diff |
| 9 | Commits on the local branch (the manager pushes); plain messages, no attribution lines (:17) | done - eight commits, single author, no trailers (verified over the range), no push (pushing is the manager's) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree; the diff is
family kernels, loader, tests, two fixture writers and CMake - no runtime/engine/spec surface; the plan's own
runnable checks were re-run directly by this review).

## GPU / card work owed to the manager (listed, none run here)

- `nemochonk_dsa_topk_launch_test` (ctest label nemochonk-device): the B1 regression test - the only check
  that runs topk_kernel at 1024 threads; build with CUDA or HIP and run on a card (built clean here, never run).
- The existing nemochonk-device-labelled device suites, if the manager's card flow runs them.
- The S6 renorm=false path end to end on the device (whole-layer MoE run with renorm false): the CPU rules
  test pins the arithmetic and the kernel branch is compile-verified; the device run is whole-layer card work.

## Run discipline

CPU and build only: no GPU test binary run, no engine run, no nvidia-smi or NVML load, cards hidden for the
CUDA configure/build. Stayed inside the worktree; relative paths only, the brief's own toolchain paths as
arguments to its commands. Temp files and logs under scratch/ (scratch/review-*: the two build dirs, the
configure/build/test/hip logs, the diff dump). No cd, no git stash, no pkill -f / pgrep -f; no sub-agents;
no questions asked; named-path adds only (never git add -A); no Co-Authored-By / Claude-Session /
Assisted-by lines; no push. REVIEW-RESULT.md the only file written and committed; no code edited;
tools/review_lint.py run on this file.