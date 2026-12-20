VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT.md - gl0-3b-attn-prefill re-review after the FIX-FIRST pass (read-only)

Re-review of `git diff ba4dc3f9..HEAD` at 1fc232273, on top of the review committed at 036f847df (FIX-FIRST on F1). The delta since that review is exactly the four fix commits - f65cbf065 (F1: the prefill TC kernel's CUDA wmma operands), 5666ff87d (F1's inherited decode sites), ad7993fa7 (F2: the decode TC launches), b408ed3d2 (F3: the klo helper) - plus FIX-REPORT.md (1fc232273); confirmed with `git diff --stat 036f847df..HEAD` - nothing else changed. The gl0-3a part and the seven gl0-3b commits were reviewed line by line at 036f847df (manager-accepted gl0-3a at c3383767d); this review verifies the fixes first-hand and re-runs every plan-named check.

## The fixes, verified one by one

### F1 (was HIGH, the FIX-FIRST ground) - FIXED, verified correct

include/maya/kernels/glimmer_prefill_body.cuh, glm_prefill_tc_kernel's CUDA (nvcuda::wmma) branch, re-derived against the tile layout rather than taken on trust:

- QK, both passes (glimmer_prefill_body.cuh:164, :201): b is col_major from `sKV + kk*16`, ldm kTileStride. With sKV staged as tile[key * 256 + dim] (stage_tile, glimmer_decode_body.cuh:70-80; kTileStride = 256, :58), col_major b gives b(e,n) = sKV[n*256 + kk*16 + e] = K[key n][dim kk*16+e], and a(m,e) = sQ[m*256 + kk*16 + e] = Q[row m][dim kk*16+e] - the two operands read the same dim block for every kk, and the kk-sum is the full dot. The pre-fix form read K[key n][dim e] against Q[...kk*16+e] - the bug the review found. In range: head_dim is a multiple of 32 (the entry points' check), so kk*16+e <= hd-1 < 256 - the load never touches the zero-padding past hd.
- P x V (glimmer_prefill_body.cuh:229-231): b is now row_major from `sKV + tt*16`, ldm unchanged: b(k,n) = sKV[k*256 + tt*16 + n] = V[key k][dim tt*16+n], against a(m,k) = sP[m*16+k] = P[row m][key k] - the product is the intended O[m][tt*16+n] += sum_k P(m,k) V[k][...]. The key and dim indices are no longer swapped.
- Both patterns are exactly the tree's tested CUDA convention: glmd_batch.cu:786-787 (QK's col_major kf from sK + ... + k, carrying the same +k dim offset as qf) and :825-827 (P x V's vf row_major from sK + kk*kWmW + nt*16). The file's HIP branch and the CPU twin were already correct and are untouched by the fix.

The inherited decode sites are fixed the same way, verified in the same read: include/maya/kernels/glimmer_decode_body.cuh:220, :256 (QK's b `+ kk*16`, both passes) and :284 (P x V's b row_major). All eight launch sites of the four kernels grep consistent (src/kernels/cuda/glimmer_attn.cu:188/195, src/kernels/cuda/glimmer_prefill.cu:134/142, models/glimmer/kernels/glm_attn.cu:354/361/401/409) - no stale launch remains anywhere.

### F2 (was MEDIUM, inherited, disclosed) - FIXED, verified

src/kernels/cuda/glimmer_attn.cu:188-189 and models/glimmer/kernels/glm_attn.cu:354-355 now launch `<<<dim3((unsigned) units, (unsigned) splits), 32, 0, stream>>>` - grid.y carries the split (the kernel reads `split = blockIdx.y`, glimmer_decode_body.cuh:154) and the block is the 32-lane warp the lane math assumes (threadIdx.x as lane, :152; every sync in the kernel is `__syncwarp`, :173/201/225/231/261/290/302 - no block-level sync needs more threads). Guards unchanged and sufficient: units <= INT32_MAX, splits <= 65535 (grid.y's limit) at both sites, and splits is already capped at kGlmMaxSplits = 64 (glimmer_splitk.hpp:34) at entry. The warp paths right below were already correct and are untouched.

### F3 (was NIT) - FIXED, verified

src/kernels/cpu/glimmer_prefill.cpp:73 now calls `glm_prefill_klo(p, window)`; the helper (include/maya/kernels/glimmer_prefill.hpp:54-58) is the identical formula (`window <= 0 -> 0`, else `max(0, p - window + 1)`), so no behaviour change - confirmed by the CPU tests re-running with the exact REPORT counts. All four consumers of the valid range - the shared CPU twin (:73), the family's INT4 twin (glm_attn_cpu.cpp:313) and both device bodies (glimmer_prefill_body.cuh:55, :113) - now compute it through the one helper, which is what the helper's contract says.

### F4 (the deviation, manager's ruling) - unchanged, correctly so

Not a FIX-FIRST ground and not coder-actionable, per the review at 036f847df: the plan's test bullet "CPU reference vs goldens at chunk 64 / 512 / 2,048 / 4,096 and prompt lengths across the window edge" is done in substance - glimmer_prefill_parity runs the CPU twin against an independent naive exact-softmax reference (written from the mask documents, not the library's code paths) at exactly those chunk numbers, the window-edge lengths (W-1 / W / W+1 / 2W / 2W+5) and the real 2,048-window crossing (L=2,100 > W); glm_prefill_ref_test holds the same twin to llama.cpp's golden attn_out on the tiny model. The literal goldens at 512/2048/4096 are infeasible on the 40-token sha256-pinned tiny fixture (tests/fixtures/glimmer/manifest.json); fixture-extension is a scope decision. FIX-REPORT.md re-flags it for the ruling; I keep the prior ruling - row 5 done in substance, the ruling stays open for the manager (below).

## The plan's required checks, re-run first-hand by this review (all green, CPU only)

- CUDA sm_75 build (the plan's nvcc): the three touched TUs force-recompiled (their objects deleted from scratch/build-cuda-gl03b, configured -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75): glimmer_prefill.cu, glimmer_attn.cu (maya_kernels) and glm_attn.cu (glimmer_kernels) compile clean for compute_75 - no warning names any touched file (the `stamp_cc` lines are the build wrapper's closure notices, not compiler warnings). The fix's changed lines are inside the sm_75-compiled TC body (GLM_TC_BODY = 1 at __CUDA_ARCH__ >= 700), so this build is what exercises the fixed code.
- HIP syntax check, gfx1201: `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` - 93/93 over the default src glob (includes glimmer_prefill.cu) and 1/1 for models/glimmer/kernels/glm_attn.cu passed explicitly, all clean. (The fix touched only the CUDA `#else` branches; the HIP preprocessor excludes those lines, so the check covers the whole files - the CUDA build above is what compiles the fix.)
- glimmer_prefill_parity: 86 checks, 0 failed (30.9 s) - the plan's chunk numbers, the window-edge lengths, the 2,048-window crossing, the refusals.
- glm_prefill_ref_test: 15 checks, 0 failed, worst rel 2.23e-07 vs the 1e-5 bar - the goldens' side.
- glm_prefill_decode_test: 20992 checks, 0 failed - prefill-then-decode == decode-only, int4 and int8, over 41 positions each.
- ctest -L glimmer: 9/9 passed (the suite sweep - the decode-path regression check for the F1/F2 fixes, which touched the decode body's header and launches).
- tools/test_kernel_registry.py: 24/24 OK; tools/gen_kernel_registry.py --check: exit 0.

Every count matches the REPORT's and FIX-REPORT's claims exactly. No GPU, engine or nvidia-smi run: compile-only builds and CPU tests only.

## Findings by severity

No open code findings - F1, F2 and F3 are fixed and verified above; I found nothing new in the fix delta (the four commits touch six files, all read line by line; no test changed, no assertion weakened, no new thread/lock, no new path outside the repo, no secret). The only open items are the manager's:

1. F4 - the ruling, requested explicitly (the prior review and FIX-REPORT both ask for it): accept the substance (the parity's independent reference + the tiny-model golden), or scope the fixture extension (new goldens via tools/glimmer/goldens.py run --tokens N + a manifest change). Either way no code change on this branch.
2. The card list (the REPORT's, updated by FIX-REPORT): the on-card TC parity is now the fixed paths' first real exercise - prefill (sm_75 + gfx1201, warp and TC vs the CPU twin / goldens) and decode TC (the operand + launch fixes were never exercised on a card either); the gfx1201 chunk/ubatch > 64 confirmation (#35129's hazard class) at the real chunk sizes; the real geometry (32 Q : 2 KV heads, head 128, chunk 2,048) and the real 2,048 window at production sizes; the real slice's G2 KL (needs the Q4_K dequantizer + the slice goldens - MANAGER-NOTE.md's still-owed line) and the long-position RoPE cosf/sinf per-backend reduction.
3. Carried, not this job's: the inherited INT4/INT8 quantise scale floor (2.72x Meta's 2^-24, glm_kv_fmt.hpp:64/105) - REPORT finding 2, a spec deviation in the manager-accepted gl0-3a, prefill==decode parity holds either way.

## What I verified clean (the brief's checklist, on the fix delta and the whole range)

- Correctness: the fix re-derived from the wmma/col_major/row_major semantics and the sKV[key*256+dim] layout (above), not taken on the commit message; the TC path's per-lane m_r/l_r registers are per-row (each lane < 16 carries its own row's max and P-sum - no shared-variable race), the padding rows are never written out (lane < gqa), a query's range [k_lo, p] is never empty, and the in-range bounds hold for every hd a multiple of 32 up to 256.
- Feature-OFF byte-identity: the F3 substitution is an identical formula (the CPU tests reproduce the REPORT's counts exactly); the device-side changes sit in compile-only branches no CPU path touches; nothing in the range modifies a decode / format / ring / store / rope behaviour, and no engine wiring exists yet (GL0 is kernels-as-libraries).
- Generated files: serve/qfn_engine.py - empty diff over the whole range; the registry header is generator-consistent (gen --check exit 0, 24/24) and the fix delta does not touch it.
- Threads / locks / stdout: no new threads or locks in the fix; tc_device_ok's static relaxed atomic cache unchanged from the accepted review; the tests are single-threaded.
- Licence (D-043): the fix delta ports nothing third-party; no llama.cpp lift, no notice owed, no Project Maya in any form.
- CFG-2: no SAGUARO_* env knob anywhere in the range.
- Commits: the four fix commits are named-path, plain-message, no attribution trailers (checked with git log --format trailers), not pushed - pushing is the manager's, and per the brief a local branch not on the remote is not a finding.
- Tests: none changed from answered to refused; no assertion weakened - the fix delta touches no test file; all three test binaries are pure additions from earlier commits.
- REPORT + FIX-REPORT claims: every claim in both checked out - the four commit mappings, the two build-check results, all test counts, the guard claim (splits capped at kGlmMaxSplits = 64 at entry plus the 65535 grid.y guard), and the F4 re-flag.

## Plan conformance

| # | Item (PLAN-gl0-3b-attn-prefill.md + the binding refs it names) | Status |
|---|---|---|
| 1 | Local layers: tiles with the 2,048 window mask over the prompt scratch + the conversation's ring | done (197cbad80, 0031f8f2d) - window-masked tiles over the resolved two-span views; the golden test drives the ring and the host+VRAM global store; the scratch/ring production layout is GL1's, documented (REPORT deviation 2), consistent with the accepted gl0-3a view contract |
| 2 | Global layers: tiles reading INT4-g32 (default) + INT8 (setting) K/V written by the same quantise as decode | done (0031f8f2d) - glm_kv_prefill routing + glm_int4_prefill over the family loader into the shared bodies; glm_prefill_decode_test appends through the decode's own append and holds prefill==decode in both formats (20992 checks) |
| 3 | Arch paths: sm_75 FP16 TC, sm_70 WMMA, sm_61 FP32, HIP WMMA gfx11/12 (#35129 chunk/ubatch > 64), FMA fallback; shared vs Glimmer-only per DESIGN-glimmer-shared.md | done (73955274c, 0031f8f2d) - the CUDA TC operand bug (F1) is fixed and verified (f65cbf065 + 5666ff87d) and the decode TC launches (F2) fixed (ad7993fa7); the warp FP32 path covers sm_61 + the FMA fallback on every class; the registry carries attn_prefill (cuda mma_f16 + hip wmma_gfx11/12 + portable FP32); the per-tile key loop is the #35129 mitigation, its on-card confirmation the manager's |
| 4 | Inputs: gl0-3a merged first; llama.cpp (MIT) read for notes only; our QFN native_flash_attn / IK2 window paths read | done - the branch sits on c3383767d (the gl0-3a tip); no lift, so no notice owed (D-043 clean) |
| 5 | Tests: CPU reference vs goldens at chunk 64 / 512 / 2,048 / 4,096 + prompt lengths across the window edge | done in substance (197cbad80, bf3cd9ea0, 0031f8f2d) - the parity's independent naive reference runs the plan's chunk numbers + the window-edge lengths + the real 2,048-window crossing; the golden pins the same twin at tiny scale; the literal goldens at 512/2048/4096 are infeasible on the 40-token sha256-pinned fixture - F4 stays open for the manager's explicit ruling (a scope decision, not a coder item) |
| 6 | Tests: prefill-then-decode == decode-only on the CPU reference; both K/V formats | done (0031f8f2d) - 20992 checks, 0 failed, INT4-g32 + INT8-g32, re-run green after the fixes |
| 7 | Rules: no GPU runs, no card time, card checks the manager's | done - CPU-only verified first-hand again; the REPORT lists the card items, FIX-REPORT updates the list |
| 8 | Rules: CUDA sm_75 build + gfx1201 HIP syntax check must pass | done - re-run first-hand by this review after the fixes: the three touched TUs compile clean with the plan's nvcc for compute_75; the HIP check is 93/93 + the family kernel 1/1 |
| 9 | Rules: one CMake target per library, tests in ctest; no SAGUARO_* knobs (CFG-2); minimal comments | done |
| 10 | Rules: commit named paths only, plain message, no attribution, no push | done - the four fix commits verified named-path, plain, no trailers, not pushed |
| 11 | REPORT: what was built, tests run with results, what the card checks must prove later | done (d3b7ef56a, 7415bc3e2) + FIX-REPORT.md (1fc232273) for the fix pass - every claim in both re-verified above |

No item is absent and nothing is put off by the coder; the only open item is the F4 ruling, which the prior review already ruled not a FIX-FIRST ground and which needs the manager's scope decision either way. The verdict is MERGE-WITH-NITS on that one open item plus the manager's card list - the code itself carries no open finding.

Rules checked: none touched (no plans/ dir and no SPEC-saguaro.md in the tree - plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md both absent; the plan's own binding rules - D-043, CFG-2, no-GPU, the two build checks, named-path commits - verified directly as above).

## Review hygiene

Read-only: REVIEW-RESULT.md is the only file written (and committed, named-path, the house pattern from 036f847df); no code, plan, config, test, fixture or report edited; nothing else committed. Every plan-named test re-run first-hand, one at a time, CPU-only (glimmer_prefill_parity; glm_prefill_ref_test; glm_prefill_decode_test; the ctest -L glimmer sweep; test_kernel_registry.py; gen_kernel_registry.py --check); the two build checks re-run first-hand (the CUDA sm_75 force-recompile of the three touched TUs with the plan's nvcc; the gfx1201 HIP syntax check over the default glob and the family kernel). No GPU, no engine, no nvidia-smi. Relative paths only (the two toolchain paths are the plan's own, in the commands the harness names); build dirs are the coder's, under the gitignored scratch/, reused and up to date; no cd, no git stash, no pkill/pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A. No BLOCKED.md: nothing blocked - every step this review owes was runnable here and was run.