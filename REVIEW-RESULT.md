# REVIEW-RESULT-ci-reds-142

VERDICT: MERGE-WITH-NITS

Diff reviewed: `git diff 9cb6cab422e5c77d7732bc7107d986ccca7850fe..HEAD` (6 commits: 5 fixes + the report),
against PLAN-ci-reds-142.md and REPORT-ci-reds-142.md. Read-only review; no code edited.

## Plan conformance

| PLAN item | Status |
|---|---|
| 1. Find the cause of each of (a)-(e); for (b) say whether the AVX2 row is wrong or the test too strict, with the difference's size by the arithmetic | done - REPORT-ci-reds-142.md sections (a)-(e) and the bound arithmetic (commit c1e223116a); the (b) verdict (rows correct, test too strict) is backed by re-running the coder's emulator scratch/fma_bound here: worst 3.57e-8*den (Q4_K in=768), analytic bound holds with ratio 1.12 |
| 2. Fix the cause where it is ours; a check needing something absent says SKIPPED with the reason, never FAIL; no weakened check without a stated bound | done - (a) fixed app/model_host/tests/host_place_test.cpp:641-660; (b) bound stated (1e-4*den, ~3x the analytic worst case, ~2800x the measured) in models/nemochonk/tests/mm_kquant_test.cpp:123-151 and moe_ggml_test.cpp:180-195,233-250; (d) SKIPPED rc 0 in tools/spec/trace.py:393-404; (e) SKIPPED rc 0 in src/kernels/cpu/pool_test.cpp:81-87 |
| 3. (c): the list names functions or markers, not line numbers | done - path:marker cites in tools/card_tests/rc2_window/switches.json and loads.py:203-235 (commit f9e9f974cf); all five shipped cites re-resolved here against the tree, GLM_TP_FUSE included |
| 4. Finish with REPORT-ci-reds-142.md | done - commit c1e223116a |

ref/RULES.md (binding per the plan): commit per piece - 5 fix commits + report, no push; build only the
targets the change touches at most 6 jobs - done below; HIP only the changed files, never the full sweep -
done below (the tool's sweep stopped after its configure).

## Verification run here (CPU only, no GPU touched)

- host_place_test: 256 checks, 0 failed (scratch/build-ci142, rebuilt from HEAD).
- nemochonk_mm_kquant_test: 101 checks, 0 failed. nemochonk_moe_ggml_test: 1173 checks, 0 failed.
- pool_test: rc 0, the no-VNNI skip (this box lacks AVX-512 VNNI; the new pack-skip branch is unreachable
  here - see nit 2).
- tools.test_spec_trace: 18/18 OK. tools.card_tests.rc2_window.test_window: 47/47 OK.
- tools/spec/trace.py --check on this branch: rc 0 with the skip line naming ref/SPEC-saguaro.md.
- CUDA build of the changed targets: configured scratch/cuda-build with
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, built nemochonk_kernels, nemochonk_model,
  nemochonk_mtp at -j 6 (the targets whose .cu sources include the changed headers): green. The four
  affected TUs compiled: kernels/mm.cu, kernels/mm_launch.cu, model/nc_ops_gpu.cu, mtp/mtp.cu. Build only;
  no GPU code run.
- HIP: tools/hip_syntax_check.py configured once (--rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201); its full 668-file sweep was stopped
  after the configure per ref/RULES.md (the integration runs it once). -fsyntax-only on the four
  changed-header TUs above via their compile_commands.json entries: all rc 0. The other changed files
  (host_place_test.cpp, pool_test.cpp, the two test .cpp, the python tooling) have no HIP part - no HIP
  check needed for them, stated as required.
- GPU tests left to the manager (none run here, per the no-GPU rule): as listed in REPORT-ci-reds-142.md:93-102 -
  the nemochonk mm device-kernel golden parity on the card, iq_mmvq_parity_test, glm_moe_rows_test, the
  glimmer linear device parity, the ds4 EP family, exl3_hip_scalar_policy_test; expert_parity stays
  unregistered wherever pack/full/experts.bin is absent, by design (its guard comment is real,
  CMakeLists.txt:3567-3569).

## Findings

No correctness bugs found. Checks from the brief: the feature-OFF paths are untouched (the diff is tests,
comments, and two tools); no lock, thread or stdout-interleaving change; the generated file
serve/qfn_engine.py is not in the diff; no paths outside the repo and no secrets in any changed line; no
card product-name decision anywhere in the diff (D-069: none touched). The (a) fix is sound: `b` and
`cache` now share the loop-body frame the callbacks capture (app/model_host/tests/host_place_test.cpp:641-660),
and the assertions are unchanged - the 10 reds were the dead-frame capture, and the fixed shape is the one
budget_floor already uses. The (b) changes are test-only with a stated bound; the decode and activation-code
checks stay bit-exact, and the bit-exact count is still printed (moe_ggml_test.cpp:201-202). The header
edits (mm.hpp, mm_body.inc, moe.hpp) are comment-only, confirmed line by line in the diff.

Nits (none blocks merge):

1. REPORT-ci-reds-142.md:40-42 enumerates N_sites self-contradictorily ("9*(in/256) for the K-quants,
   8*(in/256) for Q6_K/Q3_K/IQ4_XS" - Q6_K/Q3_K are K-quants; the code comment at
   models/nemochonk/tests/moe_ggml_test.cpp:186-188 says 9 for the K-quants, 8 for IQ4_XS, 2 for Q2_K).
   Documentation only; the 1e-4*den bound carries ~3x margin over either reading.
2. The new absent/truncated-pack skip (src/kernels/cpu/pool_test.cpp:81-87) has no permanent test pinning
   it: on a no-VNNI box the real pool_test stops at the feature check first, so the branch was exercised
   only via the coder's scratch/pool_skip_repro.cpp (which carries the code verbatim - checked). The plan
   named pool_test only and required no new test; a VNNI box without the pack would exercise it in CI.
3. tools/card_tests/rc2_window/loads.py:227 resolves a marker by substring, so a marker that is a
   substring of another identifier hits too; the env-name-within-12-lines gate bounds the false-resolve
   risk (the failure mode stays "switch unshared, both sides load", the safe direction).
4. Disclosed, not a defect: this box cannot execute the fused ggml-cpu build, so the (b) bound branch
   (nonzero diff) was not natively exercised - the report says so and the scratch/fma_bound software-FMA
   emulation stands in (re-run here, green).

## Rules checked

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not carried by this tree; ref/RULES.md's
binding items - commit per piece, no push, build-only-touched-targets, no full HIP sweep - verified above).