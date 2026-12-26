nc-split-review-142: reading-only review of saguaro/q1-nc-split 673cfdd619 (shared expert over a P2P pair, off by default).
Verdict: fix first - full review in docs/research/NC-SPLIT-REVIEW-142.md (93 lines).
Changed: docs/research/NC-SPLIT-REVIEW-142.md (new, committed 86dfed9363) and this report. No code, build, or card run: the plan forbids all three.
Tests run: none (reading only). The new fake test was audited by reading: it would fail without the change on the byte/need checks, but exercises BF16 only, no Q8_0 slicing, no pool-bytes check.
Faults: F16 shexp crashes on CUDA/HIP (nc_place.hpp:76-78 vs nc_ops_gpu.cu:129); price() books a split bind() skips when residency is off (nc_place.hpp:329 vs nc_model.cpp:966).
Clean: switch-off path, single P40 / Metal inertness, pool sizing, all moe_finish exits calling finish() once, halves surviving give-way.
Open questions: fix F16 and residency-off booking first; add Q8_0 + pool-bytes + KL tests; re-verify the claimed off/on/on/off card KL/ms before any default-on.
GPU tests left to the manager: speed_ab --step-out/--step-in off/on/on/off on 2xT4 and 4xT4 (KL, 1/3-row ms, read), plus any HIP-pair run if one is ever claimed.
HIP/CUDA builds: none run - reading-only plan, no HIP part was added to review (NcShared reuses the dev::/ops::matmul API), so no syntax check applies.
Scratch copies of the branch diff used for line numbers are in scratch/ and are not committed.
