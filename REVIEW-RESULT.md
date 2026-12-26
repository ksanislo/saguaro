MERGE-WITH-NITS

Rules checked: none touched

Review of `git diff 5c01fdd70afaad2246f61ed565cf73f5cacaefe7..HEAD` (6 commits, 8 files) against PLAN-nc-lane-fix-142.md, REPORT-nc-lane-fix-142.md and ref/SECOND-LOOKS-142F.md section 1. SPEC-saguaro.md is not present in this worktree, so no SPEC rule ids are citable; D-069 checked separately: no product-name dispatch in the diff (P40 appears only in comments/report quoting the measured 304 -> 162 ms claim, moe_cpu_lane.cpp:259-262).

## Plan conformance

| # | Item | Status |
|---|------|--------|
| 1 | Production-width bound vs the double sum, both rows, every type, five seeds; improve the vector row first if it is worse | done (35085190ee) — `vs_double` at moe_cpu_lane_test.cpp:676-735, called for all 12 Q8_K types at up 768->4096, down 4096->768 on chained relu^2-clamped up outputs, and 1024->1024, five seeds, nt=2, both scalar and default-tier rows vs `double_ref` (double sum, 2e-5 x sum \|terms\|). Vector row measured worse at in <= 1024 (worst 4.1e-6 vs scalar 3.2e-7 of sum \|terms\|); no lane-level sum-order fix available (QFN kernels accumulate in eight float lanes + hsum, row stride tied to contraction) — stated at moe_cpu_lane_test.cpp:343-351, bound set at 5x the worst measured deviation. No better order was available without repacking weight rows, so the bound-first outcome stands. |
| 2 | NEMOCHONK_LANE_VECTOR off until KL check passes; one log line when on; exact KL command named | done (0ccfaf663a) — moe_cpu_lane.cpp:271-279: unset/empty/0 -> scalar, nothing printed; on -> exactly one fprintf. KL command verbatim at moe_cpu_lane.cpp:259-269 (flags verified against models/nemochonk/model/run_main.cpp:82-103, 119). ctest sets `NEMOCHONK_LANE_VECTOR=1` (CMakeLists.txt:420) so the suite exercises the vector rows while the default stays off. |
| 3 | Worker failing before the barrier: no hang, no terminate, error reaches caller with pool and without; allocation-failure test, both ways, time limit | done (c664a49265) — new moe_lane_split.hpp:51-74 allocates inside the try, arrives at the barrier on every path, skips down only when allocation failed, joins every spawned thread; split_dispatch used by the nc_model.cpp:1938 split arm. lane_split_test.cpp runs alloc-fail (hook + real bad_alloc), down-phase throw, no-failure, nw=1, and post-failure pool reuse, all under a 10 s watchdog. |
| 4 | Nit: upbuf comment carries top_k | done (f09bc1906f, folded into df5c3b7acf) — nc_model.cpp:1932: T * top_k * fexp floats, 8 MiB at 64 rows/top_k 8/4096, 10 MiB at top_k 10 (arithmetic verified). |
| 5 | Nit: lazy-init races on lane switches / pool creation | done (df5c3b7acf) — lane_split_on()/lane_pool_on() (nc_model.cpp:1807-1835) use std::call_once; first lane_pool_ creation guarded by a static mutex (nc_model.cpp:1891-1899), pooled computed before the lock, no nested acquire. |
| — | Finish with REPORT-nc-lane-fix-142.md | done (2bc67b64ed) |

No required item missing or deferred; no test changed from answered to refused/fails and no assertion weakened (the old 2e-3-of-result comparison is superseded by the double-sum bound, which is checked for both rows). No push step required: commits on the local branch suffice (manager pushes).

## Findings

Nits only:

1. **Direct (non-ctest) run of the lane test does not exercise the vector row.** `vs_double` calls `down_tier(tier(), ...)` (moe_cpu_lane_test.cpp:713), and `vector_tier_for` returns kScalar when the switch is off (moe_cpu_lane.cpp:405), so with the env unset the "vector" row is a second scalar row and the 6098 checks pass vacuously for vector accuracy. The ctest entry sets `NEMOCHONK_LANE_VECTOR=1` (CMakeLists.txt:420), so the suite as wired does exercise it — I verified both runs (see below). The report's "unset run passes 6098" should not be read as vector coverage.
2. **split_dispatch trusts pool size == nw** (moe_lane_split.hpp:45,75-76). If a pool were ever created with a different worker count than the `nw` passed in, the barrier deadlocks. In nc_model.cpp both come from `lane_threads()` (nc_model.cpp:1897,1930), and the tests use matching counts, so the invariant holds; a guard/assert would make it self-evident.
3. **Thread-creation failure in the spawn arm can still hang at the barrier** (moe_lane_split.hpp:80-87): if `emplace_back` throws mid-loop, the `catch` records it and the join loop then waits on spawned threads blocked at `sync.arrive_and_wait()` for a caller that never runs. This is the pre-existing shape (old nc_model.cpp code) and is outside the plan's allocation-failure fault, but the header's "joins every thread it made, even when a dispatch throws" claim does not cover it.

Checked, no finding: OFF behaviour — vector default is now the scalar row (the old explicit `=0` path); split/pool switches are unchanged in semantics, only initialisation is synchronised. Locks: no nested acquire of a non-reentrant lock anywhere in the diff; `record()` takes `emu` briefly; the pool mutex is held only for creation. Threads/stdout: one stderr line per switch, via function-local static / call_once. `serve/qfn_engine.py` untouched (its generator is gone since 12-05, so no generated-file issue arises). No secrets; no runtime paths outside the repo (the KL comment names `scratch/` outputs and the repo's venv python, as instructed). `double_ref` is an independent reimplementation and passing for all 12 types also validates it against the scalar row.

## Verification run (this worktree, CPU only, no GPU run)

- `nemochonk_lane_split_test` (prebuilt, scratch/build): 24 checks ok.
- `nemochonk_moe_cpu_lane_test` with `NEMOCHONK_LANE_VECTOR=1`: 6098 checks, 0 failed, exactly one log line; with the env unset: 6098 checks, 0 failed, no log line (see nit 1).
- `nemochonk_model_place_fake_test`: 811 checks, 0 failed (all variants).
- CUDA build (nvcc 13.1, -j6, nice -n 10, scratch/build-cuda, forced recompilation of the touched TUs): `nemochonk_moe`, `nemochonk_model`, `nemochonk_moe_cpu_lane_test`, `nemochonk_lane_split_test` — rc=0.
- HIP: changed files with a HIP part are `moe_cpu_lane.cpp` and `nc_model.cpp` only (the two headers have no HIP part of their own and are covered through those TUs; the test files and CMakeLists.txt are not in the HIP build). Ran `-fsyntax-only` with the recorded commands from the existing 678-entry `scratch/hip-syntax/configure/compile_commands.json` (configured once by the coder with the prescribed rocm/ggml/arch): both rc=0. Full sweep not run, per instructions.

## Left to the manager (card work, not run here)

1. The KL check (command at moe_cpu_lane.cpp:259-269) and the P40 304 -> 162 ms re-measure, as listed in REPORT-nc-lane-fix-142.md:69-79.
2. Re-measure the 2e-5 bound constant on AVX2 / AVX-512 hardware (this box is AVX1 only).
