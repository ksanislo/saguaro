# REVIEW-RESULT-ling-experts-144

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 213d9699066ca255b5784b957e46940a3a7d61cb..HEAD` (5 commits: 6029f55289, 0b1ede09f0, 72e2090b3d, 121cf314f8, + the no-book fallback 74838a41bb, and the report 59c6701569) against PLAN-ling-experts-144.md and REPORT-ling-experts-144.md. Two MEDIUM findings (narrow, host-path-only edges with one-line hardening, each with the family reference) - neither is a missing plan item nor a weakened test, so not FIX-FIRST, but the manager should weigh them before merge.

What was run here (CPU-only, no card, nothing that touches a GPU):
- CPU build `scratch/build-cpu-l144` (MAYA_BUILD_TESTS=ON, CUDA/HIP off, fresh configure) and the plan's four test modules, one at a time: `ling_expert_tier_test` 342 checks / 0 failed, `ling_spec_test` 93 / 0, `experts_source_test` pass, `experts_residency_test` pass - the report's counts hold.
- CUDA build of the changed targets: nvcc `/usr/local/cuda-13.1/bin/nvcc`, `-DCMAKE_CUDA_ARCHITECTURES=75` (native detection has no GPU on this PC), `-j6`, `nice -n 10`, targets `ling_model` + its dependency `ling_engine`: `src/ling/ling_model.cu` and `models/ling/ling_host.cu` both compile clean, 0 errors (`scratch/review-build-cuda.log`).
- HIP: the two changed sources through the tool's own configure (ROCm 7.1 syntax, gfx1201) with `-fsyntax-only`, via `scratch/hip_check_changed.py` (configures once, checks only these two files, full sweep left to the integration): both OK (`scratch/review-hip.log`). The test and CMake files have no HIP part.

Rules checked: ref/RULES.md, the plan's binding rule file (plans/arch-next/SPEC-saguaro.md is not present in this worktree and the diff carries no @rule tags) - switch + one load line (Options::host_state, the two `ling experts:` lines at src/ling/ling_model.cu:2503 and :2546), every new buffer booked in the plan (Placement::expert_file_bytes at models/ling/ling_spec.hpp:440, the report's memory section), output bit-identical claimed with the KL check named for the manager, commit per piece, no push.

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | Layer -> ExpertLayout, read_expert_blob -> ExpertSource | done (6029f55289; `expert_layout()` src/ling/ling_expert_tier.hpp:35, the drive branch of `read_expert_blob` src/ling/ling_model.cu:3473) |
| 2 | host_blobs -> RamStore (by expert, hottest first), the budget from ModelConfig::expert_ram_bytes, RAM given back when chats or other programs need it | done (0b1ede09f0 + 74838a41bb; the store opens at src/ling/ling_model.cu:2460, the grant `ram_budget_bytes` clamped by `o_.ram_cap_gib` (ModelConfig::expert_ram_bytes via bind, models/ling/ling_host.cu:30) at :2187-2190, the give-way rank 5 `host_give_ram` :3082, the quiet refill :3094) |
| 3 | pool_give_gpu / pool_take_gpu -> Residency with the pool as its Mover; the experts give way to growing chats and come back at a quiet point | done (72e2090b3d; `PoolMover` src/ling/ling_model.cu:736, `host_give_way`/`host_take_back` :3044/:3058, the helpers pool_drop_slot/pool_take_slot src/ling/ling_expert_tier.hpp:85/:105) |
| 4 | the drive's read cache as the other families have it; delete what this replaces on the host path; the kernels stay | done (121cf314f8; `placement_of` books `expert_file_bytes` models/ling/ling_spec.hpp:440, the nemochonk pattern at nc_spec.hpp:208 - citation verified; the replaced per-shard reader block and host_blobs copies are skipped under host_state, src/ling/ling_model.cu:2262 and :2194; no kernel source in the diff) |
| 5 | No lost speed: per step, what one token does now and did before | done (REPORT's per-step "One token" lines; the lane branch adds no copy - the batch's blobs are read in place, src/ling/ling_model.cu:3506-3551 - and no lock; the take-back keeps the old 1 GiB-a-call drive rule, :760 vs the old :520/:541) |
| 6 | Tests: the family's fake-card tests plus one that FAILS without the change, proven | done as documented (the new `ling_expert_tier_test`, 444 lines, drives the tier host code, the pool helpers and the real Residency over fake tables; the per-step fail-without-the-change proofs are documented in REPORT - not re-derived here, the brief forbids editing code; the step-4 proof is self-evident: the new CHECK compares the booking against the one figure) |
| 7 | Commit per step | done (one commit per step + the follow-up + the report) |
| 8 | REPORT: done/not done honest, new card memory booked, exact card test commands (one T4 first), known gaps | done (the report's memory section books no new card RAM; the card commands and the five things a card run must show are there; the seven gaps are stated, the upload ring first) |
| 9 | CUDA + HIP compile of the changed files; NO card, no model start | done (verified above; no card was run here) |
| 10 | The old program (saguaro-ling) keeps working unchanged and stays the default | done (`Options::host_state` defaults false, src/ling/ling_model.hpp:103; only the family's `bind()` sets it, models/ling/ling_host.cu:26 - pre-existing, not added by this branch) |

No required item is missing or deferred by the coder. No test changed from answered to refused and no assertion weakened - the one edit to `ling_spec_test` only ADDS a check (models/ling/tests/ling_spec_test.cpp:131-132).

## Findings

### MEDIUM

1. **A zero (or unknown) free-RAM reading turns the quiet refill into an unbounded one** - `Model::host_quiet`, src/ling/ling_model.cu:3094-3098: `room == 0 ? ~uint64_t{0} : room` passes "unlimited" when `book->free()` (or the `hy4::ram_available()` fallback, which returns 0 for "not known", src/hy4/hy4_lane.hpp:170-172) reads 0. The refill then wants `full_ - held` (runtime/experts/include/saguaro/experts/ram_refill.hpp:53-63) - everything the give-way took back, on its own thread - exactly when the machine is full or the reading is unknown, i.e. right after the conversations took the RAM. The same 0 reading at load is treated as "no RAM" and clamps the store's grant to nothing (HostExpertTier::open, src/ling/ling_expert_tier.hpp:147-148 -> expert_ram_budget, runtime/experts/include/saguaro/experts/tier_need.hpp:35 -> ram_budget.hpp:41-43), so the two ends of the one feature disagree on what 0 means. The family reference skips the refill instead: qfn keeps a 4 GiB margin and refuses when the room is no reading or too small (models/qfn/qfn_expert_host.cpp:249-253). One-line hardening: skip the refill when `room == 0` (or pass `room` through). Host-path only (`host_state` on); the default program never reaches it.

2. **The policy's live counts are written on the decode thread and read on the host's give-way thread with no synchronisation, and the lazy allocation widens the window** - `note_routing` rides the two decode routing sites (src/ling/ling_model.cu:4009, :6401) and writes `Usage::live` (runtime/experts/include/saguaro/experts/residency.hpp:134-137), while `give_up`/`take_back` read `heat()` from the host's give-way thread (app/model_host/host_main.cpp:1148 and :1166-1167 -> src/ling/ling_model.cu:3055, :3069). This cross-thread pair is new to this engine - the old give-way read no counter the decode thread writes (the report says so: "no heat order") - and the narrow window is worse than a benign `+=` race: `Usage::note` lazily `assign`s the `live` vector (residency.hpp:135), so a give-way that fires before the first routed token could read the vector while the decode thread resizes it. After the first routing only aligned-double `+=` races remain - the same shape as the engine's pre-existing lock-free `profile_counts` (src/ling/ling_model.cu:4008), which the plan's "no extra copy or lock" rule keeps. One-line hardening: pre-allocate `u.live` at the load next to `u.saved.assign` (src/ling/ling_model.cu:2541), which closes the resize window and leaves the benign race.

### Nits

3. **The follow-up's "never to none" is overstated** - REPORT-ling-experts-144.md:27-28 (commit 74838a41bb) says the store's free-RAM reading "falls back to the machine's own (hy4::ram_available), never to none"; but `hy4::ram_available()` returns 0 for "not known" (src/hy4/hy4_lane.hpp:170-172), and 0 clamps the store's grant to nothing (see finding 1's chain) - on a machine where the reading is unknown the store is empty and every expert outside VRAM reads from the drive. Conservative (reads are still served), but not "never none"; worth one word in the report.

### Disclosed limitations (not findings)

4. The engine wiring - `PoolMover` over the real pool's tables and graphs, the load's host branch, the lane's host branch - is exercised only on a card; the CPU tests drive the tier's host code and the real `Residency` over fake tables (the plan asks for the family's fake-card tests, and the family's fake-card tests cannot run the engine). The report states the boundary (its gaps 1-7) and lists the card runs for the manager; the no-upload-ring gap (1) and the mixed_gu refusal (5) are the ones a card run must watch.

### Checked and clean

- **Feature-OFF path unchanged**: every new branch keys on `o_.host_state` (default false, src/ling/ling_model.hpp:103) or on `res_`/`tier_` being null, which only host_state sets; the old loop body is kept verbatim in the `else` (src/ling/ling_model.cu:2214-2252), the reader block is gated `any_ssd && !o_.host_state` (:2262), and the one reworded condition (`T == 1` EMA, :3615) reduces to the old one when host_state is off. `ling_host.cu`'s new overrides (give_ram/quiet/expert_cache_held) are the pre-existing Model interface qfn/nemochonk already implement; `expert_ram_held` only moved within the class.
- **Generated files**: none changed; `serve/qfn_engine.py` (edited directly since 12-05) is untouched by the diff.
- **Locks / threads / stdout**: no nested acquire - `RamRefill::giving()` before `give_way` (src/ling/ling_model.cu:3083-3085) takes the refill's mutex once; the refill thread joins in `HostExpertTier::close` before the cards go down (`Model::~Model`, :2755-2756). The `ling elastic:` lines ride the host's give-way thread as the old pool_give_gpu's did; the give-way/take-back vs decode sharing of the policy's counts is finding 2.
- **No paths outside the repo, no secrets**: the new test writes only its relative `ling_expert_tier_test_files` and removes it (models/ling/tests/ling_expert_tier_test.cpp:135-137, :442); no absolute path or credential in the diff.
- **D-069**: no decision keyed to a card's product name anywhere in the code; the report's "T4 first" is a card-run instruction for the manager, not a code branch.
- **Citations**: the report's family references all check out at the cited lines (nc_experts.cpp:415/:528/:585/:870, nc_spec.hpp:208, nc_place.hpp:1122, qfn_model.cpp:223-230, qfn_shared_experts.hpp:6, qfn_expert_host.hpp:10, glm_model.cpp:627, tuning_table_generated.hpp:96-101 rank 5 `expert_ram_tier`).
- **HIP**: the branch changed two CUDA sources (checked above) plus pure-C++ headers/tests/CMake - the latter have no HIP part, so no HIP check was owed for them.

## GPU tests left to the manager (none run here)

From the report, one T4 (sm_75) first, then the card run's five checks (the two load lines, no `could not be read`, the give-way/take-back lines, the old program unchanged, bit-identical generations or the named KL check):

    cmake -S . -B scratch/build-t4 -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DSAGUARO_HOST_LING=ON -DMAYA_BUILD_TESTS=ON
    cmake --build scratch/build-t4 -j6 --target saguaro-model
    ./scratch/build-t4/saguaro-model --family ling --pack <ling pack> --devices 0

Note: this PC has no visible GPU, so the CUDA configure needs the explicit `-DCMAKE_CUDA_ARCHITECTURES` the report already carries (native detection fails here).