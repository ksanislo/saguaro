# REVIEW-RESULT - ik2-policy-145

VERDICT: MERGE

Diff reviewed: 9227f1ac1c..HEAD (6 files: the new saguaro_experts_s3fifo library - runtime/experts/include/saguaro/experts/s3fifo.hpp 150 lines, runtime/experts/src/s3fifo.cpp 285 - the replay runtime/experts/tests/s3fifo_test.cpp 453, src/ik2/ik2_main.cu -324/+127, CMakeLists.txt's library + test registration + saguaro-ik2's include/link). Read against PLAN-ik2-policy-145.md and REPORT-ik2-policy-145.md, and every gate the plan names re-executed here CPU-only with no GPU of any kind rather than taken on the report's word. No correctness bug found; the port is order for order against the base's ExpertCache, verified line by line (below).

## Plan conformance (binding)

| # | Plan item | State | Evidence |
|---|-----------|-------|----------|
| 1 | runtime/experts/s3fifo.hpp/.cpp: the decisions over plain slot numbers, no device call, no Inkling name, in-flight a caller-given callback | done (59587a70f8) | the library is pure host (s3fifo.cpp has no device include; the Hooks struct at s3fifo.hpp:50-54 is the callback; no engine name in the code, only in comments) |
| 2 | ExpertCache keeps its interface and calls the policy; its own queues, ghosts and class lists deleted in the same commit; no behaviour change | done (bc339fe314) | no leftover reference to any deleted symbol (ghost_at, alloc_slot, evict_from_*, evict_scan, push_back/pop_front/unlink/rebuild_free, prob_cap, free_head, kMaxFreq, the Pool book fields) anywhere in src/ik2 (grep clean; the only hits are comments); Pool keeps its device fields and gains fifo; ik2_engine copies saguaro-ik2's sources/includes/defs/libs (CMakeLists.txt:2310-2317) so the hosted target gets the include and link too |
| 3 | Replay test, CPU only: 100,000 random and skewed lookups over three size classes, give and take back, through the old code kept in the test as the reference and the new | done (8b0a5029ab) | re-run here: experts_s3fifo_test rc 0, 0 mismatches, 11,727 / 34,214 hits - the report's figures exact |
| 4 | ctest, serve.test_ik2_host, CUDA build saguaro-model + saguaro-ik2, HIP syntax, tools/check_env_ban.py, tools/names_check.py --check | done (51d7884d14) | every one re-run here (results below) |

One commit per step: yes (59587a70f8, bc339fe314, 8b0a5029ab, 51d7884d14); no trailer lines (Co-Authored-By / Claude-Session / Assisted-by absent from all four). No required item left undone or put off by the coder. No test weakened - the diff is additive (one new test file, one new library, one registration) and changes no existing test.

## Gates re-run here (CPU only, one at a time)

- CUDA: nvcc 13.1, arch 75, -j6, the changed TUs' objects deleted first so the compile is fresh: saguaro-ik2, saguaro-model and experts_s3fifo_test all rc 0 (scratch/review-build.log). The ik2_main.cu warnings are exactly the report's seven #177-D (lines 189, 286, 2070, 4201, 4209, 4280, 7574) plus ik2_engine's #128-D at :14371 (the hosted `continue`); every warned symbol's occurrence count is identical at the base (scratch/base_ik2_main.cu), so all pre-existing. s3fifo.cpp: no warning.
- HIP -fsyntax-only: configured once with tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 (fresh database, scratch/hip-syntax/configure), the 668-file sweep stopped after the configure (integration runs it once). The branch's changed files only, through the database's own commands: runtime/experts/src/s3fifo.cpp rc 0; src/ik2/ik2_main.cu rc 0 on both entries (saguaro-ik2 and ik2_engine). s3fifo.hpp is a header read through those entries; s3fifo_test.cpp and CMakeLists.txt have no HIP part (host-side only) - no check owed for them.
- experts suite via ctest, one at a time: experts_residency_test, experts_residency_sim_test, experts_source_test, experts_ring_lane_test, experts_s3fifo_test - 5/5 Passed. (hy4_experts_test and evict_experts_test show Not Run: their binaries are not built in this build dir and they belong to other trees - pre-existing, unrelated to this change.)
- serve.test_ik2_host: 13 tests, OK.
- tools/check_env_ban.py: rc 0 (3173 reads, all allowlisted - the change adds no SAGUARO_* setting, confirmed: the diff adds no getenv/read of one).
- tools/names_check.py --check: rc 0 (2471 names / 4035 sites, no unclassified occurrence, no stale row).
- Load-bearing check of my own: the policy's ghost window mutated (s3fifo.cpp:145's `<=` to `<`, built in scratch) diverges from the base reference at op 645 and fails the test - the replay comparison is real, not a tautology.

## The port verified against the base (the no-behaviour-change claim)

Line-by-line against scratch/base_ik2_main.cu's ExpertCache at 9227f1ac1c:

- acquire (s3fifo.cpp:102-153) vs alloc_slot + get()'s miss (base :1598-1716, :1992-2060): the free-slot pop, the scan rule's position (before the attempt loop), the prob/main choice with its `prob_sz > prob_cap || main_sz == 0` branch and the prev_main re-check, the two attempts with the settle between them, the victim's ghost record before the ghost_seq bump, the `!prefill` gates on both the record and the bump, the window comparison against n_slots, the is_ghost ? 1 : 0 freq and the kMain/kProb insert - all term for term.
- The in-flight hook (ik2_main.cu:1600-1607) vs the base's inline busy check: cheap check first (`sseq <= g_seq_done` answers false without polling), lazy_poll only when it says maybe, re-check after - the same question in the same order; cache_settle (ik2_main.cu:1608-1611) is the base's between-attempts `cudaStreamSynchronize(g_cs); g_seq_done = g_seq_next - 1` exactly.
- evict_from_prob / evict_from_main / evict_scan (s3fifo.cpp:38-100) vs the base's (base :1633-1700): the pinned requeue, the saturating demotion to kMain with `min(freq - 1, 1)` in prob and the plain `--freq` in main, main's pinned_run bound - identical.
- The ghost book: the base's per-engine ghost_at vector vs the policy's per-pool ghosts_ map - equivalent because an item (l * E + e) belongs to exactly one pool for its whole life (xpool is fixed at init; kv_take's demotion and hot_do's swap never move an item between pools), so a per-pool map sees exactly the entries the global vector held.
- kv_take's compaction (ik2_main.cu:2530-2566): detach + clear_marks per victim, below/above collection, move_marks for each survivor, reset_and_resize at the end - same order, same books; take_plan reads the same four books through the policy's accessors (ik2_main.cu:2484-2486).
- cache_to_host / cache_to_card (ik2_main.cu:5888-5914): the device books copied into owner()/freq() and requeue(hand) doing the base's reset-then-repush-from-hand with the freq clamp - identical, hand included.
- hosted_give / hosted_take (ik2_main.cu:18362-18384, 18441-18463): detach per truncated slot then resize_to(n1) - same as the base's unlink + resize + rebuild_free; lend / give_back / hot_do's swap / off_tables / two_setup / prefetch_layer / big_begin's n_active reads all map one-to-one.
- The sizing arithmetic (init / init_packed's grouping, the budget bisection, the profile's picks-a-byte, the smart-mode tail) stays the engine's as the plan's cut says - it moved to a local `ns[]` only so the policy's books are initialised once at the end (ik2_main.cu:1730-1810), same values, same order.
- The die: the base's `die("expert cache: no slot free")` inside alloc_slot is now the engine's on acquire's false (ik2_main.cu:1873-1874) - same message, same reachability.

## Findings (none blocking)

F1 NIT - runtime/experts/src/s3fifo.cpp:140-145: the ghost window is an unordered_map insert/lookup per eviction where the base had a flat vector index, and detach_last (s3fifo.cpp:221-234) heap-allocates a vector per lend call where the base's lend allocated none. Both are on paths the plan's cut leaves to measurement (the report's open question 3 names the hook indirection; the decode measure is card run 3) - disclosed, not a behaviour change.
F2 NIT (strictly safer, disclosed nowhere) - src/ik2/ik2_main.cu:2534-2537: kv_take step 2 now guards `if (v >= 0)` before un-placing the victim, where the base wrote `EC.loc[P.owner[s]] = -1` unconditionally - an out-of-bounds loc[-1] write had plan.slots ever held a free slot (take_plan never does; the guard is the improvement, no behaviour change on valid input).
F3 NIT - runtime/experts/tests/s3fifo_test.cpp:267-270: the test's stand-in in_flight does not reproduce the engine's lazy_poll re-check (the test's Flight has nothing to poll) - disclosed in the test's own header (the check is the same question asked of the same answer); the engine's hook keeps the poll semantics term for term, verified above, so the gap is in the stand-in only, not in the shipped code.
F4 NIT - the report says a mutated ghost window diverges "at op 517"; my mutation (the window's `<=` to `<`) diverges at op 645 - a different mutation, the load-bearing property holds either way.

## Brief checks

- Behaviour with the feature OFF: no flag exists - this is a behaviour-preserving move and the replay test pins it against the base's code (0 mismatches over 100,000 lookups; the mutant diverges, so the pin is load-bearing).
- Generated file: serve/qfn_engine.py untouched (no file under serve/ in the diff; its generator is gone since 12-05, and none is needed).
- Locks / threads / stdout: no new lock, no new thread (the policy is pure host, called synchronously from the same eviction thread as before, hooks included); no new stdout/stderr line from the policy or the engine's rewiring (the protocol_printf lines print the same figures through fifo.n_slots()).
- Tests that exercise the change: yes - the replay compares hits, victims, slots and the end books against the base's own code under both workloads, and serve.test_ik2_host's 13 pass.
- No paths outside the repo, no secrets: the diff scanned (the only /data, /home, token hits are the report's log references and a comment's word "token").
- D-069: no new card-product-name decision anywhere in the diff (the T4 figures in the context are pre-existing comments); every decision reads slots, ticks and the books.

## Card runs owed (the manager's - none run here, per the brief)

The report's five, restated: (1) tools/ik2/t4_check.sh + IK2-ON-HOST 1-10 on one T4 (the give / drive / RAM give-back / server units); (2) ik2_off_test and ik2_card_test (the offload tier's dynamic cache, the decode estimate's hit rate); (3) the decode measure - one chat, then two, then prompt reads (the per-miss hook indirection's cost, F1's figure); (4) the AMD half - ik2_rdna_iq_test / ik2_rdna_pf_test / ik2_rdna_at_test, the RX 9070 XT run, and the 668-file HIP sweep at integration; (5) ik2_kernels_test. Plus the full ctest sweep (this review ran the experts subset - the tests this change touches - and the two Not Run binaries are unrelated).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md and the brief's D-069 checked instead. REVIEW-RESULT.md the only file written and committed (named-path -f past the shared git-dir exclude, the standing pattern); no code edited; scratch/ for every log (review-build.log, hip-configure-run.log, diff_ik2_main.txt, base_ik2_main.cu); relative paths only; no cd out, no git stash, no pkill -f/pgrep -f; no sub-agents; test modules one at a time; no GPU test binary, no engine, no nvidia-smi/rocm-smi load; nothing pushed (the manager's job).