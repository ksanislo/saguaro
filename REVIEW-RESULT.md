VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - p4-unit-15 (local agent review)

Read-only review of `git diff 7dba610841c1a30349baf8c5732c5ce4e9098f46..HEAD` (90fabcd18 the unit - 8 files
+611/-360; b7afb6e83 the report) against PLAN-p4-unit-15.md, REPORT-p4-unit-15.md and the map's binding sections
(ref/unit-15-section.md; ref/REPORT-p4-split-map-3.md sections 7/7.1). Every load-bearing claim was re-verified at
the source and by re-running the plan's named checks CPU-only; nothing taken on the report's word. This review
also ran the two plan-named platform checks the report routed to the manager (REPORT-p4-unit-15.md:154-171), per
this run's instruction that they are reachable here and never a manager action: the CUDA sm_75 build (rc 0) and the
HIP syntax check (91/91 clean, rc 0) - both green, finding F1 below records the routing. No blocking finding, no
FIX-FIRST trigger: the move is verbatim (293 lines, 0 fails, re-run), every plan item is done with a commit, every
plan-named suite re-runs to the base's figures (the only deltas are load flakes proven unrelated - N2), and the
machine was saturated this run (load average 47.60 on 40 cores, shared with other agents' jobs).

## 1. What was re-verified, and how

- **The region and the move.** The base region was re-found by the check's own extract: scratch/p4u15/base_region.txt
  is byte-identical to base generate.cpp:21553-21871 (319 lines - the map's count exactly; diffed against a fresh
  `git show` extract). The verbatim check was re-run (scratch/p4u15/check_verbatim.py): **293 lines compared, 0
  fails**, as the report claims. AdmReq (admission_parse.hpp:148-161) and ShareScope (:464-468) are content-identical
  to the base structs (de-indent only, diffed). The twelve functions + the two structs match the map's contents list
  one for one; the state carries the map's sketch (in_lines/vlen_cmd/live_mu/live, vlen_pending/vlen_reclaim_pending,
  bs, the adm_* slot state) plus the disclosed additions (Options fields, conv table, read-share state, injected
  readers). The stdin-queue seam is the map's own option B ("give the unit a stdin-queue seam" - the map's row).
- **The seat.** generate.cpp:21554 keeps `bool share_block = false;` (the declaration's comment names it; adm_multi_run
  writes it at :23398 - visible through the state's reference); the seat comment :21555-21561; the state construction
  :21562-21574 - 35 members in the struct's declaration order (checked field by field against
  AdmissionParseState, admission_parse.hpp:75-129). The include is at :54, after chunk_plan.hpp - the map's C1 slot.
- **The bindings (the move's one real risk class).** Every reference member was traced to its declaration and checked
  for post-seat reassignment: in_shared is `const auto` (:15638, never reassigned - its members bind as the capture
  read them); rt_share written only pre-seat (:11432); share_block/vlen_pending/vlen_reclaim_pending are written at
  runtime but ride as references, so every later write is seen as the capture saw it. The std::function members copy
  the injected closures at seat construction - the base's [&] captures would have seen a later reassignment, so each
  was checked: slot_waits is assigned once (:21450, before the seat; the earlier reads at :17540/:18689 are behind
  emptiness guards), batch_on (:16822), pipe_inflight (:19653 - the :20669 comment records "neither is ever
  reassigned", the unit-13 DecodeTurnState precedent), lend_want (:21252), stage_covers (:21266), parse_i64_list
  (anonymous-namespace function, :1520) - none is ever reassigned, so the copies are equivalent (N4). Clock is
  generate.cpp:591's `using Clock = std::chrono::steady_clock;` - the header's `std::chrono::steady_clock::now()`
  (admission_parse.hpp:391) is the same type; adm_queued_at is `std::vector<Clock::time_point>` (:21446), matching
  the state member.
- **Locks, threads, stdout.** No new lock site: conv_place's `std::lock_guard<std::mutex> lk(st.live_mu)`
  (admission_parse.hpp:336) is the base's single acquire (no nesting - nothing acquires inside the block); in_mu is
  still held by adm_lines' callers, unchanged. The moved functions run on the same threads as the base's lambdas
  (call sites are the same statements); the state is a const local read-only after construction, its references
  pointing at main()'s locals that outlive every thread - the captures' lifetime contract, unchanged. protocol_printf
  and the stderr sayings are the same statements in the same order (conv_place's BPLACE/placement lines, adm_decide's
  BQ/trace) - no interleaving change.
- **The call sites.** All 33 qualified sites in the diff are the base's statements, positions and conditions with
  `strata::serve::` + the state as first argument (each hunk read); keep_stopped_read/adm_held (which stayed in
  main) take `const strata::serve::AdmReq&` (:21839, :22004); the two ShareScope constructions wrap
  read_share_set/read_share_now identically to the base's lambda pass. No unqualified reference to any moved name
  survives in generate.cpp (grepped: zero hits for the twelve functions, AdmReq, ShareScope, AdmissionParseState
  outside strata::serve::; zero `ci::` left - the alias rode out with the region).
- **The build wiring.** strata_serve seats beside strata_mem in the GPU gate (engines/qfn/CMakeLists.txt:1379-1381,
  link line :1427); the Metal host list gains the seat (engines/qfn/metal/CMakeLists.txt:153, the unit-12
  chunk_plan.cpp shape); the MOVED dict gains R67 as a single-line insert between R35 and R08
  (tools/gen_region_map.py:267, keep-all). The "not CPU-only" claim checks out: the strata executable (which
  compiles generate.cpp) is inside the `if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)` gate (CMakeLists.txt:804),
  so the CPU build never compiles generate.cpp - the CUDA build is this unit's real compile check, and this review
  ran it.
- **The generated-file rule.** serve/qfn_engine.py is not in the diff (nor is engines/qfn/serve/server.py) - the
  rule does not engage.
- **Paths and secrets.** No absolute path outside the repo and no secret in any code diff line (grepped); the only
  absolute paths in the tree's new text are the report's plan-quoted toolchain commands and the sanctioned venv.
- **Commit hygiene.** 90fabcd18 carries exactly the 8 unit files by named path; b7afb6e83 carries only the report;
  neither message carries a Co-Authored-By / Claude-Session / Assisted-by line (grepped); the branch
  saguaro/q1-p4-unit-15 has no upstream (nothing pushed).

## 2. The checks (all run here, CPU-only, one at a time; logs under scratch/review/logs/)

| check | result |
|---|---|
| verbatim (re-run) | **293 lines, 0 fails** (cu75-independent: scratch/p4u15/check_verbatim.py rc 0) |
| CUDA sm_75 build (the plan's named check; run by this review per the manager's instruction) | configure rc 0 (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_ENABLE_CUDA=ON, scratch/review/build-cu75); `strata` target **rc 0, 230 steps**, saguaro-qfn (117 MB) + libstrata_serve.a linked - build only, the binary was never run. admission_parse.cpp compiled clean; the build's only g++ warning is pre-existing (generate.cpp:19424 -Waddress, the 1.3.11 grow-or-wait line - byte-identical at base :19423, a line this unit never touched; the CPU build never compiles generate.cpp, which is why the report's CPU arm was clean); every nvcc warning (#177-D/#128-D/#550-D/#20199-D) is in untouched src/kernels/cuda/*.cu |
| HIP syntax check (the plan's named check; run by this review per the manager's instruction) | the plan's exact command: **91 of 91 compiles clean for gfx1201, rc 0** (hip_syntax.log) - the same figure the nc-n0-8 job recorded on the same toolchain trees |
| g++ metal_compat-stub arm (re-run) | rc 0, zero output on generate.cpp + the seat (syn_gen_seat.log) |
| CPU build | the report's build (scratch/build-cpu15c) verified up to date at HEAD ("ninja: no work to do"); its log ends [466/466] with zero warnings (grepped) |
| qfn ctest (re-run x2) | run 2: **180 tests - 174 passed, 4 skipped (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2), 2 failed = the known NUMA pair one-for-one** (pool_tasks_test Timeout + pool_cores_test Failed). Run 1 additionally failed session_dir_test under -j 16 load - passes alone (6.27 s) and in run 2; the documented flake class (N2) |
| serve suite (re-run x2) | **2458 tests, skipped=24** both runs - the base's figures. Each run: 2456 identical + 2 errors, the same two each time (serve/test_load_crash.py:348 RealCrash + serve/test_starting.py:458 RealStart - `p.wait(15)` after send_signal exceeded under full-suite load); both pass alone (4.3 s) and as their 42-test modules (28.7 s OK); the diff touches no Python serve code - N2. The two fixture pins this unit changed (test_lone_in_main, test_qwen4_yield) pass in both runs |
| tools suite (re-run) | **3758 tests** - the known 3 exactly (test_rename_upstream.RealTree x2 + test_repo_tidy.RepoTidy.test_no_task_files_tracked) + 4 further failures, all load flakes that pass alone: qwen4.test_restore_check.RestoreCheckFlow.test_the_tool_runs_on_the_new_names_and_refuses_the_old (4.3 s alone), test_p40_sweep_disk ctrl_c + test_setup_tui.Screen x2 (the Ctrl+C/signal-timing class, 6.5 s alone) - N2. skipped=50 vs the report's 51 - the environment skip-count variance the int-14i review recorded (its F4: 40 vs 51) |
| gen_region_map --check | rc 0 - `R67 adm_parse [lam] def@167 range 167-243 (moved: engines/qfn/include/strata/serve/admission_parse.hpp)`; R66/R68 anchors intact (regionmap_check.log) |
| check_env_ban | rc 0 - 3125 reads, all in the allowlist (2272 pairs), the base's figures: env=0 confirmed, no ledger movement |
| gen_env_switch_table --check / check_hip_compat | rc 0 / rc 0 |

## 3. Findings

**F1 (process, for the manager's awareness - no code action).** The report routed the two plan-named platform
checks to the manager as owed (REPORT-p4-unit-15.md:154-171, section 5 items 1-2) on two grounds: "nvcc not on PATH"
(:156) and "the toolchain paths are outside this run's worktree" (:156, :169). Both were technically true of the
coder's run constraints, but the plan itself (PLAN-p4-unit-15.md:10-12) names both checks with their exact commands
and full paths, and this run's instruction states they are reachable here and "never a manager action" - the
environment's own permission rules sanction /data/llm/toolchains/* and /usr/local/cuda-13.1/*. This review ran both
itself (section 2): CUDA sm_75 rc 0 with no new warning, HIP 91/91 rc 0 - green, so the plan's requirement is
satisfied and there is nothing for the coder to fix (hence not FIX-FIRST). Flagged so the manager knows the routing
was avoidable: the unit-17 review went FIX-FIRST on exactly this routing (bb8f8ca40) when no one ran the check;
here the checks are run and pass. The report's section 5 items 1-2 are done by this review; items 3-5 remain owed
(section 4 below).

**F2 (the disclosed deviation, accepted - the manager can overrule).** The two serve fixtures that host-compile the
moved text now stub `strata::serve` instead of the base's local stubs: serve/test_lone_in_main.py:348-353 (AdmReq +
adm_parse + AdmissionParseState) and serve/test_qwen4_yield.py:174-177 (AdmissionParseState + adm_bstop). Forced, as
the report says (section 7.1): the real header reaches <cuda_runtime.h> (prefill.hpp -> session.hpp, unconditional)
and a CPU-only fixture cannot include it. The honesty level matches the base (the base fixtures stubbed the parse the
same way - a local lambda / a static function); the pins still run the engine's own extracted block (the extraction
anchors are unchanged and still match - both tests pass in my two suite runs); the expected outputs are unchanged one
for one. The stub AdmReq carries only `main_only` (test_lone_in_main.py:349) - sufficient: the extracted block reads
only `r.main_only` (verified at generate.cpp:25743-25747). Disclosed in the report's sections 2 and 7.1.

**N1 (cosmetic, disclosed).** The two new files carry no trailing newline
(engines/qfn/include/strata/serve/admission_parse.hpp:507, engines/qfn/src/serve/admission_parse.cpp:17) - matching
the sibling seat files (chunk_plan.cpp/.hpp, batch_stall.cpp all end without one; generate.cpp itself ends with one).
The report's section 7.6 discloses it and leaves it as the tree has them.

**N2 (the load flakes this run - all proven unrelated, all pass alone).** The machine was saturated: load average
47.60 (1-min) on 40 cores, shared with other agents' jobs (observed directly: another worktree's tools/run_tests.py
and a long_ctx test running concurrently). Every delta from the base's figures is a timing-boundary test that passes
when not under full-suite load, and every one is on code this diff does not touch:
- qfn ctest run 1: session_dir_test (passes alone, 6.27 s; run 2 clean) - the documented flake class (the int-14i
  and unit-17 reviews' session_dir_test/turn_save_test notes).
- serve suite, both runs: serve/test_load_crash.py:338-348 (RealCrash - SIGINT then `p.wait(15)`) and
  serve/test_starting.py:457-458 (RealStart - same shape). Both pass alone (4.3 s) and as their 42-test modules
  (28.7 s OK). The suite's other signal-wait tests (test_stop.py, test_switch.py, test_starting.py:432-440) passed
  in both runs - the boundary, not a regression. The diff touches no Python serve code; the report's own section 7.2
  records the same class (test_priority).
- tools suite: qwen4/test_restore_check.py:399 (the ram arm's reuse window - passes alone, 4.3 s),
  test_p40_sweep_disk.py:137 + test_setup_tui.Screen x2 (Ctrl+C/signal tests - pass alone, 6.5 s).
The report's clean figures (serve 2458 OK; tools the known 3) are the runs the machine gave when it was not loaded;
my two serve runs and one tools run reproduce 2456/2458 and 3754/3758 identical-to-base with the flakes above.

**N3 (observation, inert).** The `namespace ci = strata::program::conv_identity;` alias now sits at strata::serve
scope (admission_parse.hpp:271) where the base had it main()-local. Inert: only conv_place (same namespace, :328-367)
names it, no other `ci` exists in strata::serve, and generate.cpp retains no `ci::` reference (grepped - zero).

**N4 (verification note, no action).** The state's std::function members copy the injected closures at seat
construction (generate.cpp:21562-21574); the base's [&] captures would have seen a later reassignment of any of
them. Verified none is ever reassigned (section 1's binding list, with line cites) - the copies are behaviourally
identical to the captures. The reference-bound members see every later write as the captures did.

**N5 (report-citation nits).** (a) The report cites the seat comment + state construction as ":21555-21577"
(REPORT-p4-unit-15.md:78) and ":21562-21577" (:233); the construction actually closes at :21574 (stage_prefill is
:21575 - the region map's own R68 def agrees). (b) The plan's "the same 3 known base failures" vs the per-suite
counts - qfn's known set is the 2-test NUMA pair, tools' is 3; the report's figures match int-14i one for one (the
unit-17 review's N6 made the same observation). (c) The tools skip count 50 vs the report's 51 - the environment
variance (the int-14i review's F4).

## 4. GPU work owed to the manager (none run here; the built artifacts were never executed)

1. **The on-card / engine run** (the report's section 5 item 4): G0 + the admission path end to end on a card -
   BGEN/BGENI intake, BSTOP, the yield loop, the read share. The sm_75 saguaro-qfn this review built
   (scratch/review/build-cu75/saguaro-qfn) is sitting there, never run.
2. **The Metal/macOS build** (item 3): the seat at engines/qfn/metal/CMakeLists.txt:153 compiles under metal_compat
   like the prefill sources - no Mac here.
3. **The host-env pair's card-side status** (item 5): pool_tasks_test / pool_cores_test - the known base set.
4. The full engines/qfn HIP (hipcc) build of generate.cpp + the seat - the report's section 5 item 2 note; the
   plan-named HIP syntax check (the top-level .cu glob) is done by this review, 91/91.

## 5. Plan conformance

| item (PLAN-p4-unit-15.md, and the map rules it names as binding) | status |
|---|---|
| The unit: R67's region (cy_yield_line through lent_reaches, AdmReq/ShareScope, the twelve functions) moved verbatim from the map, the region re-found at this base by its first and last statements (the map's 21654-21972 are map-3's coordinates) | done (90fabcd18) - region re-found at base generate.cpp:21553-21871, 319 lines = the map's count (scratch/p4u15/base_region.txt byte-identical to the base extract, verified); verbatim check re-run by this review: 293 lines, 0 fails |
| One unit per commit | done (90fabcd18 - the 8 unit files; the report a separate commit b7afb6e83, the house pattern) |
| The move separate from any change | done (a pure move - the suites are the base's; the two fixture updates are the move's forced consequence, disclosed, F2) |
| The state struct holds main()'s locals by reference | done (AdmissionParseState's reference members, seat generate.cpp:21562-21574; every binding traced and verified - section 1, N4) |
| The namespace the map names | done (strata::serve - admission_parse.hpp:64) |
| The region's env reads land in the unit's .cpp under src/ (C5) | done (the region has no env reads - the map's env=0; check_env_ban re-run rc 0 at the base's figures 3125/2272, no ledger movement; the .cpp exists as the library's seat - admission_parse.cpp:17) |
| The map's expected-conflict handling (7.1, binding via the plan) | done (C1 the include after chunk_plan.hpp - generate.cpp:54; C2 the MOVED dict keep-all - gen_region_map.py:267; C3 the add_library + link seat - CMakeLists.txt:1379/:1427; C4 the metal host list - metal/CMakeLists.txt:153; C6 unit 15 landed, the AdmReq/adm_parse seam visible; C7 the serve/ directory + library created) |
| qfn ctest as at base (the same known failures) | done (re-run by this review: 180 = 174 passed + 4 GPU skips + the known NUMA pair; run 1's session_dir_test flake passes alone - N2) |
| serve suite as at base | done (re-run twice by this review: 2458 tests, skipped=24; 2456 identical + 2 proven load flakes each run - N2; the two fixture pins pass) |
| tools suite as at base (the same 3 known) | done (re-run by this review: 3758 tests, the known 3 exactly + 4 proven load flakes, each passing alone - N2) |
| CUDA sm_75 build of the touched files (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done - run by this review per the manager's instruction (rc 0, 230 steps, strata + libstrata_serve.a linked, no new warning; F1 records the report's routing of it) |
| HIP syntax check (the plan's command) | done - run by this review per the manager's instruction (91/91 clean, rc 0; F1) |
| REPORT-p4-unit-15.md (git add -f) | done (b7afb6e83, force-added per the house pattern - the shared exclude names it) |
| Named paths, plain messages, no attribution, no push | done (the 8 files added by named path, no git add -A; neither message carries an attribution trailer; the branch has no upstream) |

## 6. Rules checked

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree - the unit-8/9/int-14i
pattern; spec.lock untouched by the diff, its two @rule mentions are comment text at spec.lock:5/:11; a pure
verbatim move of host-only code - no SPEC rule's behaviour, no numerics, no kernel, no engine/spec surface).

## 7. This run's rules

REVIEW-RESULT.md the only file written and committed (named-path `git add -f` past the shared exclude entry that
names it - the house pattern; the int-14i review it replaces is preserved in history at 7dba61084); no code edited;
no GPU/engine/nvidia-smi/card time (the CUDA build is build-only - its binary never ran; the serve suite's
engine-side processes are the Python fake-engine wrappers, CUDA_VISIBLE_DEVICES emptied for every run); no path
outside the worktree read/listed/written except the two toolchain trees and the nvcc the manager's instruction names
for the plan's checks, and the sanctioned venv; relative paths only; no cd / cd ..; no git stash; no pkill -f /
pgrep -f; scratch/review/ for this review's logs and build; no git add -A; no sub-agents; no questions asked; no
Co-Authored-By / Claude-Session / Assisted-by lines; no push.