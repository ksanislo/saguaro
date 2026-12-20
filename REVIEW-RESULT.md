VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - p4-unit-19 (local agent review)

Review of `git diff 7dba610841c1a30349baf8c5732c5ce4e9098f46..HEAD` (b688b9a3a; the move commit e6a789b37 + the
report commit) against PLAN-p4-unit-19.md and REPORT-p4-unit-19.md, with ref/unit-19-section.md and
ref/REPORT-p4-split-map-3.md (sections 7, 7.1, 7.2) as the binding map text. Every load-bearing claim was
re-verified at the source and by re-running the plan's checks CPU-only on this host; nothing was taken on the
report's word. No blocking finding and no FIX-FIRST trigger: the move is verbatim (re-verified by this review's
own normalized diff, not the coder's script), every plan item is done with a commit, no test was changed or
weakened, and every plan-named suite re-runs to the report's figures or better. Findings are nits/observations
for the manager (N1-N6 below); the GPU/platform owed list is the map's and stands (section 4).

## 1. What this review re-ran and re-checked (all CPU-only, one at a time)

- **The verbatim chain, independently.** scratch/review_verbatim.py (this review's own): base region
  generate.cpp 23143-23545 at 7dba61084 (403 lines; first statement `auto sync_stages = [&]() -> bool {`, last
  `}();`, `ConvStreams writers = slot_writers();` right before, `auto br_env_ms` right after - all re-verified
  against the base extract) vs engines/qfn/src/sched/read_run.cpp, through the disclosed rewrite classes only
  (st.<field> -> j.<field> for the 17 job fields, st.<local> -> <local>, st.stage_dev(k) -> stages[k]->dev,
  st.stage_count -> stages.size(), st.slot_checks -> bs[(size_t) b].checks, sync_stages(st) -> sync_stages(),
  the accessor wrapper form, whitespace/comments). Result: block A (sync_stages+read, 155 vs 155 code lines) and
  block B (deeper, 9 vs 9) identical except the disclosed signature/`};`->`}` wrapper lines; block C (the five
  statics) identical in every inner body, differing only in the disclosed accessor form (static const X name =
  []{}(); -> X name() { static const X value = ...; return value; }) and the cross-reference reads
  (adm_multi -> adm_multi(), br_max -> br_max()); 0 unexplained differences; 0 leftover st.X tokens. The block
  arithmetic reconciles with the report: 166 + 9 + 45 = 220 moved lines, 183 stayed.
- **The state struct and the call sites.** ReadRunState's 38 members initialized in declaration order at
  generate.cpp:23154-23161 (order verified member by member). The 22 rewritten call-site lines carry 25
  qualified references (read x1, sync_stages x2, deeper x5, adm_multi x3, br_max x4, br_fast x4, br_chunk x2,
  br_dec_windows x4) + the 1 construction; 42 strata::sched:: lines at the tip = 19 pre-existing + 23 new, as the
  report says; 0 bare old-name references and 0 unqualified sync_stages/deeper calls remain. deeper's
  `const ConvCheckpoint*& land` reproduces the captured-reference semantics at the five call sites
  (generate.cpp:23225-23229). The five callables are declared once and never reassigned (generate.cpp:14185,
  19340, 19377, 21875, 23037), so the std::function copies see the same objects the captures reached;
  yarn_move's defaulted seventh parameter (generate.cpp:19342) stays defaulted through the 6-parameter
  std::function. stage_count-by-value is safe: `stages` is only push_back'd at startup (generate.cpp:5678) and
  never resized during serving. Lifetimes/threads unchanged: rrs is built on adm_read's stack before the reader
  thread (generate.cpp:23162) and the thread joins at :23191 before adm_read returns; the references bind the
  same locals the [&] captures had. No new locks; grid_collect's grid_mu path (generate.cpp:23038) is the same
  call path as before.
- **Accessor timing (the report's open question 2), verified safe.** The five statics now read on first call
  instead of at the old declaration seat (base 23501-23545). Nothing between the old seat and the first call can
  change their values: the only setenv calls in generate.cpp are at :2836-2871, :4337, :11115-11117 - none on the
  three moved names - and set_repeatable is only at :1127; all precede the old seat. The br_max stderr diagnostic
  now prints at the first br_dec_windows() call (generate.cpp:23558, main thread, pre-serve-loop) rather than at
  the old seat - a slight shift in startup stderr ordering, no protocol-visible change (the protocol is stdout
  protocol_printf).
- **The C5 ledger.** check_env_ban rc 0: 3125 reads, 2273 pairs - the report's figures exactly. The three reads
  are in read_run.cpp under src/ (read_run.cpp:226, :261, :277); the two generate.cpp pairs are out, three
  read_run.cpp pairs in; the (generate.cpp, SAGUARO_SLOT_ADMIT_MULTI) pair stays and is justified - the cy_on
  getenv remains at generate.cpp:21460 (verified). The three names' NEUTRAL entries in
  tools/test_repeatable_switches.py (:51, :55, :84 - the map's C5 line numbers) stay valid; the test passed in
  this review's tools run.
- **The build seats.** C3: read_run.cpp joins strata_sched behind the GPU gate (engines/qfn/CMakeLists.txt:2245-2249),
  the strata_mem precedent's exact shape (:1367-1369); the strata executable (generate.cpp) sits inside the
  SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP gate (:804), so a CPU build compiles neither the header nor the TU -
  no undefined-symbol class; strata_prefill is defined before the link (:1321) and no link cycle exists. C4: the
  Metal host-list line (metal/CMakeLists.txt:153) seats the TU; check_non_linux's phase-2 full set (53 entries,
  tools/check_non_linux.py:436) includes src/sched/read_run.cpp and compiled it in the non-Linux world - rc 0,
  33/33 phase-1 + the two documented SKIPs (pool.cpp's platform-header gap, generate.cpp's sf_json.h SDK header,
  both as at base), backend definitions 640/562 all defined. C1: the include sits after the ../conv/checkpoint.hpp
  seat (generate.cpp:254), the map's keep-both slot. C2: gen_region_map --check rc 0, R71 resolves in its new home
  (def@40 range 40-47, "(moved: engines/qfn/src/sched/read_run.cpp)") - the report's figures exactly.
- **The plan's named checks, re-run here (never a manager action):**
  - CUDA sm_75 build, as the plan names it (nvcc /usr/local/cuda-13.1/bin/nvcc, arch 75, tests OFF): rc 0 with the
    two touched TUs forced to recompile; read_run.cpp zero warnings; the one generate.cpp -Waddress at :19424 is
    the pre-existing `why == "no VRAM for its YaRN RoPE rows"` - identical text verified at base 19423, outside
    every hunk (scratch/review_cuda_build.log). nm over libstrata_sched.a: all 8 functions T (sync_stages, read,
    deeper, adm_multi, br_max, br_fast, br_chunk, br_dec_windows), the 5 accessor first-call statics present as b
    (BSS) with guard variables, 0 undefined strata::sched symbols; saguaro-qfn linked - build-only, nothing run.
  - The plan's HIP syntax check, run as written on this host
    (python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
    /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16): rc 0, **91 of 91 HIP compiles clean for
    gfx1201** (scratch/review_hip_syntax.log) - the report's figure exactly.
  - qfn ctest (scratch/build-qfn, cache verified CPU-only): 180 tests - 174 passed, 4 skipped (expert_multi_test,
    native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2), 2 failed = the known host-NUMA pair one for one
    (pool_tasks_test Timeout + pool_cores_test Failed); session_dir_test passed; 180.28s
    (scratch/review_ctest.log).
  - serve suite (the sanctioned venv python, the documented discover command): 2458 tests, **OK (skipped=24)**,
    rc 0 - zero errors in this run (scratch/review_serve.log).
  - tools suite (tools/run_tests.py): 3758 tests - 3715 ok, 40 skipped, 3 failed = exactly the known base set one
    for one (test_rename_upstream.RealTree x2 - the pre-existing 37-file rename drift, none of them this diff's
    files; test_repo_tidy.test_no_task_files_tracked - the known task-file class, now 27 tracked files including
    this unit's plan-mandated REPORT-p4-unit-19.md, dropped at the merge) (scratch/review_tools.log).
  - The house lints, all rc 0: check_env_ban (3125 reads, 2273 pairs), gen_env_switch_table --check,
    check_hip_compat, gen_region_map --check, check_non_linux.

## 2. Findings by severity

**Blocking: none. FIX-FIRST triggers: none** - no required plan item is absent, no test was changed from
answered to refused/fails, no assertion weakened (the diff touches no test file at all), the feature-OFF path is
the moved code itself (a pure move: identical statements, verified above), serve/qfn_engine.py is untouched (the
generated-file rule does not engage), and the diff carries no path outside the repo and no secret (the only
absolute paths anywhere in the unit are the plan's own HIP command's toolchain trees, run as written, and the
sanctioned venv).

Nits and observations (none blocks the merge):

- **N1 (report wording, substance holds).** REPORT-p4-unit-19.md section 3 (C4) says "check_non_linux's phase-1
  host set covers it, rc 0". Phase 1's set is the ${S}/platform/ and ${S}/core/ entries only
  (tools/check_non_linux.py:9-10; host_sources() returns 33 entries, none under sched/). The TU is covered by
  phase 2's full set (host_sources_full, 53 entries - tools/check_non_linux.py:436-439), where it compiled in the
  non-Linux world under the run this review re-ran (rc 0). The claim's substance - the tool verifies read_run.cpp
  compiles in the Mac-approximation world - is true; the phase named is not. The same wording covers chunk_plan.cpp
  and batch_stall.cpp (units 9/12), so it is the report's inherited phrasing, not a new defect.
- **N2 (the struct vs the map's literal listing - for the manager's ratification, the report's open question 1).**
  The map's ReadRunState listing names "references: bslot_ss, stages, j ..., dr, writers, n_st, adm_main_dev, the
  yarn level". The implementation holds `stages` as stage_count-by-value (read_run.hpp:106) + the stage_dev
  callable (:107), and `j` decomposed into 17 field references (:86-102). Both deviations are type-forced: GpuStage
  and AdmJob are main-local types a header cannot name, and the map itself keeps GpuStage in generate.cpp until the
  R17 split. The house rule ("state structs hold main()'s locals by reference", map section 7) is honoured for every
  member that can be held by reference, the two exceptions resolve to the same objects (stage_dev reads the same
  stages[k]->dev live; the field references bind the same members), and stage_count is safe while `stages` is never
  resized (generate.cpp:5678 is the only mutation, at startup). Disclosed, unit-13 precedent; recorded for the
  manager, not a violation.
- **N3 (accessor timing - disclosed, verified safe here).** The five statics read on first call rather than at
  main()'s old declaration seat; section 1 above verifies nothing between the two points can change their values
  (no setenv on the three names, set_repeatable only at generate.cpp:1127, all before the old seat). The one
  observable difference is the br_max stderr diagnostic printing slightly later in the startup sequence (first call
  via br_dec_windows() at generate.cpp:23558, main thread, before the serve loop) - stderr only, no protocol
  interleaving change; the serve suite's clean run corroborates.
- **N4 (load-flake corroboration).** This review's standalone runs fired neither load-flake class: serve 2458 OK
  with 0 errors (the report's two post-SIGINT p.wait(15) errors did not fire), tools with exactly the known 3
  (the report's three flakes - test_p40_sweep_disk, test_setup_tui x2 - did not fire; 3715 = the report's 3712 +
  the 3). The report's "load-correlated, not tree-determined, listed not fixed" characterization stands; the diff
  touches no serve/ or Python file.
- **N5 (trivial arithmetic).** The report says "19 patterns, 24 substitutions"; this review counts 25 qualified
  references across the same 22 call-site lines (double references on generate.cpp:23654 and :23839). The line
  count and the mechanical correctness are unaffected; noted only for the record.
- **N6 (coverage class, precedent-consistent).** No CPU test executable links strata_sched (GPU-gated; the report's
  open question 6, the unit-9/12 pattern) - the moved code's coverage is the verbatim chain, the CUDA build + nm,
  and the on-card G0 owed below. Consistent with the accepted precedent; the map assigns G0 to the manager.

## 3. Plan conformance

Every item the PLAN requires (PLAN-p4-unit-19.md; the map's section 7 conventions and the unit-19 section it names
as binding), each with its commit:

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Base: int-14i (saguaro/q1-int-14i, tip 7dba61084, carrying unit 9) | done - branch base is 7dba61084 (verified) |
| 2 | The unit, verbatim from ref/unit-19-section.md (R71: sync_stages, read with its nested run, deeper, the five read-beat statics) | done - e6a789b37; verbatim chain re-verified by this review's own normalized diff (section 1), 0 unexplained differences |
| 3 | Line numbers are map-3's; the region re-found at this base by its first and last statements | done - generate.cpp 23143-23545 (403 lines); first/last statements and the writers/br_env_ms neighbours re-verified against the base extract |
| 4 | One unit per commit (map section 7) | done - e6a789b37 (the move + its map-mandated C1-C5 accompaniments), b688b9a3a (the report) |
| 5 | The move separate from any change | done - pure move; no behaviour change, no test change, no drive-by edits in the diff (the 8 files are the move + the accompaniments + the report) |
| 6 | State structs hold main()'s locals by reference (the unit-5/6/7/12 pattern) | done - 34 of 38 ReadRunState members are references to the same main() locals the captures reached; the two exceptions (stage_count/stage_dev, the decomposed j fields) are type-forced by main-local GpuStage/AdmJob, disclosed, unit-13 precedent (observation N2) |
| 7 | The namespace the map names | done - strata::sched (read_run.hpp:61; the map's section 7 namespace list) |
| 8 | The region's env reads land in the unit's .cpp under src/ (C5) | done - the three reads at read_run.cpp:226/:261/:277; the ledger pairs moved and check_env_ban rc 0; the (generate.cpp, SAGUARO_SLOT_ADMIT_MULTI) pair stays, justified by the cy_on read at generate.cpp:21460 (verified) |
| 9 | Behaviour byte-identical: the qfn ctest as at base (the same known failures only) | done - coder 174 passed/4 skipped/2 failed (the known NUMA pair); this review re-ran: identical figures (section 1) |
| 10 | Behaviour byte-identical: the serve suite as at base | done - coder 2458 (2 errors + 24 skipped, twice - the documented load-flake pair); this review re-ran: 2458 OK skipped=24, 0 errors (section 1) |
| 11 | Behaviour byte-identical: the tools suite as at base (the same 3 known base failures only) | done - coder 3758 with the known set + 3 load flakes; this review re-ran: 3758, 3715 ok, 40 skipped, 3 failed = exactly the known base set (section 1) |
| 12 | The CUDA sm_75 build of the touched files (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done - coder rc 0 build-only; this review re-ran: rc 0, both touched TUs recompiled, zero warnings from read_run.cpp, the generate.cpp -Waddress confirmed pre-existing at base 19423, nm clean, saguaro-qfn linked, nothing run (section 1) |
| 13 | The HIP syntax check (the plan's command, as written, on this host) | done - coder 91/91; this review re-ran the plan's command as written: rc 0, 91 of 91 clean for gfx1201 (section 1) |
| 14 | REPORT-p4-unit-19.md (git add -f) | done - b688b9a3a, force-added past the shared exclude (the house pattern the plan names) |
| 15 | Named paths, plain messages, no attribution, no push | done - no Co-Authored-By/Claude-Session/Assisted-by trailers in either commit (verified); e6a789b37 carries the 7 move files, b688b9a3a the report; the branch has no upstream (no push) |
| 16 | The map's GPU-owed for the unit (G0 on CUDA/HIP after the move - the map assigns it to the manager) | done as listed - REPORT section 5 and section 4 of this review name it; not run here (no GPU use in a review, per the run's rules) |
| 17 | The map's section 7.1 expected conflicts recorded for integration (C1-C5) | done - REPORT section 6; this review verified each seat at its source (section 1: C1 generate.cpp:254, C2 gen_region_map --check, C3 CMakeLists.txt:2245-2249, C4 metal/CMakeLists.txt:153, C5 the ledger) |

## 4. GPU / platform owed (listed, not run - the manager's)

- G0 on CUDA/HIP after the move (placement/behavior identity, the unit-13 pattern) - the map's owed for this unit,
  "the only one whose GPU-owed list is not empty": the moved bodies' host-side sync surface (device_sync,
  cudaStreamSynchronize, the OnDevice wraps, stage_stream's streams) exercised on real cards.
- The on-card admission exercise: the SAGUARO_SLOT_ADMIT_MULTI path and the SAGUARO_BATCH_READS_* knobs, through
  the moved read/run (the report's section 5).
- The qfn-metal CI job's real-SDK compile of the new seat (read_run.cpp under metal_compat - this review's
  check_non_linux run covers the Mac-approximation world only, section 1's C4).
- The standing list (the int-14i review's F3): the HIP/Metal/Windows parent builds, G0 generally.

## 5. Rules checked

Rules checked: none touched - the diff changes no spec.lock pin and no @rule tag anywhere in the tree (the 8 files
are C++/CMake/ledger/Moved-dict/report only); plans/arch-next/SPEC-saguaro.md is absent in this tree, as the
int-14i review found, so there are no SPEC rule ids to name for a change that engages none.

## 6. This review's process

Read-only apart from REVIEW-RESULT.md: no code, test, build-file or ledger file edited; the review's own tooling
and logs live under scratch/ (scratch/review_verbatim.py, review_base_generate.cpp, review_generate_diff.txt,
review_cuda_build.log, review_hip_syntax.log, review_ctest.log, review_tools.log, review_serve.log,
review_non_linux.log); REVIEW-RESULT.md is the only file written and committed (named-path add -f, the house
pattern). No GPU use of any kind: the CUDA build and the HIP syntax check are build-only (no binary run, no card
time, no engine, no nvidia-smi); the test modules the plan names (the qfn ctest, the serve suite, the tools suite)
were run one at a time, standalone, after the builds; no sub-agents; no git stash, no pkill -f / pgrep -f, no
push; no path outside the worktree read, listed or written except the plan's own HIP command's two toolchain trees
(run as written on this host, per the plan and unit 13's resolution) and the sanctioned venv python; relative paths
everywhere else, no cd (ctest --test-dir used); tools/review_lint.py run against this file before the commit.