VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - p4-unit-16 (local agent review)

Read-only review of `git diff 7dba610841c1a30349baf8c5732c5ce4e9098f46..HEAD` (3fc99a8ec the unit - 5 files
+402/-162; 84f4f7664 the report; the range also carries unit 15's already-reviewed branch - 90fabcd18 + b7afb6e83,
reviewed MERGE-WITH-NITS at f146f7114 - and the b65caef74 merge that lands it, the plan's order) against
PLAN-p4-unit-16.md, REPORT-p4-unit-16.md and the map's binding sections (ref/unit-16-section.md;
ref/REPORT-p4-split-map-3.md sections 7/7.1, the R72/R73 rows). Every load-bearing claim was re-verified at the
source and by re-running the plan's named checks CPU-only; nothing taken on the report's word. The two toolchain
checks the plan names (the CUDA sm_75 build, the HIP syntax check) were run by this review per this run's
instruction that they are reachable here and never a manager action: the CUDA build rc 0 with the three touched
files recompiled in-session (the coder's build tree's objects were deleted and rebuilt so the check is this
review's own), the HIP syntax check 91/91 clean - both green. No blocking finding, no FIX-FIRST trigger: the move
is verbatim (143 lines, 0 fails, re-run on an independently re-extracted base region), every plan item is done
with a commit, every plan-named suite re-runs to the base's figures (the only deltas are load flakes proven
unrelated - N2/N3), and the R72/R73 boundary the report discloses (section 7.1) is verified against the map-3
base to be the only cut a lambda allows - finding F1 records it for the manager with the analysis, no code action.

## 1. What was re-verified, and how

- **The region and the move.** The base region was re-extracted independently (`git show
  3fc99a8ec~1:engines/qfn/src/program/generate.cpp` lines 23249-23391 - 143 lines, first statement `auto
  br_env_ms`, last `};` closing fl_take) and is byte-identical to the check's own extract
  (scratch/p4u16/region_r72_prefix.txt, diffed). The verbatim check was re-run
  (scratch/p4u16/check_verbatim.py): **143 lines compared, 0 fails**, as the report claims. The rule list was
  read line by line: every substitution is a disclosed seam (capture reads through the state, the lambda -> the
  template signature, BSlot -> Slot, ConvCheckpoint -> strata::conv::ConvCheckpoint, Clock::now ->
  std::chrono::steady_clock::now, drive.d -> st.dispatch, the persist_slot call passing the lambda's three
  defaults explicitly, the block statics' `static` dropped, the strict 8-space de-indent); the comment lines carry
  no substitutions; the lambda's closing `};` - a context line in the diff - is reused as the state initializer's
  closing, which is why the hunk is -148/+25.
- **The map-3 base cut (the R72/R73 boundary, report section 7.1).** Verified against scratch/p4u16/base_map3.cpp:
  the map's R72 range (23647-23893) ends at `const auto now = Clock::now();` inside adm_multi_run's br_tick
  (map-3 line 23893) and R73 (23894-) opens at `auto ms = ...` (line 23894) - the map's own manifest cuts the
  br_tick lambda between those two lines. A lambda cannot be moved partially, and splitting it would be a change
  the map's house rule ("moves separate from changes", section 7) forbids; the map's R73 row (map:162 - `ms`, the
  read-beat gate + `GateOff` + the loan sizing + the piece cap, `take`, `make_piece`, `queue_pieces`, `finish`,
  `at`, `cy_done`) is the lambda's body and map:312 assigns it "after R67/R71's seams"; the unit-16 section's own
  ReadBeatState sketch (bs, adm_stop_of/adm_paused/adm_reading, fast_lane_max, grouped/stage_serving/
  stage_split_only, the BrGate) carries none of adm_multi_run's locals, its C6 seam is fl_take's parse
  (map:348 - "fl_take parses its line with adm_parse"), and its heading is "Unit 16 - serve/" while the R72 table
  row's destinations are "serve/ + sched/" - the turn machine's sched/ half is a later unit's. The coder's
  resolution - move the physically whole 143-line prefix, leave adm_multi_run whole in main() with its references
  qualified, disclose - is the only cut a lambda allows and honours the map's own structure. F1 records it; the
  unit-15 review's share_block boundary (REVIEW-RESULT f146f7114's own finding class) is the precedent.
- **The state struct and the seat.** ReadBeatState (read_beat.hpp:100-161) carries the map's sketch plus every
  other local the region's [&] captured. The seat (generate.cpp:23260-23269, comment :23250-23259) was traced
  member by member against the struct declaration: 41 members, position-for-position in declaration order. The
  bindings are the same main() locals the captures had (fast_lane_max/grouped/stage_serving/stage_split_only,
  admission_parse_state, bs/adm_stop_of/adm_paused/adm_reading/adm_cancel/adm_mtp_ready/adm_queued, o.max_context/
  o.prompt_cache, n_vocab/nan_flush/cvec_cached, the six injected callables, the yarn pair, fl_fixed_ms/fl_adaptive/
  fl_adaptive_max/fl_lane_row_ms/efit_on, bslot_ss/g/batch_mtp/slot_mtp/turn_slot/ckpt_pool/stall_watch, drive.d,
  pipe_rows, ver, adm_queued_at). The std::function signatures were checked against the real lambdas: persist_slot
  (generate.cpp:20717 - the call's explicit `false, false, nullptr` are exactly the lambda's turn/eidle/skip
  defaults), slot_fit (:17715, -> int), stage_verifier (:19459, -> Verifier&), mtp_pass_idle (:7322, std::string&),
  slot_turbo (:16619, int/int/int), adm_deepest_slot (:21976, returns admit_reuse::pick). adm_stop_of is
  `std::vector<std::atomic<bool>*>` (:21449), turn_slot `std::vector<TurnHold>` (:13360), ckpt_pool
  `CheckpointPool` (:12879, the :1974 using), stall_watch `BatchStallWatch` (:12884), Drive::d is
  `strata::core::ExpertDispatch` (:1544), admission_parse_state is `const AdmissionParseState<BSlot, PfPart>`
  (:21563, unit 15's C6 seam). Clock is generate.cpp:592's `using Clock = std::chrono::steady_clock;` - the
  header's `std::chrono::steady_clock::now()` is the same type. The references bind the same locals the captures
  had, so every later write is seen as the capture saw it (the unit-5/6/7/12/15 pattern).
- **The qualified references.** No unqualified reference to a moved name (br_gate, br_dec_share, br_dec_max_ms,
  br_dec_drain_ms, fl_take, br_env_ms) is left in generate.cpp - grep finds only the include (:224), the seat
  comment (:23250-23259) and the stale "(the br_gate static above)" comment (:23338, the report's section 7.4
  disclosure). The report's "22 references" is exact: 12 `strata::serve::br_gate` references (11 lines - :23343-
  23344 is one statement carrying two) + 10 `strata::serve::br_dec_*`. The two fl_take call sites (:24137,
  :25665) are the same statements, positions and conditions as the base, with the state threaded first.
- **C5 (the env reads).** read_beat.hpp carries no getenv (grep rc 1); the three SAGUARO_BATCH_READS_DECODE_*
  reads are in src/serve/read_beat.cpp:45-47 through the file-local br_env_ms (the region's own reader, body
  verbatim), bounded exactly as the base bounded them (SHARE min(0.9, .), defaults 4000/10000). The header
  declares the three figures + the gate extern (the unit-9 split). config/env_reads_allow.txt and spec.lock are
  untouched across the whole range (git diff rc-empty).
- **The statics' storage timing (report section 7.3).** BrGate (br_gate.hpp:21-26) has no user-defined
  constructor - default-constructed atomics/mutex/cv, nothing read, no side effect - so the gate's construction
  moving from first-pass to startup is unobservable; the three figures read getenv at startup instead of first
  pass and nothing writes the environment in between. Disclosed, sound.
- **The generated-file rule.** serve/qfn_engine.py is untouched (the range's diff is empty for it; unit-16's
  commit is the 5 files below). No fixture or test reads fl_take/br_gate/br_env_ms by name - the only mention
  outside engines/qfn is tools/test_repeatable_switches.py:13's docstring prose; the report's "no fixture
  updates" claim verifies (and the serve suite's 2458 confirm it).
- **The region map.** gen_region_map --check rc 0 with R72 resolving at generate.cpp:23270-24256 (the
  adm_multi_run anchor intact). No MOVED entry is correct: the dict's own R20 comment (gen_region_map.py:270-272)
  records that an entry is needed only when the anchor stops resolving in generate.cpp - R72's does not. Unit 15
  added R67's entry because its anchor moved out; the asymmetry is the tool's documented rule.
- **The commits.** 3fc99a8ec is the unit alone (5 files, +402/-162 - the move plus its forced CMake seats, the
  suites green at it); 84f4f7664 is the report (git add -f). One unit per commit, the move separate from any
  change. Neither message carries a Co-Authored-By / Claude-Session / Assisted-by trailer (grepped). The branch
  has no upstream (nothing pushed). generate.cpp is 31823 lines at HEAD (31945 - 122 = the report's figure).
- **No paths outside the repo, no secrets.** The new files carry only repo-relative includes and prose; the diff
  adds no absolute path, no key, no token. The only absolute paths in the whole run are the two the plan and this
  run's instructions name (the nvcc at /usr/local/cuda-13.1, the HIP toolchain trees) and the sanctioned venv.
- **Locks, threads, stdout.** No new lock site: the move adds none; BrGate's mu/cv usage is the base's, reached
  through the same qualified calls (between_chunks, br_tick, GateOff) from the same threads. The fprintf(stderr)
  lines moved verbatim - the same messages, the same order, from the same two call sites - so the stdout/stderr
  line interleaving is unchanged. fl_take is called from the main thread as the lambda was; the state is const&
  in it; no new thread.

## 2. The checks (all run here, CPU-only, one at a time; logs under scratch/review/)

1. **Verbatim** - re-run: 143 lines, 0 fails (section 1). The base extract re-extracted from git and diffed
   byte-identical.
2. **g++ metal_compat-stub syntax arm** - re-run with the metal include roots reconstructed from
   metal/CMakeLists.txt + engines/qfn/CMakeLists.txt (metal_compat first, then metal/include, engines/qfn/include,
   engines/qfn/src, src, include, runtime/{mem,platform,sample,conv}/include, -DCUDART_VERSION=12060,
   -DSTRATA_VERSION="0.1.49.2" from the build's own compile_commands): rc 0, zero output, on generate.cpp
   (syn_gen16_r.log), read_beat.cpp (syn_seat16_r.log) and admission_parse.cpp (syn_seat15_r.log) - the move's
   real Metal-path compile check on this host; the first attempt's only failure was the missing quoted
   STRATA_VERSION (my invocation, not the code).
3. **tools/gen_region_map.py --check**: rc 0 (regionmap16.log), R72 at generate.cpp:23270-24256.
4. **tools/check_env_ban.py**: rc 0 at the base's figures - 3125 reads, all in the allowlist (2272 pairs)
   (envban16.log); no ledger movement (the reads are indirect, invisible to the scanner before and after).
5. **tools/test_repeatable_switches.py**: Ran 5 tests, OK - the NEUTRAL entries for the three names stay valid
   (the br_env_ms call sites are under engines/qfn/src).
6. **tools/gen_env_switch_table.py --check**: rc 0 (envtable16.log - the tool is silent on success).
7. **tools/check_hip_compat.py**: rc 0 (hipcompat16.log); the tool's own SyntaxWarning line is pre-existing
   tool output, not this tree's.
8. **CPU build**: the coder's scratch/build-cpu16 (the plan's flags) verified up to date at HEAD (ninja: no work
   to do) with its log 466/466 targets, zero warnings (cpu16_build.log re-checked: 276 Building lines, 0
   warning). The strata executable is GPU-gated, so arms 2 and 9 are the moved code's real compile checks.
9. **The CUDA sm_75 build** (the plan's named check): configure on the plan's flags rc 0 (cu16_configure.log -
   the coder's tree had lost build.ninja to the interrupted first pass, so configure was re-run; 4.7s on the
   existing cache), then `cmake --build --target strata -j 16` rc 0 (cu16_build.log - 21 steps incremental, 8
   pre-existing nvcc #177-D warnings all in the untouched moe_fused_iq.cu). The three touched files' objects were
   then deleted and rebuilt in this session (cu16_build2.log): admission_parse.cpp, read_beat.cpp, generate.cpp
   all rc 0; the build's single warning is the pre-existing -Waddress at generate.cpp:19425 (`why == "no VRAM for
   its YaRN RoPE rows"` - base :19424, the +1 shift is the include line; outside every diff hunk :253,
   :23250-23431, :24137, :25665), zero from read_beat.cpp/admission_parse.cpp. Binary-level (build-only, the
   binary never run): nm -C on saguaro-qfn shows br_dec_share/br_dec_max_ms/br_dec_drain_ms/br_gate all defined
   (B - the namespace-scope objects the statics became), zero undefined strata::serve:: references, and
   fl_take instantiated as `strata::serve::fl_take<main::BSlot, main::PfPart, main::TurnHold>` - the template
   resolving in generate.cpp's TU, as designed. saguaro-qfn linked (the strata target).
10. **The HIP syntax check** (the plan's named check, the plan's exact command): rc 0, **91 of 91 HIP compiles
    clean for gfx1201** (hip16.log) - the base's figure one-for-one. The tool globs top-level src/*.cu only and
    this unit adds no .cu files; the moved code is host-only, covered by arms 2 + 9.
11. **qfn ctest** (CUDA_VISIBLE_DEVICES= empty, scratch/build-cpu16): run 1 - 180 tests, 173 passed + 4 GPU skips
    (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2 - the known four) + 3 failed:
    the known NUMA pair (pool_tasks_test Timeout, pool_cores_test Failed) + turn_save_test. turn_save_test passes
    alone (1.12s, --output-on-failure) - a load flake, the same class as unit-15 review's session_dir_test; run
    2 (ctest16_run2.log): 174 passed + 4 skipped + the known NUMA pair only - the base's figure one-for-one.
12. **The serve suite** (CUDA_VISIBLE_DEVICES= /opt/llm/saguaro/.venv/bin/python -m unittest discover -s serve -t
    .): Ran 2458 tests, OK (skipped=24) - the base's figure one-for-one (serve16.log; the ResourceWarning lines
    are stderr noise, the summary is OK).
13. **The tools suite** (CUDA_VISIBLE_DEVICES= /opt/llm/saguaro/.venv/bin/python tools/run_tests.py): Ran 3758
    tests, failures=3, skipped=51 (tools16.log) - exactly the 3 known base failures (test_rename_upstream.RealTree
    x2 + test_repo_tidy.RepoTidy), one-for-one; the report's run-1 fourth failure (test_setup_dash.IdleScreen's
    timing test) did not reproduce. The bare "FAIL: the on arm's mean KL ..." line is the captured stdout of the
    self-guarding comparison gate ("a FAIL or a CHECK leaves the switch off, which is what ships anyway") with
    its test OK - the report's reading, confirmed; the summary's failures=3 carries only the three headers.

## 3. Findings (no blocking finding; none is FIX-FIRST)

- **F1 - the R72/R73 boundary, for the manager's awareness (no code action; the manager may overrule).** The
  map's unit-16 Contents row names adm_multi_run, and the plan says "the unit, verbatim from the map". The coder
  left adm_multi_run whole in generate.cpp with its 22 references qualified. This is not a skipped item: the map's
  own manifest cuts the br_tick lambda mid-body (verified against the map-3 base - R72 ends at `const auto now =
  Clock::now();`, R73 opens at `auto ms = ...`, section 1 above), a lambda cannot be moved partially, splitting it
  would be a change the map's house rule forbids, and the map's unit-16 section itself is serve/-scoped (state
  sketch without adm_multi_run's locals, C6 = fl_take's parse seam, "Unit 16 - serve/" against the R72 row's
  "serve/ + sched/" destinations - the turn machine's sched/ half is a later unit's, map:312). The report
  discloses the boundary in full (section 7.1) with the map-3 verification; the unit-15 review's share_block
  boundary is the precedent class. Listed so the manager sees it; nothing to fix here.
- **F2 - the include's seat deviates from the map's C1 slot (disclosed, sound; the manager may overrule).** The
  map's C1 seats each unit's header in generate.cpp's strata include block (~:54/55). read_beat.hpp reaches
  ../../../src/conv/checkpoint.hpp (unit 10, CUDA-typed), and generate.cpp seats that include deliberately after
  its _WIN32 block to keep the Windows include order unchanged - so the read_beat.hpp include sits at :256 with
  it, after `#include <cuda_runtime.h>`, with a comment saying why. The Windows order is unchanged, the strata
  block's shape is intact; a C1-slot seat would have reordered the Windows includes. Disclosed (report section
  7.2); no action.
- **N1 - the two new files' missing trailing newline** (read_beat.hpp ends `}  // namespace strata::serve` with no
  final newline; read_beat.cpp likewise) - the sibling seat files' pattern (admission_parse.hpp/.cpp and
  batch_stall.cpp all lack it; unit-15 review's N1). Cosmetic; a later tidy pass can fix the family at once.
- **N2 - the tools suite's load-flake set.** The report's run-1 fourth failure (IdleScreen's timing test) is
  disclosed in full with its solo-pass evidence and did not reproduce in this review's full run (exactly the
  known 3). The coder's disclosure is accurate.
- **N3 - this review's qfn ctest run-1 turn_save_test flake** (passes alone 1.12s, passes in run 2): a load
  flake, not in the known base set, unrelated to the move's code (the turn-save path is untouched); recorded for
  the run record only.
- **N4 - the report's seat citation drift**: the report cites the seat at ":23247-23283" (sections 2/6); the seat
  is the comment at :23250-23259 + the state at :23260-23269 (:23247-23249 are br_dec_windows' lambda, which
  stays). The struct's own ":23260" cite (section 2) is exact. Same class as unit-15 review's N5; no action.
- **N5 - the report's "22 references" is exact** (12 br_gate counted as references across 11 lines + 10 br_dec_*);
  recorded as verified, no action.

## 4. GPU work owed to the manager (none run here; the built artifacts were never executed)

The report's section 5 list, confirmed current: (1) the Metal/macOS build - the seat is on
SAGUARO_METAL_HOST_SOURCES (metal/CMakeLists.txt:154, the unit-12/15 shape) and the stub arm covers the host
side, the real Xcode/clang build is owed (no Mac here); (2) the on-card / engine run - the fast lane's take/pre,
the gate's share/max/drain figures, the yield loop's br_tick waits, the read share, end to end on a card (the
built sm_75 binary was never run - build-only; the move is byte-identical, so this is the standing owed list, not
this unit's new risk); (3) the Windows clang-cl build of generate.cpp + the header (the include's seat keeps the
Windows order, the real compile is owed); (4) the host-env pair's card-side status (pool_tasks_test/
pool_cores_test - the standing list). The plan's two toolchain checks (the CUDA sm_75 build, the HIP syntax
check) were run by this review and are green (section 2, arms 9 + 10) - they are not owed.

## 5. Plan conformance

| # | The plan's item (PLAN-p4-unit-16.md) | Status |
|---|---|---|
| 1 | Base int-14i (7dba61084); the branch carries it | done - the branch is 7dba61084's descendant via b65caef74 (unit 15's branch, a direct descendant of the plan's base) |
| 2 | Order: after p4-unit-15, consuming its adm_parse/AdmReq (the map's C6) | done - b65caef74 merges unit 15 first; read_beat.hpp:62 includes admission_parse.hpp; the state's adm_state member binds main()'s AdmissionParseState (generate.cpp:23262) |
| 3 | The unit verbatim from ref/unit-16-section.md | done (3fc99a8ec) - the whole prefix the map's own R72/R73 cut allows (143 lines verbatim, 0 fails); adm_multi_run stays whole per the map's R73 assignment - the disclosed boundary, finding F1 (manager may overrule) |
| 4 | The region re-found at this base by its first and last statements | done - first `auto br_env_ms`, last `};` closing fl_take; the extract re-verified byte-identical at 3fc99a8ec~1:23249-23391 (section 1) |
| 5 | One unit per commit | done - 3fc99a8ec is the unit (5 files); the report is separate (84f4f7664) |
| 6 | The move separate from any change | done - a pure move; no behaviour change (the suites are the base's one-for-one, section 2) |
| 7 | The state struct holds main()'s locals by reference | done - ReadBeatState's 41 members traced field-by-field against the seat (section 1); the map's sketch (bs, adm_stop_of/adm_paused/adm_reading, fast_lane_max, grouped/stage_serving/stage_split_only, the BrGate) all present |
| 8 | The namespace the map names | done - strata::serve (read_beat.hpp:77) |
| 9 | The region's env reads land in the unit's .cpp under src/ (C5) | done - br_env_ms + the three statics + the gate defined in src/serve/read_beat.cpp:34-48; the header declares them extern; no getenv in the header; the ledger unchanged (check_env_ban rc 0 at 3125/2272) |
| 10 | The map's C1-C7 conflict handling | done - C3/C7 the keep-both add_library (CMakeLists.txt:1385, admission_parse.cpp + read_beat.cpp); C4 the metal host seat (metal/CMakeLists.txt:154); C5 as item 9; C6 as item 2; C1 deviated with the disclosed reason (F2); C2 no MOVED entry needed while R72's anchor resolves (the dict's own R20 rule) |
| 11 | Behaviour byte-identical: the qfn ctest as at base (the same 3 known base failures only) | done - re-run: 180 = 174 passed + 4 GPU skips + the known NUMA pair, one-for-one (run 2; run 1's turn_save flake passes alone - N3) |
| 12 | The serve suite as at base | done - re-run: 2458 OK skipped=24, one-for-one |
| 13 | The tools suite as at base (the same 3 known base failures only) | done - re-run: 3758, exactly the known 3, skipped=51; the report's run-1 IdleScreen flake disclosed, not reproduced |
| 14 | The CUDA sm_75 build of the touched files (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) | done - re-run by this review (arm 9): rc 0, the three touched files recompiled in-session, the only warning pre-existing (-Waddress generate.cpp:19425), nm-clean, fl_take instantiated |
| 15 | The HIP syntax check (the plan's exact command) | done - re-run by this review (arm 10): rc 0, 91/91 clean for gfx1201 |
| 16 | REPORT-p4-unit-16.md (git add -f) | done - 84f4f7664 |
| 17 | Named paths, plain messages, no attribution, no push | done - the 5 files added by named path; no Co-Authored-By / Claude-Session / Assisted-by trailers (grepped); the branch has no upstream |

No item above is missing or deferred by the coder; every row is done with a commit, re-verified at the source and
by re-running the plan's checks.

## 6. Rules checked

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree - the unit-8/9/15
pattern; spec.lock untouched across the range; this is a pure verbatim move of host-only code - no SPEC rule's
behaviour, no numerics, no kernel, no engine/spec surface. The map's house conventions (section 7: one unit per
commit, the move separate from any change, the state struct by reference, the strata::serve namespace, C5's env
reads under src/) and the map's C1-C7 are the binding rules here and are itemised in section 5.)

## 7. This run's rules

REVIEW-RESULT.md the only file written and committed (replacing unit-15's, preserved in history at f146f7114;
named-path add -f past the shared .git/info/exclude entry that names it, the house pattern); no code edited; no
GPU/engine/nvidia-smi - every test run carried CUDA_VISIBLE_DEVICES= empty, the CUDA build is build-only (its
binary never run; the three touched files' objects were deleted and rebuilt so the plan's named check is this
review's own); no path outside the worktree read/listed/written except the two toolchain trees + the nvcc the
plan and this run's instructions name and the sanctioned venv; relative paths only; no cd/cd .., no git stash, no
pkill -f/pgrep -f; scratch/review/ for this review's logs (the coder's scratch/p4u16 extract and check script
re-used read-only); no git add -A; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session /
Assisted-by lines; no push; the test modules run are only the plan's named ones (qfn ctest, the serve suite, the
tools suite, test_repeatable_switches) plus the plan's named tool checks, one at a time.