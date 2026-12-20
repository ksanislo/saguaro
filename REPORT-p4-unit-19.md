# REPORT-p4-unit-19.md - P4 item 1's nineteenth unit: the map's R71, the ReadPipeline's read/run (sched/, M10's core)

Base: int-14i (saguaro/q1-int-14i, tip 7dba61084 - carries unit 9's merge 3889e3cf4 plus mu-2-mac-drain, nc-n0-9,
slot-alone-speed-14, p3-qe-refusals-reland and crash-paths-audit, per the plan's "Base: int-14i"). The unit,
verbatim from the map: ref/unit-19-section.md; the whole map: ref/REPORT-p4-split-map-3.md (sections 7.1 for the
expected conflicts, 7 for the house conventions). Line numbers are map-3's; the region was re-found at this base by
its first and last statements, as the plan says: generate.cpp 23143-23545 (403 lines) - first statement the
`auto sync_stages = [&]() -> bool {` lambda opener, last the br_dec_windows static's closing `}();`, with the
`auto br_env_ms = ...` line (R72's start) right after it and the `ConvStreams writers = slot_writers();` line right
before (base 23142). Map-3's 23244-23646 is the same 403-line region at its own coords (the -101 shift the
intervening merges carry). The region is one span at this base; what moves is the map's ReadRunState listing - the
four lambdas and the five statics, 220 lines (section 2's seam) - and the admission's own tail inside the span
(183 lines) stays, as section 2 discloses.

## 1. The unit and why

R71, M10's core, rank 6 - the map's words: "the device-heaviest of the six, and the only one whose GPU-owed list is
not empty, which is why it ranks last despite being the M10 core". Contents per the map: sync_stages (ConvSyncScope
+ device_sync over the stages), read (the read thread's first-time state: checkpoint_restore / session_zero +
cudaStreamSynchronize / the drafter's kv_restore + set_prompt_len / the yarn rows, with its nested run lambda and
the root / message / turn checkpoint sections), run, deeper - the ReadPipeline's read/run. The map's state-struct
listing: ReadRunState { references: bslot_ss, stages, j (the job - R69/R70's admission state), dr (the drafter),
writers, n_st, adm_main_dev, the yarn level }. Device: dev=18 - but every hit is a host-side sync (device_sync,
cudaStreamSynchronize, the OnDevice wraps, stage_stream's cudaStream_t); zero `<<<` in the region (verified -
scratch/p4u19/region_original.txt has no launch token), no kernel launch. Movable under unit 10's precedent (the
CUDA-typed surface behind the engine's compat guards - ConvSyncScope/checkpoint_restore are unit 10's, in HEAD).
Env: the three SAGUARO_SLOT_ADMIT_MULTI / SAGUARO_BATCH_READS_CHUNK / SAGUARO_BATCH_READS_DECODE_WINDOWS reads move
with the unit (C5). Makes visible: sync_stages/read/run - R73's piece queue and R74's adm_run consume them.
Collisions: zero; no CONFLICT branch targets it.

## 2. The move (e6a789b37)

New files, both trailing-newline clean (unit 14's pattern, unit 9's O1 nit avoided):

- `engines/qfn/src/sched/read_run.hpp` (157 lines) - the moved surface as `strata::sched`, the engine-private home
  beside src/conv/checkpoint.hpp (the map row names unit 10's precedent: the moved surface is CUDA-typed -
  ConvSyncScope/ConvStreams, cudaStreamSynchronize, the OnDevice wraps, stage_stream's cudaStream_t - so the header
  is compiled only where generate.cpp is). The header carries `<cuda_runtime.h>` for the state's stage_stream
  callable's return type (unit 10's precedent), `../conv/checkpoint.hpp` for the ConvStreams/ConvCheckpoint/
  ConvSyncScope/ImgKey sources (the ../ shape, as checkpoint.hpp's own), and forward declarations for the two
  generate.cpp-adjacent types the state references (strata::core::MtpDrafter, strata::prefill::Prefill - the
  chunk_plan.hpp / group_policy.hpp pattern), so everything but the CUDA type stays library-free.
- `engines/qfn/src/sched/read_run.cpp` (283 lines) - the four moved lambdas as namespace functions and the five
  statics as accessors: sync_stages (ReadRunState&), read (ReadRunState&, std::string& err), deeper (ReadRunState&,
  const ConvCheckpoint*& land, const ConvCheckpoint& c), and adm_multi() / br_max() / br_fast() / br_chunk() /
  br_dec_windows() - the region's five read-beat statics as first-call accessors (the unit-13 stage_room pattern:
  the same value the main()-level static read, read on the first call instead of when main()'s flow passed the
  declaration; nothing protocol-visible runs between the two points - the admission's queueing gates call them
  after the read's own first use). The three env reads move with the accessors into the .cpp under src/ (the map's
  C5 rule: the tools suite scans src/ only).

The state struct is the map's ReadRunState, 38 members: the 14 direct references (bslot_ss, b, n, g, sp - stage 0's
Prefill, dr, yarn_rows, ids, writers, paused, adm_stop, slot_checks, adm_main_dev, n_st), the 17 decomposed AdmJob
fields (started, ck, resume, at, read_end, root_at, msg_at, turn_at, yarn_to, yarn_mv, root_ck, msg_ck, turn_ck,
have_root, have_msg, have_ck, imgs - AdmJob is generate.cpp's main-local type, so the struct carries the fields the
bodies read or write by reference, every one the same object the [&] capture reached, as strata/sched's GroupPolicy
does for the Options ones), stages.size() as a value (stage_count), and the six callables (stage_dev - the unit-13
GpuStage seam: the stage's dev through one std::function, GpuStage staying in generate.cpp until the map's
model/+experts/+exec split moves it; stage_stream, grid_collect, imgs_below, yarn_move, yarn_trim - the
generate.cpp-local readers the bodies call, as copies of the same code the captures called; yarn_move's defaulted
seventh parameter stays defaulted at its own seat). The references bind the same main() locals the [&] captures
had, seeing every later write, as the capture did (the unit-5/6/7/12 pattern).

**The seam (disclosed).** The map's R71 line range spans the tail of main()'s adm_read lambda. The admission's own
tail - the reader thread (base 23309-23371), the pump loop and the cancel / refusal handling (23381-23500), the
slot settle and the AdmEnd returns - stays in generate.cpp: it returns main()'s local AdmEnd enum, writes
main()'s local BSlot (sl = BSlot{}), and calls the admission-local end_slot / keep_where_stopped / pipe_drain /
pump lambdas - R51 / R67 / R70's territory, which this unit must not touch. What moves is what the map's
ReadRunState names: the four lambdas and the five statics, 220 of the region's 403 lines. generate.cpp builds the
state where the lambdas were (the 19-line seam comment + construction at base 23143's seat) and calls through.

generate.cpp -201 lines (32,242 -> 32,041; +500/-244 across the 7 committed files): the include after the
../conv/checkpoint.hpp seat (the map's C1 slot, keep-both), the 166-line sync_stages+read lambda block replaced by
the construction, the 9-line deeper lambda and the 45-line statics block deleted, and the 22 rewritten call-site
lines (19 patterns, 24 substitutions, every count asserted by scratch/p4u19/surgery.py before it wrote: read x1,
sync_stages x2, deeper x5 - the 2-line checks loop plus the three explicit checkpoint calls, br_dec_windows x4,
br_max, br_fast, br_chunk, adm_multi x3 through their accessors); the 19 pre-existing strata::sched:: (GroupPolicy)
lines are untouched (42 strata::sched:: lines at the tip = 19 GroupPolicy + 23 new: 1 construction + 22 call sites).

**The verbatim chain** (scratch/p4u19/verbatim_check.py, vs the base extract scratch/p4u19/region_original.txt -
generate.cpp 23143-23545 at 7dba61084, 403 lines): four asserted blocks, all clean - A sync_stages, B read (with
its nested run), C deeper, D the five statics - through the disclosed rewrite classes only: st.stage_dev(k-1) ->
stages[k-1]->dev, st.stage_count -> stages.size(), st.slot_checks -> bs[(size_t) b].checks, sync_stages(st) ->
sync_stages() (the moved lambda's own calls), st.<job field> -> j.<job field> (the 17 decomposed fields),
st.<other> -> <other> (every other capture read), the wrapper lines -> the lambda / static forms they replaced, and
whitespace. The one class beyond the mapping: D's accessors sit apart by blank lines where the base's statics were
contiguous - whitespace-only, filtered and disclosed here. 0 unexplained differences.

## 3. The build seats and the ledger (C1-C5)

- C1, the include slot: after the ../conv/checkpoint.hpp include (generate.cpp:254), the map's keep-both slot with
  units 13-18.
- C3, the CMake seat: read_run.cpp joins the existing strata_sched library behind the GPU gate
  (engines/qfn/CMakeLists.txt's `_strata_gpu_runtime_target` block: target_sources + the GPU include seat + the
  PUBLIC strata_prefill link its Prefill symbols resolve through). Not CPU-only, the strata_mem precedent's exact
  ground: the moved bodies carry the ConvSyncScope / device_sync / cudaStreamSynchronize surface and call
  strata::prefill::Prefill, whose header reaches <cuda_runtime.h> - so no CPU test executable links it (the
  unit-9/12 pattern; section 5's owed list). The map's "Device: dev=18" holds for the code: every hit host-side,
  zero launches.
- C4, the Metal seat: metal/CMakeLists.txt's SAGUARO_METAL_HOST_SOURCES gains the TU (the unit-8/9/12 slot, beside
  chunk_plan.cpp / batch_stall.cpp - "not CPU-only: it compiles under metal_compat like the chunk_plan /
  batch_stall sources above"; check_non_linux's phase-1 host set covers it, rc 0).
- C5, the ledger: config/env_reads_allow.txt - the two generate.cpp pairs (SAGUARO_BATCH_READS_CHUNK,
  SAGUARO_BATCH_READS_DECODE_WINDOWS) out, three read_run.cpp pairs in (the three reads above); the
  (generate.cpp, SAGUARO_SLOT_ADMIT_MULTI) pair stays - the cy_on read at generate.cpp:21460 remains (the R72-side
  yield gate, not the region's), the unit-14 SAGUARO_KV_ROT pattern. check_env_ban rc 0: 3125 reads, 2272 -> 2273
  pairs. test_repeatable_switches.py's NEUTRAL entries stay valid (the tools suite's run confirms - the test is not
  among the failures).
- C2, the MOVED dict: tools/gen_region_map.py's MOVED gains R71 -> engines/qfn/src/sched/read_run.cpp (appended at
  the dict's end, the keep-all convention). gen_region_map --check rc 0: the anchor resolves in the new home
  (R71 sync_stages def@40 range 40-47, "(moved: engines/qfn/src/sched/read_run.cpp)").

## 4. Checks (CPU only, one at a time, vs REPORT-int-14i.md's figures - the suites not re-run at base in this
worktree, int-14i's method)

- **CPU build** (scratch/build-qfn, cache verified: Release, SAGUARO_BUILD_TESTS=ON, conversation tests ON,
  CUDA/HIP OFF): rc 0, zero warnings (190 targets built, 270 CXX objects; logs scratch/p4u19/qfn_build.log).
- **qfn ctest** (scratch/build-qfn): 180 tests - 174 passed, 4 skipped (expert_multi_test, native_hadamard_test,
  tq_cpu_parity, tq_cpu_parity_avx2 - no AVX-512 on this host), 2 failed = the known host-NUMA pair one for one
  (pool_tasks_test Timeout + pool_cores_test Failed); session_dir_test passed (the int-14i F7 flake did not fire);
  191.19s. One for one with int-14i's "174 passed + 4 skipped + the known NUMA pair".
- **CUDA sm_75 build** (scratch/build-cuda75, cache verified: nvcc 13.1 + CMAKE_CUDA_ARCHITECTURES=75 +
  SAGUARO_ENABLE_CUDA=ON + tests OFF): rc 0, build-only - strata_sched (read_run.cpp.o, 73,304 bytes), strata
  (generate.cpp.o among them), saguaro-qfn linked (117,593,800 bytes); both artifacts never run. Zero warnings
  from read_run.cpp (the 285 log warnings are the pre-existing .cu kernel ones); the one generate.cpp -Waddress at
  19424 is pre-existing - the identical `why == "no VRAM for its YaRN RoPE rows"` line at base 19423 (verified via
  git show), outside every hunk (the unit-13/14/17 reports name the same warning at their coords). nm over the
  linked binary: all 8 strata::sched symbols defined (T sync_stages/read/deeper/adm_multi/br_max/br_fast/br_chunk/
  br_dec_windows + their local clones), the 5 accessor first-call statics present as b (BSS) - 0 undefined.
- **The plan's HIP syntax check, run on this host**: the plan names the command and says the toolchain is on
  mangonel - this host is mangonel, the toolchain trees the plan names are here, and unit 13 closed its review B1
  with the same run (659cb2f03, "91/91 clean"). Run as written
  (`python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`): **91 of 91 HIP compiles clean for gfx1201**
  (scratch/p4u19/hip_syntax.log). The disclosure units 14/17 made stands: the tool's default glob covers the
  top-level src/*.cu (91 files) - engines/qfn's sources sit outside its default coverage, and its flag set is the
  top-level build's, so the explicit-files form for engines/qfn sources is not the plan's command and was not run.
- **serve suite** (`python -m unittest discover -s serve -p "test_*.py" -t .`, the documented command, on the
  sanctioned venv python): 2458 tests, twice - run 1 (1277.4s) and run 2 (1560.0s): 2 errors + 24 skipped each.
  The two errors are the documented pair - serve.test_load_crash.RealCrash.test_a_direct_start_stands_with_the_
  crash_page and serve.test_starting.RealStart.test_a_failed_load_stands_with_the_error_and_offers_the_last_config -
  both `subprocess.TimeoutExpired` on the post-SIGINT `p.wait(15)` shutdown wait under full-suite load. This is
  REPORT-int-p3b.md's named load-flake class, verbatim ("both a subprocess.TimeoutExpired on the post-SIGINT
  p.wait(15) shutdown wait under full-suite load. Both pass in isolation... Load flakes, listed not fixed"; its open
  question 4: "green in isolation, untouched code under test, load-correlated... the waits' timeouts are the knob -
  not touched here"). Both pass standalone, 4/4 (the first isolated run plus three more, ~4s each). The tests start
  the Python serve server with a fake engine ("Crash Fake 9B" - test_load_crash.py's own dying_engine); this diff
  touches no serve/ file and no Python at all (C++ engine + CMake + ledger + MOVED dict), so the code under test is
  untouched by this unit. int-14i's clean serve run confirms the pair is load-correlated, not tree-determined.
- **tools suite** (`python3 tools/run_tests.py`, the house runner): 3758 tests - 3712 ok, 40 skipped, 6 failed
  (914.6s). The 6: the known base set one for one - test_rename_upstream.RealTree x2 (test_check_passes_over_the_
  worktree, test_internal_tool_check_passes_over_the_worktree) and test_repo_tidy (test_no_task_files_tracked) -
  plus the three documented load flakes - test_p40_sweep_disk.SweepDiskTest.test_ctrl_c_trap_removes_every_session_
  folder and test_setup_tui.Screen x2 - which are exactly REPORT-int-p3b.md's "tools load flakes (test_p40_sweep_
  disk, test_setup_tui x2)", green standalone 3/3 (6.2s). The 40 skip count is int-14i's F4 environment figure
  (40 vs the 51 unit-14 saw) and unit-17's 40. The ds4_w4a8_kl test's stdout carries its own arm diagnostics
  (PASS/CHECK/FAIL lines about the on-arm mean KL) - informational, the test is among the 3712 ok.
- **The house lints, all rc 0**: check_env_ban (3125 reads, all in the allowlist, 2273 pairs), gen_env_switch_table
  --check, check_hip_compat, gen_region_map --check (R71 resolved in its new home, def@40 range 40-47),
  check_non_linux (33/33 phase-1 sources + the two documented SKIPs - pool.cpp's platform-header gap and
  generate.cpp's sf_json.h SDK header, as at the base; backend definitions 640/562 all defined in every backend).

## 5. GPU / platform owed (listed, not run - the manager's standing list plus this unit's)

- **G0 on CUDA/HIP after the move** (placement/behavior identity, the unit-13 pattern) - the map's owed for this
  unit, "the only one whose GPU-owed list is not empty": the moved bodies' host-side sync surface (device_sync,
  cudaStreamSynchronize, the OnDevice wraps, stage_stream's streams) exercised on real cards.
- The on-card admission exercise: the SAGUARO_SLOT_ADMIT_MULTI path (the admissions' reads through
  Prefill::enqueue) and the SAGUARO_BATCH_READS_* knobs, through the moved read/run.
- The qfn-metal CI job's real-SDK compile of the new seat (read_run.cpp under metal_compat - the unit-8/9/12
  pattern's owed half).
- The standing list (from the int-14i review's F3): the HIP/Metal/Windows parent builds, G0 generally, unchanged.

## 6. Expected conflicts at integration (the map's section 7.1 convergence class)

- C1 the include slot (keep-both with units 13-18's includes).
- C2 the MOVED dict (keep-all; R71 appended at the dict's end - the unit-7/8/14/17 append convention; unit-9's O2
  nit's source, noted not re-litigated).
- C3 the CMake add-seat lines (keep-both with unit 13's split_search seat and units 14-18's libraries; the
  strata_sched block this unit extends is the one unit 13's review anticipated).
- C4 the Metal host-list line (same slot keep-both, beside chunk_plan.cpp / batch_stall.cpp).
- C5 the ledger pairs (adjacent drops / additions, keep-all).
- qwen4-ep-build/card-ep's R14/R15 Drive edits and R69/R70's admission-state territory are adjacent to (not on)
  the moved lambdas - ReadRunState carries the job's fields by reference, the admission tail stays; keep-both at
  worst.

## 7. Open questions for the manager

1. The seam's ratification: the map's R71 range spans the admission's tail; the move carries what the map's
   ReadRunState names (the four lambdas + the five statics) and the tail stays (R51/R67/R70's territory - it
   returns the main-local AdmEnd and writes the main-local BSlot). The map's text supports the reading (the state
   struct listing is the move's scope); recorded for the ratification the unit-13 review's I1 class names.
2. The accessor timing: the five statics read on first call instead of at main()'s declaration point (the unit-13
   stage_room precedent) - nothing protocol-visible runs between the two points; the 5 b-symbol accessors' statics
   in the linked binary are the pattern's fingerprint.
3. The serve pair's two load-flake errors (documented class, listed not fixed - section 4; both standalone 4/4,
   code under test untouched). If they reproduce under the manager's box, p3b's knob (the waits' timeouts) is the
   place, outside this unit.
4. The tools suite's three load flakes (same treatment, standalone 3/3) and the 40-vs-51 skip count (F4's
   environment difference).
5. The HIP check's coverage: the plan's command as written ran clean (91/91) on this host; the tool's default glob
   does not reach engines/qfn (units 14/17's disclosure) - an explicit-files form for the engine sources would
   need the tool's flag set extended, outside this unit's scope.
6. strata_sched is GPU-gated: no CPU test executable links it (the unit-9/12 pattern, unit-17's O4 class) - the
   on-card exercise (section 5) is the coverage.
7. The one `cd` this run typed: `cd scratch/build-qfn` for the ctest run (relative, in-worktree; `ctest
   --test-dir` is the no-cd form - noted for the next unit's rules-check line).

## 8. Rules checked

CPU-only (no GPU binary run, no engine, no nvidia-smi, no card time; the CUDA sm_75 build build-only, artifacts
never run); stayed in the worktree (every artifact under scratch/p4u19/ or this report; relative paths for my own
writes - the absolute paths typed are the sanctioned venv's python and the plan's own HIP command's two toolchain
trees, run as written on this host per the plan and unit 13's resolution, 659cb2f03); no git stash, no pkill -f /
pgrep -f, no sub-agents, no push, no questions asked; named paths for git add (the 7 move files in e6a789b37; this
report force-added past the shared exclude that names REPORT-*.md - the house pattern the plan says), never
git add -A; plain messages, no Co-Authored-By / Claude-Session / Assisted-by lines; one unit per commit, the move
separate from any change (e6a789b37 carries the move + its map-mandated accompaniments - C2's MOVED entry, C3/C4's
build seats, C5's ledger pair - and nothing else: no behaviour change, no test change, no drive-by edits; this
report the second commit); the plan's named test modules (the qfn ctest, the serve suite, the tools suite) run one
at a time, the house lints are tool checks not test modules (the unit-13/14/17 precedent); no test added, changed
or weakened; serve/qfn_engine.py untouched (no serve/ code edited - the generated-file rule does not engage, the
int-14i review's finding); the only absolute-path exception beyond the sanctioned venv is the plan's own HIP
command (section 4), and the one cd is disclosed (section 7's item 7).