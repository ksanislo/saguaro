# REPORT-p4-unit-16.md - P4 item 1's sixteenth step: the read-beat out of QFN main() (serve/, R72)

The map's Unit 16 - serve/'s read-beat (M6's seam), R72 - moved out of engines/qfn/src/program/generate.cpp's
main() into include/strata/serve/read_beat.hpp as strata::serve: br_env_ms, the three SAGUARO_BATCH_READS_DECODE_*
statics (br_dec_share / br_dec_max_ms / br_dec_drain_ms), br_gate, fl_take (the fast lane, its SAGUARO_FAST_LANE
mark taken off) and its nested pre, with the explicit ReadBeatState<BSlot, PfPart, TurnHold> the moved lambda's
[&] captures became (built at the region's seat, every reference binding the same main() local the capture had).
src/serve/read_beat.cpp seats the strata_serve library's second file (the map's C7 - keep-both on unit 15's
add_library) and holds the unit's env reads (C5): br_env_ms and the three statics + the gate are defined there,
the header declares them extern (the unit-9 split), because the turn machine that reads them - adm_multi_run's
br_tick - stays in generate.cpp (the map's R73, a later unit's).  Not CPU-only, like unit 15 (the header reaches
<cuda_runtime.h> through admission_parse.hpp's prefill.hpp -> session.hpp chain and through ../conv/checkpoint.hpp),
so strata_serve stays in the GPU gate and the Metal build compiles the seat under metal_compat.  The move is
3fc99a8ec (5 files, +402/-162; generate.cpp 31945 -> 31823 lines).  Verbatim: 143 lines compared, 0 fails
(section 2).  The plan's named checks: CPU build 466/466 zero warnings; qfn ctest 180 = 174 passed + 4 GPU skips
+ the known NUMA pair one-for-one with the base; serve 2458 OK skipped=24; tools 3758 = the known 3 (section 3
discloses run 1's fourth failure - a load flake in an unrelated dashboard timing test that passes 5/5 alone and
did not reproduce in run 2); gen_region_map --check, check_env_ban, gen_env_switch_table --check, check_hip_compat,
tools.test_repeatable_switches all rc 0 / OK; the g++ metal_compat-stub syntax arm rc 0 on generate.cpp + both
seats; the CUDA sm_75 build rc 0 (the plan's named check, nvcc 13.1.115, strata target linked, nm-clean); the HIP
syntax check 91/91 clean for gfx1201 (the plan's named check).  Env: the map's env=3 are indirect reads
(br_env_ms(k) -> getenv(k)) - invisible to check_env_ban before and after (rc 0 unchanged at 3125 reads /
2272 pairs), no ledger movement.

## 1. The unit and why

The map's Unit 16 (ref/unit-16-section.md, verbatim): move R72 - the read-beat, the fast lane + the decode-turn
gate's figures - out of QFN main() into serve/.  The map's R72 range (map-3 coords 23647-23893, 247 lines,
dev=4/env=1) starts at br_env_ms and runs through fl_take, its nested pre, and into adm_multi_run's br_tick -
cutting the br_tick lambda between `const auto now = Clock::now();` and `auto ms = ...` (verified against the
map-3 base, scratch/p4u16/base_map3.cpp).  A lambda cannot be split, and adm_multi_run's body is the map's R73 -
a later unit's, after R67/R71's seams - so it stays in main() and its references to the moved names are qualified.
What moves is the physically whole prefix (23249-23391 at this base, 143 lines): br_env_ms + the three statics +
br_gate + fl_take + pre.  dev=4 splits 3 moved / 1 stays (section 7's first disclosure).

The unit consumes unit 15's seam (the map's C6, the manager's pick for Q2): this branch merged
saguaro/q1-p4-unit-15 first (b65caef74), so read_beat.hpp includes strata/serve/admission_parse.hpp and the state
struct's adm_parse member binds main()'s AdmissionParseState.  Unit 15's pattern is followed throughout: the
header-inline template over main()-local types, the explicit state struct built at a seat in main(), the qualified
call sites, the extern declaration in the header + definition in the .cpp (unit 9's batch_stall split).

## 2. The move (3fc99a8ec)

| file | delta | what |
|---|---|---|
| engines/qfn/include/strata/serve/read_beat.hpp | new, 302 lines | the moved region: the externs + the state struct + fl_take (the header-inline template), in the region's own order |
| engines/qfn/src/serve/read_beat.cpp | new, 48 lines | the library's second seat: br_env_ms (file-local) + the three statics' definitions + br_gate's definition (C5 - the region's env reads land under src/, never in the include/ header) |
| engines/qfn/src/program/generate.cpp | +40/-162 | the include (:256, section 7's second disclosure), the seat (:23260), 12 br_gate + 10 br_dec_* qualified references in adm_multi_run, the 2 fl_take call sites threaded (:24137, :25665); the region out |
| engines/qfn/CMakeLists.txt | +9/-2 | src/serve/read_beat.cpp joins the strata_serve STATIC (the map's C7 - keep-both on unit 15's add_library seat); the comment follows |
| engines/qfn/metal/CMakeLists.txt | +1 | the seat on SAGUARO_METAL_HOST_SOURCES beside admission_parse.cpp (the unit-12 chunk_plan.cpp shape) |

**What generate.cpp keeps.**  The region's seat comment and the state construction (:23247-23283): every state
member binds the same main() local the capture had, seeing every later write, as the capture did - the fast-lane
figures (fl_fixed_ms, fl_adaptive, fl_adaptive_max, fl_lane_row_ms), the admission state (admission_parse_state,
adm_state, adm_stop_of, adm_paused, adm_reading, adm_cancel, adm_mtp_ready, adm_queued, adm_queued_at), the slot
machinery (bs, o.max_context, o.prompt_cache, n_vocab, nan_flush, cvec_cached, slot_fit, persist_slot, bslot_ss),
the turn machinery (stage_serving, stage_split_only, stage_verifier, mtp_pass_idle, slot_turbo, slot_mtp,
turn_slot, ckpt_pool, stall_watch, dispatch, pipe_rows, ver, g), and the yarn pair (yarn_rows, yarn_thr) the
state's adm_deepest_slot call reads.  adm_multi_run - the map's R73 - stays whole in main() with its 22 references
qualified (strata::serve::...); br_dec_windows / br_max / br_fast stay unqualified (they are main()'s own statics,
unit 19's).  The two fl_take call sites are the same statements, positions and conditions, with the state threaded
as the first argument.

**The disclosed rewrites** (the full rule list is scratch/p4u16/check_verbatim.py, the unit-12/15 scratch
pattern; 143 base lines compared, 0 fails): the capture reads go through the state (word-bounded `name` ->
`st.name` - every one a capture read); the lambda's signature becomes the template's
(`template <class Slot, class Part, class Turn> bool fl_take(const ReadBeatState<Slot, Part, Turn>& st, const
std::string& l, bool ctl)` - BSlot -> Slot, PfPart -> Part, TurnHold -> Turn); `BSlot` -> `Slot` and
`ConvCheckpoint` -> `strata::conv::ConvCheckpoint` inside the body (the template's own spelling); `Clock::now()`
-> `std::chrono::steady_clock::now()` (the lambda's alias is main()'s); `drive.d.` -> `st.dispatch.` (the
ExpertDispatch reference, the unit-7 std::function-free pattern where the type is nameable); the persist_slot
call passes the lambda's three default arguments explicitly (`..., true, true, false, false, nullptr` - a
std::function member cannot carry defaults); the three statics' and the gate's `static` storage-class dropped
(they are namespace-scope definitions now - section 7's third disclosure).  Pure comment lines are verbatim; the
de-indent is strict 8-space (the region left main()'s body).

**The include's seat (:256).**  Not the map's C1 strata slot (:54/55): read_beat.hpp includes
../../../src/conv/checkpoint.hpp (unit 10's header, which has its own _WIN32/NOMINMAX/windows.h block), and
generate.cpp seats that include deliberately after its own _WIN32 block to keep the Windows include order
unchanged.  The read_beat.hpp include therefore sits with it - after the `#include <cuda_runtime.h>` line that
follows `#include "../conv/checkpoint.hpp"` - with a comment saying why.  Section 7's fourth disclosure.

**No fixture updates.**  Nothing extracts the moved text (verified by grep: serve/env_switches.py's name list and
the config fixtures name the three SAGUARO_BATCH_READS_DECODE_* switches, which are unchanged; no test reads
fl_take/br_gate/br_env_ms by name).

**The region map.**  No MOVED entry in tools/gen_region_map.py: R72's manifest anchor is adm_multi_run, which
stays in generate.cpp, so --check resolves R72 there as before (rc 0, R72 at generate.cpp:23270-24256) - the R20
precedent in the MOVED dict's comment.  Unit 15 added an entry for R67 because its anchor moved out; R72's does
not.  Section 7's fifth disclosure.

**The env ledger.**  config/env_reads_allow.txt unchanged: the map's env=3 (SAGUARO_BATCH_READS_DECODE_SHARE /
_MAX_MS / _DRAIN_MS) are read indirectly - br_env_ms("NAME", default) -> getenv(k) - so check_env_ban's literal-
inside-getenv pattern never saw them, before or after (rc 0 at the base's figures: 3125 reads / 2272 pairs).
The only listed name of the family is ..._WINDOWS (line 659), untouched.  tools/test_repeatable_switches.py's
NEUTRAL entries for the three names stay valid: its READ regex matches helpers whose name contains "env"
(br_env_ms("SAGUARO_...") matches) and it scans engines/qfn/src only - the br_env_ms call sites moved with the
statics into src/serve/read_beat.cpp, still under that tree (the unit-9 lesson: C5 puts the reads in the .cpp,
not the header).  tools.test_repeatable_switches: 5 tests OK.

## 3. Tests (the plan's named checks, CPU-only one at a time; the two toolchain checks at the end)

All logs under scratch/logs/.  The host has no cards to spare and the run's rules forbid GPU use - every test
run carries CUDA_VISIBLE_DEVICES= empty.

1. **Verbatim** - scratch/p4u16/check_verbatim.py: OK, 143 base lines compared, 0 fails (the disclosed rules +
   the strict de-indent only).  The base text is the map-3 file's region (scratch/p4u16/base_map3.cpp), re-found
   at this base by its first and last statements before moving (the plan's rule).
2. **The g++ metal_compat-stub syntax arm** (the unit-15 method): `g++ -std=c++20 -fsyntax-only` with
   -I engines/qfn/metal/include/metal_compat + the strata/runtime include roots + -DCUDART_VERSION=12060 +
   -DSTRATA_VERSION - rc 0, zero output, on generate.cpp (scratch/logs/syn_gen16.log), read_beat.cpp
   (syn_seat16.log) and admission_parse.cpp (syn_seat15.log).  The first arm run caught the one real bug of the
   move - the state struct was missing the yarn pair (yarn_rows / yarn_thr) the seat binds and fl_take's
   adm_deepest_slot call reads; fixed by adding the two members after adm_deepest_slot in the struct and the two
   bindings in the seat, then re-run clean.  The aggregate's member order matches the seat's binding order
   position-for-position (the compiler checks every type; the yarn pair sits between adm_deepest_slot and
   slot_fit in both).
3. **tools/gen_region_map.py --check**: rc 0 (scratch/logs/regionmap_check16.log) - R72 resolves at
   generate.cpp:23270-24256 (the adm_multi_run anchor intact, section 2's no-MOVED-entry note).
4. **tools/check_env_ban.py**: rc 0 at the base's figures - 3125 reads, all in the allowlist (2272 pairs)
   (scratch/logs/envban16.log); no --write, no ledger movement (section 2's env note).
5. **tools/test_repeatable_switches.py**: Ran 5 tests, OK.
6. **tools/gen_env_switch_table.py --check**: rc 0 (scratch/logs/envtable16.log).
7. **tools/check_hip_compat.py**: rc 0 - every CUDA name and header the HIP build compiles has a mapping, no
   inline PTX, no void* arithmetic, no CUDA-only declaration the HIP build uses (scratch/logs/hipcompat16.log;
   the tool's own SyntaxWarning line is pre-existing tool output, not this tree's).
8. **CPU build** (the base's configure): cmake -S engines/qfn -B scratch/build-cpu16 -G Ninja
   -DCMAKE_BUILD_TYPE=Release -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON, then
   cmake --build -j 16: rc 0, 466/466 targets, zero warnings - the base's figure one-for-one (the strata
   executable is GPU-gated, so the CPU build does not compile generate.cpp or strata_serve; arms 2 and 9 are the
   moved code's real compile checks).
9. **The CUDA sm_75 build of the touched files** (the plan's named check; nvcc 13.1.115 at the sanctioned path):
   cmake -S engines/qfn -B scratch/build-cu16 -DCMAKE_BUILD_TYPE=Release -DSAGUARO_ENABLE_CUDA=ON
   -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 (configure rc 0, 45.5s),
   then cmake --build --target strata -j 16: rc 0, zero errors.  The first pass was interrupted by a host move
   mid-build; ninja resumed incrementally and the second pass (scratch/logs/cu16_build2.log) finished clean with
   zero warnings.  The first pass's warnings are the codebase's own: 252 lines from .cu kernel compiles plus 9
   host lines (layer.cpp 5, conversation_file.cpp 2, verify.cpp 1, generate.cpp 1); the generate.cpp one is the
   pre-existing -Waddress at :19425 (`why == "no VRAM for its YaRN RoPE rows"`), outside every diff hunk
   (:253, :23246-23557, :24256, :25784) - untouched code.  Zero warnings from read_beat.cpp or
   admission_parse.cpp.  The binary-level checks unit 9's method names: nm -C on scratch/build-cu16/saguaro-qfn
   shows br_gate / br_dec_share / br_dec_max_ms / br_dec_drain_ms all defined (B - the namespace-scope objects
   the statics became), zero undefined strata::serve:: references, and fl_take instantiated as
   `strata::serve::fl_take<main::BSlot, main::PfPart, main::TurnHold>` (the template resolving in generate.cpp's
   TU, as designed).
10. **The HIP syntax check** (the plan's named check; the sanctioned toolchains): `python3 tools/hip_syntax_check.py
    --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
    -j 16`: rc 0, 91 of 91 HIP compiles clean for gfx1201 (scratch/logs/hip16.log) - the base's figure
    one-for-one.  The tool globs top-level src/*.cu only (unit-9's finding) and this unit adds no .cu files; the
    moved code is host-only and arms 2 + 9 cover its host side.
11. **qfn ctest** (CUDA_VISIBLE_DEVICES= empty): ctest --test-dir scratch/build-cpu16 -j 16: 180 tests =
    174 passed + 4 GPU skips (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2) +
    the known host-env pair one-for-one with the base (pool_tasks_test Timeout, pool_cores_test Failed - the
    standing NUMA pair, unit 9/12/15's list).
12. **The serve suite**: CUDA_VISIBLE_DEVICES= /opt/llm/saguaro/.venv/bin/python -m unittest discover -s serve
    -t .: Ran 2458 tests, OK (skipped=24) - the base's figure one-for-one (scratch/logs/serve16.log).
13. **The tools suite**: CUDA_VISIBLE_DEVICES= /opt/llm/saguaro/.venv/bin/python tools/run_tests.py, run twice:
    - Run 1: Ran 3758 tests - 3703 ok, 51 skipped, 4 failed (scratch/logs/tools16.log).  The 4: the 3 known base
      failures (test_rename_upstream.RealTree x2 + test_repo_tidy.RepoTidy) + test_setup_dash.IdleScreen's
      test_ready_and_quiet_slows_the_timers_and_lays_out_rarely.  The fourth is a load flake, not this move's:
      it asserts the dashboard's drain interval had slowed to the idle rate (0.25) and found the active rate
      (0.05) - the idle transition had not fired yet under the suite's load; the module tests Python dashboard
      code this move does not touch (the diff is C++ under engines/qfn + the two CMakeLists); it passes alone -
      the whole module 45/45 OK, and the single test 5/5 OK in five consecutive solo runs.  The run's other bare
      "FAIL: the on arm's mean KL ..." line is captured stdout of a self-guarding comparison gate (ds4_w4a8_kl /
      mm3 compare: "a FAIL or a CHECK leaves the switch off, which is what ships anyway") - its test counts OK;
      the unittest summary's failures=4 carries only the four headers above.
    - Run 2: Ran 3758 tests - 3704 ok, 51 skipped, 3 failed (scratch/logs/tools16_run2.log): exactly the 3 known
      base failures, one-for-one.  The IdleScreen flake did not reproduce; the KL gate line printed again as
      captured stdout with its test OK.
    So the tools suite is the base's one-for-one: the same 3 known base failures only (run 2), with run 1's
    fourth failure disclosed above and evidenced as unrelated.

## 4. (no separate section - the plan names no launch-order check; the note is in section 3)

## 5. GPU work owed to the manager (listed, not run)

This run's rules forbid GPU use; the cards serve other work.  The two toolchain checks the plan names (the CUDA
sm_75 build, the HIP syntax check) were run here on the sanctioned toolchains (section 3, arms 9 + 10).  Owed:

1. **The Metal/macOS build.**  The seat is on SAGUARO_METAL_HOST_SOURCES (metal/CMakeLists.txt, the unit-12/15
   chunk_plan.cpp shape): the Mac build compiles read_beat.cpp under metal_compat like the prefill sources and
   unit 15's seat.  The g++ stub arm (section 3, arm 2) covers the host side against the stub headers; the real
   Xcode/clang build is owed.  No Mac here.
2. **The on-card / engine run.**  The read-beat's behaviour end to end on a card - the fast lane's take/pre, the
   decode-turn gate's share/max/drain figures, the yield loop's br_tick waits, the read share - G0 + the
   admission path (unit 15's section 5 list carries): no card here, CPU-only run.  The move is byte-identical
   (the suites are the base's one-for-one), so this is the standing owed list, not this unit's new risk.
3. **The Windows clang-cl build.**  The include's seat (:256, after generate.cpp's _WIN32 block) keeps the
   Windows include order unchanged (section 2), but the real clang-cl compile of generate.cpp + the header is
   owed - no Windows toolchain here.
4. **The host-env pair's card-side status** (pool_tasks_test/pool_cores_test - the known base set): owed with
   the rest (unit-9/12/15's standing list).

## 6. Expected conflicts

- **engines/qfn/CMakeLists.txt**: unit 17+ (the map's units after 16) also touch the strata_serve add_library
  line (C7 - keep-both).  This unit's delta is +1 source file on that line and the comment above it; a merge
  keeps both sources.
- **engines/qfn/src/program/generate.cpp**: units 17+ (R73's adm_multi_run move, after R67/R71's seams) edit the
  same main() region this unit's seat lives in.  The seat (:23247-23283) and the qualified references in
  adm_multi_run are the conflict surface; the move is self-contained (no behaviour change), so a conflict resolves
  by keeping both units' references qualified.
- **engines/qfn/metal/CMakeLists.txt**: the host-sources list grows one line per unit (the unit-12/15 shape);
  trivial.
- **tools/gen_region_map.py**: no conflict - this unit adds no MOVED entry (section 2); a later unit whose anchor
  moves adds its own.

## 7. Open questions, deviations

1. **The R72/R73 boundary - the map's range cuts a lambda.**  The map's R72 range (247 lines, map-3 coords
   23647-23893; dev=4/env=1) runs from br_env_ms to the `auto ms = ...` line inside adm_multi_run's br_tick -
   mid-lambda (verified against the map-3 base, scratch/p4u16/base_map3.cpp).  A lambda cannot be split across
   files, and adm_multi_run's body is the map's R73 - a later unit's, after R67/R71's seams - so it stays in
   main() whole.  What moves is the physically complete prefix (143 lines): br_env_ms + the three statics +
   br_gate + fl_take + pre.  dev=4 splits 3 moved (the three figures) / 1 stays (the gate's br_tick readers stay
   with adm_multi_run, qualified).  The map's intent - the read-beat out of main(), the turn machine to follow -
   is honoured; the cut point is the only one a lambda allows.  No question owed: the map's own R73 row names
   adm_multi_run as the next unit's.
2. **The include's seat deviates from the map's C1 slot.**  The map seats the unit's header in generate.cpp's
   strata include block (:54/55).  read_beat.hpp reaches ../../../src/conv/checkpoint.hpp (unit 10), whose
   _WIN32/NOMINMAX/windows.h block would reorder generate.cpp's Windows includes if seated there (generate.cpp
   seats that include deliberately after its own _WIN32 block).  The include therefore sits at :256, with the
   other CUDA-typed headers, after the _WIN32 block - the Windows order unchanged, the strata block's shape
   intact.  A comment at the seat says why.
3. **The statics' storage timing.**  The three figures and the gate were function-local statics in main() (first
   pass initialises them); they are namespace-scope definitions in read_beat.cpp now (initialised before main).
   The values come from getenv at process start - nothing writes the environment between startup and the first
   br_tick call - so the observable values are identical; the gate's construction moves earlier, which is
   unobservable (BrGate's constructor takes no arguments and reads nothing).  Disclosed per the map's section 7
   (the static-storage note).
4. **The stale comment left verbatim.**  generate.cpp:23338's comment "(the br_gate static above)" now names a
   gate that is no longer above in this file.  Left as-is: the move's verbatim rule skips pure-comment lines, and
   rewording a comment is a change the move must not carry.  Disclosed; a later unit may reword it.
5. **No MOVED entry in the region map.**  Unit 15 added one for R67 (its anchor moved out of generate.cpp).
   R72's manifest anchor is adm_multi_run, which stays, so --check resolves R72 at generate.cpp:23270 as before -
   the R20 precedent in the MOVED dict's own comment ("anchors that stay").  Adding an entry would misfile R72
   as moved.  Disclosed.
6. **The tools suite's run-1 fourth failure.**  test_setup_dash.IdleScreen's timing test failed under suite load
   (the idle transition not yet fired at the assert) and passed 5/5 solo + the module 45/45; run 2 of the full
   suite is the base's one-for-one (the known 3 only).  The module tests Python dashboard code this move does not
   touch.  Disclosed in full in section 3, arm 13.
7. **The CUDA build's interrupted first pass.**  The host moved mid-build; ninja resumed incrementally, the
   second pass finished rc 0 with zero errors and zero warnings, and the binary-level nm checks pass (section 3,
   arm 9).  Disclosed for the record.

## 8. Rules checked

- **One unit per commit; the move separate from any change.**  3fc99a8ec is the unit - the move plus its forced
  CMake seats, one self-contained commit (the suites are green at it); the report is a separate commit (the
  house pattern, unit-9's a98d8f161 + 6c9c048ac, unit-12's d55d9edda + 34ef953f2, unit-15's b7afb6e83).  A pure
  move - no behaviour change (the suites are the base's one-for-one).
- **The state struct holds main()'s locals by reference.**  ReadBeatState's members are references (plus the
  std::function members the unit-7 pattern injects for the generate.cpp-local lambdas) bound at the seat
  (generate.cpp:23260-23283) to the same locals the captures had.
- **The namespace the map names.**  strata::serve (the map's serve/ destination).
- **C5 / the map's section 7 (env).**  The region's env reads land in the unit's .cpp under src/: br_env_ms (the
  region's own reader, now file-local) + the three statics' definitions + the gate's definition are in
  src/serve/read_beat.cpp; the header declares them extern (the unit-9 split).  The ledger is unchanged
  (check_env_ban rc 0 at 3125 reads / 2272 pairs - the reads are indirect, invisible to the scanner before and
  after); test_repeatable_switches 5 OK (the NEUTRAL entries stay valid - the br_env_ms call sites are under
  engines/qfn/src).
- **The map's C6/C7.**  Unit 15 merged first (b65caef74); read_beat.hpp includes admission_parse.hpp and the
  state's adm_parse member binds main()'s AdmissionParseState.  The add_library seat keeps both sources
  (admission_parse.cpp + read_beat.cpp).
- **Named paths, plain messages, no attribution, no push.**  The 5 files were added by named path (no git add -
  A); this report goes in by `git add -f` per the plan; the messages carry no Co-Authored-By / Claude-Session /
  Assisted-by lines; nothing is pushed.
- **This run's rules.**  Relative paths only, except the two toolchain paths the plan and the run's instructions
  name explicitly (the CUDA nvcc at /usr/local/cuda-13.1/bin/nvcc, the HIP toolchains at /data/llm/toolchains/);
  no cd / cd ..; no git stash; no pkill -f / pgrep -f; scratch/ for the logs and the check scripts; no
  sub-agents; no questions asked; no GPU, no engine, no nvidia-smi (every test run carries CUDA_VISIBLE_DEVICES=
  empty; the CUDA build is build-only, its binary never run).
- **CTX-1.**  plans/arch-next/SPEC-saguaro.md is absent from this worktree (unit-8/9/15's pattern); this is a
  pure verbatim move of host-only code - no SPEC rule's behaviour, no numerics, no kernel, no engine/spec change.