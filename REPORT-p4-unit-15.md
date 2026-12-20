# REPORT-p4-unit-15.md - P4 item 1's fifteenth step: the admission line parse out of QFN main() (serve/, R67)

The map's Unit 15 - serve/'s line parse (M6's seam), R67 - moved out of engines/qfn/src/program/generate.cpp's
main() into include/strata/serve/admission_parse.hpp as strata::serve: cy_yield_line through lent_reaches, the
AdmReq and ShareScope structs, the twelve functions the whole admission path parses through, with the explicit
AdmissionParseState<BSlot, PfPart> the moved lambdas' [&] captures became (built at the region's seat, every
reference binding the same main() local the capture had).  src/serve/admission_parse.cpp seats the strata_serve
library - not CPU-only (read_share_set -> Prefill::set_cpu_pool -> prefill.hpp -> session.hpp -> <cuda_runtime.h>,
the coupling REPORT-p4-unit-1.md section 2 names), so the library joins the GPU gate beside strata_mem and the
Metal build compiles the seat under metal_compat.  Env: none (the map's env=0) - no ledger movement.  The move is
90fabcd18 (8 files, +611/-360; generate.cpp 32242 -> 31945 lines).  Verbatim: 293 lines compared, 0 fails
(section 2).  The plan's named checks, CPU-only one at a time: CPU build 466/466 zero warnings; qfn ctest 180 =
174 passed + 4 GPU skips + the known NUMA pair one-for-one with the base; serve 2458 OK skipped=24; tools 3758 =
the known 3 one-for-one; gen_region_map --check, check_env_ban, gen_env_switch_table --check, check_hip_compat all
rc 0; the g++ metal_compat-stub syntax arm rc 0 on generate.cpp + the seat (section 3).  The CUDA sm_75 build and
the HIP syntax check the plan names need toolchain paths outside this run's worktree (nvcc not on PATH) and are
owed to the manager with the Metal build and the on-card run, commands included (section 5).

## 1. The unit and why

The map's row (ref/unit-15-section.md, verbatim): "**Unit 15 - serve/ (M6's line parse): R67, current 21654-21972
(319 lines).**"  Contents: cy_yield_line, the AdmReq struct, adm_parse (BGEN/BGENI/GEN + the sampling keys),
img_decoding, conv_place (the conv-identity placement over strata::program::conv_identity), adm_decide, adm_take,
adm_bstop, adm_lines, read_share_set, ShareScope, read_share_now, adm_lend_covers, lent_reaches.  "Makes visible:
AdmReq + adm_parse - consumed by R69/R70/R72/R73/R74/R76 (the intake seam the whole admission path parses
through); this is what unblocks M6's R76 loop shell and M10's admission moves.  GPU owed: none.  Collisions:
zero."

The base is int-14i (the plan's line), which carries unit 9 and map-3's open question 3 - the manager's pick.
The plan's rules are the map's section 7: one unit per commit; the move separate from any change; the state
struct holds main()'s locals by reference; the namespace the map names; the region's env reads land in the unit's
.cpp under src/ (C5).  The plan's line-number warning held: the map's 21654-21972 are the map's own base's
coordinates; the region was re-found at this base by its first and last statements - the cy_yield_line lambda
(base generate.cpp:21553) through the end of the lent_reaches lambda (21871) - 319 lines, the map's count
exactly (scratch/p4u15/base_region.txt).

The destination is the map's: serve/ -> include/strata/serve/admission_parse.hpp, namespace strata::serve, with
the library's seat at src/serve/admission_parse.cpp (the unit-12 chunk_plan.{hpp,cpp} shape, inverted: the
definitions ride in the header as templates, the .cpp seats the library - section 2).

**Why the state is templated and the functions header-inline.**  The region's lambdas captured main()'s locals by
[&]; the explicit state carries them (the unit-5/6/7/12 pattern).  Two of the captured types are generate.cpp's
main()-local element types - BSlot (the map's R51, a later unit's split) and PfPart (R37's construction) - so the
state and the twelve functions are templates over them (AdmissionParseState<Slot, Part>) and instantiate in
generate.cpp's TU, at the seat inside main(), the one scope that can name them (section 2).

**The three seams the map's own notes name** (the header's comment block carries them too):
- the stdin queue: R47's StdinShared stays in main - the state carries the queue (in_lines) and the two
  StdinShared members the moved bodies touch (vlen_cmd - cy_yield_line reads it; live_mu/live - conv_place's
  paul-oom-140b6 snapshot), all standard types, so the unit never names R47's type;
- the GpuStage barrier (the map's section 10 Q1 - the type stays in generate.cpp until the model/+experts/+exec
  split moves it): read_share_set writes each stage's prompt path, so the state carries a stages[i]->sp accessor
  (stage_sp) and the stage count as a value (stage_count - GroupPolicy's later_stages pattern; unit-13's
  SplitSearchState carried the same one field the same way);
- generate.cpp's anonymous-namespace readers the moved bodies call (parse_i64_list - R13; slot_waits, lend_want,
  stage_covers, batch_on, pipe_inflight - main()'s own closures): they ride in the struct as std::function members
  + a reference, one indirection later (the unit-7 pattern).

**Not CPU-only.**  read_share_set calls Prefill::set_cpu_pool, whose header reaches <cuda_runtime.h>
(prefill.hpp -> session.hpp:22, unconditional - the coupling REPORT-p4-unit-1.md section 2 names, the strata_mem
note in engines/qfn/CMakeLists.txt), so strata_serve joins the GPU gate beside strata_mem and the Metal build
compiles the seat under metal_compat.  The map's "GPU owed: none" is about correctness (nothing numerical or
device-side moved); the platform-build confirmations this host cannot run are section 5.

## 2. The move (90fabcd18)

| file | delta | what |
|---|---|---|
| engines/qfn/include/strata/serve/admission_parse.hpp | new, 506 lines | the moved region: the state struct + the twelve functions + AdmReq/ShareScope, in the region's own order |
| engines/qfn/src/serve/admission_parse.cpp | new, 16 lines | the library's seat: includes the header, holds no definitions (section 2's instantiation note) |
| engines/qfn/src/program/generate.cpp | +59/-356 | the include (:54), the seat (:21562), 33 qualified call sites; the region out |
| engines/qfn/CMakeLists.txt | +13/-1 | strata_serve STATIC in the GPU gate beside strata_mem; the strata link line gains it |
| engines/qfn/metal/CMakeLists.txt | +1 | the seat on SAGUARO_METAL_HOST_SOURCES (the unit-12 chunk_plan.cpp shape) |
| tools/gen_region_map.py | +1 | the R67 MOVED entry (the unit-8/12 precedent) |
| serve/test_lone_in_main.py | +8/-2 | the fixture's parse stub follows the move (section 2's fixture note) |
| serve/test_qwen4_yield.py | +5/-1 | the fixture's bstop stub follows the move (same) |

**What generate.cpp keeps.**  The region's seat comment and the state construction (:21555-21577): every state
member binds the same main() local the capture had, seeing every later write, as the capture did.  The
`bool share_block = false;` declaration (:21554) stays in main() - the state reads st.share_block, the
declaration's own comment names it ("a run of queued reads (SAGUARO_SLOT_ADMIT_MULTI) is under way";
adm_multi_run writes it).  The R66/R67 cut context (the yield loop's comment, stage_prefill - R68) is untouched.
The 33 call sites are the same statements, positions and conditions, qualified (strata::serve::...) with the
state threaded as the first argument; keep_stopped_read and adm_held - lambdas that stayed in main() - now take
`const strata::serve::AdmReq&`.

**The disclosed rewrites** (the full rule list is scratch/p4u15/check_verbatim.py, the unit-12 scratch pattern):
the capture reads go through the state (40 substring rules - `vlen_pending` -> `st.vlen_pending`,
`in_shared->live_mu` -> `st.live_mu`, `o.batch_groups` -> `st.batch_groups`, ... every one a capture read);
the 12 lambda signatures become template signatures (`auto adm_parse = [&](const std::string& l, AdmReq& r) ->
bool {` -> `template <class Slot, class Part> bool adm_parse(const AdmissionParseState<Slot, Part>& st, const
std::string& l, AdmReq& r) {`); the internal call sites thread the state (`adm_parse(l, r)` ->
`adm_parse(st, l, r)` etc.); `BSlot`/`PfPart` become the template parameters `Slot`/`Part`; `Clock::now()`
becomes `std::chrono::steady_clock::now()` (Clock is generate.cpp:591's file-local alias
`using Clock = std::chrono::steady_clock;` - the same type; the header cannot name a generate.cpp-local alias,
the same reason Options/BSlot/PfPart ride as fields/parameters); read_share_set's `stages.size()` /
`stages[i]->sp` become `stage_count` / `stage_sp((size_t) i)` (the GpuStage barrier seam above); read_share_now's
one-line lambda splits into a function whose return statement is the lambda's body verbatim.

**The verbatim check** (scratch/p4u15/check_verbatim.py, rc 0): every base-region line - comments included -
appears in the header, in order, after the disclosed substitutions and de-indenting; the header's added /// doc
lines and the two struct definitions are the only additions.  **293 lines compared, 0 fails.**  An independent
code-only pass (comments and blanks stripped, SequenceMatcher) agrees: 234 of 268 base code lines match verbatim;
the 34 that do not are exactly the 12 signature lines + 12 `};` closings + 6 call-site threading lines + the
BSlot/PfPart/Clock/stages/share_block/read_share_now seams listed above - no unexplained difference.

**The instantiation, for the header's two "section 2" references.**  BSlot and PfPart are main()-local types:
no other TU can name them, and an explicit instantiation in generate.cpp could not either (they are not at
namespace scope - only the seat inside main() can name them).  So the twelve functions are header-inline
templates: the bodies instantiate where the state is built - at the seat, inside main() - and the header is the
unit's visible surface (the map's "Makes visible: AdmReq + adm_parse").  The seat TU (src/serve/admission_parse.cpp)
holds no definitions of its own: it seats the strata_serve library (the GPU gate, the strata link line, the Metal
host list) and compiles the header as a TU of its own, proving the header self-contained.

**The two serve fixtures (the plan's byte-identical clause forced this).**  Two serve tests host-compile the
moved text: test_lone_in_main's `test_the_engine_refuses_what_its_slots_cannot_take` extracts the BGEN/BGENI
intake block from the current generate.cpp (engine_lines.between) and runs it; test_qwen4_yield's
`test_the_engine_speaks_it` extracts the yield loop and runs it.  The move changed that text's dependencies -
the qualified `strata::serve::adm_parse(admission_parse_state, ...)` / `adm_bstop(admission_parse_state, ...)`
calls - and the fixtures' local stubs (the base's `struct AdmReq` + lambda; `static int adm_bstop(int slot)`)
no longer matched.  The real header cannot be included in a CPU-only fixture (<cuda_runtime.h> reach, section 1),
so each fixture now stubs `strata::serve` - a minimal AdmReq/AdmissionParseState + the parse/bstop with the same
behaviour the base's stub had - and declares the state variable.  The pins still run the engine's own extracted
block (the extraction anchors are unchanged, still matching the current generate.cpp), and the expected outputs
are unchanged one for one.  The first full serve run caught the breakage (3 failures: the 2 fixture regressions
+ 1 load flake - section 7); after the fixture fix the full suite is 2458 OK skipped=24, as at base.

## 3. Tests (CPU only, the plan's named checks, one at a time)

Logs under scratch/logs/, the check script under scratch/p4u15/.  The host has no GPU (CUDA_VISIBLE_DEVICES=
emptied for every run); no engine, no nvidia-smi, no card touched.

| check | command | result |
|---|---|---|
| verbatim | `python3 scratch/p4u15/check_verbatim.py` | **rc 0** - 293 lines compared, 0 fails (section 2) |
| host syntax (the fast pre-check, unit-1..12's metal_compat-stub method) | `g++ -std=c++20 -fsyntax-only` over `engines/qfn/src/program/generate.cpp` + `engines/qfn/src/serve/admission_parse.cpp` with `-I engines/qfn/metal/include/metal_compat -I engines/qfn/metal/include -I engines/qfn/include -I runtime/{artifact,conv,exec,mem,platform,sample,sched}/include -I include -I src -DCUDART_VERSION=12060 -DSTRATA_VERSION='"0.1.49.2"'` | **rc 0, zero output both** (scratch/logs/syn_gen2.log).  Extra assurance beyond the plan's named checks - the CUDA build (section 5) compiles both TUs for real with the real CUDA headers (unit-8's stronger method; the stub predates some generate.cpp includes, unit-12's note) |
| CPU build (standalone, the base's configuration) | `cmake -S engines/qfn -B scratch/build-cpu15c -G Ninja -DCMAKE_BUILD_TYPE=Release -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON && cmake --build ... -j 16` | **rc 0, 466/466 targets, zero warnings** - the base's target count one for one (int-14i: 466/466).  A plain `-DSAGUARO_BUILD_TESTS=ON` configure also built rc 0 (365/365, zero warnings - scratch/build-cpu15) |
| qfn ctest | `CUDA_VISIBLE_DEVICES= ctest --test-dir scratch/build-cpu15c -j 16` | **180 tests - 174 passed, 4 skipped, 2 failed = the known host-NUMA pair one-for-one with the base**: pool_tasks_test (Timeout) + pool_cores_test (Failed) - the host has 2 NUMA nodes and the tests assume one (int-14i's known set, no merge branch changes them).  The 4 skips are the same GPU-gated tests as the base's (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2 - SKIP_RETURN_CODE 77, no card here) |
| serve suite | `CUDA_VISIBLE_DEVICES= /opt/llm/saguaro/.venv/bin/python -m unittest discover -s serve -t .` | **2458 tests, OK (skipped=24)** - as at base one for one (int-14i: 2458 OK skipped=24).  The first run (before the fixture fix, section 2) was 2458 with 3 failures - the 2 fixture regressions the move forced + 1 load flake (section 7); the full re-run after the fix is clean |
| tools suite | `CUDA_VISIBLE_DEVICES= /opt/llm/saguaro/.venv/bin/python tools/run_tests.py` | **3758 tests - 3704 ok, 51 skipped, 3 failed = the known base set one-for-one**: test_rename_upstream.RealTree.test_check_passes_over_the_worktree + test_internal_tool_check_passes_over_the_worktree + test_repo_tidy.RepoTidy.test_no_task_files_tracked (int-14i's known 3).  test_repo_tidy fails on any tracked task file (the base's 24 REPORT-* files pre-date this unit; this report joins them as one more tracked task file - the failure is unchanged, not new) |
| region map | `python3 tools/gen_region_map.py --check` | **rc 0** - R67 resolves at its new home: `R67 adm_parse [lam] def@167 range 167-243 (moved: engines/qfn/include/strata/serve/admission_parse.hpp)`; R66/R68's anchors intact (scratch/logs/regionmap_check2.log) |
| env ban | `python3 tools/check_env_ban.py` | **rc 0** - 3125 reads, all in the allowlist (2272 pairs), the same figures as the base: env=0 confirmed, no ledger movement (the map's env=0 line; check_env_ban needed no --write, unlike unit-12's moved reads) |
| switch table | `python3 tools/gen_env_switch_table.py --check` | **rc 0** (scratch/logs/env_switch_check2.log) |
| HIP compat | `python3 tools/check_hip_compat.py` | **rc 0** - with the unit-8/12 scope note: the tool scans the top-level src/include/tests, not engines/qfn, so it is a no-op for this move's files |

**The launch-order note** (the plan does not name a launch-order check; unit-9's pattern is recorded anyway):
the moved text is host-only - zero kernel launches, zero CUDA runtime calls in the moved bodies (the header's six
case-insensitive cuda/kernel grep hits are the two comment lines + the SamplerParams type references, no launch
surface); the only CUDA-adjacent surface is the `Prefill& sp` reference + `set_cpu_pool` (host-side pool arming);
the 33 call sites are the same statements, positions and conditions.

## 4. (no separate section - the plan names no launch-order check; the note is in section 3)

## 5. GPU work owed to the manager (listed, not run)

This run's rules forbid touching any path outside the worktree, and `command -v nvcc` finds no nvcc on PATH -
the map's section 10 already assigns this work ("The CUDA sm_75 build of any unit that adds a .cpp under src/
(the house compile check, the manager's - the agents have no nvcc on PATH)"; this unit adds
src/serve/admission_parse.cpp).

1. **The CUDA sm_75 build of the touched files (the plan's named check).**  The plan's command shape:
   `cmake -S engines/qfn -B <dir> -DCMAKE_BUILD_TYPE=Release -DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`
   (sm_75 per the plan), then build the `strata` target.  What it would confirm beyond the stub arm (section 3):
   generate.cpp + the seat against the real CUDA headers (unit-8's stronger method), and the strata_serve link
   order at the binary level (unit-9's nm check: every strata::serve symbol defined, 0 undefined reference).
2. **The HIP syntax check (the plan's named check).**  The plan's command:
   `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`
   - the toolchain paths are outside this run's worktree.  Notes: the tool globs top-level src/*.cu only
   (unit-9's finding) and this unit adds no .cu files; the touched files are host-only, and the g++ stub arm
   covers the host side (rc 0, section 3); check_hip_compat rc 0 (top-level-only scope note).  The real
   hipcc/ROCm compile of the HIP build's generate.cpp + seat is owed.
3. **The Metal/macOS build.**  The seat is on SAGUARO_METAL_HOST_SOURCES (metal/CMakeLists.txt, the unit-12
   chunk_plan.cpp shape): the Mac build compiles it under metal_compat like the prefill sources.  No Mac here.
4. **The on-card / engine run.**  G0 + the admission path end to end on a card (BGEN/BGENI intake, BSTOP, the
   yield loop, the read share): no card here, CPU-only run.
5. **The host-env pair's card-side status** (pool_tasks_test/pool_cores_test - the known base set): owed with
   the rest (unit-9/12's standing list).

## 6. Expected conflicts

- The map's Unit 15 line: "Collisions: zero; check-longctx-one-token's BADM edits are R57/R60's refusal sites,
  not here."
- generate.cpp: any concurrent unit touching main()'s admission region conflicts textually - keep-both
  convergence (unit-12 section 6's pattern; the seat + the qualified call sites are additive).
- gen_region_map.py's MOVED dict: the R67 entry appends after R35's - the append-vs-append source unit-9's
  review O2 and unit-12 section 6 noted; the resolution keeps all entries.
- The two serve test files: only units touching those fixtures.

## 7. Open questions, deviations

1. **The fixture stubs (the deviation, disclosed).**  The two serve fixtures (section 2) stub strata::serve's
   adm_parse/adm_bstop rather than compiling the real header - forced: the header reaches <cuda_runtime.h>
   (prefill.hpp -> session.hpp:22, unconditional) and a CPU-only host compile has no CUDA toolkit.  The pins
   still run the engine's own extracted block (unchanged anchors, unchanged expected outputs), and the base
   fixtures stubbed the parse the same way (a local lambda / a static stub) - the honesty level is the base's.
   The alternatives are worse: including the real header is impossible CPU-only; narrowing the extraction anchors
   to avoid the moved calls would weaken the pin.  The manager can overrule.
2. **The test_priority load flake.**  `test_a_cancel_while_paused_leaves_the_line` (serve/test_priority.py)
   failed the first full serve run (`assertTrue(self.svc.fifo.locked())` - False) and passes alone and in the
   full re-run.  Not move-caused: the test is pure Python service code and the move touches no Python serve code
   except the two fixture files; the flake is timing under load - int-14i's session_dir_test precedent (its
   report: "load-timing and not merge-caused").
3. **The Clock substitution.**  `Clock::now()` -> `std::chrono::steady_clock::now()`: Clock is generate.cpp:591's
   file-local alias for steady_clock - the same type, the same instant; the header cannot name a
   generate.cpp-local alias (the same reason Options' fields ride and BSlot/PfPart are template parameters).
4. **share_block stays in main().**  The base region's `bool share_block = false;` declaration is at main()'s
   seat (generate.cpp:21554), not in the header - the state reads st.share_block; the declaration's comment names
   it (adm_multi_run writes it).  The map's state-struct sketch ("the adm_* slot state") does not list it; it is
   main()'s own flag, not a capture.
5. **The build-count note.**  The base's engines/qfn run was 466 targets (conversation tests on); a plain CPU
   configure is 365 - both rc 0 zero warnings; the 466 one is the one whose ctest (180 tests) matches the base's
   figures one for one.
6. **The two new files carry no trailing newline** (the tree pattern unit-9's review O1 noted; left as the tree
   has them).
7. **The C6 ordering (the map's section 11 Q2).**  The plan (the manager's) ran unit 15 on int-14i; the
   AdmReq/adm_parse seam is now visible - R69/R70/R72/R73/R74/R76 and M6's R76 loop shell + M10's admission moves
   are unblocked (the map's "Makes visible" line).

## 8. Rules checked

- **C5 / the map's section 7 (env).**  The region has no env reads (the map's env=0) - no ledger movement:
  check_env_ban rc 0 at the base's figures (3125 reads / 2272 pairs), no --write needed.  The unit's .cpp under
  src/ exists as the library's seat (and compiles the header as a TU of its own); there were no env reads to
  land in it.
- **One unit per commit.**  90fabcd18 is the unit - the move plus its forced fixture updates, one self-contained
  commit (the suites are green at it); the report is a separate commit (the house pattern, unit-9's a98d8f161 +
  6c9c048ac, unit-12's d55d9edda + 34ef953f2).
- **The move separate from any change.**  A pure move - no behaviour change (the suites are the base's one-for-
  one).  The fixture updates are the move's forced consequence (the extracted text's dependencies changed), not
  an independent change; disclosed in sections 2 and 7.
- **The state struct holds main()'s locals by reference.**  AdmissionParseState's members are references (plus
  the stage_count value + the std::function members the unit-7 pattern injects) bound at the seat
  (generate.cpp:21562-21577) to the same locals the captures had.
- **The namespace the map names.**  strata::serve (the map's serve/ destination).
- **Named paths, plain messages, no attribution, no push.**  The 8 files were added by named path (no
  git add -A); this report goes in by `git add -f` per the plan; the messages carry no Co-Authored-By /
  Claude-Session / Assisted-by lines; nothing is pushed.
- **This run's rules.**  No path outside the worktree read/listed/written (the reason section 5's two named
  checks are owed); relative paths only; no cd / cd ..; no git stash; no pkill -f / pgrep -f; scratch/ for the
  logs and the check scripts; no sub-agents; no questions asked; no GPU, no engine, no nvidia-smi.
- **CTX-1.**  plans/arch-next/SPEC-saguaro.md is absent from this worktree (unit-8/9's reviews' pattern); this
  is a pure verbatim move of host-only code - no SPEC rule's behaviour, no numerics, no kernel, no engine/spec
  surface, no spec.lock change.