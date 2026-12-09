# REVIEW-RESULT: glm-mortar-slowload (ec20e9978..HEAD, 4 commits) - MERGE-WITH-NITS

Verdict: **MERGE-WITH-NITS**. The read behind the fix checks out against the source, the two fixes are correct and
scoped as claimed, the feature-OFF path is unchanged, the tests the report claims were run do run and pass (re-run
here, CPU-only), and the commit hygiene is clean. The nits are documentation-level and do not block; the .cu glue is
compile-unverified here by the tree's own lack of nvcc/hipcc and is the manager's first card-list item, as the report
says.

## What was reviewed

`git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` - 4 commits: c11adb414 (the StartHeartbeat progress lines),
eec44daf5 (the single-node AMD registered-tier gate), 89efb0a05 (the CHANGELOG lines), d2cae64ac (this task's REPORT).
5 files, +342/-48: src/core/glm_fast_path.cu, src/core/glm_memory.hpp, tests/glm_memory_test.cpp, CHANGELOG.md,
REPORT-glm-mortar-slowload.md. Read against PLAN-glm-mortar-slowload.md and REPORT-glm-mortar-slowload.md.

## The brief's checks, in order

**Correctness.** No bug found.

- The gate (src/core/glm_fast_path.cu:660 -> src/core/glm_memory.hpp:296-298 `tier_registers`): on NVIDIA
  (`hip=false`) it reduces to `nodes >= 2` - exactly the old `nodes.size() < 2 -> nullptr` gate (glm_fast_path.cu's
  pre-diff form `(v && atoi(v)==0) || nodes.size() < 2`), including `SAGUARO_GLM_NUMA=0` refusing everywhere and an
  unreadable node count (0) staying on the allocator. The single-node AMD-HIP registration is the intended change.
- The attribute skip (glm_fast_path.cu:664-672) is inside `#if defined(MAYA_USE_HIP)` / `#else`, so CUDA builds keep
  the `CanUseHostPointerForRegisteredMem` check verbatim; the refusal path of the registration itself (cudaHostRegister
  failure -> munmap -> nullptr, glm_fast_path.cu:831-833) falls back to the allocator through the caller's existing
  `pin_tier` retry (glm_fast_path.cu:2497-2508), so a driver that really refuses registration loses nothing.
- `numa_pinned`'s new single-node branch (glm_fast_path.cu:683-685) prints and falls through to the MPOL_INTERLEAVE
  path with the one-node mask - correct; the `nodes[1]` reads stay inside the `nodes.size() >= 2` branch
  (glm_fast_path.cu:686, 694-695), so the one-node case cannot read past the vector.
- The pool block's new scope (glm_fast_path.cu:2041-2098) wraps the same statements re-indented: verified by a
  token-level diff of the region between `const size_t main_bytes` and `F->pool = segs[0];` against ec20e99's - the
  only differences are the added `{`/`}` and the heartbeat's two lines. `segs`, `seg_of`, `el_off` stay declared
  outside the block (used after it at :2100-2110); the failure `return false` inside the block is at the same point
  in the sequence as before.
- `StartHeartbeat` (glm_fast_path.cu:614-646): the interval is read once per instance, `<= 0` means no thread at all,
  the clamp to 86400 keeps `every_ * 10` inside int (the comment says so), the thread checks `done_` every 100 ms so
  the destructor's join costs at most one 100 ms tick, and `what_` is copied into the string before any thread runs,
  so the stack `hb_what` buffers at the three call sites are safe. The class in the .cu is byte-identical to the one
  in scratch/hb_harness.cpp (verified by extraction and compare), and the harness behaves: lines at the 1 s interval
  while guarded, silent at 0.
- Includes: `<thread>`, `<atomic>`, `<chrono>`, `<algorithm>`, `<cstdio>`, `<cstdlib>` are all already in
  glm_fast_path.cu (lines 46-61); `glmfast::tier_registers` is reachable through glm_fast_state.hpp:12's include of
  glm_memory.hpp. `std::thread` is used unguarded elsewhere in the same file, so no new link obligation.

**Feature OFF unchanged.** `SAGUARO_GLM_START_HEARTBEAT_S=0`: the constructor returns before creating any thread and
prints nothing - the guards are silent scope additions. NVIDIA builds: the gate is the old one (above), the attribute
check is unchanged, and the only new print ("row halves: one NUMA node", glm_fast_path.cu:684) sits behind a gate an
NVIDIA single-node host never passes. Windows: `numa_pinned` is `#ifdef __linux__`-only (glm_fast_path.cu:649, 840-844),
and the pin_tier/pool heartbeats add no output when the stretches finish under 20 s. One behaviour change beyond the
stated single-node scope is disclosed below as INFO 1 (2+ node HIP hosts also change path); it is safe by the
refusal fallback but the CHANGELOG's framing ("was gated to hosts of two or more NUMA nodes") does not mention it.

**Locks, threads, stdout interleaving.** No new mutex, no nested acquire of anything: `StartHeartbeat` owns one thread
and one atomic; the three guards are sequential, never nested (the pool guard's block contains no pin call; `numa_pinned`
is called from glm_fast_path.cu:2497 and returns before `pin_tier` at :2508 runs - the two "pinning the RAM tier"
heartbeats cannot overlap). Every heartbeat print is a single `fprintf(stderr, ...)` - the same stream and the same
one-call-per-line form as every other engine log line in the file, so glibc's FILE lock keeps lines whole against
concurrent stderr writes from the service/CPU-lane threads. The serve side is unaffected: narrate_start
(serve/server.py:1600-1650) matches "PLE on"/"expert arena:"/"loaded "/"expert cache "/"session is up"/"WARNING - "
and none of those substrings occurs in the new lines ("backing the expert pool", "pinning the RAM tier", "row halves:
one NUMA node - interleaved" - checked each against every pattern).

**Generated file.** serve/qfn_engine.py and engines/qfn/ are untouched (the diff stat's 5 files above); the generator
rule is moot and honoured.

**Tests that really exercise the change.** Re-run here, CPU-only, one at a time, from the committed tree:

- `glm_memory_test`: `g++ -std=c++20 -O2 -Wall -Wextra -I include tests/glm_memory_test.cpp` - zero warnings - and
  run: "GLM memory policy checks passed (CPU only)", exit 0. `check_tier_registers` (tests/glm_memory_test.cpp:259-273,
  called from main at :284) pins the predicate's shapes directly: 2/4 nodes on both vendors, one node AMD-yes/
  NVIDIA-no, node count 0 on both, `numa_off` over three shapes. The checks are live (main calls them; the asserts
  name exact values).
- The heartbeat harness: rebuilt and re-run (scratch/review_hb_harness): `glm fast: CUDA0 test stretch - still
  running (1 s)` / `(2 s)` at the 1 s interval, silent with the switch at 0, exit 0 - and the class compared
  byte-identical to the .cu's.
- What is NOT exercised here: the .cu glue (the gate wiring, the three guard sites, the `#if`/`#else` around the
  attribute check) - no nvcc/hipcc in this tree, as the report says. Checked without a toolkit instead: the file's
  preprocessor conditionals balance to 0 and its brace balance (strings/comments stripped) is 0; the only new syntax
  is the class, which compiles and behaves in the harness. The manager's HIP build is the real check and is first on
  the report's list. The plan names no test module, so nothing beyond the report's own was run; the report's list of
  not-run modules (ctest, glm_pack_test/glm_model_test, the serve load-progress modules) is sensible and carried.

**No paths outside the repo, no secrets.** The diff's comments reference repo-relative paths only (src/mm3/mm3_model.cu,
glm_model.cu, hip_compat/cuda_runtime.h - each spot-checked and real: mm3's note at src/mm3/mm3_model.cu:442-448 says
exactly what the report quotes, `#define cudaHostAlloc hipHostMalloc` at include/maya/hip_compat/cuda_runtime.h:80,
P125w's probe at src/core/glm_model.cu:916-946). The report's `~/scratch/...` and `/opt/llm/...` mentions are mortar's
own paths quoted from the plan, not read here. No keys, tokens or host credentials anywhere in the diff.

**Plan fidelity.** The plan asked: the read first (what runs after the profile line, what can take >20 min or block,
whether it logs progress), then the fix (progress lines every ~20 s; the cause fixed if it is a plan error), commit
per part with named paths, 1.3.6, no servers on mortar. The report delivers all of it: the read walks the post-profile
sequence with file:line (spot-checked: the profile line at glm_fast_path.cu:1918, the pool line at :2134, the warm-up's
every-10% print - all real), names the two silent stretches, finds the plan's suspected AMD-host-limit error real
(mm3's measured note), and fixes it plus the progress lines. Three named-path commits + the report commit; each commit
touches only its stated files (verified with git show --stat). The 1.3.6 question is handled as the report says: the
lines sit under this tree's "1.3.5 (unreleased)" and b35e87eca (on saguaro/q1-int-136, not an ancestor of HEAD -
verified) states the convention that moves them at the merge. No attribution lines in any commit (grep clean). PLAN
uncommitted and scratch/ gitignored (verified with git check-ignore).

## Findings by severity

**FIX-FIRST:** none.

**MEDIUM:** none.

**LOW (nits, not owed for this plan):**

- L1 - docs/SETTINGS.md:96's `SAGUARO_GLM_NUMA` row now under-describes the default: it says "on with 2+ NUMA
  nodes", but since eec44daf5 the registered path is also on for one node on AMD's Linux. The plan did not ask for
  docs work and the house's tools/test_settings_doc.py does not enforce engine dev switches (the new
  `SAGUARO_GLM_START_HEARTBEAT_S` needs no row - it is an engine-read development switch with a full source comment,
  the class the file's docstring exempts), but the NUMA row's default column is now wrong for AMD single-node hosts
  and could be corrected in a future docs pass.
- L2 - The report's and commits' framing "2+ nodes register as always" (REPORT line 81, CHANGELOG.md:25) is exact
  for CUDA builds but not for HIP: on HIP the old `CanUseHostPointerForRegisteredMem` check returned nullptr
  (ROCm answers it unsupported - the report's own P125w finding), so 2+ node AMD Linux hosts previously took the
  allocator and now take the registered path. See INFO 1; the code is safe either way, the wording is just not quite
  the whole truth.

**INFO:**

- I1 - The attribute skip (glm_fast_path.cu:664-672) applies to ALL HIP builds, so the registered path's reach grows
  beyond the stated single-node fix: a 2+ node AMD Linux host now pins through mmap/fault-in/cudaHostRegister where
  it previously fell to hipHostMalloc at the attribute check. This matches mm3's precedent (registered is AMD Linux's
  default there, any node count - src/mm3/mm3_model.cu:448-455) and a refused registration falls back to the
  allocator exactly as before, so it is a safe widening - but it is a behaviour change on hosts the report's summary
  does not mention, and the manager's regression list item 4 ("a 2+ NUMA node AMD Linux box (the registered path is
  unchanged there)") should note that the path there is NEW on HIP, not unchanged.
- I2 - The two pin guards share one message ("pinning the RAM tier (X GB)", glm_fast_path.cu:675 and :2425, with the
  same size - both are n*stride): on a host where registration is refused only after 20+ s and the allocator's pin
  then also runs past 20 s, the log shows the same line twice in a row. Distinguishable only by the following
  "arena pin ... cudaHostRegister" line's presence or absence. Cosmetic; a "(registered path)"/"(allocator)" tag
  would remove the ambiguity if it ever matters.
- I3 - With the heartbeat on (the default), each guard's destructor waits up to one 100 ms sleep tick to join even
  when the stretch finished instantly - at most ~300 ms across a whole start (three guards). Negligible against a
  start that reads tens of GB; noted only for completeness.
- I4 - The pool guard's message sizes the stretch by `main_bytes` only (glm_fast_path.cu:2043-2044) while its block
  also allocates the xpool (`xtot`, :2090) - the narration's GB figure is the main pool's, which is the honest
  reading of "the expert pool"; no action.
- I5 - The report's file:line cites run 1-2 lines short of HEAD's actual lines in places (the class is at
  glm_fast_path.cu:607-646 vs the report's 606-646; the pool block at :2041-2098 vs :2039-2096; `tier_registers` at
  glm_memory.hpp:296-298 vs :288-301; the test at :259-273 vs :259-275). All land within a line or two of what they
  mean; no action.

## Carried for the manager (the report's GPU list, verified sensible)

1. The HIP build of saguaro-glm (the .cu glue's first real compile).
2. Mortar: re-run the 12-09 A/B - the heartbeat lines localise any slow stretch, the "arena pin ... cudaHostRegister"
   line proves the registered path, the start reaches ready.
3. If it still does not come ready: the heartbeat lines say which stretch; attach the log.
4. Regression hosts - with I1's note: on a 2+ node AMD Linux box the registered path is NEW on HIP (previously the
   attribute check sent it to the allocator), so watch that box's log for the "arena pin" line and for the tier's
   behaviour under its real node count; single-node NVIDIA byte-identical; Windows untouched.
5. Optional A/B: `SAGUARO_GLM_START_HEARTBEAT_S=0` - the log exactly as before.
6. The not-run CPU modules: the tests-on ctest run, glm_pack_test/glm_model_test (need a card), the serve suite's
   test_load_progress.py/test_starting.py (they read engine logs; the new lines match none of narrate_start's
   patterns - checked above - so they should be unaffected).

## Reviewer's own runs (all CPU-only, inside the worktree, logs and binaries under scratch/)

- `g++ -std=c++20 -O2 -Wall -Wextra -I include tests/glm_memory_test.cpp -o scratch/review_glm_memory_test` - zero
  warnings; run: "GLM memory policy checks passed (CPU only)", exit 0.
- `g++ -std=c++20 -O2 -Wall -Wextra -pthread scratch/hb_harness.cpp -o scratch/review_hb_harness` - zero warnings;
  run: the two expected 1 s-interval lines, silence at 0, exit 0.
- Static checks: preprocessor depth and brace balance of glm_fast_path.cu both 0; the pool block's statement sequence
  token-identical to ec20e99's apart from the wrapping braces and the heartbeat's two lines; the harness's class
  byte-identical to the .cu's; every cited source (mm3's note, the hip_compat define, P125w's probe, the profile/pool
  lines, narrate_start's patterns, b35e87eca's convention commit) exists and says what the report claims.
- No GPU, no engine, no nvidia-smi/rocm-smi; nothing outside the worktree read, listed or written; no sub-agents.