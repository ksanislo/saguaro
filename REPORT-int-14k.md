# REPORT-int-14k - the next 1.4 integration onto int-14j

saguaro/q1-int-14k on int-14j (28355857e). The plan's five merges: p3-grow-path was already in the base (verified
an ancestor of int-14j - merged at a1ddcef0f in the int-14e era), the other four merged --no-ff, one merge commit
each, in the plan's order. Every branch's task files dropped at its merge, with one exception the plan names
(spec-pipe-default-check's enable-conditions report, kept). No VERSION change (1.4.0-beta.10 stays; the manager
tags). No push.

## State found

- The worktree came up with the setup's gate-plan-precheck merge already on int-14j (6830757d9) plus the
  untracked MERGE-STATUS.md and .merge-rc of an interrupted prior attempt (moved to scratch/). gate-plan-precheck
  is not in the plan's merge list; it stays as inherited base - its report (068289ded) lists the card checks it
  owes, and this run's CUDA sm_75 build and HIP syntax check cover two of them (the facts-parity run on a card
  host remains the manager's).
- p3-grow-path (the Broker, f92329d0b, review MERGE-WITH-NITS) is an ancestor of int-14j - the plan's first
  merge is satisfied by the base; no action taken.
- The prior attempt had stopped on p3-delete-engine-refusals' conflict (MERGE-STATUS: CONFLICT
  engines/qfn/src/program/generate.cpp, .merge-rc 3) but left the tree clean (no MERGE_HEAD); the merge was
  re-run from scratch.
- plans/q1/CARD-BATCHES.md - the plan's review registry - is not in the worktree, not in any branch's tree, not
  in git history: the known-absent file (INT-136-LIST.md records the same finding for its run; the file lives
  outside the repo with no git copy). The review gate was verified per branch instead:
  - p3-grow-path: MERGE-WITH-NITS (f92329d0b's REVIEW-RESULT);
  - p3-delete-engine-refusals: "review passed (manager)" - the scope call recorded in the branch's own PLAN
    (a0dfd1828), closing the reviews' F1;
  - p4-unit-13: the eleven reviews' FIX-FIRST ground was B1 alone - the plan-named HIP syntax check deferred to
    the manager - and the branch tip (659cb2f03) records the manager's mangonel run closing it (91/91 clean);
    this run's HIP check re-verifies it on the merged tree;
  - nc-n0-6: MERGE-WITH-NITS (0e0d27555, two documentation-only nits);
  - spec-pipe-default-check: no REVIEW-RESULT.md on the branch; the plan names the merge with the flip off and
    the enable-conditions report + A/B script kept - see below.

## The merges

| # | branch (tip) | merge | conflicts and how they were resolved |
|---|--------------|-------|--------------------------------------|
| 1 | p3-grow-path (f92329d0b) | already in base (a1ddcef0f) | - |
| 2 | p3-delete-engine-refusals (a0dfd1828) | aa31ba313 | generate.cpp (below); the pin adapted to HEAD (below) |
| 3 | p4-unit-13 (659cb2f03) | d8d7a1556 | generate.cpp's include block; config/env_reads_allow.txt |
| 4 | nc-n0-6 (18a797392) | 80be0a09c | models/nemochonk/CMakeLists.txt |
| 5 | spec-pipe-default-check (f15178198) | 1e152b8fb | CHANGELOG.md; the flip commit 1ef5b6d70 reverted |

### p3-delete-engine-refusals - row 5 only (the manager scope call)

The branch's PLAN carries the manager's scope call: the job lands row 5 only - the grow path's table-exhausted
memory shortfall no longer refuses (slot_grow_or_end's tail loses the ram/vram classification and the "no RAM is
left" / "no VRAM is left" / "slot budget has no room" stderr, keeps the BWAIT hold and return 2); rows 1/2/3/4/6
and item 1's grep post-condition (row 7) wait on p3-delete-engine-refusals-2, whose dependency (the Broker's
budget/floor) is in base via int-14e, so that job is unblocked. The review's F1 was that scope decision; the
PLAN records "-> review passed (manager)".

The one conflict, engines/qfn/src/program/generate.cpp: the branch was cut before int-14e's N4 moved the
shortfall's detail line inside the BWAIT's once-per-wait gate, and before grow-path's vision_hold wording
("BWAIT %d %s", vision or memory). Resolved keeping both sides' intent: the refusal words gone (row 5), and the
neutral "waits at N tokens" line inside the gate - N4's once-per-wait; the branch's placement outside the gate
predates N4 and would say the line on every settle of a held slot, the thing N4 fixed - with the BWAIT keeping
HEAD's vision/memory form.

The pin tools/test_delete_engine_refusals.py (the branch's new file) needed three adaptations to HEAD's tree and
is part of the merge commit:
- GROW_END's "auto copy_to_slot = [&]" anchor is gone from HEAD (p3-delete-solo-session a1e5c040e removed the
  lambda); the region now ends at "auto copy_from_slot = [&]" (unique, verified).
- The two hold sites say the BWAIT line in their own forms - the early site (ram_reclaim's hold) the literal
  "BWAIT %d memory" form, the tail site grow-path's vision_hold %s form - so BWAIT_LINE split into
  EARLY_BWAIT_LINE / TAIL_BWAIT_LINE.
- The fixture gains `bool vision_hold = false;` (the tail's statements reference it; false is the memory hold,
  so the fixture's expected "BWAIT 3 memory" stands).

12/12 OK. check_env_ban rc 0 at the merge (3127 reads, 2273 pairs); stdout lint's 21 failures all pre-existing
(the generate.cpp diff is the one hunk, outside every hit); generate.cpp g++ -std=c++20 -fsyntax-only rc 0.

### p4-unit-13 - the map's R30 moved

The 628-line layer-split search (gdn_snapshot_bytes..stage_of) out of generate.cpp's main() into
engines/qfn/src/exec/split_search.{hpp,cpp} as strata::exec (move commit c876574dc; the branch's eleven reviews
verified the region byte-identical with the disclosed rewrite classes). The qfn and metal CMakeLists add the
source, gen_region_map's R30 row follows the file, the env allowlist's SPLIT_* pairs move with the reads. The
R30 region's removal auto-merged (HEAD had not touched it); the two conflicts were generate.cpp's include block
(HEAD's P4 units 8/9/11/12 kept beside the branch's split_search.hpp) and config/env_reads_allow.txt (resolved
as the union, then check_env_ban --write regenerated from the merged tree: 3127 reads, 2274 pairs, rc 0).
generate.cpp and split_search.cpp g++ -std=c++20 -fsyntax-only rc 0; gen_region_map --check rc 0.

### nc-n0-6 - the MQA-256 library (N0.6)

kernels/mqa.hpp's portable core, mqa.cpp the host side on every build, mqa.cu + mqa_launch.cu the device half
under a backend, tests/mqa_test.cpp's CPU pin, tests/device's mqa_device_test compiling mqa.cu as C++ one thread
a block. The branch's nc-n0-5 dependency merge (7285440db) is already in base via int-14j's 67d6b5f23
(merge-base fc02c4ed8, the nc-n0-5 tip). The one conflict, models/nemochonk/CMakeLists.txt: the branch descends
from the pre-N0.3 nc-n0-5 line (DSA-only NEMOCHONK_DSA_SOURCES), HEAD's one target holds gdp/gdp_chunk/mm/hc/dsa
- resolved as the union on HEAD's structure: mqa.cpp joins every build's list beside dsa.cpp, mqa.cu +
mqa_launch.cu join NEMOCHONK_KERNELS_GPU_SRC (so the HIP LANGUAGE list and the backend defs carry them), the
comment names N0.6, and the python3-missing warning names nemochonk_mqa_test beside the others (the house
pattern - int-14j's nc-n0-5 resolution). The mqa_test block and tests/device/CMakeLists.txt auto-merged. mqa.cu
carries no __half (the 62da47290 gdp_chunk.cu HIP shape does not arise); mqa.cpp g++ -std=c++20 -fsyntax-only
rc 0.

### spec-pipe-default-check - the flip stays OFF

The plan: "its default-flip commit stays OFF - only the enable-conditions report and the A/B script; drop or
revert the flip commit if it is a separate commit". The flip (1ef5b6d70 - default = true in config/settings.toml
and the engine's kernel_settings.hpp mirror) is a separate commit and was reverted inside the merge: the pipe's
default stays false in both, docs/SETTINGS.md and the two tools' expectations back at HEAD's state, CHANGELOG's
flip entry dropped with it (the conflict resolved keeping HEAD's side - the flip's "Changed since beta.9" section
never lands). What lands:
- the enable-conditions report, REPORT-spec-pipe-default-check.md (step 1's read of generate.cpp:7366's gate and
  the per-host verdict: no production config in the tree engages the pipe if the default flips - mangonel 4x T4
  three later stages and four groups, mortar / Paul / the Mac one card, all "not taken"; the only visible change
  elsewhere is one startup line);
- the A/B script, bench/spec-pipe-ab/ (run.sh + spec_pipe_ab.py - step 2's two-card T4 pair driver: clock-locked,
  fresh server per arm, arms rotated, 3 rounds, the tester's greedy thinking-off loads, the engine's own tok/s,
  one table behind the byte-identical-text gate; run.sh back at step 2's text - the flip's two-line header tweak
  reverted with the commit).

The branch has no REVIEW-RESULT.md; the plan names the merge with the flip off, and the A/B card run is the
manager's (the report lists it, with the flip decision behind it).

## Integration fixes

- d2efa17d4 - config/env_reads_allow.txt regenerated (check_env_ban --write) for the spec-pipe merge:
  bench/spec-pipe-ab/spec_pipe_ab.py's env.get("SAGUARO_PIPED_MTP") read - the A/B script's check of a run
  config's env block, the documented read shape - entered the tree after the p4-unit-13 merge's regeneration, so
  test_check_env_ban's TreeToday failed the first tools pass with the one missing pair. check_env_ban rc 0 after:
  3128 reads, all in the allowlist (2275 pairs); the module re-runs 11 OK.
- CHANGELOG.md (424956d5b): one line under the 1.4.0 beta section's "Fixed/changed since beta.9" list - the grow
  path's memory-shortfall refusal wording gone (p3-delete-engine-refusals row 5: a batch slot whose context
  grows waits, one BWAIT line, when the tables are exhausted; the request path's bounded refusal unchanged).
  The other three merges are internal (p4-unit-13's R30 move, nc-n0-6's MQA-256 library, spec-pipe's flip stayed
  OFF) and are not listed, per int-14j's rule.

## Checks (CPU only; no GPU use, no engine run, no nvidia-smi load)

- qfn ctest (standalone, -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON,
  -DSAGUARO_GGML_DIR=<the pinned 3cf03257 checkout>, scratch/build-qfn, 468/468 targets): 181 tests -
  175 passed, 4 skipped (expert_multi_test, native_hadamard_test, tq_cpu_parity, tq_cpu_parity_avx2: this host
  has no AVX-512), 2 failed = the known host-NUMA pair one for one: pool_tasks_test (Timeout) +
  pool_cores_test (Failed). int-14j: 180 tests, the same 4 skips and the same 2 failures. The +1 seat is
  gate-plan-precheck's recorded_facts_test (in the base via the setup's merge; passed).
- serve suite (/opt/llm/saguaro/.venv/bin/python -m unittest discover -s serve -t .): 2460 tests in 1308 s,
  skipped=24 (int-14j's count one for one), 2 errors: test_load_crash.RealCrash's
  test_a_direct_start_stands_with_the_crash_page and test_starting.RealStart's
  test_a_failed_load_stands_with_the_error_and_offers_the_last_config
  - both subprocess.TimeoutExpired at the tests' own 15 s wrapper wait, the run having overlapped another
  agent's serve suite on the host. Both modules re-ran alone: 42 OK. A timing race under load, not merge-caused
  (int-14j's test_priority flake is the same shape; that module's test did not fail here).
- tools suite (tools/run_tests.py, the .venv python): 3833 tests, skipped=51 (int-14j's count one for one; the
  +25 vs its 3808 are gate-plan-precheck's test_gate_plan_precheck 13 and this integration's
  test_delete_engine_refusals 12).
  - First pass: 7 failures. The 3 known base failures (test_rename_upstream RealTree x2, test_repo_tidy - the
    tracked REPORT-int-* files pre-date this merge; this report becomes one more, and the kept
    REPORT-spec-pipe-default-check.md is a second tracked task file the plan names); test_check_env_ban's
    TreeToday (the missing allowlist pair, fixed in d2efa17d4, module re-run 11 OK); and 3 load flakes beside
    the other agent's suite: test_p40_sweep_disk's ctrl-C trap (exit 0 != 130) and test_setup_tui's two Ctrl-C
    tests (bridge-thread liveness / TUI timing). All three re-ran alone under the .venv python: OK (the
    setup TUI's 25-test module included). No merged branch touches the setup TUI or the p40 sweep
    (git diff 6830757d9..HEAD over those paths empty).
  - Second pass after the fix: 3833 tests, 6 failures - the 3 known plus the same 3 timing tests (host load
    average 81 with four concurrent suites from other agents at the time). The standing failures are the known
    3.
- CUDA sm_75 build (nvcc /usr/local/cuda-13.1, CMAKE_CUDA_ARCHITECTURES=75, -j 16, new build dirs; built only,
  nothing run):
  - engines/qfn target strata = saguaro-qfn (generate.cpp, split_search.cpp and every TU the merges changed) in
    scratch/build-cuda75-qfn: rc 0, linked. 9 warnings, all pre-existing: generate.cpp's one is the YaRN-move
    line (present in the base at 6830757d9, outside the merge's hunks), layer.cpp x5 / conversation_file.cpp x2
    / verify.cpp x1 are in files no merge touches.
  - Top-level nemochonk_kernels + nemochonk_describe + all thirteen test executables in scratch/build-cuda75
    (gdp_chunk.cu, dsa.cu, dsa_launch.cu, mqa.cu and mqa_launch.cu under nvcc; the two device tests linking the
    .cu files compiled as C++): rc 0, 0 warnings, linked.
- HIP syntax check (tools/hip_syntax_check.py, rocm-7.1-syntax, llama.cpp-3cf03257, gfx1201, -j 16):
  99 of 99 clean - int-14j's 97 plus nc-n0-6's mqa.cu and mqa_launch.cu; the __half shape did not arise in the
  MQA files. This also re-verifies p4-unit-13's closed B1 on the merged tree.
- Smaller checks at the merges: test_delete_engine_refusals 12/12; check_env_ban rc 0 (3128 reads, 2275 pairs);
  gen_region_map --check rc 0; stdout lint's 21 failures all pre-existing; generate.cpp / split_search.cpp /
  mqa.cpp g++ -std=c++20 -fsyntax-only rc 0.
- Logs: scratch/{qfn-configure,qfn-build,ctest-qfn,serve-suite,serve-recheck,tools-suite,tools-suite-pass2,
  tools-recheck,tools-recheck2,cuda75-qfn-configure,cuda75-qfn-build,cuda75-configure,cuda75-nemochonk-build,
  hip-syntax}.log; the prior attempt's MERGE-STATUS.md and .merge-rc in scratch/.

## For the manager

- The GPU work each branch's review owes, carried over and listed (none run here):
  - p4-unit-13's G1 - the on-card split-plan identity after R30's move (the map's G1; the sm_75 build here is
    build-only); G3 - the Metal/macOS and Windows builds with the new sources; G4 - the engine build/link on the
    CUDA/HIP arms (the sm_75 build above is the CUDA arm's compile and link evidence).
  - nc-n0-6's card parity runs (its review's nits are documentation-only); the real hipcc gfx1201 build of the
    nemochonk kernels (the syntax check is clang-only).
  - p3-grow-path's carried M2 (the YaRN-move and end_slots_vram still end an active slot's vram for memory,
    outside slot_grow_or_end's scope) and the multi-GPU grow observation (the grow path asks the Broker for the
    first short card only).
  - gate-plan-precheck's facts-parity run on a card host.
  - The spec-pipe A/B itself (bench/spec-pipe-ab/run.sh on a two-card T4 pair) and the flip decision behind it.
  - p3-delete-engine-refusals-2 (rows 1/2/3/4/6/7 - the Broker is in base, so the job is unblocked) with the
    config/env_reads_allow.txt update its remaining deletions owe.
- The Mac/Metal build has not been compiled here (as every integration).
- Open questions:
  - spec-pipe-default-check has no REVIEW-RESULT.md; the plan names the merge with the flip off and the
    enable-conditions report kept - the review (if owed) and the A/B verdict are the manager's.
  - The kept REPORT-spec-pipe-default-check.md adds one more tracked task file to test_repo_tidy's failure list
    (it was already a known failure on the tracked REPORT-int-* files); if the manager wants it out of the tree,
    it is one git rm.