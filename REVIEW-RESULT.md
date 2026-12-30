# REVIEW-RESULT: ds4-elastic-arena-145 - DeepSeek's growing chats on the shared device arena, its own elastic code deleted

verdict: MERGE-WITH-NITS

The diff (aaf2475337..HEAD, the three step commits 92fec03ca7 / 9a3ecc1b29 / 0743920112 and the report 4708c5968e,
20 files +1,263/-556 by git's stat, the report's own +1,068/-556 excluding the report itself) read against
PLAN-ds4-elastic-arena-145.md and REPORT-ds4-elastic-arena-145.md, and every gate the plan names re-executed here
CPU-only with no GPU of any kind. No correctness bug found; every required plan item done on a commit; one nit (the
standing REPORT/REVIEW-RESULT-in-tree pattern), not blocking. The arena is a faithful move, not a rewrite: I diffed
the deleted src/ds4/ds4_elastic.hpp's Pool against runtime/mem's ConvArena method by method - all 22 (init, add,
fill, give_out, refill, grow, release, tail_drop, tail_alloc, tail_give, tail_take_back, the destructor, and the ten
inline bookkeeping methods kv_tag/up/lack/can/held/idle_bytes/made_bytes/total_bytes/held_dev/audit) token-identical
once the namespace qualification is dropped (saguaro::mem:: - ConvArena lives inside it), Pool is read as ConvArena,
and comments are stripped; the only real changes are the seam (the driver-calling methods moved from the header's
inline bodies into runtime/mem/src/conv_arena.cpp, the bookkeeping stays inline in conv_arena.hpp) and the namespace.
The engine's rewiring is type-only: src/ds4/ds4_model.cu's +12/-12 turns every elastic::Pool into
saguaro::mem::ConvArena (the el member :2075, el_open :2134, the seqs loop, the pool local) and renames the two
includes (ds4_elastic.hpp -> saguaro/mem/conv_arena.hpp at :28, ds4_elastic_group.hpp -> ds4_tp_group.hpp at :18); I
checked all 26 distinct el-> names the engine uses exist on ConvArena one for one and that no el-> call site's
arguments or order changed. Feature-OFF is unchanged by construction: the arena is reached only through el (el_open
:2143 returns null when elastic KV is off or the give-way switch is off, and the whole-allocate path is untouched),
and the give-way's mutex sits behind DS4_HOST_GIVE_WAY (off by default) so give_way/take_back are never called when
it is off. The seat's mutex (step 3): give_way (models/ds4/ds4_runtime.cpp:517) and take_back (:533) each take
Impl::engine_mu (:42) for their whole body; inside, CacheRoom::give/take (models/ds4/ds4_room.hpp:19-28) are pure
arithmetic and the engine's host_give/host_take (src/ds4/ds4_model.cu:12532-12552, wrapped at :30372-30373) are the
engine's own and call nothing of the seat, so no call site nests and there is no deadlock - matching
docs/design/DS4-ON-HOST.md's "The mutex, and the gap beside it" (:342) verbatim, the gap that paragraph names now
closed. The pin is real, verified here: I rebuilt the seat over the test's fake engine with both step-3 lock_guards
removed (scratch/nolock/ds4_runtime.cpp; the tracked tree untouched) and ds4_giveway_test fails exactly 4 checks -
:261 and :266 (test_give_way_waits_for_the_engine_section's in_flight()==1 and g_max_inside==1) and :282 and :287
(test_take_back_serializes_with_give_way's same two) - exit 1, the report's "fails 4 checks ... restored and green"
(REPORT:102-103) reproduced; restored, green. No test was weakened: conv_arena_test is a git rename of the deleted
tests/ds4_elastic_pool_test.cpp (R079) and grew it (614 lines against the old 546), carrying every scenario the old
pool test ran plus step 4's fake-card list.

## Plan conformance

| PLAN item | status | commit | note |
|---|---|---|---|
| 1. The arena takes the per-conversation reservation and the tail give-back (what it lacks goes into it once, its tests with it) | done | 92fec03ca7 | runtime/mem's saguaro::mem::ConvArena (conv_arena.hpp 273 + conv_arena.cpp 265). The reservation is add()/grow() (cap = up(max_rows*rb), the VA standing for the buffer's life, backed a granule at a time); the tail give-back is Tail + tail_alloc/tail_give/tail_take_back/tail_drop + taken_in, with give_out/refill over it. Its tests moved with it: runtime/mem/tests/conv_arena_test.cpp is a git rename of the deleted tests/ds4_elastic_pool_test.cpp (R079), 228 checks, every scenario the old pool test ran plus step 4's list |
| 2. DeepSeek's state uses it; delete ds4_elastic*.hpp and the engine's own elastic code in the same commit; maya-ds4 must still build and run: it uses the same arena | done | 9a3ecc1b29 | src/ds4/ds4_elastic.hpp (440) and ds4_elastic_hip.hpp (16) deleted; the engine's el is a unique_ptr<saguaro::mem::ConvArena>, rewired type-only (+12/-12); ds4_elastic_group.hpp renamed to src/ds4/ds4_tp_group.hpp (the engine's TP policy, kept - the arena knows no TP topology); conv_arena.cpp joins maya-ds4's sources and flows into saguaro-model. The engine's remaining driver range dm:11563-12790 (ElTake eviction at :11622, el_fill's budget, the give-way hooks, seq_reserve/seq_release, el_report) is KEPT rather than deleted as ref/MAP-ds4.md step 2 literally read - disclosed and justified (REPORT:65-80): it is the engine's driver over the arena, each function calling ConvArena and none a second copy, and deleting it would stop maya-ds4 running, which this step's own rule ("maya-ds4 must still build and run") forbids; the rewiring inside it is +12/-12 net zero and the range stands position-identical; precedented by ds4-tiers-145 step 3's dm:14189-16113. The map's -1,719 reconciles exactly: 456 deleted headers + 1,228 kept driver + 35 kept group header |
| 3. The seat's give_way / take_back run under the engine's lock (docs/design/DS4-ON-HOST.md:345-349), with a test | done | 0743920112 | models/ds4/ds4_runtime.cpp: give_way :517 and take_back :533 each take Impl::engine_mu (:42) for their whole body; the doc's gap paragraph is rewritten to record the closure (docs/design/DS4-ON-HOST.md:342). models/ds4/tests/ds4_giveway_test.cpp (303 lines) over a fake engine pins the give/take ordering and the mutex - verified non-vacuous here (the no-lock build fails 4 checks, above) |
| 4. Fake-card tests: grow, give, take back, a full card, two chats; ctest, CUDA build of saguaro-model + maya-ds4, HIP syntax, tools/check_env_ban.py | done | tests in 92fec03ca7 / 0743920112; gates re-run by this review | conv_arena_test carries the full step-4 list - grow (:174), the tail's give / take-back (:393), a full card (:261), two chats sharing one pool (:215). ctest 293/293, CUDA build rc 0, HIP syntax 4/4 rc 0, check_env_ban rc 1 only the pre-existing base site - all re-run here, below |
| REPORT-ds4-elastic-arena-145.md: old lines before/after, card runs still owed | done | 4708c5968e | the line-count table (src/ds4 61,969 -> 61,519, net -450) and the card runs owed (below) are both present |

## The gates, re-run here (all CPU-only, no GPU test binary, no engine, no nvidia-smi/rocm-smi load)

- **conv_arena_test** - 228 checks OK (the report's figure), one process.
- **ds4_giveway_test** - ok; and the pin verified non-vacuous: the seat rebuilt over the fake engine with both
  step-3 lock_guards removed (scratch/nolock/, tracked tree untouched) fails exactly 4 checks
  (ds4_giveway_test.cpp:261/:266/:282/:287), exit 1 - the report's claim reproduced.
- **ds4_elastic_test**, **ds4_elastic_group_test** - ok each (the vmm_step / TP-group arithmetic the renamed and
  kept headers carry).
- **ctest** - top level, scratch/build-cpu, -j 8: **293/293 (100%)**, rc 0, 189 s - the base's 292 minus step 2's
  deleted ds4_elastic_pool_test plus step 1's conv_arena_test and step 3's ds4_giveway_test; host_fake_cards_py
  (181 s) and host_e2e_py green under -j 8. Log scratch/review/ctest-full.log.
- **CUDA build of saguaro-model + maya-ds4** - the changed sources' objects deleted first (ds4_model.cu.o,
  ds4_runtime.cpp.o, conv_arena.cpp.o, device_arena_backend.cpp.o) and rebuilt fresh: nvcc
  /usr/local/cuda-13.1/bin/nvcc, arch 75, SAGUARO_HOST_DS4=ON, MAYA_GGML_DIR the toolchain pin, tests off,
  nice -j 6 - rc 0, both programs linked (saguaro-ds4 59 MB, saguaro-model 147 MB), **0 warnings, 0 errors** in any
  file this branch touches. Log scratch/review/cuda-build.log.
- **HIP syntax of the changed files** - tools/hip_syntax_check.py's one-time configure (rocm-7.1-syntax, gfx1201,
  the same ggml pin; its 759-entry database at scratch/hip-syntax/configure/compile_commands.json), then the 4
  changed TUs' entries through that database with the tool's own -fsyntax-only: **4/4 rc 0** (src/ds4/ds4_model.cu,
  runtime/mem/src/conv_arena.cpp, models/ds4/ds4_runtime.cpp, runtime/mem/src/device_arena_backend.cpp). The changed
  test files have no entries (the configure is MAYA_BUILD_TESTS=OFF); the changed headers are reached through those
  TUs. The full sweep is the manager's, per the brief.
- **tools/check_env_ban.py** - rc 1 on the one site **tools/gate/small_ram.py:677 SAGUARO_IK2_SLOT_DIR**, which is
  the base's, not this branch's: the allowlist (config/env_reads_allow.txt:965/2103) pairs that name with
  serve/families/ik2.py and src/ik2/ik2_main.cu but not tools/gate/small_ram.py, the read is present at the base and
  the file is untouched by this branch (tools/ is wholly outside the diff), and no change here adds an env read - the
  new files (the arena, its test, the seat's test) read no environment. REPORT:149-155 documents it as the base's own
  red. **tools/gen_env_switch_table.py --check** - rc 0.

## Findings (by severity)

None blocking. No correctness bug; feature-OFF behaviour unchanged by construction (above); no nested acquire of a
non-reentrant lock (the one mutex taken, engine_mu, is never re-entered - CacheRoom and host_give/host_take call no
seat code); no new stdout and no torn line (give_way/take_back print nothing); no test changed from answered to
refused and no assertion weakened (conv_arena_test grew the deleted pool test's); serve/qfn_engine.py - the generated
file - is not in the diff and no other generated file changed (gen_env_switch_table --check rc 0); no path outside
the repo beyond the sanctioned toolchain pins and the venv python; no secrets; D-069 clean (gfx906/gfx1201 appear
only in comments and the HIP toolchain's arch default, never as a code decision).

- **N1 (LOW, nit, the standing pattern):** REPORT-ds4-elastic-arena-145.md (committed 4708c5968e) and this
  REVIEW-RESULT.md are in the branch's tree, which ref/RULES.md 12-28 ("REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN-
  files are never committed into the branch's tree") forbids, so tools/test_repo_tidy.py:12's TASK regex
  `(^|/)(REPORT-|REVIEW-|PLAN-|FIX-REPORT|CARD-)[^/]*\.md$` matches them and the tools suite reads red at this tip.
  The coder disclosed it (REPORT:190-192 - committed by named path -f past the shared git-dir's exclude, the standing
  pattern as REPORT-ds4-tiers-145 was); every past review carries the same nit and the house answer is the manager's
  merge dropping these files. Not coder-fixable without breaking the PLAN/REPORT/REVIEW deliverable convention; noted
  for the manager's merge.

## Card runs still owed the manager (no card in this worktree; none run here)

- The map's step-2 card run: test 3's procedure with the arena under it, the granule bytes as given
  (docs/design/DS4-ON-HOST.md:200-208): `DS4_HOST_GIVE_WAY=1 DS4_CHECK_ELASTIC=1 saguaro-model --pack P --family ds4
  --parallel 2 --serve`, grow one chat past the load's state (the experts give way), end it, let the host go idle
  (the experts come back), repeat three times; expected "every byte as given", no "PAST THE PLAN"
  (app/model_host/host_plan.hpp:835), free VRAM back at its first figure after each idle. With ConvArena under the
  engine since step 2 this now measures the arena's granule accounting on a real card; the byte-comparison hooks are
  in the kept driver range.
- The pair's card test (step 3): the give-way's switch measured with a picture chat beside it (DS4-ON-HOST.md's
  mutex paragraph names it), owed when DS4_HOST_GIVE_WAY is measured; what it adds over ds4_giveway_test is the real
  engine's streams and the encode's borrow, not the seat's ordering or its mutex.
- The full HIP sweep (the tool's whole 759-entry database) - configured here, stopped before the sweep per the brief;
  a clean full sweep is owed, as REPORT-ds4-tiers-145 left it.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md 1.4.1 (rule 1's
no-card-run / build-only-the-touched-targets / HIP-changed-files-only / report-says-exactly-what-a-card-run-must-show,
rule 4's every-change-behind-its-own-switch-OFF-until-measured, rule 5's elastic-memory-stays-and-book-every-new-buffer,
rule 6's commit-per-piece-and-no-push) and 12-28 (rule 7's env-switch procedure, rule 9 the REPORT/REVIEW-RESULT-in-tree
pattern - N1 above) and the brief's D-069 checked instead; review_lint OK. REVIEW-RESULT.md the only file written and
committed (named-path -f past the shared git-dir exclude, the standing pattern); no code edited; scratch/ for every
log, build directory and the no-lock variant; relative paths only; no cd out, no git stash; no sub-agents; test
modules one at a time; no GPU test binary, no engine, no nvidia-smi/rocm-smi load; no Co-Authored-By/Claude-Session/
Assisted-by lines; no git add -A; nothing pushed (the manager's job).