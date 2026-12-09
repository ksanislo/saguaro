# REVIEW-RESULT: nits-136-b (ec20e9978..HEAD, 10 commits) - MERGE

Verdict: **MERGE**. The task fixed every fixable nit the glm-mortar-slowload review raised (L1, L2, I2), carried
I1 into the manager's regression note exactly as that review directed, left I3/I4/I5 as directed, re-ran the
review's CPU tests (re-run again here, CPU-only, all pass), and brought docs/UPSTREAM.md section 7 up to date
with every fact checkable against the two source branches in history. The four new commits plus the report are
docs/string-literal/report-only; no correctness bug, no OFF-path change, no new locks or threads. Four INFO
observations, none owed. The .cu glue remains compile-unverified here (no nvcc/hipcc on PATH; the ggml dependency
is fetch-time and absent from the tree - see INFO 3) and the HIP build on the AMD box stays the manager's first
card-list item, as every prior review said.

## What was reviewed

`git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (f0449fc65) - 10 commits, linear (no merges): the
glm-mortar-slowload task's four commits (c11adb414 StartHeartbeat, eec44daf5 the single-node AMD gate, 89efb0a05
the CHANGELOG lines, d2cae64ac its report), its review (2f5a77cf7, MERGE-WITH-NITS), and this task's five
(ec44b3552 L1, 891e5850d L2, 3281dc2ef I2, 106ebe112 step 2, f0449fc65 the report). Read against
PLAN-nits-136-b.md and REPORT-nits-136-b.md. The base task's commits were reviewed at 2f5a77cf7; I re-spot-checked
its load-bearing claims against HEAD and they all hold (the gate at src/core/glm_fast_path.cu:660 ->
src/core/glm_memory.hpp:296-298 reduces to the old one on NVIDIA; the attribute skip is `#if defined(MAYA_USE_HIP)`
-only, the CUDA check verbatim at :667-672; the refusal falls back to the allocator through the caller's existing
`pin_tier` at :2497-2503; `numa_pinned` is Linux-only, :649/:839-844; the pool block's new scope wraps the same
statements; the StartHeartbeat class is sound - no thread at 0, the clamp keeps `every_*10` in int, `what_` copied
before any thread runs). This review's weight is on the five new commits.

## The brief's checks, in order

**Correctness.** No bug found.

- L1 (ec44b3552, docs/SETTINGS.md:96): the `SAGUARO_GLM_NUMA` default column now reads "on with 2+ NUMA nodes;
  AMD's Linux registers the tier on one node too" - exact against `tier_registers` (`nodes >= 2 || (hip && nodes
  == 1)`, glm_memory.hpp:296-298; unreadable count 0 and `=0` stay on the allocator). The row keeps its name and
  three-column shape; tools/test_settings_doc.py's `covered()` (tools/test_settings_doc.py:128-130) is a
  name-substring check on the raw text - unaffected, as the report claims. `SAGUARO_GLM_START_HEARTBEAT_S`
  correctly carries no row: it is not in the test's fixed ENGINE_CHECKED list (tools/test_settings_doc.py:46-104,
  grep clean) and the list's own comment (:42-44) exempts "the engine's further development switches ...
  documented in the engine's source comments" - the switch has its full source comment at
  glm_fast_path.cu:607-612. The prior review's adjudication (REVIEW-RESULT.md:111-114) stands.
- L2 (891e5850d, CHANGELOG.md:25): the two added sentences are exact - ROCm answers
  `CanUseHostPointerForRegisteredMem` unsupported (the prior report's own P125w finding), the HIP build skips the
  check (`#if defined(MAYA_USE_HIP)` at glm_fast_path.cu:663-673 keeps the CUDA check verbatim in `#else`), the
  registration is the test with the allocator fallback, and "one node or more" matches the predicate. The bullet's
  structure is unchanged; tools/test_docs_new_engines.py only assertRegexes the CHANGELOG for the HY4/IK2 measured
  figures (tools/test_docs_new_engines.py:50-54) and its assertNotIns concern README/SETUP strings (:78, :85, :88,
  :121) - presence checks no added text can break, as the report claims. The prior report's line 81 (the other
  "2+ nodes register as always" spot the prior review named) is left, with a stated reason (transient file,
  dropped at merge, superseded by this report's I1 carry) - accepted: the permanent record (CHANGELOG) is fixed.
- I2 (3281dc2ef, glm_fast_path.cu:675 and :2425): string-literal-only - `git show` is exactly two changed lines,
  the review's own "(registered path)"/"(allocator)" tags, arguments and `%.2f` untouched. The two messages are
  distinguishable and 48/42 bytes inside the 128-byte `hb_what` (re-run: scratch/review_i2_msg_check, "ok", exit
  0). The guards cannot overlap: the pool guard's block closes at :2096, `numa_pinned` (:648) returns before
  `pin_tier` is called (:2503), and the pin guard lives in the lambda - sequential, never nested. No test or tool
  parses either message (grep over tests/ tools/ serve/ clean).
- I1 (carried, no code change): correct disposition - the review marked it "the manager's regression list item 4
  should note that the path there is NEW on HIP", and REPORT-nits-136-b.md's GPU item 4 says exactly that. The
  widening is safe by the refusal fallback and matches mm3's precedent (src/mm3/mm3_model.cu:447, "AMD Linux's
  default 1, NVIDIA's and Windows HIP's 0" - verified at the cited line).
- I3/I4/I5: left, as the prior review directed ("noted only for completeness" / "no action" / moot for a
  transient report). The report's I4 section repeats the prior review's I4 verbatim, including its
  glm_fast_path.cu:2090 cite - see INFO 1.
- Step 2 (106ebe112, docs/UPSTREAM.md:82, :84, :87 - all inside section 7): every checkable fact verified against
  the two source branches read from history (not from the tree - neither report is carried here, and both branches
  are pending, confirmed non-ancestors of HEAD, so the note's cite-by-branch is the accurate pointer):
  - #1608 is the survey's highest-numbered open PR (sorted PR numbers in REPORT-up-maya-1207.md end at #1608);
    224 open / 158 new-updated / 66 unchanged (158+66=224); 453 commits v1.1.90..origin/main; the qwen4moe
    engine's 211 commits under the Project Maya Attribution License 1.0, IDEA-only, no code crosses - all at the
    survey's lines 12-13, 30, 155.
  - The fetch-date provenance: 0b342dd8e is dated 2026-12-07 14:27 -0800 and is an ancestor of the branch tip
    44e0be4bf, which carries the report's post-H1/N1-N6 final form - the report's explanation for citing the
    branch over up1's stale "0b342dd8e" pointer checks out (up1's report line 10 does cite 0b342dd8e).
  - up1's dispositions match REPORT-up1-upstream-intake-14.md §1-4 (23 IN, #1497/#1466 N/A-or-already-have,
    bl46/bl47/bl49 on saguaro/int-135, the pending 1.3.5 integration); up1's open question 1 (its §9.1: "§7's
    triage log still ends at the 2026-11-24 row") is what the row + the advanced resume point answer.
  - The resume point `updated:>2026-12-07` is gap-safe as reasoned: a date-only bound is strictly-after midnight
    UTC of the 07th, re-covering the survey's own fetch day rather than risking a gap before it (section 5's
    "each pass resumes from the last one recorded here", UPSTREAM.md:66, verified). The new row has the header's
    five columns.
  - Nothing parses section 7: rename_rules.py skips UPSTREAM.md (tools/saguaro/rename_rules.py:319-322,
    SKIP_PATHS + SKIP_NAMES, "must spell the old names"), test_rename_upstream.py only asserts that skip
    (tools/test_rename_upstream.py:191-196), and the other UPSTREAM.md hits are prose (tools/card_tests/
    ds4_w4a8_kl.sh:8) and the tools' own docstrings. The report's verification claim stands.

**Feature OFF unchanged.** The five new commits add no behaviour: I2 is string-only (the line exists only with the
heartbeat ON and the stretch past its interval; at `SAGUARO_GLM_START_HEARTBEAT_S=0` the constructor returns
before any thread or print, glm_fast_path.cu:618-620), L1/L2/step 2 are docs, the report is a report. The base
task's OFF-path analysis (prior review :46-52) re-spot-checked at HEAD holds: NVIDIA keeps the old gate and the
attribute check verbatim, Windows keeps `numa_pinned` Linux-only, and the one new print ("row halves: one NUMA
node") sits behind a gate a single-node NVIDIA host never passes.

**Locks, threads, stdout interleaving.** No new mutex or thread anywhere in the new commits. The three heartbeat
guards remain sequential, never nested (cites under I2 above); every heartbeat line is still one
`fprintf(stderr, ...)` - the file's house form, so glibc's FILE lock keeps lines whole. The new strings match
none of narrate_start's patterns (serve/server.py:1634-1647: "PLE on" / "expert arena:" / " loaded "+"GiB at" /
"expert cache "+" slots, " / "session is up" / "WARNING - ") - each new line checked against each pattern; the
serve start narrator is unaffected, as the report claims.

**Generated file.** `git diff ec20e9978..HEAD -- serve/ engines/qfn/` is empty: serve/qfn_engine.py and the whole
qfn tree untouched across the range; the generator rule is moot and honoured.

**Tests that really exercise the change.** Re-run here, CPU-only, one at a time, from the committed tree:

- `glm_memory_test`: `g++ -std=c++20 -O2 -Wall -Wextra -I include tests/glm_memory_test.cpp` - zero warnings -
  and run: "GLM memory policy checks passed (CPU only)", exit 0. `check_tier_registers` (tests/
  glm_memory_test.cpp:259-273) is live, called from main at :284, and pins the predicate's shapes with exact
  values. The I2 edit cannot reach it (string-literal-only, different file region), re-run as the plan asks.
- The StartHeartbeat harness: regenerated by MY OWN extraction from the current glm_fast_path.cu
  (scratch/review_make_harness.py -> scratch/review_hb_harness.cpp; the class is byte-identical to the coder's
  scratch/hb_harness.cpp - verified, so I2 did not touch it), `g++ -std=c++20 -O2 -Wall -Wextra -pthread`: zero
  warnings; run prints the 1 s / 2 s lines, silence at interval 0, "harness done", exit 0.
- Static balance: scratch/balance_check.py on the edited file AND on a baseline I generated from 2f5a77cf7
  (scratch/review_glm_fast_path_pre_i2.cu): brace 0, preprocessor 0, final state CODE, both BALANCED.
- I2 message check (the report's own new check, re-run): the two tags distinguishable, len 48/42, "ok", exit 0.
- The L1/L2 docs fixes: verified by reading, as the report says (the plan names no docs module): the two docs
  tests' coverage logic checked above - name-substring for SETTINGS.md, presence-regex for the CHANGELOG - and
  the edited text cannot break either. The plan names no module for step 2 and nothing parses section 7 (above).
- What is NOT exercised here: the .cu glue (the gate wiring, the three guard sites, the `#if`/`#else` around the
  attribute check) - no nvcc/hipcc on PATH, and even with the nvcc 13.1 present at /usr/local/cuda/bin (INFO 3)
  the file includes "ggml.h", which the build fetches from a pinned llama.cpp commit (CMakeLists.txt:2169) and
  which is absent from the tree (find clean). The HIP build is the manager's first item, unchanged.

**No paths outside the repo, no secrets.** The new diff's citations are repo-relative paths, branch names and
the `gh pr list -R mw00/project-maya` command (the documented intake flow, not a local path) - nothing read or
written outside the worktree by the task. A key-pattern scan over the full range is clean (the only hits are
prose "token"s in unchanged SETTINGS.md context). Commit hygiene: 10 commits, single author, zero attribution
lines (grep over bodies clean), each new commit touches only its named paths (`git show --stat`: SETTINGS.md /
CHANGELOG.md / glm_fast_path.cu / UPSTREAM.md / the report, one each). PLAN-nits-136-b.md left uncommitted (the
shared exclude names it at :904 - queried via `git check-ignore`, the file never read directly); scratch/
gitignored (.gitignore:22); the report and this file are past the exclude that names them (:905, :42 - the house
force-add way, confirmed the same way).

**Plan fidelity.** Step 1: "fix every LOW/NIT/INFO marked fixable, one commit each, named paths" - L1, L2, I2
fixed, one named-path commit each; I1 carried into the GPU note (the review marked it a manager-note item, not a
code fix); I3/I4/I5 left exactly as the review's wording directs ("noted only for completeness" / "no action" /
moot). "Re-run the CPU tests the review ran" - done (glm_memory_test, the harness, the balance checks), and
re-run again here. Step 2: the triage log row, the advanced resume point and the disposition note, docs only.
"REPORT: per item, fixed (commit) or left (why). No GPU." - REPORT-nits-136-b.md does per-item accounting with
commit hashes and reasons for every carry/left, and records no GPU use. The fast-forward base (the nits live only
on saguaro/q1-glm-mortar-slowload; ec20e9978 a direct ancestor; the range linear) verified.

## Findings by severity

**FIX-FIRST:** none.

**MEDIUM:** none.

**LOW:** none.

**INFO (no action owed):**

1. REPORT-nits-136-b.md:63 (the I4 section) cites the block's xpool allocation as glm_fast_path.cu:2090; the
   `cudaMalloc(&F->xpool, xtot)` line is at :2088 (the :2043-2044 message cite is exact). A two-line drift of the
   same I5 class the report itself acknowledges for the prior report ("all land within a line or two ... the
   report is transient ... moot") - the cite is inherited from the prior review's I4 verbatim. No action.
2. docs/UPSTREAM.md:87's note inherits up1's intro arithmetic: "the 12-05 intake plan's 26 takes ... found 23
   already IN ... 2 not-applicable / already-have ... and the rest (bl46/bl47, bl49)" - 23+2 plus three named
   branch items does not sum to 26. This is the prose-precision mismatch up1's OWN review already recorded as a
   nit (503a7d192: "the intro's '26 takes'/non-IN count vs the tables' 28 rows and #1397", MERGE-WITH-NITS), and
   the note cites up1's report by branch for the authoritative per-row detail. Faithful recording of the source,
   not a new error; a one-phrase tightening is available if the owner ever wants it. No action.
3. The report's "no nvcc/hipcc in this tree" is accurate as to PATH, but nvcc 13.1 (V13.1.115) exists at
   /usr/local/cuda/bin on this machine. It changes nothing owed: a compile of glm_fast_path.cu is impossible
   in-worktree regardless, because its "ggml.h" include comes from the build's fetched pinned llama.cpp commit
   (CMakeLists.txt:2169, "empty: fetch the pinned commit") and no ggml.h exists in the tree (find clean, and
   third_party/ggml holds only patches). The manager's first card item (the HIP build on the AMD box) stands;
   worth knowing that a CUDA-side syntax check on THIS box would only need the ggml dependency present.
4. src/core/glm_memory.hpp:290's "Two or more NUMA nodes register as they always have" is CUDA-history framing -
   the same L2 class the CHANGELOG fix addressed, since on HIP a 2+ node host previously fell to the allocator at
   the attribute check. The comment describes the predicate's unchanged 2+ clause, and the HIP truth is documented
   at the use site (glm_fast_path.cu:663-666) and in CHANGELOG.md:25; the prior review did not flag the hpp and
   the plan did not ask for it. No action.

## Carried for the manager (the report's GPU list, verified sensible; unchanged)

1. The HIP build of saguaro-glm - the .cu glue's first real compile, and the real check on the I2 string edit
   (compile-unverified here: no nvcc/hipcc on PATH, the ggml dependency absent - INFO 3).
2. Mortar: re-run the 12-09 A/B - the heartbeat lines localise any slow stretch (the I2 tags now tell the
   registered-path and allocator pins apart), the "arena pin ... cudaHostRegister" line proves the registered
   path, the start reaches ready.
3. If it still does not come ready: the heartbeat lines say which stretch; attach the log.
4. Regression hosts - with I1's note: on a 2+ node AMD Linux box the registered path is NEW on HIP (previously the
   attribute check sent it to the allocator), so watch that box's log for the "arena pin" line and for the tier's
   behaviour under its real node count; single-node NVIDIA byte-identical; Windows untouched.
5. Optional A/B: `SAGUARO_GLM_START_HEARTBEAT_S=0` - the log exactly as before.
6. The not-run CPU modules: the tests-on ctest run, glm_pack_test/glm_model_test (need a card), the serve suite's
   test_load_progress.py/test_starting.py (they read engine logs; the I2 lines match none of narrate_start's
   patterns - serve/server.py:1634-1647, checked above - so they should be unaffected).

## Reviewer's own runs (all CPU-only, inside the worktree, logs and binaries under scratch/)

- `g++ -std=c++20 -O2 -Wall -Wextra -I include tests/glm_memory_test.cpp -o scratch/review_glm_memory_test` -
  zero warnings; run: "GLM memory policy checks passed (CPU only)", exit 0.
- scratch/review_make_harness.py (my own extraction from the current .cu; class byte-identical to the coder's
  scratch/hb_harness.cpp) -> scratch/review_hb_harness.cpp -> `g++ -std=c++20 -O2 -Wall -Wextra -pthread` - zero
  warnings; run: the 1 s / 2 s lines, silence at 0, "harness done", exit 0.
- scratch/balance_check.py on src/core/glm_fast_path.cu and on scratch/review_glm_fast_path_pre_i2.cu (generated
  from 2f5a77cf7): brace 0, preprocessor 0, final state CODE, both BALANCED.
- `g++ -std=c++20 -O2 -Wall -Wextra scratch/i2_msg_check.cpp` and run: len 48/42, the two tags distinguishable,
  "ok", exit 0.
- Read-only verification: every cited file:line above (glm_fast_path.cu, glm_memory.hpp, the test, SETTINGS.md,
  CHANGELOG.md, UPSTREAM.md, the docs tools, serve/server.py, mm3_model.cu); the two source reports read from
  their branches into scratch/review_up_maya_report.md and scratch/review_up1_report.md; the branch-pending
  claims (merge-base checks); the commit hygiene (`git show --stat` per commit, attribution grep); the exclude
  claims via `git check-ignore` only.
- No GPU, no engine, no nvidia-smi/rocm-smi, no build attempted (impossible in-tree, INFO 3); no sub-agents.
- One disclosed slip: checking for a compiler, I ran read-only `ls /usr/local/cuda` and `ls /usr/local/cuda/bin`
  - paths outside the worktree (system toolkit dirs), no writes, no GPU use; everything else stayed inside. The
  shared gitdir's exclude file was never read directly, only queried through `git check-ignore`.