# REPORT-nits-136-b: the glm-mortar-slowload review's fixable nits - L1/L2/I2 fixed, I1 carried, I3-I5 left, the CPU tests re-run, and UPSTREAM.md section 7's triage log brought up to date

Task: PLAN-nits-136-b.md. The glm-mortar-slowload task's review (REVIEW-RESULT.md, committed at the base
branch's tip 2f5a77cf7, verdict MERGE-WITH-NITS) raised two LOW nits (L1, L2) and five INFO items (I1-I5).
This task fixes the fixable ones (L1, L2, I2), carries I1 (a behaviour-change note, not a code fix), leaves
I3/I4/I5 as the review directed (no action / noted only for completeness), re-runs the CPU tests the review
ran, brings docs/UPSTREAM.md section 7's triage log up to date with the 12-07 up-maya-1207 survey and up1's
intake audit (up1's open question 1), and records all of it here. No GPU of any kind was run; nothing outside
the worktree was read, listed or written.

Base: the worktree opened at ec20e9978 (the dev merge-base). The nits, the review and the review's named CPU
tests (tests/glm_memory_test.cpp, the StartHeartbeat harness) live only on saguaro/q1-glm-mortar-slowload, so
that branch was fast-forwarded in (linear; ec20e9978 is a direct ancestor): this branch is 2f5a77cf7 (the
review) plus the four commits below.

## What changed (the nits, per item)

- **L1 - fixed (ec44b3552).** docs/SETTINGS.md:96's `SAGUARO_GLM_NUMA` default column under-described the
  default. The review's point: since eec44daf5 the registered path is also on for one node on AMD's Linux, but
  the row said only "on with 2+ NUMA nodes". The default column now reads "on with 2+ NUMA nodes; AMD's Linux
  registers the tier on one node too". The row's name and its three-column shape are unchanged, so
  tools/test_settings_doc.py - which checks only that the setting NAME carries a row, not its wording - is
  unaffected.

- **L2 - fixed (891e5850d).** The "2+ nodes register as always" framing (the prior report's line 81 and
  CHANGELOG.md:25) is exact for CUDA builds but not for HIP: on HIP the old `CanUseHostPointerForRegisteredMem`
  check returned nullptr (ROCm answers it unsupported - the prior report's own P125w finding), so a 2+ node AMD
  Linux host previously took the allocator at that check too, and only now - with the HIP build skipping it -
  does it reach the registered path. CHANGELOG.md:25's 1.3.5 GLM bullet gained two sentences telling that whole
  truth: a second gate (the driver's attribute check, which ROCm answers unsupported) had kept even 2+ node AMD
  hosts on the allocator; the HIP build now skips it - the registration itself is the test, and where the driver
  refuses the tier falls back to the allocator as before - so AMD Linux registers the tier on one node or more.
  "One node or more" is exact against `glmfast::tier_registers` (nodes >= 2 || (hip && nodes == 1); an
  unreadable node count of 0 stays on the allocator, per the review). The bullet's structure is unchanged, so
  tools/test_docs_new_engines.py - which regexes the CHANGELOG only for the HY4/IK2 speed figures - is
  unaffected. The prior report's line 81 is not edited (reports are transient and dropped from the tree at
  merge); this report and the I1 carry-forward supersede it.

- **I1 - carried (no code change).** The review's point: the attribute skip (glm_fast_path.cu:664-672) applies
  to ALL HIP builds, so the registered path's reach grows beyond the stated single-node fix - a 2+ node AMD
  Linux host now pins through mmap/fault-in/cudaHostRegister where it previously fell to hipHostMalloc at the
  attribute check. This is a safe widening (it matches mm3's precedent - registered is AMD Linux's default
  there at any node count, the `pool_register` comment at src/mm3/mm3_model.cu:447, "AMD Linux's default 1,
  NVIDIA's and Windows HIP's 0"; and a refused registration falls back to the allocator exactly as before), but
  it is a behaviour change on hosts the prior report's summary does not mention. It is carried, not fixed: the
  widening is the mortar-slowload task's intended change, and the correction belongs in the manager's regression
  note. It is carried into the GPU list below (item 4): on a 2+ node AMD Linux box the registered path is NEW on
  HIP, not "unchanged" as the prior report's item 4 said.

- **I2 - fixed (3281dc2ef).** The two pin guards shared one message ("pinning the RAM tier (%.2f GB)",
  glm_fast_path.cu:675 and :2425, both n*stride), so on a host where registration is refused only after 20+ s
  and the allocator's pin then also runs past 20 s, the log showed the same line twice in a row, distinguishable
  only by the following "arena pin ... cudaHostRegister" line's presence or absence. The review's suggested
  "(registered path)"/"(allocator)" tags are added: :675 (the numa_pinned / registered-path guard) now reads
  "pinning the RAM tier (%.2f GB, registered path)" and :2425 (the pin_tier / allocator guard) "pinning the RAM
  tier (%.2f GB, allocator)". String-literal only; no logic, no control flow.

- **I3 - left (the review: "noted only for completeness").** With the heartbeat on, each guard's destructor
  waits up to one 100 ms sleep tick to join even when the stretch finished instantly - at most ~300 ms across a
  whole start (three guards), negligible against a start that reads tens of GB. No action.

- **I4 - left (the review: "no action").** The pool guard's message sizes the stretch by `main_bytes` only
  (glm_fast_path.cu:2043-2044) while its block also allocates the xpool (`xtot`, :2090); the narration's GB
  figure is the main pool's, which is the honest reading of "the expert pool". No action.

- **I5 - left (the review: "no action").** The prior report's file:line cites run 1-2 lines short of HEAD's
  actual lines in places (the class at glm_fast_path.cu:607-646 vs the report's 606-646; the pool block,
  `tier_registers`, the test). All land within a line or two of what they mean, and the report is transient
  (dropped at merge), so the drift is moot. No action.

## Step 2: docs/UPSTREAM.md section 7's triage log (up1's open question 1)

up1's intake audit (REPORT-up1-upstream-intake-14.md, on saguaro/q1-up1-upstream-intake-14) left one open
question this plan answers: section 7's triage log still ended at the 2026-11-24 row although the 12-07
up-maya-1207 survey and up1's audit (12-09) had both run since, and section 5 says each pass resumes from the
last recorded row. Committed (106ebe112), all inside section 7:

- A 2026-12-07 row: newest PR checked #1608 (the survey's highest-numbered open PR, mirroring the 11-24 row's
  #1236); PR list fetched 2026-12-07 (the survey recorded no precise time; its report commit 0b342dd8e is
  12-07 14:27 -0800); 224 open (158 new/updated since 11-24); Report column citing `REPORT-up-maya-1207.md`
  (survey) + `REPORT-up1-upstream-intake-14.md` (up1's audit).
- The Next-pass resume point advanced from `updated:>2026-11-24T23:38:25Z` to `updated:>2026-12-07` - the
  survey classified all 224 open PRs as of 12-07 (158 graded, the other 66 keeping their 11-24 verdicts), so
  the next PR triage resumes from there; a date-only bound is gap-safe, re-covering the survey's own fetch day
  rather than risking a gap before it.
- A note recording the survey's scope (453 upstream commits v1.1.90..origin/main and the 224 open PRs, each
  graded ALREADY-HAVE / NOT-APPLICABLE / PORT / LATER / IDEA with a top-10 PORT-candidate ranking; the qwen4moe
  engine's 211 commits are under the Project Maya Attribution License 1.0, so IDEA-only and no code crosses) and
  up1's audit disposition (23 of the 12-05 plan's 26 takes already IN the tree, 2 not-applicable / already-have
  on a different architecture - #1497 session cache, #1466 prompt memo - and the rest, Inkling's AMD kernels
  bl46/bl47 and the CPU-lane self-tuning bl49, already on saguaro/int-135, the pending 1.3.5 integration;
  re-porting those onto dev would duplicate reviewed code and fight that merge).

Both reports are REPORT-* task files, not carried in the tree; the note states they drop from the tree at merge
per the house rule and stay recoverable from history, on saguaro/q1-up-maya-1207 and saguaro/q1-up1-upstream-
intake-14. They are cited by branch, not hash, because both branches are pending (unmerged); up1 cited the
survey as "recoverable at 0b342dd8e", but that is the pre-nit-fix version (the report was later refined by the
H1 and N1-N6 fixes, final at the branch tip 44e0be4bf), so the branch is the more accurate pointer.

No test parses section 7: rename_rules.py skips UPSTREAM.md (SKIP_PATHS and SKIP_NAMES, "must spell the old
names") and test_rename_upstream.py only asserts that skip; the other UPSTREAM.md hits are a prose comment
(ds4_w4a8_kl.sh) and the rename tool's own docstring. The plan names no test module for this step, so none was
run.

## Tests run (CPU-only, one at a time; the CPU tests the review ran)

The review (REVIEW-RESULT.md:67-82) re-ran, from the committed tree, the glm_memory_test CPU test, the
StartHeartbeat harness, and static brace/preprocessor balance checks of glm_fast_path.cu. All were re-run here
after the I2 edit, one at a time:

- `glm_memory_test` - `g++ -std=c++20 -O2 -Wall -Wextra -I include tests/glm_memory_test.cpp` (output
  scratch/nits_glm_memory_test): zero warnings; run prints "GLM memory policy checks passed (CPU only)", exit
  0. It pins `tier_registers`'s shapes (2/4 nodes register on both vendors; one node registers on AMD's Linux
  and not on NVIDIA's; an unreadable node count stays on the allocator) - unaffected by the I2 string edit,
  re-run as the review's own check.
- The StartHeartbeat harness - regenerated from the edited glm_fast_path.cu (scratch/make_hb_harness.py ->
  scratch/hb_harness.cpp, the class extracted verbatim), `g++ -std=c++20 -O2 -Wall -Wextra -pthread`: zero
  warnings; run prints the "glm fast: CUDA0 test stretch - still running (1 s)"/"(2 s)" lines, then silence at
  interval 0, then "harness done", exit 0.
- Static balance - scratch/balance_check.py on the edited file and on the pre-edit HEAD baseline: brace depth 0
  and preprocessor depth 0 for both, final state CODE. The I2 edit is string-literal only, so the file's
  structure is unchanged.
- I2 message check (new, for the fix) - scratch/i2_msg_check.cpp prints the two new heartbeat strings: they are
  distinguishable ("... registered path)" vs "... allocator)"), each under the 128-byte `hb_what` buffer (len
  48 and 42), "ok", exit 0.

The L1/L2 docs fixes were verified by reading, not by a test run (the plan names no docs module):
test_settings_doc.py checks only that each setting NAME carries a row (the NUMA row's name is unchanged), and
test_docs_new_engines.py regexes the CHANGELOG only for the HY4/IK2 speed figures (untouched). The review's
not-run CPU modules (ctest, glm_pack_test/glm_model_test, the serve load-progress modules) are carried to the
manager below.

## GPU tests left to the manager (the review's list, verified sensible; item 4 carries I1)

1. The HIP build of saguaro-glm - the .cu glue's first real compile, and the real check on the I2 string edit
   (no nvcc/hipcc in this tree, so the edit is compile-verified here only by the balance and message checks
   above).
2. Mortar: re-run the 12-09 A/B - the heartbeat lines localise any slow stretch (the I2 tags now tell the
   registered-path and allocator pins apart), the "arena pin ... cudaHostRegister" line proves the registered
   path, the start reaches ready.
3. If it still does not come ready: the heartbeat lines say which stretch; attach the log.
4. Regression hosts - with I1's note: on a 2+ node AMD Linux box the registered path is NEW on HIP (previously
   the attribute check sent it to the allocator), so watch that box's log for the "arena pin" line and for the
   tier's behaviour under its real node count; single-node NVIDIA byte-identical; Windows untouched.
5. Optional A/B: `SAGUARO_GLM_START_HEARTBEAT_S=0` - the log exactly as before.
6. The not-run CPU modules: the tests-on ctest run, glm_pack_test/glm_model_test (need a card), the serve
   suite's test_load_progress.py/test_starting.py (they read engine logs; the I2 lines match none of
   narrate_start's patterns - serve/server.py:1634-1647 - so they should be unaffected).

## House state

Four named-path commits (ec44b3552 L1, 891e5850d L2, 3281dc2ef I2, 106ebe112 step 2), each only the paths
above; this report force-added past the shared info/exclude that names REPORT-*.md (the house way);
PLAN-nits-136-b.md left uncommitted; scratch/ gitignored and holding the harness, its binary, the balance and
message checks and the research copies; no attribution lines anywhere; no paths outside the worktree read,
listed or written; no GPU, no engine, no nvidia-smi/rocm-smi; no sub-agents; relative paths only;
serve/qfn_engine.py untouched.