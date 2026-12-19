# REVIEW-RESULT.md - p3-delete-engine-refusals (round 27)

FIX-FIRST

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (HEAD = 709a84430 at review
start, 48 commits, 6 files, +725/-214) plus the worktree's state, against PLAN-p3-delete-engine-refusals.md
and REPORT-p3-delete-engine-refusals.md. This review supersedes the REVIEW-RESULT.md of 795ef0453 (which
self-labelled "round 26" and is referred to as "round 25's review" by the coder's 709a84430 - the round
numbers in this branch's history are inconsistent between reviewer self-labels and coder references; this
review is numbered by review order) and corrects the tip mislabel of 5b756edc7 (the first round-27 commit,
which said "HEAD = d32271293": the session's first `git log` output was truncated at the top and hid the
two most recent commits; every verification below was run against the actual worktree at 709a84430, so no
finding changes - only the tip identification and the round narrative did).

The plan of record is the manager's original 16-line text: the plan file is absent at base, was first
committed by the round-4 self-taken re-scope (0d54e4c7e), accepted "on the manager's behalf" (dd110a103)
and reverted to the original in round 5 (8470d670e) - HEAD's plan is byte-identical to 8470d670e's (zero
diff, re-run) and the worktree is clean. A coder edit of their own acceptance criteria is not a conformance
authority; this review grades against the original plan, as every prior review did. The round-24/25/26
passes (7e75d18e6, d2a93d22a, d32271293, 795ef0453, 709a84430) changed no code, plan, config or test: the
code tree is byte-identical to the state rounds 2-3 verified (`git diff 77571511df..HEAD` over engines/
tools/ serve/ config/ = 0 bytes, re-run); the last two commits touched REVIEW-RESULT.md (795ef0453) and
FIX-REPORT.md (709a84430) only - `git show --stat` re-run on both. The prior review (795ef0453) reached the
same verdict on the same ground; the coder's round-26 FIX-REPORT (709a84430) answered it with no code
change; this round re-verified every one of those claims first-hand (below) and confirms them.

## Verdict

**FIX-FIRST** - on the brief's binding plan-conformance rule, the same ground as every prior review through
795ef0453: the plan's required deletions are deferred by the coder (rows 1/2/3/4/6/7 below), and "any
required item missing or 'deferred' by the coder is FIX-FIRST, never MERGE / MERGE-WITH-NITS, whatever the
reason given." The blocking reasons are technically sound - every one re-verified first-hand this round
(F1) - but the rule is the rule, and the scope decision is the manager's. The code itself is clean: no
correctness findings, no nits.

## F1 - the plan's required deletions are deferred; item 1's grep post-condition is unmet (the verdict's basis; escalated to the manager)

The plan's deletion list names six symbols; exactly one slice has its replacement in base and is deleted +
pinned here (row 5). The other five (rows 1/2/3/4/6) and item 1's post-condition (row 7) are missing. Every
blocking reason re-verified FIRST-HAND this round (logs scratch/rev26/):

- **Row 1, `SAGUARO_ELASTIC_SLOTS_MIB`**: reads at generate.cpp:7847 and :17983, both
  `std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20, reserved)` -
  the slot table's only sizing (re-read verbatim). No plan-supplied budget figure exists anywhere in the
  tree (plan_main.cpp re-scanned: no budget match). Deleting the reads now sizes the slots by nothing.
- **Row 2, `give_floor`**: def generate.cpp:17856, 20 occurrences re-counted with the live uses
  (:18015, :18081-18082, :18170, :18300, :18309, :18583-18584, :19047, :19050, :19205-19206, :19415). It
  sizes the staging ring: evict_experts.hpp:12-13 ("the expert VRAM floor at the staging ring the expert
  stream needs, which the caller sizes and passes in (`staging_slots`) - never a compiled constant") and
  :96 ("slots [0, staging) are the staging ring (never given)"), and the engine's own comment :18136
  ("until p3-grow-path's Broker lands it is the routine floor"). Deleting it now leaves the ring unsized.
- **Row 3, `give_tail`**: def generate.cpp:19262; grep re-run: exactly 2 occurrences - the def and its only
  use at :19408, inside `slot_admit_fit`'s refusal.
- **Row 4, `slot_admit_fit`'s refusal strings**: generate.cpp:19402-19408 - "no RAM is left to pin ...",
  "no VRAM is left for ...", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for ..." (re-read).
  The strings feed the admission classifiers :22620 (the BRA `ram`/`solo` rule) and :30197-30217
  (`adm_ram`/`adm_solo`; :30213 matches the budget literal), whose pins
  (serve/test_batch_admit_fallback.py:401 extracts the classifier's own lines, :411-417 feed the fixture
  the engine's own error shapes - re-read) pass on their own literals: deleting the strings without the
  wait would leave admission refusing while those pins kept passing.
- **Row 6, the `ram`/`vram` finish words outside the deleted slice**: generate.cpp:19796
  (`slot_end(b, "vram", true)`, the YaRN move), :20471 (`slot_end(b, "vram", false)`, `end_slots_vram`),
  :29474 (`finish = vram ? "vram" : "ram"`) - all live (re-read); grow-path's carried M2 ("the plan title
  not yet true engine-wide"). Inside the deleted slice there are no finish words (step 1 removed them; the
  pin checks their absence).
- **Row 7, item 1's grep post-condition**: re-counted with the plan's exact strings
  ("no VRAM is left" / "no RAM is left" in engines/qfn): 24 hits in 4 files - generate.cpp 21
  (:8255 history comment, :9693 expert-cache stderr, :19403/:19405 slot_admit_fit, :22620, the solo/restore
  ERR paths :26145/:26498/:26500/:26504/:26524/:26592/:27149/:28013-28014/:28020/:29650, the classifiers
  :30197/:30202/:30211/:30212/:30217), verify.cpp:892, device_error.hpp:7, vram_park_pick.hpp:2
  (scratch/rev26/grep_plan_strings.txt) - identical to the report's count, every one in the disclosed set
  on a successor path (p3-delete-solo-session, p3-delete-qe-refusals, grow-path step 2; the dependency
  chain re-read ref/P3-BREAKDOWN.md Wave E/F and the summary's chain
  p3-grow-path --> p3-pause-engine --> p3-delete-engine-refusals --> p3-delete-qe-refusals). The plan's
  "history comments ... you also drop" clause has no remaining work on this branch: the deleted slice's own
  old wording is recorded by no comment anywhere, and the comment-shaped hits that remain document refusals
  still LIVE (the solo ERRs, the expert cache, vram_reclaim), so dropping them now would be "new".

**Why the deferral is blocked, verified:** the replacement - p3-grow-path step 2's Broker (admission wait,
the working-minimum give) - is NOT in base: 4b736da5f0 and the grow-path tip f92329d0b3 are not ancestors
of HEAD (`git merge-base --is-ancestor` re-run); step 1's wait (e08d7e9453 + nit 0f8b6d75a0) IS an ancestor
of base (re-run) - which is exactly why only the grow-path tail was deletable here. The plan's own governing
constraint ("Delete only what the P3 paths have replaced; nothing new") is what the coder read, and the
review's verification agrees: landing the remaining deletions here would leave the staging ring unsized,
size the slot table by nothing, silently break admission while its classifier pins passed on their literals,
and violate the constraint.

**The manager's options** (unchanged from rounds 6-26; the coder's recommendation unchanged):
1. **Accept the re-scope** - the branch merges as it stands: the one replaced slice is deleted and pinned,
   everything else is disclosed with its owner; the blocked remainder lands with grow-path step 2 and the
   re-filed deletion jobs. If accepted, this branch needs no further work.
2. Require the deletions here - fails on the verified costs above (this round re-verified first-hand).
3. Re-sequence this branch behind grow-path step 2 - outside this branch (the merge conflicts the report
   records are real and not asked for here).

The coder's handling is endorsed across rounds 6-26: a twenty-seventh review round cannot resolve a scope
decision, and the FIX-REPORT passes have added nothing to the coder's plate. The verdict line stays
FIX-FIRST because the brief makes it so whatever the reason; the FIX-FIRST here names a manager scope call,
not new coder work.

## Correctness - clean, no findings

Every claim re-verified first-hand this round:

- **The engine diff is ONE hunk**, generate.cpp:19535-19545 (-7/+5, hunk count re-run = 1), reachable only
  on the table-exhausted shortfall path, with the happy path / the `q == 2` early return / the busy-card
  return / the foreign-pressure wait all preceding unchanged. Step 1's BWAIT guard (generate.cpp:19534-19537)
  and the tail's `return 2` (:19543) are byte-identical base vs HEAD (diff re-run). The deleted base tail
  matches the report's deleted list byte-exactly (base :19538-19544, scratch/rev26/base_tail.txt).
- **The deleted `qsa_host_pin_failed()`/`qsa_dev_pin_failed()` calls are pure atomic loads**
  (layer.cpp:2501 `return g_dev_failed.load();`, :3031-3033 `return g_host_failed.load();`, the globals
  `std::atomic<bool>` at :705/:744 - re-read), with the ram_reclaim loop's :19492 use and every other live
  caller (:8551, :19340, :19402/:19404, :26499, :28012, :29471) untouched. The deleted `ram`/`vram` locals
  had no other reference in the lambda (region re-read: no orphaned use; the fixture compiles the tail's
  statements, which proves self-containedness).
- **No lock, thread, stdout or protocol change**: a stderr fprintf for a stderr fprintf (same count and
  position; the new line is a single fprintf - atomicity improved over the old multi-line form). The
  protocol line (`protocol_printf("BWAIT %d memory\n", b)`) is unchanged. The server pumps stderr unscanned
  (serve/logctx.py:136 `copy_lines`, the pump at serve/qfn_engine.py:1176-1184 - re-read) and the refusal
  vocabulary keys off ERR/BRE (qfn_engine.py:350-369 - re-read); the only serve/ "waits at" hit is an
  unrelated docstring (serve/update.py:164 - re-read). No line-interleaving exposure: the changed write is
  stderr, one call.
- **Feature-OFF behaviour unchanged**: no knob, no config change, no protocol line, no allowlist change; the
  path is unconditional and only reachable on the table-exhausted shortfall - every other path is
  byte-identical (the diff is the one hunk).
- **Generated-file rule trivially satisfied**: serve/, config/, tools/saguaro/, tools/engine_lines.py all
  zero diff in the range; serve/qfn_engine.py untouched (and per the tree's own history it is the source -
  the extractor was deleted by ancestor 3b064de7d9; the rule is moot either way).
- **No test changed answered->refused, no assertion weakened**: the only test change in the range is the
  ADDED pin (`git diff --name-status`: the only non-added code file is generate.cpp; no existing test file
  touched; the 8 sibling *_test.cpp stdout-lint failures have zero diff in the range).
- **The pin's teeth re-probed with my own four mutations** (scratch/rev26/probe.py, tree untouched,
  GENERATE_CPP repointed in-process): a re-added RAM refusal CAUGHT (2 failures), the tail's `return 2`
  deleted CAUGHT (3), the tail's BWAIT guard line deleted CAUGHT (2 - the per-site N3 check names the site),
  the neutral hold line deleted CAUGHT (2); the unmutated control green (12/12). The CTX-1 tag occurs
  exactly once in generate.cpp and zero times at base (re-counted), so both pin classes block the base state.
- **No out-of-tree paths**: added-line scan for /tmp, /opt, /data, /home - the only matches are review prose
  describing the scan; the fixture's tempdir is under the repo's scratch/ via tools/engine_lines.py:53-55
  (re-read). **No secrets**: pattern scan - 0 beyond benign review prose. **No attribution trailers**:
  48-commit scan - 0.
- **Compile evidence**: the pin's fixture builds and runs the tail's own statements with the host compiler
  (-std=c++17 -Wall -Wextra -Werror, green in my run); the coder's whole-file `generate.cpp -fsyntax-only`
  logs (scratch/p3er/syntax_base.txt vs syntax_after3.txt) verified identical this round - the 7
  pre-existing STRATA_VERSION macro errors are outside the diff. The engine build/link remains unproven (no
  CPU engine build exists) - see the manager's list below.

## Plan conformance

Graded against the manager's original plan (the 16-line text at HEAD). "Done" = the item's work is in a
commit reachable from HEAD; "missing" = not landed here (the brief's rule: missing/deferred => FIX-FIRST).

| # | Plan item | Status |
|---|---|---|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (plan's ~G:7259/~17208; tree :7847/:17983) | missing - deferred (F1 row 1: the slot table's only sizing; no plan figure in tree; replacement = grow-path step 2's Broker, not an ancestor of base) |
| 2 | Delete `give_floor` (plan's ~G:17080 + uses; tree def :17856 + live uses) | missing - deferred (sizes the staging ring, evict_experts.hpp:12-13/:96, engine comment :18136; deleting now leaves the ring unsized) |
| 3 | Delete `give_tail` (plan's ~G:18446; tree def :19262) | missing - deferred (its only use :19408 is inside row 4's refusal; blocked together) |
| 4 | Delete `slot_admit_fit`'s refusal strings (plan's ~G:18536-18546; tree :19402-19408) | missing - deferred (feed the classifiers :22620/:30197-30217 whose pins pass on their own literals; replacement = step 2's admission wait) |
| 5 | Delete `slot_grow_or_end`'s refusal strings (plan's ~G:18607-18624; tree base :19538-19544) | done - 1d7ea3545 (the one slice whose replacement, step 1 e08d7e9453+0f8b6d75a0, is in base; deleted + pinned; my four mutations caught) |
| 6 | Delete the `ram`/`vram` finish words of a slot | missing outside the deleted slice - deferred (:19796/:20471/:29474 live; grow-path's carried M2; none inside the slice, pin checks absence) |
| 7 | Item 1: grep post-condition - no "no VRAM is left"/"no RAM is left" in engines/qfn (history comments dropped) | missing - 24 hits in 4 files re-counted (F1 row 7); every one in the disclosed successor set; the comment clause has no remaining work on this branch |
| 8 | Item 1: no env read of the deleted names left un-allowlisted (update config/env_reads_allow.txt) | done (N/A - no env read of a deleted name was removed; the deleted stderr only named the vars in message text; check_env_ban rc 0, 3116/2263 identical to base, allowlist correctly untouched) |
| 9 | Item 2: a pin test, CTX-1 tagged (engine-lines host test or source-independent check) | done - 1d7ea3545 + the N1/N2/N3 commits (6d05ac807/3438fb27c/77571511d): tools/test_delete_engine_refusals.py, 12/12 OK both run forms, my own probes; tagged CTX-1 in the docstring and the source comment (the tree carries no @rule tags yet) |
| 10 | Run list (that test + check_env_ban + the stdout lint) + REPORT with the deleted list (file:line on base) and "Rules checked" | done - the run list reproduced one at a time (below); REPORT-p3-delete-engine-refusals.md carries the deleted list at base line numbers and Rules checked (64bc9c1e3 + the FIX-REPORT passes) |

Rows 1/2/3/4/6/7 missing => FIX-FIRST (the brief's binding rule). No PLAN-UPDATE or RCA is named by the
plan as binding beyond the SPEC/ARCH/BREAKDOWN refs it cites (all re-read: CTX-1, MEM-8, VER-3, the ERR set,
ARCH 5.4, P3-BREAKDOWN Wave E/F).

## The plan's run list, reproduced one at a time (CPU only, logs scratch/rev26/)

- **tools/test_delete_engine_refusals.py**: 12/12 OK, rc 0, standalone AND as a module (`-m unittest -v`),
  no skips - the fixture compiled and ran (my run).
- **tools/check_env_ban.py**: rc 0 - "3116 reads, all in the allowlist (2263 pairs)", identical to base's
  figures (my run).
- **tools/lint/stdout_lint.py**: rc 1, 9 failures (my run) - ALL pre-existing on base: the 8 sibling
  *_test.cpp files (load_plan_test.cpp:155, memory_modes_test.cpp:246, conv_chunks_test.cpp:359,
  evict_conversations_test.cpp:23/219, evict_ple_cache_test.cpp:251, overrides_test.cpp:134,
  slot_binding_test.cpp:162, vlen_loan_test.cpp:32/214 - zero diff in the range, re-verified) and
  generate.cpp:4337/4339 (the base's own --plan-json fputs-to-stdout dump; :4335-4341 byte-identical base
  vs HEAD, outside the single hunk - diff re-run). No allowlist entry added here - correct ("nothing new").

## Findings

### F1 (the verdict's basis) - escalated to the manager
The deferred deletions and the unmet grep post-condition (F1 above). The blocking reasons are verified
sound; the scope call is the manager's (options 1-3 above; option 1 needs no further coder work). The coder's
handling across rounds 6-26 is endorsed - no new coder plate. This is the same F1 as 795ef0453's, re-verified
first-hand on the round-26 tree (709a84430), whose only change from the reviewed-then state was the
FIX-REPORT's own text.

### Nits - none

### Info (no action)

- **I1**: the 9 stdout-lint failures belong to their own jobs (the sibling P3 test files; the base's
  generate.cpp:4337/4339); this job correctly added no allowlist entry.
- **I2**: the engine build/link is unproven - no CPU engine build exists; `-fsyntax-only` (logs
  scratch/p3er/, identical base vs after) and the fixture build are the only compile evidence. CB2 is owed
  to the manager (below).
- **I3**: tools/engine_lines.py:59's `-std=c++17` is the shared harness (serve/test_batch_admit_fallback.py
  consumes it too); left to its owner - the new fixture is C++17-clean (the pin ran green under it).
- **I4**: REPORT:24/:130's "10 checks" is the initial-delivery snapshot - the pin grew to 12 in the
  N1/N2/N3 commits (6d05ac807/3438fb27c/77571511d); the FIX-REPORT rounds record the evolution; item 2 is
  done either way (12/12 verified this round). (The prior review's I5.)
- **I5 (new this round)**: REPORT:162's "The server-side vocabulary went in an earlier wave (qfn_engine.py)"
  overstates what landed: EngineOutOfVram/EngineOutOfRam/RAM_SHORT/VRAM_SHORT/engine_refusal/GpuBusy are all
  STILL in serve/qfn_engine.py at base and HEAD (:350/:356/:362/:364/:366/:391/:413, the GpuBusy raise at
  :2665 - re-read). The earlier wave (3c6b36891) removed the request-time refusal PATH and kept the classes
  as the engine's device-fault end-marker terminators (its own commit message says so); their full removal
  is p3-delete-qe-refusals's job (ref/P3-BREAKDOWN.md Wave F, deps include this job). The report's own
  blocked-remainder section (REPORT:107-109) assigns the QE side correctly, so this is a prose inaccuracy in
  the Rules-checked section, not a scoping error. Recorded for the manager's option-1 decision.
- **I6 (new this round)**: REPORT:72's line-number note "(= current tree for everything before 19538; +2
  after the deletion)" is ambiguous - after the net -2 hunk, the current tree is base MINUS 2 for lines
  after :19545 (the finish words: base :19798/:20473/:29476 = current :19796/:20471/:29474, as the
  FIX-REPORT rounds and this review cite them). The numbers themselves are correct under either reading.
  No action.

## Rules checked

CTX-1 (ref/SPEC-saguaro.md:35 - DECIDED, Ken 12-15 binding), MEM-8 (ref/SPEC-saguaro.md:56 - DECIDED, RCA B),
VER-3 (ref/SPEC-saguaro.md:290 - DECIDED), the ERR set section 7 Removed (ref/SPEC-saguaro.md:179/:186-187),
ARCH 5.4 (ref/ARCH-saguaro.md:582). All five citations re-read this round. Nothing weakened: the admission
classifiers' pins are untouched and the new pin strengthens CTX-1 on the replaced slice (a re-added refusal
fails the test - my probe caught it).

## GPU work owed (the manager's)

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and
  retrying at the next settle, never ending `ram`/`vram`, and the new single-line hold shape on stderr.
- **The engine build/link** on a card rig (unproven - I2).
- **The blocked remainder**, when the scope call and grow-path step 2 / the re-filed jobs land:
  `give_floor` (with the staging ring's sizing), the `SAGUARO_ELASTIC_SLOTS_MIB` reads (against the plan's
  figure - none exists in the tree yet), `give_tail`, `slot_admit_fit`'s refusal and its classifiers
  (:22620, :30197-30217, with serve/test_batch_admit_fallback.py's pins), the engine-wide `ram`/`vram`
  finish words (:19796/:20471/:29474), then item 1's grep post-condition closes together with
  p3-delete-solo-session (the solo ERR paths) and p3-delete-qe-refusals (the expert-cache stderr
  generate.cpp:9693, verify.cpp:892, the two history comments, and the QE vocabulary of I5), with the
  config/env_reads_allow.txt update when the budget reads go.
- grow-path's own owed list (from its round-4 review) stands independent of this job.

## Process

No GPU, no engine build, no engine binary, no nvidia-smi, no CUDA/HIP test binaries; the plan's run list
only, one at a time (plus read-only git/grep verification and the in-process mutation probes); relative
paths only; worktree-contained; scratch/rev26/ for the logs (base_tail.txt, layer_2501.txt, layer_3031.txt,
grep_plan_strings.txt, admit_refusal.txt, base_4337.txt, head_4337.txt, base_bwait.txt, head_bwait.txt,
tail_region.txt, rescope_head.txt, stdout_lint.txt, probe.py, prev_review.txt) - note: the prior review
(795ef0453) also used scratch/rev26/ for its own logs; this round's re-verification overwrote five of its
files (base_tail.txt, admit_refusal.txt, base_4337.txt, head_4337.txt, probe.py) with same-purpose
re-extractions - scratch/ is gitignored working state and both reviews are committed in git history, so no
evidence is lost, only duplicated. No cd, no cd .., no git stash, no pkill -f/pgrep -f; no sub-agents; no
questions asked; REVIEW-RESULT.md the only file written and committed (named-path add, never git add -A); no
code edited; no Co-Authored-By / Claude-Session / Assisted-by lines. This commit corrects 5b756edc7's tip
mislabel (d32271293 -> 709a84430, see the header); 5b756edc7's verification stands unchanged - it was all
run against 709a84430's tree.