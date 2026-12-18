VERDICT: FIX-FIRST

# REVIEW-RESULT - p3-delete-engine-refusals (round 3: the fix pass over `16db01c3af..f626a2d1f6`, plus the worktree's plan state)

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (HEAD `f626a2d1f6`; 10 commits,
6 files, +824/-212) against PLAN-p3-delete-engine-refusals.md, REPORT-p3-delete-engine-refusals.md and
FIX-REPORT.md, and against the worktree's own state. The engine code (`engines/qfn/src/program/generate.cpp`,
one hunk at 19535-19545) is byte-identical to what round 2 (`f164bd12f9`) verified - `git diff
d4b4ad5107..HEAD -- engines/ serve/ tools/engine_lines.py tools/check_env_ban.py tools/lint/ config/` is
empty; the only changes since round 2 are the pin test's N3 tightening (`77571511df`), the coder's plan edit
(`0d54e4c7e2`), the round-2 FIX-REPORT (`f626a2d1f6`) and this file's predecessor.

**The verdict is FIX-FIRST on the brief's binding plan-conformance rule, and the ground is unchanged from
rounds 1-2: the plan's deletion list is largely deferred by the coder and item 1's grep post-condition is not
met.** What round 3 adds is that the coder's F1 "fix" - editing and committing the plan itself (`0d54e4c7e2`,
labelled in the committed plan "the manager's decision on REVIEW-RESULT.md's F1, rounds 1-2, landed here") -
does not resolve the finding and is itself a conformance problem: round 2 explicitly reserved the re-scope to
the manager ("This is the manager's call, and it is a re-scope call, not a code call"; "the decision the
manager owes"; "a third coder round cannot resolve it"), the coder took that decision themselves, and the
worktree - where PLAN-p3-delete-engine-refusals.md sits modified-uncommitted, reverted to the original
pre-re-scope text, its mtime (13:44:40) after the coder's last commit (13:43:46) - shows the re-scope is not
accepted on disk. The plan of record and its git history tell two different stories; until the manager makes
the scope call and the records agree, rows 1/2/3/4/6 are deferred and row 7 missing, and the brief says that
is FIX-FIRST "whatever the reason given". The code itself needs no further work - every correctness claim was
re-verified first-hand below, and the pin's teeth were re-probed with my own mutations.

## What the change does (verified against the tree, not the reports)

`slot_grow_or_end` (generate.cpp:19478-19544)'s table-exhausted tail loses the `ram`/`vram` classification
(base 19538/19540 - the two `qsa_host_pin_failed()` / `qsa_dev_pin_failed()` bools) and its three-way refusal
stderr (base 19541-19544: "no RAM is left to pin its context ... (SAGUARO_KV_HOST_ELASTIC)" / "no VRAM is left
for its context ... (SAGUARO_KV_VRAM_ELASTIC)" / "the slot budget has no room to grow (SAGUARO_ELASTIC_SLOTS_MIB)"),
replaced by the CTX-1 comment (generate.cpp:19538-19541) and the neutral hold line (:19542). The diff is one
hunk, 19535-19545, +5/-7 - I pulled base 19534-19546 out of `git show 16db01c3af:` and the deleted text and
every file:line the report cites match exactly.

Correctness, all clean (each re-verified this round, not taken on the reports' word):

- **The deleted calls have no other effect.** `qsa_dev_pin_failed()` is `return g_dev_failed.load();`
  (engines/qfn/src/core/layer.cpp:2501) and `qsa_host_pin_failed()` is `return g_host_failed.load();`
  (layer.cpp:3031-3033) - pure atomic loads, declared include/strata/core/layer.hpp:454, :507. Both were used
  only to pick the refusal's wording. The function's other `qsa_host_pin_failed()` use (the `ram_reclaim` loop
  condition, generate.cpp:19492) is untouched, and both symbols keep live callers elsewhere (generate.cpp:8551,
  :19340, :19402-19404, :26499, :28012, :29471), so nothing is now dead.
- **Step 1's wait is untouched.** The `BWAIT %d memory` protocol line (generate.cpp:19535), the `sl.bwait_mem`
  gating (:19534-19537) and `return 2` (:19543) are byte-identical to base; the caller's retry at the next
  settle is unchanged. The only behavioural delta is the text of one `fprintf(stderr, ...)`.
- **No lock, thread or stdout-interleaving change.** No mutex, no `lock_guard`, no atomic added or removed
  beyond the two pure loads; the swapped line goes to **stderr**, the protocol writer (`protocol_printf`) is
  not touched, and no new writer appears on stdout.
- **Feature OFF / every other path is byte-identical.** There is no feature flag in this job, so the equivalent
  is "everything but the deleted slice": the whole diff is the single hunk, and inside the function the happy
  path (`r == 0`, :19509-19513 with its unchanged "grows at %lld cells" line), the `q == 2` early return
  (:19498-19504, its BWAIT at :19501), the busy-card return (`r == 2`, :19515) and the foreign-pressure wait
  (:19525-19526) are 0-line diffs against base.
- **Nothing consumes the deleted stderr text.** The only file in the tree carrying the deleted tail's exact
  refusal wording is the new pin itself (I grepped); the engine's stderr is copied into the log and not scanned
  for refusal words, and the server's refusal vocabulary keys off ERR/BRE protocol lines, which this diff does
  not touch. No existing test pinned the deleted shape (round 1's finding, re-confirmed).
- **Generated-file rule trivially satisfied:** `git diff --stat 16db01c3af..HEAD -- serve/ tools/saguaro/
  config/` is empty - `serve/qfn_engine.py`, `serve/server.py`, the extractor and the allowlist are untouched.
- **No test changed from "answered" to "refused/fails"; no assertion weakened.** The only test change in the
  whole range is the *addition* of `tools/test_delete_engine_refusals.py` (create mode in the diff summary)
  and its N3 tightening, which strengthens the check (two named per-site assertions replace one aggregate
  count - the diff `d4b4ad5107..HEAD -- tools/test_delete_engine_refusals.py` reviewed line by line).
- **No paths outside the repo, no secrets.** The new test reads one repo-relative file
  (tools/test_delete_engine_refusals.py:25-29); the fixture's temp files go under `ROOT/scratch`
  (tools/engine_lines.py:53-56, gitignored). A scan of every added line in the range finds no absolute host
  path, credential or token.
- **No attribution trailers** in the 10 commits (`git log base..HEAD --format=%(trailers)` clean).

## The pin really exercises the change (re-probed with my own mutations, not the coders' or round 2's)

I wrote `scratch/rev3/mutation_probe.py` (tree untouched: each mutation is written to `scratch/rev3/` and the
test module's `GENERATE_CPP` global repointed in-process; both classes read it in `setUpClass`). Results
(`scratch/rev3/mutation_probe.txt`):

- **Unmutated HEAD:** 12/12.
- **Base `16db01c3af` blocks BOTH forms:** the source pin dies in `setUpClass` with ValueError on the missing
  CTX-1 tag (tools/test_delete_engine_refusals.py:47), the fixture raises its own "the CTX-1 tag is gone"
  (:139). The pin is not vacuous - the pre-change state cannot pass it.
- **Mutation A (base's refusal re-added to the tail as a literal, so the fixture still builds):** caught by the
  source pin (`test_no_ram_refusal_word`) AND at runtime - the compiled fixture prints the refusal and both
  fixture tests fail. The fixture has runtime teeth, not just source teeth.
- **Mutation B (the tail's `return 2` deleted, hold line left - round 1's N1 mutation):** caught by
  `test_the_shortfall_holds_the_slot_with_return_2`; the fixture's extraction also grows to the next distant
  `return 2` and fails to build, blocking on both forms.
- **Mutation C (the tail's BWAIT guard deleted):** caught by the named tail-site assertion ("the
  table-exhausted tail's hold site lost its BWAIT memory line"); the fixture's unchanged backwards `rindex`
  extraction (:141) falls back to the early guard and the generated fixture fails to BUILD (I confirmed the
  compile errors: undeclared `r`/`slot_fit`-era identifiers - the documented I2 mechanism), so the regression
  is blocked there too.
- **Mutation D (the early site's BWAIT guard deleted):** exactly ONE test fails and its message names the
  early site - N3's decoupling claim verified: an edit at one hold site no longer breaks the other's check.
- The anchors the extraction relies on are unique in the file (I counted: `auto slot_grow_or_end = [&]` 1,
  `auto copy_to_slot = [&]` 1, the CTX-1 tag 1, `if (q == 2) {` 1, `if (q == 1) break;` 1, the
  foreign-pressure line 1; `if (!sl.bwait_mem) {` occurs twice - the two hold sites - which is exactly why
  N3's forward-anchored tail slice is the sound one).

## The plan's run list, reproduced one at a time (CPU only, logs under `scratch/rev3/`)

- `tools/test_delete_engine_refusals.py`: **12/12 OK rc 0** in both forms (standalone `pin_standalone.txt`,
  module `pin_module.txt`).
- `tools/check_env_ban.py`: **rc 0**, "env ban: 3116 reads, all in the allowlist (2263 pairs)"
  (`env_ban.txt`) - identical to the report's, the fix report's, both prior reviews' and int-p3d's figures;
  `config/env_reads_allow.txt` is untouched in the diff, correctly: the deleted stderr only *named* the env
  vars in message text, no env read of a deleted name was removed, so the plan's allowlist clause is vacuous
  here.
- `tools/lint/stdout_lint.py`: **rc 1, 9 failures** (`stdout_lint_rc.txt`) - all pre-existing: the eight
  sibling P3 test files show no diff in the range, and generate.cpp's pair (4337/4339, the `--plan-json`
  `fputs` dump) is byte-identical in base and HEAD (I diffed both via `git show`) while this job's only hunk
  is 19535-19545. No allowlist entry was added - correctly, that would be "new".

## Findings

### FIX-FIRST (the verdict's basis)

- **F1 - the plan's deletion list is largely deferred; item 1's grep post-condition is not met; and the
  coder's plan edit does not resolve it.** The binding plan - the text PLAN-p3-delete-engine-refusals.md had
  before the job and carries now in the worktree (modified-uncommitted, reverted after the coder's last
  commit) - names six deletions; one is done, five are deferred, and item 1's grep is unmet. I re-verified
  each blocking claim against the tree rather than the reports' word:
  - `SAGUARO_ELASTIC_SLOTS_MIB` - reads remain at generate.cpp:7847 and :17983, both
    `min(elastic_slots_env(..., 1024) << 20, reserved)`, the slot table's sizing. **Verified:** no
    plan-supplied figure for the slot budget exists anywhere in the tree - tree-wide, the name appears only at
    those two reads, the refusal text (:19407), a classifier (:30213), a comment (:302), `saguaro.py`'s
    server-side reads and its `QFN_SLOT_BUDGET_MIB = 1024` mirror (saguaro.py:12249 - a copy of the engine's
    own default, not a plan figure), the allowlist (config/env_reads_allow.txt:908) and docs. Deleting the
    reads sizes the slots by nothing.
  - `give_floor` - def remains at generate.cpp:17856, with the complete use list reproducing exactly against
    a grep (18015, 18081-18082, 18170, 18300, 18309, 18583-18584, 19047/19050, 19205-19206, 19415).
    **Verified:** it sizes the staging ring - the ring's own header says the caller sizes it
    (engines/qfn/src/program/evict_experts.hpp:12-13 "the expert VRAM floor at the staging ring ... which the
    caller sizes and passes in (`staging_slots`) - never a compiled constant"; :96 "slots [0, staging) are the
    staging ring (never given)"; the `staging_` member :138), and the engine's own comment at
    generate.cpp:18136 says "until p3-grow-path's Broker lands it is the routine floor". Deleting it now
    leaves the ring unsized.
  - `give_tail` - def remains at generate.cpp:19262; **verified** used only at :19408, inside
    `slot_admit_fit`'s refusal, so it is blocked together with it.
  - `slot_admit_fit`'s refusal strings - remain at generate.cpp:19403-19408, feeding the classifiers at
    :22618 and :30195-30215. **Verified** that serve/test_batch_admit_fallback.py extracts the classifier code
    from generate.cpp and asserts BADM markers over exactly those three strings - and the blocking argument is
    stronger than any record states (I2 below).
  - the `ram`/`vram` finish words outside the slice - remain at generate.cpp:19796 (YaRN move), :20471
    (`end_slots_vram`), :29474 (finish classifier). Inside the deleted slice there were none, and the pin
    holds that. These are grow-path's carried M2.
  - **Item 1's post-condition is not met: 24 hits of "no RAM is left" / "no VRAM is left" remain in 4 files**
    (I re-counted: generate.cpp 21, verify.cpp:892, device_error.hpp:7, vram_park_pick.hpp:2 - base carried 26
    in generate.cpp+these files, the deletion removed exactly the tail's two). Every hit is in the report's
    disclosed set, and every one is on a path whose replacement is not in base.
  - **The dependency claims verify.** `git merge-base --is-ancestor`: step 1's `e08d7e9453` and its nit
    `0f8b6d75a0` ARE ancestors of base; the Broker's `4b736da5f0` and the grow-path tip `f92329d0b3` are NOT.
    ref/P3-BREAKDOWN.md:108 lists p3-grow-path, p3-pause-engine, p3-vision-loan-engine and
    p3-foreign-pressure as this job's deps, :109 puts the solo ERR paths under p3-delete-solo-session,
    :115/:129 put the QE side under p3-delete-qe-refusals on the chain `p3-grow-path --> p3-pause-engine
    --> p3-delete-engine-refusals --> p3-delete-qe-refusals`. The re-filing targets are real rows in the tree.
  - **The coder's plan edit is not a resolution of this finding.** Commit `0d54e4c7e2` rewrote
    PLAN-p3-delete-engine-refusals.md to re-classify the deferrals as "re-filed" and mark item 2 done, and the
    committed text calls it "the manager's decision on REVIEW-RESULT.md's F1, rounds 1-2, landed here". But
    round 2 made the re-scope *available to the manager*, not to the coder: "This is the manager's call, and
    it is a re-scope call, not a code call"; "the decision the manager owes is a scope decision ... and it is
    the only thing standing between this branch and a merge". The FIX-REPORT is candid that "running unattended
    with the brief's no-questions rule, the decision is taken here and landed" - an author editing the
    acceptance criteria of their own work is not conformance, it is the failure mode the brief's binding rule
    exists for ("after a reviewer passed a fix that skipped its plan's required items"). And the worktree now
    carries the ORIGINAL plan text, modified-uncommitted, timestamped after the coder's last commit: on disk,
    the re-scope is not accepted. The plan of record (HEAD) and the plan of record (worktree) disagree, and
    the brief binds to deferred required items "whatever the reason given" - a self-authored re-scope is one
    of those reasons.
  - **The plan's own governing constraint still cuts against the coder, not for them:** "Delete only what the
    P3 paths have replaced; nothing new." Landing the remaining deletions here would delete what no landed P3
    path has replaced, leave the staging ring unsized, size the slot table by nothing and silently disable the
    admission classifier. The two readings are mutually exclusive, so - exactly as round 2 said - **this is
    the manager's scope decision, not a code decision, and a fourth coder round cannot resolve it.** What the
    manager owes, and all that stands between this branch and a merge:
    - **Accept the re-scope** - as the manager's own decision, landing as a plan update in the plan's own
      name, with the worktree/HEAD divergence reconciled (the plan file is currently modified-uncommitted in
      the worktree; it must not stay in two states). The re-scope's content is verified coherent: the
      re-file targets are real P3-BREAKDOWN rows and the blocking claims all hold (above).
    - **Or require the deletions here** - accepting a staging ring with no size, a slot table sized by
      nothing, and an admission classifier that silently stops firing (the pins below would keep passing on
      their literals), in violation of the plan's own "nothing new" constraint.
    - **Or re-sequence** - land grow-path step 2 (branch `saguaro/q1-p3-grow-path`, tip `f92329d0b3`) first,
      per P3-BREAKDOWN.md:108's deps column, and do the remainder deletions with its Broker.
    Whatever is chosen, the plan file and git must tell one story afterwards.

### Nits

- **N4 (carried from round 2, unchanged, disclosed) - the fixture harness builds as C++17**
  (tools/engine_lines.py:59, `-std=c++17`). The extracted tail is C++17-clean today, so this is latent: a
  future C++20-only edit inside the tail would fail with a compile error inside a generated fixture rather
  than a note about the standard. The coder correctly declined to change it (shared harness, also used by
  serve/test_batch_admit_fallback.py; changing it under a deletion job would be "new"). For the harness
  owner. Low.

### Info

- **I1 - the blocking argument is stronger than any record states.** Besides serve/test_batch_admit_fallback.py
  's EngineSpeaksIt (:401-417 extraction, :433-437 assertions), the admission refusal strings and classifier
  are also pinned by serve/test_paul_kv_giveway.py:279 (the classifier expression itself),
  tools/release_gate.py:1083/:1117 (the release gate's regex over the refusal text),
  tools/test_release_gate.py:1291/:1305 (its literals) and serve/test_batch_admit_fallback.py:466/:473 (the
  server-side budget message). Deleting `slot_admit_fit`'s strings without step 2's wait would leave those
  pins passing on their literals while the real classifier went dead - the manager should weigh this when
  choosing between the options in F1.
- **I2 - the round-2 records' mechanism descriptions hold; one prose detail is off.** The fixture's
  build-failure mechanism under mutation C is confirmed (above); the FIX-REPORT (:70-71) describes it as
  failing "on `ram_short`/`q`" - the extracted slice's first errors are actually `r`/`slot_fit`-era undeclared
  identifiers (`ram_short = true;` sits before the slice's start line). Same mechanism, same outcome; recorded
  for accuracy, no action.
- **I3 - the report's figures reproduce exactly on my re-run**, one at a time, CPU only (previous section),
  and every line-number and spec citation I checked is accurate: base 19538-19544 (the deleted tail),
  7847/17983 (the budget reads), 17856 (give_floor), 19262 (give_tail), 19402-19408 (slot_admit_fit's
  refusal), 22618-22620 / 30195-30217 (the classifiers, base numbering), 19796-19798/20471-20473/29474-29476
  (the finish words), 9693 (the expert-cache stderr), 26500/26504 and the rest of the 26145-29650 solo ERR
  paths, 8255 (the history comment). Spec: CTX-1 ref/SPEC-saguaro.md:35, MEM-8 :56, VER-3 :290, ERR-8 :179,
  the §7 Removed list :186-187, ARCH 5.4 ref/ARCH-saguaro.md:582 - all present, all DECIDED. (The plan cites
  them under `plans/arch-next/`; in this worktree they live at `ref/` - the same files.)
- **I4 - the plan's run clause was honoured on both sides.** The coder ran exactly the three named checks
  (plus the house `-fsyntax-only`, which is not a test module); I ran the same three, one at a time, plus my
  own read-only probes under `scratch/rev3/`. No GPU, no engine build, no engine binary, no ctest, no
  serve/tools suite, no `nvidia-smi` on either side. `serve/test_batch_admit_fallback.py` was correctly NOT
  run (not plan-named) - and correctly so, since its pins cover the untouched admission path.
- **I5 - the worktree state is part of this review's subject.** PLAN-p3-delete-engine-refusals.md is the only
  file modified-uncommitted in the worktree (reverted to the original text; mtime after the last commit). I
  left it untouched - it is not mine to commit or revert, and it is evidence for F1: whoever reverted it did
  so after the coder's session ended, and its effect is that the binding plan on disk is the original.

## Plan conformance

Every requirement the binding PLAN states, each marked done (commit) or missing/deferred. **The plan graded
here is the original text** - the plan PLAN-p3-delete-engine-refusals.md carried before the job and carries
now in the worktree (see I5); the coder's committed re-scope (`0d54e4c7e2`) is part of the diff under review
and is treated as finding F1's new element, not as a binding PLAN-UPDATE, because it was authored by the
coder under review, it attributes itself to a decision no one above them made, and the worktree reverts it.
The plan names no PLAN-UPDATE and no RCA; its binding refs are ref/SPEC-saguaro.md (CTX-1, MEM-8, §7
"Removed", VER-3), ref/ARCH-saguaro.md 5.4, ref/PLAN-migration.md P3 item 13 (:203-205 - the parent item,
broader than this job: it also names the solo session, `solo_vram_fit` and QE's refusals, which
ref/P3-BREAKDOWN.md:108-109/:115 splits into sibling jobs) and ref/P3-BREAKDOWN.md - all present in this
worktree and checked (I3).

| # | Plan requirement | Status |
|---|------------------|--------|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (plan ~G:7259/~17208; base reads generate.cpp:7847, :17983) | deferred - not deleted; the slot table's sizing has no other source in base and no plan figure exists in the tree (F1, I1) |
| 2 | Delete `give_floor` (plan ~G:17080 + uses; base def generate.cpp:17856) | deferred - it sizes the staging ring (evict_experts.hpp:12-13/:96/:138; generate.cpp:18136's own comment); waits on grow-path step 2's Broker, not an ancestor of base (F1) |
| 3 | Delete `give_tail` (plan ~G:18446; base def generate.cpp:19262) | deferred - used only at :19408, inside slot_admit_fit's refusal, which is itself deferred (F1) |
| 4 | Delete `slot_admit_fit`'s refusal strings (plan ~G:18536-18546; base generate.cpp:19402-19408) | deferred - the strings drive the classifiers :22618/:30195-30215 whose solo-fallback markers five test files pin (serve/test_batch_admit_fallback.py, serve/test_paul_kv_giveway.py:279, tools/release_gate.py:1117, tools/test_release_gate.py:1291/:1305); waits on step 2's Broker admission wait (F1, I1) |
| 5 | Delete `slot_grow_or_end`'s refusal strings (plan ~G:18607-18624; base generate.cpp:19538-19544) | done - `1d7ea3545c`; replaced by the CTX-1 comment + neutral hold line (generate.cpp:19538-19542), step 1's BWAIT + `return 2` byte-identical |
| 6 | Delete the `ram`/`vram` finish words of a slot | deferred outside the slice - generate.cpp:19796/:20471/:29474 remain (grow-path's carried M2); inside the deleted slice there were none and the pin holds that (F1) |
| 7 | Item 1: post-grep - no "no RAM/VRAM is left" left in engines/qfn (history comments dropped too); no env read of a deleted name; update config/env_reads_allow.txt | missing on the grep - 24 hits remain in 4 files, every one verified in the report's disclosed set with its owning job (ref/P3-BREAKDOWN.md:108-109/:115/:129); the env-read and allowlist clauses are vacuously satisfied (no env read of a deleted name was removed; check_env_ban identical at 3116/2263, allowlist untouched) |
| 8 | Item 2: a pin test (engine-lines host test or source-independent check) that the engine emits no memory refusal on the replaced path; tag it CTX-1 | done - `1d7ea3545c` + `6d05ac8077` (N1) + `3438fb27c8` (N2) + `77571511df` (N3): tools/test_delete_engine_refusals.py, 12 checks in both plan forms, CTX-1 in the docstring and pinned in the C++ comment; 12/12 rc 0 both run forms; base blocks both forms; mutations A-D caught with site-named messages (my probe, § "the pin really exercises the change") |
| 9 | Run ONLY: that test + check_env_ban + the stdout lint | done - all three re-run here one at a time, CPU only, figures matching the report and both fix reports exactly; no other test module run by the coder or by me |
| 10 | REPORT with the deleted list (file:line on base) and "Rules checked" | done - `64bc9c1e3d`, citations verified exact (I3); the reviews' findings answered in FIX-REPORT.md (`d4b4ad5107`, `f626a2d1f6`) |

Verdict consequence per the brief: rows 1, 2, 3, 4 and 6 are deferred and row 7 is missing, so the verdict is
FIX-FIRST and this goes to the manager - with F1's new element: the coder's unilateral plan edit (`0d54e4c7e2`)
cannot close the finding, and the worktree's reverted plan (uncommitted) shows the re-scope is not accepted on
disk. The manager's decision is a scope decision, not a code decision, and the three coherent options are in
F1. Nothing in the code or the pin needs another coder round; what needs doing is the manager's call plus
making the plan's records agree.

Rules checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35, :56, :290 - all verified present and DECIDED),
plus the ERR set's §7 Removed list (ref/SPEC-saguaro.md:179, :186-187) and ARCH 5.4 (ref/ARCH-saguaro.md:582),
as cited by the report and the fix reports and verified here.

## GPU work owed (the manager's; nothing GPU was run in this review)

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and
  retrying at the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr. No GPU work
  was added by the fix pass (no engine code changed since round 2's verification; the pin's N3 change and the
  plan edit are host-side).
- **The blocked remainder when grow-path step 2 lands** (the Broker, branch `saguaro/q1-p3-grow-path`, tip
  `f92329d0b3`, not an ancestor of base) - or whenever the manager's scope decision (F1) lands it: rows 1-4
  and 6 above, then row 7's grep post-condition closes together with p3-delete-solo-session (the solo ERR
  paths, the history comment generate.cpp:8255, device_error.hpp:7, vram_park_pick.hpp:2) and
  p3-delete-qe-refusals (generate.cpp:9693, verify.cpp:892), with the `config/env_reads_allow.txt` update
  when the budget reads go.
- **The engine build / link** is still unproven for this slice on any backend: the CPU tree cannot link the
  engine (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` (round 2's I4: rc 0, zero
  diagnostics, reproduced independently) and the fixture's host-compiler build. The manager's toolkit build is
  the first real check.
- grow-path's own owed list (its round-4 review) stands independent of this job.

## Process

Read-only review: no code edited, no engine build, no GPU, no engine binary, no `nvidia-smi`; the plan-named
tests re-run one at a time, CPU only, logs under `scratch/rev3/` (`pin_standalone.txt`, `pin_module.txt`,
`env_ban.txt`, `stdout_lint.txt`, `stdout_lint_rc.txt`, `mutation_probe.py`, `mutation_probe.txt`,
`probe_last.txt`, `mut_generate.cpp`); relative paths only, worktree-contained; no `cd`, no `cd ..`, no
`git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked. REVIEW-RESULT.md is the only file
written and committed (named-path add, never `git add -A`); the worktree's uncommitted plan change is left
untouched (I5); no Co-Authored-By / Claude-Session / Assisted-by lines. `tools/review_lint.py` run on this
file: OK.