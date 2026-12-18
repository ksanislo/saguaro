VERDICT: FIX-FIRST

# REVIEW-RESULT - p3-delete-engine-refusals (1.4 P3 item 13: delete the engine's memory refusals, fixed floors and budgets)

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (2 commits: `1d7ea3545c` the deletion
+ pin test, `64bc9c1e3d` the report) against PLAN-p3-delete-engine-refusals.md and
REPORT-p3-delete-engine-refusals.md. Diff: 3 files, +297/-7 - `engines/qfn/src/program/generate.cpp` (one hunk,
base 19535-19545), `tools/test_delete_engine_refusals.py` (new), `REPORT-p3-delete-engine-refusals.md`.

The verdict is FIX-FIRST on the brief's plan-conformance rule alone: the plan's deletion list is largely
**deferred** by the coder (five of its six named symbols, and item 1's grep post-condition), and the brief is
binding - "any required item missing or 'deferred' by the coder is FIX-FIRST, never MERGE / MERGE-WITH-NITS,
whatever the reason given". The coder's technical reasons are accurate - I verified each one (F1 below) - but
that makes this a manager re-scope decision, not a review pass. The slice that WAS deleted is correct, well
pinned and well reported.

## What the change does (verified)

`slot_grow_or_end`'s table-exhausted tail loses the `ram`/`vram` classification (the two
`qsa_host_pin_failed()`/`qsa_dev_pin_failed()` bools, base 19538/19540) and its three-way refusal stderr (base
19541-19544: "no RAM is left to pin its context ... (SAGUARO_KV_HOST_ELASTIC)" / "no VRAM is left for its
context ... (SAGUARO_KV_VRAM_ELASTIC)" / "the slot budget has no room to grow (SAGUARO_ELASTIC_SLOTS_MIB)"),
replaced by a CTX-1 comment and a neutral hold line
`"saguaro batch: elastic slot %d waits at %lld tokens"` (generate.cpp:19538-19542). Step 1's wait is untouched:
the `BWAIT %d memory` protocol line (generate.cpp:19534-19537), `return 2` (generate.cpp:19543) and the caller's
retry at the next settle. I verified base 19538-19544 against `git show 16db01c3af:` - the deleted text and the
report's file:line citations match exactly.

Correctness checks, all clean:

- The deleted `qsa_host_pin_failed()` / `qsa_dev_pin_failed()` are pure atomic loads (engines/qfn/src/core/layer.cpp:2501,
  :3031-3033; declared include/strata/core/layer.hpp:454, :507) - dropping the calls has no other effect, as the
  report claims. The function's other `qsa_host_pin_failed()` use (the ram_reclaim loop condition,
  generate.cpp:19492) is untouched.
- No lock, thread or stdout-interleaving change: the diff swaps one `fprintf(stderr, ...)` for another on the
  same stream; no nested acquire, no new writer, protocol lines (`protocol_printf`) untouched.
- Generated-file rule trivially satisfied: `serve/qfn_engine.py` and everything under `serve/` are untouched
  (the diff is the 3 files above; `git diff --stat` over `serve/` is empty).
- No paths outside the repo, no secrets: the new test reads only `engines/qfn/src/program/generate.cpp` under
  `ROOT = Path(__file__).resolve().parents[1]` (tools/test_delete_engine_refusals.py:22-26).
- No commit trailers: `git log 16db01c3af..HEAD` carries no Co-Authored-By / Claude-Session / Assisted-by lines;
  two clean commits, named-path adds.

## Findings

### FIX-FIRST (the verdict's basis)

- **F1 - the plan's deletion list is largely deferred; item 1's post-condition is not met.** The plan names six
  deletions; one (slot_grow_or_end's refusal strings) is done, five are deferred by the coder:
  - `SAGUARO_ELASTIC_SLOTS_MIB` - reads remain at generate.cpp:7847 and :17983 (both
    `min(env << 20, reserved)`, the slot table's sizing).
  - `give_floor` - def remains at generate.cpp:17856, with uses at 18015, 18081-18082, 18170, 18300, 18309,
    18583 (the report's list; I found further uses it omits at 19047/19050, 19205-19206, 19415 - which only
    strengthens the report's blocking argument).
  - `give_tail` - def remains at generate.cpp:19262, used at 19408 inside slot_admit_fit's refusal.
  - `slot_admit_fit`'s refusal strings - remain at generate.cpp:19402-19408, feeding the admission classifiers
    at 22620 and 30197-30217.
  - the `ram`/`vram` finish words outside the deleted slice - remain at generate.cpp:19798 (YaRN move),
    :20473 (`end_slots_vram`), :29476 (finish classifier). Inside the deleted slice there were none (step 1
    removed them; the pin holds that).
  - Item 1's post-condition ("no 'no VRAM is left' / 'no RAM is left' text remains in engines/qfn, history
    comments included") is not met: I count 24 hits in 4 files (generate.cpp 21, verify.cpp:892,
    device_error.hpp:7, vram_park_pick.hpp:2) - exactly the report's disclosed set, every hit on a path whose
    replacement is not in base.

  The coder's scoping is technically sound and I verified each blocking claim, not just the report's word for
  it: (a) step 1 (`e08d7e9453`, nit `0f8b6d75a0`) are ancestors of base (`git merge-base --is-ancestor` - both
  yes), the grow-path Broker (`4b736da5f0`) and branch tip (`f92329d0b3`) are NOT ancestors of HEAD; (b) the
  staging ring's size comes from `give_floor` (evict_experts.hpp:96 "slots [0, staging) are the staging ring
  (never given)", :138; generate.cpp:18136's own comment "until p3-grow-path's Broker lands it is the routine
  floor") - deleting it now leaves the ring unsized; (c) no plan-supplied slot-budget figure exists anywhere in
  the tree, so deleting the `SAGUARO_ELASTIC_SLOTS_MIB` reads sizes the slots by nothing; (d) deleting
  slot_admit_fit's strings without the Broker's admission wait would break `serve/test_batch_admit_fallback.py`,
  which pins the classifiers over those exact strings (serve/test_batch_admit_fallback.py:401-417 - verified);
  (e) the remaining hits belong to p3-delete-solo-session / p3-delete-qe-refusals per ref/P3-BREAKDOWN.md:108-109,
  :129-130 (the chain and the deps check out). But the brief's rule does not bend for a good reason: this is
  FIX-FIRST and goes to the manager, who must either re-scope the plan to the replaced slice (re-filing the rest
  under grow-path step 2 and the sibling deletion jobs, as the report proposes) or require the remaining
  deletions to land here. No test was changed from "answered" to "refused/fails" and no assertion was weakened
  anywhere in the diff (the only test change is the new pin, which strengthens CTX-1).

### Nits

- **N1 - the pin's "wait present" checks are not tail-specific** (tools/test_delete_engine_refusals.py:46-50).
  `protocol_printf("BWAIT %d memory\n", b)` and `return 2;` each occur earlier in the extracted region too (the
  q==2 early return at generate.cpp:19498-19504; the busy-card returns at :19515, :19526), so both assertions
  would pass even if the tail's own BWAIT line or `return 2` were deleted while the neutral hold line stayed.
  The substance is still covered - the unique hold line (:53) pins the tail's presence and the absence checks
  (:59-73) pin the refusals' removal - but the two assertions could be tightened (e.g. extract between the
  hold-line anchor and `copy_to_slot`, or count occurrences). Review-verified mutation: on base, all four
  absence checks fail (the region still carries every refusal string), so the test really exercises the change.
- **N2 - the pin's form departs from the plan's wording** (plan item 2: "an engine-lines host test
  (tools/engine_lines.py) or a source-independent check"). The pin is a source-text extraction via
  `engine_lines.between` - neither a host-compiled fixture nor source-independent. The report justifies it (the
  behaviour needs the engine RUNNING; no CPU engine build exists - engines cannot link without ggml/llama.cpp)
  and the docstring discloses it (tools/test_delete_engine_refusals.py:9-11). The manager should accept the
  source pin or ask for a host fixture; it does not change the verdict, which F1 already fixes.

### Info

- **I1** - the report's `give_floor` use list omits generate.cpp:19047/19050, :19205-19206, :19415 (verified
  present). Cosmetic; the omission strengthens, never weakens, the blocking argument.
- **I2** - the report's verification figures reproduce exactly on my re-run, one at a time, CPU only:
  `tools/test_delete_engine_refusals.py` 10/10 OK rc 0 (standalone; I ran the standalone form only);
  `tools/check_env_ban.py` rc 0 "3116 reads, all in the allowlist (2263 pairs)" - identical to the report and
  to int-p3d, and `config/env_reads_allow.txt` is untouched in the diff (correctly: the deleted stderr only
  NAMES the env vars in message text; no env read of a deleted name was removed, so the plan's allowlist
  clause is vacuous here - I confirmed the reads at generate.cpp:7847/:17983 and the reclaim-mode reads remain);
  `tools/lint/stdout_lint.py` rc 1 with the same 9 failures, all pre-existing on base: the generate.cpp pair
  (4337/4339, the `--plan-json` fputs dump) is untouched by this diff (its only hunk is 19535-19545) and the
  eight test files show no diff against base. Logs under scratch/p3er-review/.
- **I3** - the report's line-number citations are accurate throughout: base 19538-19544 (the deleted tail),
  7847/17983 (the budget reads), 17856 (give_floor def), 19262 (give_tail def), 19402-19408 (slot_admit_fit's
  refusal), 22620 / 30197-30217 (the classifiers), 19798/20473/29476 (the finish words), 9693 (expert-cache
  stderr), 26145-29650 (the solo/restore/parked ERR paths), 8255 (history comment) - all verified against
  `git show 16db01c3af:`. The spec citations check out too: CTX-1 ref/SPEC-saguaro.md:35, MEM-8 :56, VER-3
  :290, ERR-8 :179 and the §7 Removed list :186-187, ARCH 5.4 ref/ARCH-saguaro.md:582.
- **I4** - no existing test pinned the deleted tail's stderr shape (grepped the tree: the only hits for
  "waits at %lld tokens" and the three refusal strings outside generate.cpp are the new pin's own assertions
  and docstring), so the deletion breaks no pin; `serve/test_batch_admit_fallback.py`'s pins cover the
  untouched admission path and remain green by non-change.

## Plan conformance

Every numbered item the PLAN requires (the deletion-list paragraph, items 1-2, the run clause, the report), each
marked done (commit) or missing/deferred. Binding refs named by the plan: ref/SPEC-saguaro.md (CTX-1, MEM-8,
§7 Removed, VER-3), ref/ARCH-saguaro.md 5.4, ref/PLAN-migration.md P3 item 13, ref/P3-BREAKDOWN.md. No
PLAN-UPDATE / RCA file is named by this plan.

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (plan ~G:7259/~17208; base reads generate.cpp:7847, :17983) | deferred - not deleted; the slot table's sizing has no other source in base (F1) |
| 2 | Delete `give_floor` (plan ~G:17080 + uses; base def generate.cpp:17856) | deferred - it sizes the staging ring (evict_experts.hpp:96/:138); waits on grow-path step 2's Broker, not in base (F1) |
| 3 | Delete `give_tail` (plan ~G:18446; base def generate.cpp:19262) | deferred - used only inside slot_admit_fit's refusal, which is itself deferred (F1) |
| 4 | Delete `slot_admit_fit`'s refusal strings (plan ~G:18536-18546; base generate.cpp:19402-19408) | deferred - the strings feed the classifiers 22620/30197-30217 pinned by serve/test_batch_admit_fallback.py:401-417; waits on step 2's Broker admission wait (F1) |
| 5 | Delete `slot_grow_or_end`'s refusal strings (plan ~G:18607-18624; base generate.cpp:19538-19544) | done - `1d7ea3545c`; replaced by the CTX-1 comment + neutral hold line, step 1's BWAIT + return 2 untouched |
| 6 | Delete the `ram`/`vram` finish words of a slot | deferred outside the slice - generate.cpp:19798/:20473/:29476 remain (grow-path's carried M2); inside the deleted slice there were none and the pin holds that (F1) |
| 7 | Item 1: post-grep - no "no RAM/VRAM is left" left in engines/qfn (history comments dropped); no env read of a deleted name; update config/env_reads_allow.txt | missing - 24 hits remain in 4 files, every one disclosed in the report with its owning job (verified hit-by-hit); the allowlist clause is vacuously satisfied (no env read of a deleted name was removed; check_env_ban identical at 3116/2263, allowlist untouched) |
| 8 | Item 2: a pin test (engine-lines host test or source-independent check) that the engine emits no memory refusal on the replaced path; tag CTX-1 | done - `1d7ea3545c` adds tools/test_delete_engine_refusals.py, 10 checks, CTX-1 in the docstring and pinned in the C++ comment; fails on base (verified), green on HEAD; form departs from the plan's wording, disclosed (N2) |
| 9 | Run ONLY: that test + check_env_ban + the stdout lint | done - all three re-run here one at a time, CPU only, figures matching the report exactly (I2); no other test module run by the coder or by me |
| 10 | REPORT with the deleted list (file:line on base) and "Rules checked" | done - `64bc9c1e3d`; citations verified accurate (I3) |

Verdict consequence per the brief: rows 1, 2, 3, 4, 6 deferred and row 7 missing -> FIX-FIRST, to the manager.
The manager's call is a re-scope (accept the replaced slice; re-file the remainder under grow-path step 2 and
p3-delete-solo-session / p3-delete-qe-refusals, as the report proposes) or a demand that the remaining
deletions land here - the second would break serve/test_batch_admit_fallback.py's pins and leave the staging
ring unsized, so the re-scope is the technically coherent path, but it is the plan that binds, not the report.

Rules checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35, :56, :290 - all verified present and DECIDED), plus
the ERR set's §7 Removed list (ref/SPEC-saguaro.md:179, :186-187) and ARCH 5.4 (ref/ARCH-saguaro.md:582) as
cited by the report and verified.

## GPU work owed (the manager's; nothing GPU was run in this review)

- The report's own list stands: CB2 (card batch 2 on int-p3d, per the plan's line 4) for the replaced slice's
  runtime behaviour - a table-exhausted slot holding with `BWAIT <slot> memory`, retrying at the next settle,
  never ending `ram`/`vram`, and the new hold line's shape on stderr.
- The blocked remainder when grow-path step 2 lands (the Broker): the F1 items above, then item 1's grep
  post-condition closes together with p3-delete-solo-session and p3-delete-qe-refusals, with the
  config/env_reads_allow.txt update when the budget reads go.

## Process

Read-only review: no code edited, no engine build, no GPU, no nvidia-smi; the plan-named tests re-run one at a
time, CPU only (logs under scratch/p3er-review/: base_generate.cpp, stdout_lint_review.txt); relative paths
only, worktree-contained; no cd .., no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked.
REVIEW-RESULT.md is the only file written and committed (named-path add); no Co-Authored-By / Claude-Session /
Assisted-by lines. tools/review_lint.py run on this file: OK.