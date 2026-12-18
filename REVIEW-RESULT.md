VERDICT: FIX-FIRST

# REVIEW-RESULT - p3-delete-engine-refusals (round 2: the fix pass over `16db01c3af..HEAD`)

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` against
PLAN-p3-delete-engine-refusals.md, REPORT-p3-delete-engine-refusals.md and FIX-REPORT.md. Five commits over the
base, 5 files, +699/-214: `engines/qfn/src/program/generate.cpp` (one hunk, 19535-19545),
`tools/test_delete_engine_refusals.py` (new, then tightened twice), `REPORT-p3-delete-engine-refusals.md`,
`FIX-REPORT.md`, `REVIEW-RESULT.md`.

**The verdict is FIX-FIRST on the brief's plan-conformance rule, and the ground is unchanged from round 1.**
Round 1 (`b394d0cb3c`) was FIX-FIRST on F1: the plan's deletion list is largely deferred by the coder and item
1's grep post-condition is not met. The fix pass answered F1 **by decision, not by landing** (FIX-REPORT.md's
"RE-SCOPE"), fixed N1 and N2, and changed no engine code. I re-verified every load-bearing claim of both the
report and the fix report first-hand (F1 below) - they are accurate - but the brief is binding: "Any required
item missing or 'deferred' by the coder is FIX-FIRST, never MERGE / MERGE-WITH-NITS, **whatever the reason
given**". Rows 1/2/3/4/6 of the conformance table are deferred and row 7 is missing, so this cannot pass here.
What this review adds is the manager's decision, made cheap: the re-scope is verified coherent, and the
alternative (demanding the deletions now) is verified incoherent. Nothing in the diff needs another coder round.

## What the change does (verified against the tree, not the reports)

`slot_grow_or_end`'s table-exhausted tail loses the `ram`/`vram` classification (base 19538/19540 - the two
`qsa_host_pin_failed()` / `qsa_dev_pin_failed()` bools) and its three-way refusal stderr (base 19541-19544:
"no RAM is left to pin its context ... (SAGUARO_KV_HOST_ELASTIC)" / "no VRAM is left for its context ...
(SAGUARO_KV_VRAM_ELASTIC)" / "the slot budget has no room to grow (SAGUARO_ELASTIC_SLOTS_MIB)"), replaced by a
CTX-1 comment and a neutral hold line. I pulled base 19534-19546 out of `git show 16db01c3af:` - the deleted
text and every file:line the report cites match exactly, 7 lines out (base 19538-19544). Current tree:
the BWAIT guard generate.cpp:19534-19537, the comment :19538-19541, the hold line :19542, `return 2` :19543.

Correctness, all clean:

- **The deleted calls have no other effect.** `qsa_dev_pin_failed()` is `return g_dev_failed.load();`
  (engines/qfn/src/core/layer.cpp:2501) and `qsa_host_pin_failed()` is `return g_host_failed.load();`
  (layer.cpp:3031-3033) - pure atomic loads, declared include/strata/core/layer.hpp:454, :507. Both were used
  only to pick the refusal's wording. The function's other `qsa_host_pin_failed()` use (the `ram_reclaim` loop
  condition, generate.cpp:19492) is untouched, and both symbols still have live callers elsewhere
  (generate.cpp:8551, :19340, :19402-19404, :26499, :28012, :29471), so nothing is now dead.
- **Step 1's wait is untouched.** The `BWAIT %d memory` protocol line (generate.cpp:19535), `sl.bwait_mem`
  gating (:19534-19537) and `return 2` (:19543) are byte-identical to base; the caller's retry at the next
  settle is unchanged. The only behavioural delta is the text of one `fprintf(stderr, ...)`.
- **No lock, thread or stdout-interleaving change.** No mutex, no `lock_guard`, no atomic added or removed
  beyond two pure loads; the swapped line goes to **stderr**, the protocol writer (`protocol_printf`) is not
  touched, and no new writer appears on stdout.
- **The happy path and every other path are byte-identical.** A slot that grows returns 0 at generate.cpp:19509-19512
  with its unchanged "grows at %lld cells" line; the `q == 2` early return (:19498-19504), the busy-card
  returns (:19515, the busy card's take) and the foreign-pressure wait (:19525-19526) are 0-line diffs. There is no feature flag
  in this job, so "feature OFF" here means "the slot did not run out of table" - and that path is unchanged.
- **Nothing consumes the deleted stderr text.** Grepped the tree for the hold line's shape and for the three
  refusal strings outside generate.cpp: the only hits are the new pin's own assertions and docstring. The
  engine's stderr is copied line-for-line into the log (serve/qfn_engine.py:1177-1182) and is not scanned for
  refusal words - the server's refusal vocabulary keys off ERR/BRE protocol lines (serve/qfn_engine.py:371-373),
  which this diff does not touch. `serve/test_vram_refusal.py` and `serve/test_qfn_vram_finish.py` pass literal
  strings to `engine_refusal`, so they are unaffected by the deletion.
- **Generated-file rule trivially satisfied:** `git diff --stat 16db01c3af..HEAD -- serve/ tools/saguaro/` is
  empty - `serve/qfn_engine.py`, `serve/server.py` and the extractor are untouched.
- **No test changed from "answered" to "refused/fails"; no assertion weakened.** The only test change in the
  whole range is the *addition* of `tools/test_delete_engine_refusals.py` (and its two tightenings); no
  existing test file appears in the diff.
- **No paths outside the repo, no secrets.** The new test reads one repo-relative file under
  `ROOT = Path(__file__).resolve().parents[1]` (tools/test_delete_engine_refusals.py:25-29); the fixture's temp
  files go under `ROOT/scratch` via `tools/engine_lines.py:53-56`. No absolute host path, credential or token
  anywhere in the added lines.
- **No attribution trailers:** `git log 16db01c3af..HEAD --format=%(trailers)` carries no Co-Authored-By /
  Claude-Session / Assisted-by line.

## The pin really exercises the change (re-verified independently, not taken on the coder's word)

I wrote two scratch probes (`scratch/rev2/mutation_check.py`, `scratch/rev2/fixture_mutation.py`; tree
untouched) rather than re-reading the coder's `scratch/n1_mutation.py` / `n2_mutation.py`:

- **On base the pin fails.** Re-running the pin's own extraction over `git show 16db01c3af:`: the region still
  carries "no RAM is left", "no VRAM is left", "the slot budget has no room to grow" and
  `SAGUARO_ELASTIC_SLOTS_MIB`, and the CTX-1 tag count is 0 - **5 of the source pin's checks fail on base**, so
  the test is not vacuous. (The two anchors resolve 1/1 on base too, so the extraction is stable across the change.)
- **Three mutations are caught.** (a) base's refusal stderr re-added to the tail -> `region_no_ram` fails;
  (b) the tail's `return 2` deleted, neutral hold line left -> the tail slice's count drops 1 -> 0, caught
  (this is exactly round 1's N1 mutation, which the old region-wide `assertIn` missed); (c) the tail's BWAIT
  guard deleted -> the region's BWAIT count drops 2 -> 1, caught.
- **The host fixture has runtime teeth, not just source teeth.** I compiled and ran the fixture with a refusal
  re-added: the run prints
  `saguaro batch: elastic slot 3 waits at 1234 tokens: no RAM is left to pin its context (SAGUARO_KV_HOST_ELASTIC)`
  and the fixture's absence assertion fails on it. Unmutated, the run prints `BWAIT 3 memory`, the neutral hold
  line and `rc=2 bwait_mem=1`, with no refusal word in either stream.
- **The extraction does not drift.** The fixture locates its statements by `rindex("if (!sl.bwait_mem) {")`
  backwards from the tag and `index("return 2;")` forwards (tools/test_delete_engine_refusals.py:124-127); I
  printed the extracted text and it is exactly the tail's guard-through-`return 2`, and the fixture raises if
  the hold line is missing from what it extracted (:128-129).

## Findings

### FIX-FIRST (the verdict's basis) - unchanged from round 1, now answered by the coder with a re-scope

- **F1 - the plan's deletion list is largely deferred; item 1's post-condition is not met.** The plan names six
  deletions; one is done, five are deferred, and item 1's grep is unmet. I re-verified each blocking claim
  against the tree rather than the report's word:
  - `SAGUARO_ELASTIC_SLOTS_MIB` - reads remain at generate.cpp:7847 and :17983, both
    `min(elastic_slots_env(..., 1024) << 20, reserved)`, the slot table's sizing. **Verified:** no plan-supplied
    figure for the slot budget exists anywhere in the tree - the name appears only at those two reads, the
    refusal text (:19407), a classifier (:30213), a comment (:302) and `config/env_reads_allow.txt:908` (saguaro.py's
    read, not a figure). Deleting the reads sizes the slots by nothing.
  - `give_floor` - def remains at generate.cpp:17856. **Verified:** it sizes the staging ring - the ring's own
    header says the caller sizes it (engines/qfn/src/program/evict_experts.hpp:12-13 "the expert VRAM floor at
    the staging ring ... which the caller sizes and passes in (`staging_slots`) - never a compiled constant";
    :96 "slots [0, staging) are the staging ring (never given)"; :138 `staging_`), and the engine's own comment
    at generate.cpp:18136 says "until p3-grow-path's Broker lands it is the routine floor". Deleting it now
    leaves the ring unsized. The fix report's complete use list (18015, 18081-18082, 18170, 18300, 18309,
    18583-18584, 19047, 19050, 19205-19206, 19415) reproduces exactly against a grep - round 1's I1 omission is
    closed in the record.
  - `give_tail` - def remains at generate.cpp:19262; **verified** used only at :19408, inside slot_admit_fit's
    refusal, so it is blocked together with it.
  - `slot_admit_fit`'s refusal strings - remain at generate.cpp:19402-19408, feeding the classifiers at :22620
    and :30197-30217. **Verified** that `serve/test_batch_admit_fallback.py:401-417` extracts the classifier
    code from generate.cpp and asserts BADM markers over exactly those three strings. One correction to the
    record (I5 below): that fixture's `errs[]` are literals, so deleting the refusal *strings* would not break
    the fixture's build - what would break is the real behaviour (the classifier's `rfind("no RAM is left", 0)`
    would never fire, so the solo fallback marker would silently stop being set). The conclusion - blocked
    together - stands; the stated mechanism was slightly off.
  - the `ram`/`vram` finish words outside the slice - remain at generate.cpp:19798 (YaRN move), :20473
    (`end_slots_vram`), :29476 (finish classifier). Inside the deleted slice there were none, and the pin holds
    that. These are grow-path's carried M2.
  - **Item 1's post-condition is not met: 24 hits of "no RAM is left" / "no VRAM is left" remain in 4 files**
    (I re-counted: generate.cpp 21, verify.cpp:892, device_error.hpp:7, vram_park_pick.hpp:2). Every hit is in
    the report's disclosed set, and every one is on a path whose replacement is not in base.
  - **The dependency claims verify.** `git merge-base --is-ancestor`: step 1's `e08d7e9453` and its nit
    `0f8b6d75a0` ARE ancestors of base; the Broker's `4b736da5f0` and the grow-path tip `f92329d0b3` are NOT.
    ref/P3-BREAKDOWN.md:108 lists p3-grow-path, p3-pause-engine, p3-vision-loan-engine and p3-foreign-pressure
    as this job's deps, :109 puts the solo ERR paths under p3-delete-solo-session, :115/:129 put the QE side
    under p3-delete-qe-refusals on the chain `p3-grow-path --> p3-pause-engine --> p3-delete-engine-refusals
    --> p3-delete-qe-refusals`. The re-filing targets are real rows in the tree, not inventions.
  - **The plan's own governing constraint cuts against the coder, not for them:** "Delete only what the P3
    paths have replaced; nothing new." Landing the remaining deletions here would delete what no landed P3 path
    has replaced, leave the staging ring unsized, size the slots by nothing and silently disable the admission
    classifier. So the two readings of the plan are mutually exclusive, and the plan - not the report - is what
    binds. **This is the manager's call, and it is a re-scope call, not a code call:** either the plan is
    re-scoped to the replaced slice (the coder's and my recommendation - the remainder re-filed under grow-path
    step 2 and the two sibling deletion jobs, where the rows already exist), or the remaining deletions are
    required here and the manager accepts the broken pins and the unsized ring. A third coder round cannot
    resolve it: there is nothing more to delete without a replacement that is not in this tree.

### Nits (new, from the fix pass - none changes the verdict)

- **N3 - the BWAIT count couples the pin to the function's *other* hold site**
  (tools/test_delete_engine_refusals.py:55-58). `assertEqual(self.region.count(BWAIT_LINE), 2)` is what makes
  the check tail-specific, but it also fails on any legitimate future edit that adds or removes a hold site
  elsewhere in `slot_grow_or_end` (the `q == 2` early return at generate.cpp:19498-19504 is the other carrier),
  and the failure message ("2 != 3") does not say which site moved. The intent is documented at :56-57, so this
  is a maintainability nit: a per-site count (tail slice + the early-return slice) would fail with a message
  that names the site. Low.
- **N4 - the fixture builds the engine's C++20 statements as C++17** (`tools/engine_lines.py:59`,
  `-std=c++17`). The extracted tail happens to be C++17-clean today, so this is latent: a future edit using
  C++20-only syntax inside the tail would fail with a compile error inside a generated fixture rather than a
  note about the standard. Not this job's file to change (the harness is shared with
  `serve/test_batch_admit_fallback.py`); worth a line in whoever owns `engine_lines.py`. Low.

### Info

- **I1 - round 1's N1 and N2 are genuinely FIXED, not argued away.** N1: the wait checks are tail-specific now
  (the region-wide BWAIT count of 2 plus the tail slice's `return 2` count of 1), and I reproduced both of its
  mutations catching (§ above). N2: the plan's item 2 now exists in **both** its forms - `GrowTailFixtureTest`
  is a real engine-lines host test (extract -> stub the inputs -> compile `-Wall -Wextra -Werror` -> run ->
  assert the printed lines), in the house pattern of `serve/test_batch_admit_fallback.py`'s `EngineSpeaksIt`,
  and the source pin stays beside it. The plan's "or" is now satisfied by its first form, so round 1's N2
  wording objection is closed.
- **I2 - the fixture's stub surface is exactly the tail's dependencies, which is itself a small proof of the
  deletion.** Re-adding the `qsa_host_pin_failed()` classification alongside the refusal makes the fixture fail
  to *build* (`'strata::core' has not been declared` - I hit this before rewriting the mutation to a literal
  string). `run_fixture` raises on a failed build (tools/engine_lines.py:63-64), so the regression is still
  blocked - just by a compile error in a generated file rather than by an assertion. No action.
- **I3 - the report's verification figures reproduce exactly on my re-run**, one at a time, CPU only:
  `tools/test_delete_engine_refusals.py` **12/12 OK rc 0** in both forms (standalone
  `scratch/rev2/pin_standalone.txt`, module `scratch/rev2/pin_module.txt`); `tools/check_env_ban.py` **rc 0**
  "env ban: 3116 reads, all in the allowlist (2263 pairs)" (`scratch/rev2/env_ban.txt`) - identical to the
  report's, the fix report's and int-p3d's, and `config/env_reads_allow.txt` is untouched in the diff, which is
  correct: the deleted stderr only *named* the env vars in message text, no env read of a deleted name was
  removed, so the plan's allowlist clause is vacuous here (the reads at generate.cpp:7847/:17983 and the
  reclaim-mode reads all remain). `tools/lint/stdout_lint.py` **rc 1, 9 failures** (`scratch/rev2/stdout_lint.txt`)
  - all pre-existing: the eight sibling P3 test files show no diff against base, and generate.cpp's pair
  (4337/4339, the `--plan-json` `fputs` dump) is byte-identical in base and HEAD (I diffed both) while this
  job's only hunk is 19535-19545. No allowlist entry was added, correctly - that would be "new".
- **I4 - I reproduced the house CPU syntax check independently and it is cleaner than the record claims.** The
  coder's logs (`scratch/p3er/syntax_base.txt`, `syntax_after3.txt`) are byte-identical (md5
  `0bbd7095896cb8d416ede216e4679d9e`, 32 lines, all seven the pre-existing `STRATA_VERSION` macro errors at
  2263/3578/4352/10714/13927/16780, none near the edit). I also ran the TU myself with the macro quoted and
  the full include set (`-Iengines/qfn/include -Iengines/qfn/src -Iruntime/mem/include
  -Iruntime/platform/include -Iinclude -Isrc -Isrc/gpu/fake -Isrc/gpu/fake/compat -Ithird_party`,
  `-DSTRATA_VERSION='"0.0.0"'`): **rc 0, zero diagnostics** (`scratch/rev2/syntax_head4.txt`). The edit adds no
  diagnostic of any kind, including under the default warning set.
- **I5 - one mechanism correction for the record** (see F1's slot_admit_fit bullet): the admit-fallback fixture
  would not fail to *build* if the refusal strings went; it would keep passing while the real classifier went
  dead. The blocking argument is stronger than stated, not weaker.
- **I6 - the report's line-number and spec citations are accurate throughout.** Verified against
  `git show 16db01c3af:` and the tree: base 19538-19544 (the deleted tail), 7847/17983 (the budget reads),
  17856 (give_floor), 19262 (give_tail), 19402-19408 (slot_admit_fit's refusal), 22620 / 30197-30217 (the
  classifiers), 19798/20473/29476 (the finish words), 9693 (the expert-cache stderr), 26145-29650 (the
  solo/restore/parked ERR paths), 8255 (the history comment). Spec: CTX-1 ref/SPEC-saguaro.md:35, MEM-8 :56,
  VER-3 :290, ERR-8 :179, the §7 Removed list :186-187, ARCH 5.4 ref/ARCH-saguaro.md:582 - all present, all
  DECIDED. (The plan cites them under `plans/arch-next/`; in this worktree they live at `ref/` - the same files,
  the plan's paths are the migration tree's.)
- **I7 - no registry update is owed for the new test.** The tools suite is discovered
  (`tools/maya_changed.py:54`: `python -m unittest discover -s tools -p "test_*.py"`), so
  `tools/test_delete_engine_refusals.py` is picked up automatically; it skips cleanly where no host C++
  compiler exists (tools/test_delete_engine_refusals.py:132-133) and runs in 0.19 s.
- **I8 - the plan's run clause was honoured on both sides.** The coder ran exactly the three named checks (plus
  the house `-fsyntax-only`, which is not a test module); I ran the same three, one at a time, plus my own
  read-only probes under `scratch/rev2/`. No GPU, no engine build, no ctest, no serve/tools suite, no
  `nvidia-smi` on either side. `serve/test_batch_admit_fallback.py` was correctly NOT run (not plan-named) -
  and correctly so, since its pins cover the untouched admission path.

## Plan conformance

Every requirement the PLAN states, each marked done (commit) or missing/deferred. The plan names no PLAN-UPDATE
and no RCA; its binding refs are ref/SPEC-saguaro.md (CTX-1, MEM-8, §7 "Removed", VER-3), ref/ARCH-saguaro.md
5.4, ref/PLAN-migration.md P3 item 13 and ref/P3-BREAKDOWN.md - all present in this worktree and checked (I6).

| # | Plan requirement | Status |
|---|------------------|--------|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (plan ~G:7259/~17208; base reads generate.cpp:7847, :17983) | deferred - not deleted; the slot table's sizing has no other source in base and no plan figure exists in the tree (F1) |
| 2 | Delete `give_floor` (plan ~G:17080 + uses; base def generate.cpp:17856) | deferred - it sizes the staging ring (evict_experts.hpp:12-13/:96/:138; generate.cpp:18136's own comment); waits on grow-path step 2's Broker, not an ancestor of base (F1) |
| 3 | Delete `give_tail` (plan ~G:18446; base def generate.cpp:19262) | deferred - used only at :19408, inside slot_admit_fit's refusal, which is itself deferred (F1) |
| 4 | Delete `slot_admit_fit`'s refusal strings (plan ~G:18536-18546; base generate.cpp:19402-19408) | deferred - the strings drive the classifiers :22620/:30197-30217 whose solo-fallback markers `serve/test_batch_admit_fallback.py:401-417` pins; waits on step 2's Broker admission wait (F1, I5) |
| 5 | Delete `slot_grow_or_end`'s refusal strings (plan ~G:18607-18624; base generate.cpp:19538-19544) | done - `1d7ea3545c`; replaced by the CTX-1 comment + neutral hold line (generate.cpp:19538-19542), step 1's BWAIT + `return 2` byte-identical |
| 6 | Delete the `ram`/`vram` finish words of a slot | deferred outside the slice - generate.cpp:19798/:20473/:29476 remain (grow-path's carried M2); inside the deleted slice there were none and the pin holds that (F1) |
| 7 | Item 1: post-grep - no "no RAM/VRAM is left" left in engines/qfn (history comments dropped too); no env read of a deleted name; update config/env_reads_allow.txt | missing on the grep - 24 hits remain in 4 files, every one verified in the report's disclosed set with its owning job (ref/P3-BREAKDOWN.md:108-109/:115/:129); the env-read and allowlist clauses are vacuously satisfied (no env read of a deleted name was removed; check_env_ban identical at 3116/2263, allowlist untouched) |
| 8 | Item 2: a pin test (engine-lines host test or source-independent check) that the engine emits no memory refusal on the replaced path; tag it CTX-1 | done - `1d7ea3545c` + `6d05ac8077` (N1) + `3438fb27c8` (N2): tools/test_delete_engine_refusals.py, 12 checks in both plan forms, CTX-1 in the docstring and pinned in the C++ comment; 12/12 rc 0 both run forms, 5 checks fail on base, 3 mutations + 1 runtime mutation caught (I1, I3, § "the pin really exercises the change") |
| 9 | Run ONLY: that test + check_env_ban + the stdout lint | done - all three re-run here one at a time, CPU only, figures matching the report and the fix report exactly (I3); no other test module run by the coder or by me |
| 10 | REPORT with the deleted list (file:line on base) and "Rules checked" | done - `64bc9c1e3d`, citations verified exact (I6); the review's findings answered in FIX-REPORT.md `d4b4ad5107` |

Verdict consequence per the brief: rows 1, 2, 3, 4 and 6 are deferred and row 7 is missing, so the verdict is
FIX-FIRST and this goes to the manager. **The decision the manager owes is a scope decision, not a code
decision**, and it is the only thing standing between this branch and a merge:

- **Re-scope (recommended, and technically the only coherent option):** accept the replaced slice - the one
  deletion whose replacement (p3-grow-path step 1) is in base - and re-file the remainder where its
  replacements live (grow-path step 2's Broker for rows 1-4 and 6; p3-delete-solo-session and
  p3-delete-qe-refusals for row 7's hits). The re-filing targets already exist as rows in ref/P3-BREAKDOWN.md,
  so the re-scope needs a plan edit, not new code.
- **Require the deletions here:** the manager would be accepting a staging ring with no size, a slot table
  sized by nothing, and an admission classifier that silently stops firing - and would be violating the plan's
  own "delete only what the P3 paths have replaced; nothing new".

Rules checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35, :56, :290 - all verified present and DECIDED), plus
the ERR set's §7 Removed list (ref/SPEC-saguaro.md:179, :186-187) and ARCH 5.4 (ref/ARCH-saguaro.md:582), as
cited by the report and the fix report and verified here.

## GPU work owed (the manager's; nothing GPU was run in this review)

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and
  retrying at the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr. The fix pass
  added no GPU work (no engine code changed; the fixture is host-compiler only).
- **The blocked remainder when grow-path step 2 lands** (the Broker, branch `saguaro/q1-p3-grow-path`, tip
  `f92329d0b3`, not an ancestor of base): rows 1-4 and 6 above, then row 7's grep post-condition closes
  together with p3-delete-solo-session (the solo ERR paths, the history comment generate.cpp:8255,
  device_error.hpp:7, vram_park_pick.hpp:2) and p3-delete-qe-refusals (generate.cpp:9693, verify.cpp:892), with
  the `config/env_reads_allow.txt` update when the budget reads go.
- **The engine build / link** is still unproven for this slice on any backend: the CPU tree cannot link the
  engine (no ggml/llama.cpp), so the only compile evidence is `-fsyntax-only` (I4). The manager's toolkit build
  is the first real check.
- grow-path's own owed list (its round-4 review) stands independent of this job.

## Process

Read-only review: no code edited, no engine build, no GPU, no engine binary, no `nvidia-smi`; the plan-named
tests re-run one at a time, CPU only, logs under `scratch/rev2/` (`pin_standalone.txt`, `pin_module.txt`,
`env_ban.txt`, `stdout_lint.txt`, `syntax_head4.txt`, `mutation_check.py`, `fixture_mutation.py`); relative
paths only, worktree-contained; no `cd`, no `cd ..`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents;
no questions asked. REVIEW-RESULT.md is the only file written and committed (named-path add, never
`git add -A`); no Co-Authored-By / Claude-Session / Assisted-by lines. `tools/review_lint.py` run on this file:
OK.