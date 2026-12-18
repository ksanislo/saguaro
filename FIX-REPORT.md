# FIX-REPORT.md - p3-delete-engine-refusals: REVIEW-RESULT.md's FIX-FIRST answered finding by finding

Review: `REVIEW-RESULT.md` (commit `b394d0cb3c`), verdict FIX-FIRST, over `git diff 16db01c3af..64bc9c1e3d`
(the deletion `1d7ea3545c` + the report `64bc9c1e3d`). This file is the fix pass: every finding -> what
changed or why not. Two code commits - N1 `6d05ac8077`, N2 `3438fb27c8` - both touching
`tools/test_delete_engine_refusals.py` and nothing else; F1 is answered by decision (re-scope), recorded
below; this report last. No engine code changed anywhere in the fix pass; CPU only throughout.

## F1 (FIX-FIRST) - the plan's deletion list is largely deferred; item 1's post-condition not met

**Answered by decision: RE-SCOPE - this job's scope is the replaced slice; the rest is re-filed where its
replacements live. No remaining deletion is landed here.** The review itself framed the manager's call as
"re-scope ... or require the remaining deletions to land here - the second would break pins and leave the
staging ring unsized, so the re-scope is the technically coherent path". Running unattended, the decision is
taken here: the re-scope. Every blocking claim was re-verified against the tree before deciding, not taken on
the review's word:

- **`give_floor`** (def generate.cpp:17856) sizes the staging ring - the ring's own header says the caller
  sizes it (`engines/qfn/src/program/evict_experts.hpp:12-13`: "the expert VRAM floor at the staging ring ...
  which the caller sizes and passes in (`staging_slots`) - never a compiled constant"; `:96`: "slots [0,
  staging) are the staging ring (never given)"; `:138`), and the engine's own comment at generate.cpp:18136
  says so: "until p3-grow-path's Broker lands it is the routine floor". Deleting it now leaves the ring
  unsized. Its code uses, complete: 18015, 18081-18082, 18170, 18300, 18309, 18583-18584, 19047, 19050,
  19205-19206, 19415 (the report's list plus the review's I1 additions - all verified present).
  **Re-file: p3-grow-path step 2's Broker** (ref/P3-BREAKDOWN.md:89 - `slot_admit_fit` + `slot_grow_or_end`
  call `ClaimBook` + `Broker::grow`; branch `saguaro/q1-p3-grow-path`, tip `f92329d0b3`, unmerged).
- **`SAGUARO_ELASTIC_SLOTS_MIB`** (reads generate.cpp:7847 and :17983 - both
  `min(elastic_slots_env(..., 1024) << 20, reserved)`, the slot table's sizing): no plan-supplied figure
  exists anywhere in the tree - the name appears only at those reads, the refusal/classifier text (19407,
  30213), the comment 302, and the allowlist entry `config/env_reads_allow.txt:908` (saguaro.py's read, not a
  figure). Deleting the reads sizes the slots by nothing. **Re-file: the same Broker/plan path** (MEM-8: the
  budget comes from the plan; the plan's figure has not landed). The `config/env_reads_allow.txt` update comes
  with the reads, when they go.
- **`give_tail`** (def 19262): used only at 19408, inside slot_admit_fit's refusal - blocked together with it.
- **`slot_admit_fit`'s refusal strings** (19402-19408): feed the admission classifiers (22620's BRA
  `ram`/`solo` rule, 30197-30217's `adm_ram`/`adm_solo`) that `serve/test_batch_admit_fallback.py` pins with
  a host fixture over the exact strings - re-verified: its fixture's `errs[]` (serve/test_batch_admit_fallback.py:415-417)
  carries "no RAM is left for the slot's pinned copy", "no VRAM is left for 4096 cells of context in slot 3",
  "elastic slots: the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for 2048 cells", and the run's
  BADM lines are asserted over them (:433-437).
  Deleting the strings without the Broker's admission wait breaks those pins and leaves admission refusing.
  **Re-file: step 2's Broker admission wait, with the classifier pins.**
- **The `ram`/`vram` finish words outside the slice** (19798 the YaRN move, 20473 `end_slots_vram`, 29476 the
  finish classifier): grow-path's carried M2 ("the plan title not yet true engine-wide" - its round-4 review,
  `f92329d0b3`); the plan's own constraint forbids deleting them here. Inside the deleted slice there were
  none - step 1 removed them, and the pin holds that.
- **Item 1's grep post-condition**: 24 hits in 4 files remain (re-counted after the fixes - unchanged; the
  fix diff touches no C/C++ file): generate.cpp's solo/restore/parked ERR paths (26145, 26498, 26500, 26504,
  26524, 26592, 27149, 28013-28020, 29650) + the history comment 8255 -> **p3-delete-solo-session**
  (ref/P3-BREAKDOWN.md:109: the solo request path's ERRs); generate.cpp:9693 (the expert-cache stderr) +
  verify.cpp:892 -> **p3-delete-qe-refusals** (the chain `p3-grow-path --> p3-pause-engine -->
  p3-delete-engine-refusals --> p3-delete-qe-refusals`, ref/P3-BREAKDOWN.md:129); `device_error.hpp:7` +
  `vram_park_pick.hpp:2` (the two history comments naming the solo-path refusal) -> the solo job, with the
  refusals they record. The post-condition closes when the chain lands.

Why not "require the remaining deletions to land here": every one is blocked on a replacement that is NOT in
base - the only verified ancestors of `16db01c3af` among the replacements are step 1's `e08d7e9453` + nit
`0f8b6d75a0` (the review's `git merge-base --is-ancestor` checks; the fix pass changes nothing here) - and
landing them here would break `serve/test_batch_admit_fallback.py`'s pins, leave the staging ring unsized,
size the slots by nothing, and violate the plan's own governing constraint: "Delete only what the P3 paths
have replaced; nothing new." That constraint is the plan's, not the coder's gloss - the re-scope is the only
option that keeps the plan self-consistent.

The plan file (`PLAN-p3-delete-engine-refusals.md`) stays as the manager's record, untracked per the house
pattern (the shared exclude 1806); this report is the committed record of the re-scope, and the re-filing
targets already carry the items in the tree (ref/P3-BREAKDOWN.md:89/:109 + the QE row, the dependency chain
:129). No engine code changed for F1.

## N1 - FIXED (`6d05ac8077`): the pin's wait-present checks are tail-specific

The review: the `BWAIT` and `return 2` `assertIn` checks were region-wide; both occur earlier in the region
(the `q == 2` early return at 19500-19504; the busy-card returns), so they would pass even if the tail's own
BWAIT line or `return 2` were deleted while the neutral hold line stayed.

Changed in `tools/test_delete_engine_refusals.py`: the BWAIT check now counts the line over the region -
exactly two hold sites carry it (the `q == 2` early return - step 1's nit `0f8b6d75a0` - and the
table-exhausted tail), so deleting EITHER drops the count below 2; the `return 2` check now runs over the
tail's own slice (the CTX-1 comment -> the `copy_to_slot` anchor, a new `cls.tail` extraction), which carries
exactly one `return 2`; the tag check strengthens to a uniqueness pin (`// p3-delete-engine-refusals
(CTX-1)` occurs exactly once in generate.cpp - the tail's new anchor cannot drift). The hold-line check and
all five absence checks are unchanged. Mutation-verified (`scratch/n1_mutation.py`, the tree untouched - the
mutations are string edits of the read text): deleting the tail's BWAIT guard, deleting the tail's `return
2`, or deleting only the tail's BWAIT line (the review's mutation, hold line left) each drops a count and
fails the tightened check; the untouched source counts (2, 1).

## N2 - FIXED (`3438fb27c8`): the pin now carries the plan's item 2 in BOTH its forms

The review: the pin was a source-text extraction via `engine_lines.between` - neither the plan's "engine-lines
host test (tools/engine_lines.py)" nor its "source-independent check"; the manager should accept the source
pin or ask for a host fixture.

Changed in `tools/test_delete_engine_refusals.py`: `GrowTailFixtureTest` - the engine-lines host test, in the
house pattern of `serve/test_batch_admit_fallback.py`'s `EngineSpeaksIt` (the engine's own statements, only
their inputs stubbed). The tail's own statements are extracted from generate.cpp - the BWAIT guard the hold
runs under (located backwards from the CTX-1 tag), through the tail's own `return 2` - wrapped in a fixture
that stubs only the statements' inputs (`protocol_printf` stood in for by stdout), compiled with the host C++
compiler under `-Wall -Wextra -Werror` (CPU only: the host compiler, never nvcc/hipcc, no engine build, no
card) and RUN: the run says the slot WAITS - `BWAIT 3 memory` on the protocol lines, the neutral hold line
`saguaro batch: elastic slot 3 waits at 1234 tokens` on stderr, `rc=2 bwait_mem=1` - and carries no refusal
word (`no RAM is left` / `no VRAM is left` / `the slot budget has no room` / `SAGUARO_ELASTIC_SLOTS_MIB`) in
anything it prints. The source pin stays beside it (the region's refusal-absence checks; the N1-tail-specific
wait checks); the docstring now names both forms. Mutation-verified (`scratch/n2_mutation.py`, the tree
untouched): re-adding base's refusal stderr to the tail makes the compiled run carry it and the absence pin
fails; base `16db01c3af` carries no CTX-1 tag (count 0), so both pin forms block the base state. Item 2's
first form - the plan's wording - is now in the tree.

## I1 - not changed: the report stays the coder's record

`REPORT-p3-delete-engine-refusals.md` is left as committed (the house pattern - the p3-memory-modes precedent
supersedes a record, never rewrites it). The review's omission is recorded here: `give_floor`'s code uses also
at 19047/19050, 19205-19206, 19415 (verified present; counted in F1's re-file list above). The omission
strengthens the blocking argument, never weakens it - the review's own words.

## I2, I3, I4 - no action (info)

The review verified them itself. The fix pass changes no line any of them cites: the two fix commits touch
`tools/test_delete_engine_refusals.py` only (`git show --stat 6d05ac8077 3438fb27c8`: 1 file each), so the
report's citations, the lint figures and the admit-fallback pins all stand exactly as reviewed.

## Verification (the plan's run list, exactly - one at a time, CPU only)

- **`tools/test_delete_engine_refusals.py`** (the plan's pin): 12/12 OK, rc 0, both run forms (standalone and
  `python -m unittest tools.test_delete_engine_refusals -v`) - the 10 source checks (N1-tightened) + the 2
  fixture checks. Mutations: `scratch/n1_mutation.py` (3 mutations, all caught), `scratch/n2_mutation.py`
  (refusal re-add caught; base blocked).
- **`tools/check_env_ban.py`**: rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)", identical to
  the report's and the review's figures (`scratch/fix_env_ban.txt`). No allowlist change: no env read of a
  deleted name was removed (the `config/env_reads_allow.txt` update is owed when the budget reads go with
  step 2 - F1 above).
- **`tools/lint/stdout_lint.py`**: rc 1, 9 failures - the same pre-existing set (`scratch/fix_stdout_lint.txt`:
  the 8 sibling test files + generate.cpp:4337/4339's `--plan-json` dump), identical to base; the fix pass
  touches no C/C++ file, so the set cannot move. No allowlist entry added ("nothing new").
- **Not run** (not plan-named): the engine build (cannot link on CPU - no ggml/llama.cpp), ctest, the serve
  suite, the tools suite, `serve/test_batch_admit_fallback.py` (its pins cover the untouched admission path -
  the review's I4; the fix pass changes nothing it reads).

## GPU work owed (the manager's) - unchanged by the fixes, restated so this file stands alone

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory`,
  retrying at the next settle, never ending `ram`/`vram`, and the hold line's shape on stderr. The fix pass
  adds no GPU work: no engine code changed; the new fixture runs on the host compiler only.
- **The blocked remainder when grow-path step 2 lands** (the Broker): F1's re-file list - `give_floor` (with
  the staging ring's sizing), the `SAGUARO_ELASTIC_SLOTS_MIB` reads (against the plan's figure - none in the
  tree yet - and the `config/env_reads_allow.txt` update), `give_tail`, `slot_admit_fit`'s refusal + the
  classifiers (22620, 30197-30217, with `serve/test_batch_admit_fallback.py`'s pins), and the engine-wide
  `ram`/`vram` finish words (19798/20473/29476, grow-path's carried M2). Then item 1's grep post-condition
  closes together with p3-delete-solo-session (the solo ERR paths, the history comment 8255,
  `device_error.hpp:7`, `vram_park_pick.hpp:2`) and p3-delete-qe-refusals (generate.cpp:9693,
  verify.cpp:892).
- grow-path's own owed list (its round-4 review) stands independent of this job.

## Process

No GPU, no engine build, no `nvidia-smi`; relative paths only; `scratch/` for the logs
(`scratch/n1_mutation.py`, `scratch/n2_mutation.py`, `scratch/fix_env_ban.txt`, `scratch/fix_stdout_lint.txt`);
no `cd`/`cd ..`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked; no
Co-Authored-By / Claude-Session / Assisted-by lines. Commits: N1 (`6d05ac8077`), N2 (`3438fb27c8`), this
report after - named-path add with `-f` (the shared exclude 43 names this file, the house way), never `git
add -A`. `PLAN-p3-delete-engine-refusals.md` left untracked (the shared exclude 1806, the house pattern for
plan files). The fix diff touches `tools/test_delete_engine_refusals.py` only; `serve/qfn_engine.py` and
everything under `serve/` untouched (the generated-file rule trivially satisfied); no paths outside the
worktree.