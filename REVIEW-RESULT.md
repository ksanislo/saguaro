# REVIEW-RESULT.md - p3-delete-engine-refusals (round 26)

VERDICT: FIX-FIRST

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (d32271293, 46 commits, 6 files,
+685/-214) plus the worktree's state, against PLAN-p3-delete-engine-refusals.md (the plan of record - the
manager's original 16-line text, worktree-clean, zero diff vs HEAD; history re-verified: the round-4 re-scope
0d54e4c7e, its acceptance dd110a103, the round-5 revert 8470d670e - all in HEAD's history, and the plan's diff
from 8470d670e to HEAD is 0 lines) and REPORT-p3-delete-engine-refusals.md.

The round-25 fix pass (d32271293) changed no code, plan, config or test (`git diff d2a93d22a..HEAD` is
FIX-REPORT.md only - re-run); the code tree is byte-identical to the state rounds 2-3 verified (`git diff
77571511df..HEAD -- engines/ tools/ serve/ config/` empty - re-run this round).

The verdict is FIX-FIRST on the brief's binding plan-conformance rule - the same ground as rounds 1-25: the
plan's required deletions are deferred by the coder (table rows 1/2/3/4/6), and item 1's grep post-condition is
unmet (row 7). "Any required item missing or 'deferred' by the coder is FIX-FIRST, never MERGE / MERGE-WITH-
NITS, whatever the reason given." Every blocking reason was re-verified FIRST-HAND this round, not carried on
trust (details under F1 and the conformance table).

## Findings

### F1 (blocking, the verdict's basis) - the plan's required deletions are deferred; the scope call is the manager's

The plan names six deletion targets in generate.cpp; only one - `slot_grow_or_end`'s table-exhausted refusal
tail (base 19538-19544, re-verified byte-exact vs `git show 16db01c3af:`, `scratch/rev26/base_tail.txt`) - has
its replacement (p3-grow-path step 1, `e08d7e9453` + nit `0f8b6d75a0`, both re-verified ancestors of base) in
this branch, and that slice is deleted (1d7ea3545) and pinned. The other five are deferred by the coder, each
on a replacement that is NOT in base. Every blocking reason re-verified first-hand this round:

- **`SAGUARO_ELASTIC_SLOTS_MIB`** (row 1): reads re-read verbatim at `engines/qfn/src/program/generate.cpp:7847`
  and `:17983` - `std::min<uint64_t>((uint64_t) elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024) << 20,
  reserved)`, the slot table's only sizing (`scratch/rev26/elastic.txt`). `engines/qfn/src/plan/plan_main.cpp`
  re-scanned: 73 lines, 0 matches for `budget`/`SAGUARO_ELASTIC`/`mib` - no plan-supplied budget figure exists
  anywhere in the tree. Deleting the reads now sizes the slot table by nothing.
- **`give_floor`** (row 2): def re-read at `generate.cpp:17856` (`const int64_t give_floor = 128;`), 20
  occurrences re-counted - the def and the live uses (e.g. `:18015`, `:18170`, `:19415`; `scratch/rev26/
  give_floor.txt`). It sizes the staging ring: the call site passes it as `ExpertVramEvictable`'s
  `staging_slots` argument (`:18169-18171` - re-read), `evict_experts.hpp:11-13` says the caller sizes it,
  "never a compiled constant", `:96-97` "slots [0, staging) are the staging ring (never given)", and the
  engine's own comment `:18135-18136` says "until p3-grow-path's Broker lands it is the routine floor".
  Deleting it now leaves the ring unsized.
- **`give_tail`** (row 3): grep re-run - exactly 2 occurrences: the def at `:19262` and its only use at `:19408`,
  inside `slot_admit_fit`'s refusal (`scratch/rev26/give_tail.txt`). It goes with row 4's strings or stays.
- **`slot_admit_fit`'s refusal strings** (row 4): re-read verbatim at `:19402-19408` ("no RAM is left to pin ...",
  "no VRAM is left for ...", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room for ...";
  `scratch/rev26/admit_refusal.txt`). They drive the admission classifiers that key on those exact prefixes -
  `:22620`'s BRA `ram`/`solo` rule and `:30197-30217`'s `adm_ram`/`adm_solo` (`:30213` matching the budget
  literal) - all re-read (`scratch/rev26/classifiers.txt`). The pins pass on their own literals
  (`serve/test_batch_admit_fallback.py:401` extracts the classifier's own lines; `:414-417` feed the fixture the
  engine's own error shapes - re-read, `scratch/rev26/admit_pin.txt`). Deleting the strings without the Broker's
  admission wait would leave admission refusing with the classifiers silently dead while their pins keep passing
  on their literals.
- **The `ram`/`vram` finish words outside the deleted slice** (row 6): `:19796` (`slot_end(b, "vram", true)`, the
  YaRN move), `:20471` (`slot_end(b, "vram", false)`, end_slots_vram), `:29474` (`finish = vram ? "vram" : "ram"`)
  - all re-read (`scratch/rev26/finish_words.txt`), all live; grow-path's carried M2 ("the plan title not yet
  true engine-wide").

Ancestry re-verified (`git merge-base --is-ancestor`, `scratch/rev26/ancestry.txt`): step 1 (`e08d7e9453`) and
its nit (`0f8b6d75a0`) ARE ancestors of base `16db01c3af`; the Broker (`4b736da5f0`) is neither of base nor
HEAD, and the grow-path tip (`f92329d0b3`) is NOT an ancestor of HEAD. The plan's governing constraint ("Delete
only what the P3 paths have replaced; nothing new") therefore forbids landing the deferred deletions here:
their replacements are not in this branch, so anything deleted in their place would be "new".

The round-4 self-taken re-scope stays reverted (`8470d670e`, re-verified in HEAD's history; the plan's diff from
the revert to HEAD is 0 lines) - a coder edit of their own work's acceptance criteria is not a conformance
authority; the call is the manager's. The manager's three options, unchanged:

1. **Accept the re-scope** - the branch merges as it stands (this review's verification supports the slice it
   lands); the plan is amended in the manager's name and the remainder re-filed to grow-path step 2 /
   p3-delete-solo-session / p3-delete-qe-refusals. If accepted, this branch needs no further work.
2. **Require the deletions here** - fails on the verified costs above (the ring unsized, the slots sized by
   nothing, admission refusing with the classifier pins passing on their literals, the plan's own constraint
   violated).
3. **Re-sequence the plan** behind grow-path step 2 - outside this branch.

The coder's handling of F1 is endorsed across rounds 6-25 and adds nothing to the coder's plate: a twenty-sixth
coder round cannot resolve a scope decision. The coder's round-25 pass re-verified every blocking reason
first-hand and changed nothing - the correct handling of a review that carries no nits.

### Nits - none

The code change is clean (details under "Correctness" below); the only finding is F1, and it is the manager's.

### Info (no action)

- **I1** - the stdout lint's 9 failures are all pre-existing on base (re-verified first-hand this round: the 8
  sibling `*_test.cpp` files have zero diff in the range, `git diff --name-only 16db01c3af..HEAD -- '*_test.cpp'`
  = 0, and `generate.cpp:4335-4341` - the lint's 4337/4339 hits - is byte-identical base vs HEAD
  (`scratch/rev26/base_4337.txt` vs `head_4337.txt`) and outside the range's single hunk). Owned by their jobs'
  lint-allowlist work, not this branch.
- **I2** - the engine build/link is unproven on CPU (no ggml/llama.cpp); the pin fixture's compile-and-run and
  the `-fsyntax-only` logs are the only compile evidence. Listed as GPU work owed below.
- **I3** - `tools/engine_lines.py`'s `-std=c++17` (line 58) is a shared harness (`serve/test_batch_admit_fallback.py`
  also consumes it); the plan's run clause forbids running the other consumer here, so a `-std=c++20` switch is
  unverifiable, and C++20 is not a safe superset for arbitrary C++17 fixture code. The new fixture is C++17-clean
  today (the pin re-ran green under the unchanged flag). Left to the harness owner.
- **I4** - every cited line number and spec citation verified this round: CTX-1 `ref/SPEC-saguaro.md:35`, MEM-8
  `:56`, VER-3 `:290`, ERR-8 `:179`, section 7 Removed `:186-187`, ARCH 5.4 `ref/ARCH-saguaro.md:582`,
  P3-BREAKDOWN rows `ref/P3-BREAKDOWN.md:108` (this job, deps p3-grow-path/p3-pause-engine/p3-vision-loan-engine/
  p3-foreign-pressure)/`:109` (p3-delete-solo-session)/`:115` (p3-delete-qe-refusals, dep p3-delete-engine-
  refusals)/`:129` (the chain p3-grow-path --> p3-pause-engine --> p3-delete-engine-refusals -->
  p3-delete-qe-refusals). The brief's plans/arch-next/ paths are this worktree's ref/ paths (no plans/ dir).
- **I5** - REPORT-p3-delete-engine-refusals.md:24/:130/:142 say the pin carries "10 checks"; the pin grew to 12
  in the review-driven N1/N2/N3 commits (`6d05ac807`/`3438fb27c`/`77571511d` - all re-verified in HEAD's
  history, after the report's commit `64bc9c1e3`). The report is the initial-delivery snapshot; the FIX-REPORT
  rounds record the evolution (all say 12/12, matching this round's re-run). No action - the plan's item 2 is
  done either way (row 8).

## Correctness - clean, no findings

- The engine diff is ONE hunk, `generate.cpp:19535-19545` (-7/+5, `grep -c '^@@'` on the range's generate.cpp
  diff = 1 - re-run), reachable only on the table-exhausted shortfall path; the happy path, the `q == 2` early
  return, the busy-card return and the foreign-pressure wait all precede it unchanged (the whole lambda re-read,
  `scratch/rev26/grow_head.txt`), and the hunk's own context lines show step 1's BWAIT guard and the `return 2`
  intact around the edit. The deleted base tail matches the report's deleted list byte-exactly
  (`scratch/rev26/base_tail.txt` vs `head_tail.txt`).
- The deleted `qsa_host_pin_failed()`/`qsa_dev_pin_failed()` calls are pure atomic loads (`src/core/layer.cpp:2501`
  `g_dev_failed.load()`, `:3031-3033` `g_host_failed.load()` - re-read, `scratch/rev26/pin_failed.txt`; the
  globals are `std::atomic<bool>` at `layer.cpp:705`/`:744`), and the ram_reclaim loop's `:19492` use is
  untouched (re-read).
- **Locks/threads/stdout interleaving**: no lock, no thread, no protocol-line change. The changed line writes
  stderr; the server pumps engine stderr without scanning it (`serve/qfn_engine.py:1176-1184` - the `err_pump`
  thread, `copy_lines` to the log - re-read) and the refusal vocabulary keys off the ERR/BRE protocol lines
  (`serve/qfn_engine.py:350-373` - re-read, `scratch/rev26/server_vocab.txt`); the only `serve/` hit for
  "waits at" is an unrelated docstring (`serve/update.py:164` - re-read). Nothing in serve/ consumes the old
  stderr shape.
- **Feature-OFF behaviour unchanged**: no knob, no allowlist change (config/env_reads_allow.txt byte-identical
  base vs HEAD - re-verified by diff), no protocol line; the path is the same wait (BWAIT + return 2, the caller
  retries at the next settle).
- **Generated-file rule**: `serve/`, `config/`, `tools/saguaro/` have 0-byte diffs in the range; `serve/qfn_engine.py`
  untouched (the diff's 6 files are FIX-REPORT.md, PLAN-*.md, REPORT-*.md, REVIEW-RESULT.md, generate.cpp and the
  new pin test - none generated).
- **Tests**: no test changed answered->refused; no assertion weakened - the only test change is the ADDED pin
  (`git diff --name-status`: the only non-added code file is generate.cpp; no existing test file touched).
- **The pin's teeth re-probed with my own mutations this round** (`scratch/rev26/probe.py`, tree untouched -
  the probe re-asserts it after the run, GENERATE_CPP repointed in-process, mutated copies under
  `scratch/rev26/probe_*/`): a re-added refusal (base's classified tail replacing the neutral hold) is CAUGHT
  by 6 checks (the four source-absence checks + both fixture checks); the tail's `return 2` deleted is CAUGHT
  by 3; the tail's BWAIT guard deleted is CAUGHT by 3 (the per-site N3 check names the site); the unmutated
  control is clean (0 failures). The CTX-1 tag occurs exactly once in the tree and ZERO in base (both re-counted);
  the extraction anchors' uniqueness is itself pinned (`test_the_anchors_are_unique`).
- **No out-of-tree paths, no secrets, no attribution trailers**: added-line scan for /tmp, /opt, /data, /home -
  the only matches are the FIX-REPORT's own prose describing the scan; 0 real hits; the fixture's tempdir is
  under the repo's `scratch/` (gitignored) via `tools/engine_lines.py`'s `run_fixture`; secret-pattern scan -
  0 real hits (the two matches are the report prose describing the scan); 46-commit trailer scan for
  Co-Authored-By / Claude-Session / Assisted-by: 0 matches.

## Plan conformance

The plan of record is the manager's original 16-line text (verified: worktree-clean, zero diff vs HEAD; the
round-4 re-scope 0d54e4c7e was reverted in round 5, `8470d670e`, re-verified this round). Every numbered item it
requires, and its state on this branch:

| # | Plan requirement | State | Evidence |
|---|------------------|-------|----------|
| 1 | Delete `SAGUARO_ELASTIC_SLOTS_MIB` (plan ~G:7259/~17208; actual reads `generate.cpp:7847`/`:17983`) | **missing** (deferred by the coder - F1) | reads re-read verbatim, the slot table's only sizing; no plan-supplied figure in the tree (`plan_main.cpp` 73 lines, 0 matches); replacement (plan/Broker) not in base (`4b736da5f0` not an ancestor - re-run) |
| 2 | Delete `give_floor` (plan ~G:17080, uses ~17240/17306/17568/17909; actual def `:17856`, 20 occurrences) | **missing** (deferred - F1) | def + live uses re-read/re-counted; sizes the staging ring via the `:18169-18171` call site (`evict_experts.hpp:11-13`/`:96-97`, the engine's own comment `:18135-18136`); replacement (grow-path step 2's Broker) not in base |
| 3 | Delete `give_tail` (plan ~G:18446; actual `:19262`) | **missing** (deferred - F1) | grep: exactly 2 occurrences - the def and its only use `:19408` inside row 4's refusal |
| 4 | Delete `slot_admit_fit`'s refusal strings (plan ~G:18536-18546; actual `:19402-19408`) | **missing** (deferred - F1) | strings re-read; they drive the classifiers `:22620`/`:30197-30217` pinned by `serve/test_batch_admit_fallback.py:401`/`:414-417` on their own literals; replacement (step 2's Broker admission wait) not in base |
| 5 | Delete `slot_grow_or_end`'s refusal strings (plan ~G:18607-18624; actual base 19538-19544) | **done** (1d7ea3545) | the deleted tail re-verified byte-exact vs base; the CTX-1 hold keeps step 1's BWAIT + return 2 |
| 6 | Delete the `ram`/`vram` finish words of a slot | **missing** (deferred - F1) | none remain inside the deleted slice (pinned); `:19796`/`:20471`/`:29474` re-read, all live - grow-path's carried M2 |
| 7 | Item 1: after, no "no VRAM is left" / "no RAM is left" text remains in engines/qfn (history comments dropped too); update `config/env_reads_allow.txt` for deleted names' reads | **missing** (grep post-condition unmet; allowlist clause N/A) | 24 hits re-counted with the plan's exact strings in 4 files - generate.cpp 21, verify.cpp:892, device_error.hpp:7, vram_park_pick.hpp:2 (`scratch/rev26/grep_exact.txt`) - every one in the REPORT's disclosed set on a successor path (p3-delete-solo-session, p3-delete-qe-refusals, grow-path step 2; chain `ref/P3-BREAKDOWN.md:108`/`:109`/`:115`/`:129` - re-read). check_env_ban rc 0 (3116/2263): no env read of a deleted name was removed - the deleted stderr only named the vars in message text, the reads remain where the budget is sized - so the allowlist needs no update (byte-identical base vs HEAD - re-verified) |
| 8 | Item 2: a test that pins it, tagged CTX-1 | **done** (1d7ea3545 + N1/N2/N3) | `tools/test_delete_engine_refusals.py` - 12 checks, both plan forms (engine-lines host test that compiles and RUNS the tail + source pin); teeth re-probed first-hand this round (above) |
| 9 | Run ONLY: the pin test + check_env_ban + the stdout lint | **done** (reproduced this round, one at a time, CPU only) | the pin 12/12 rc 0 no skips (both forms, `scratch/rev26/pin_standalone.log`/`pin_module.log`); check_env_ban rc 0 (3116/2263, `scratch/rev26/env_ban.log`); stdout lint rc 1 with the same 9 failures, all pre-existing (I1, `scratch/rev26/stdout_lint.log`/`stdout_lint_rc.txt`) |
| 10 | REPORT with the deleted list (file:line on base) and "Rules checked" | **done** (64bc9c1e3) | REPORT-p3-delete-engine-refusals.md - the deleted list with base line numbers, the blocked remainder disclosed with each replacement, Rules checked (I5: its check count is the initial snapshot, 12 now) |

Rows 1/2/3/4/6/7 missing (deferred by the coder) -> FIX-FIRST, to the manager (F1). No test changed
answered->refused, no assertion weakened.

Rules checked: CTX-1, MEM-8, VER-3 (ref/SPEC-saguaro.md:35/:56/:290), the ERR set section 7 Removed (:179/:186-187), ARCH 5.4 (ref/ARCH-saguaro.md:582).

## GPU work owed (the manager's)

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced slice's
  runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and retrying at the
  next settle, never ending ram/vram, the neutral hold line on stderr.
- The engine build/link on a card rig (I2 - unproven on CPU).
- The blocked remainder when the scope call and grow-path step 2 / the re-filed jobs land: give_floor (with the
  staging ring's sizing), the SAGUARO_ELASTIC_SLOTS_MIB reads (against the plan's figure - none exists in the
  tree yet, with the `config/env_reads_allow.txt` update), give_tail, slot_admit_fit's refusal and its
  classifiers, the engine-wide ram/vram finish words; then row 7's grep closes with p3-delete-solo-session and
  p3-delete-qe-refusals.
- grow-path's own owed list (CUDA/HIP/Metal builds, CB2's GM/G1/G3, the live Q13 proof, pin_budget_test) stands
  independent of this job.

## Process

Review-answering: REVIEW-RESULT.md the only file written and committed (named-path add, never `git add -A`); no
code edited; no GPU, no engine binary, no nvidia-smi, no CUDA/HIP test binaries; relative paths only,
worktree-contained; `scratch/rev26/` for the logs (`grep_exact.txt`, `elastic.txt`, `give_floor.txt`,
`give_tail.txt`, `admit_refusal.txt`, `finish_words.txt`, `ancestry.txt`, `tree_identical.txt`, `base_tail.txt`,
`head_tail.txt`, `pin_failed.txt`, `classifiers.txt`, `admit_pin.txt`, `engine_lines_head.txt`, `breakdown.txt`,
`grow_head.txt`, `server_vocab.txt`, `pin_standalone.log`, `pin_module.log`, `env_ban.log`, `stdout_lint.log`,
`stdout_lint_rc.txt`, `base_4337.txt`, `head_4337.txt`, `probe.py`, `probe.log`, `probe_*/`); the plan's run
list run one at a time; no cd, no cd .., no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked;
no Co-Authored-By / Claude-Session / Assisted-by lines.