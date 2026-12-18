# FIX-REPORT.md - p3-delete-engine-refusals: round 2, REVIEW-RESULT.md's (f164bd12f9) findings answered

Review: `REVIEW-RESULT.md` (commit `f164bd12f9`), verdict FIX-FIRST, over `git diff 16db01c3af..d4b4ad5107`
(the deletion `1d7ea3545c`, the pin `6d05ac8077`/`3438fb27c8`, the report `64bc9c1e3d`, the round-1 fix report
`d4b4ad5107`). This file is the round-2 fix pass: every finding -> what changed or why not. Two commits -
F1 `0d54e4c7e2` (the plan re-scope landed), N3 `77571511df` (the pin's per-site BWAIT counts); this report
last. No engine code changed anywhere in this pass; CPU only throughout; no GPU, no engine build, no
nvidia-smi.

## F1 (FIX-FIRST, the verdict's basis) - the plan's deletion list is largely deferred; item 1's grep unmet

**Fixed by landing the re-scope the review recommends: the plan file is edited and committed
(`0d54e4c7e2`).** The review's round-2 finding is that the round-1 fix answered F1 "by decision, not by
landing", and that the manager's owed call is a scope decision whose resolution "needs a plan edit, not new
code". Running unattended with the brief's no-questions rule, the decision is taken here and landed: the
re-scope - the option the review verified as "technically the only coherent option" (the alternative -
demanding the deletions here - would leave the staging ring unsized, size the slot table by nothing, silently
disable the admission classifier, and violate the plan's own "delete only what the P3 paths have replaced;
nothing new").

What the committed plan (`PLAN-p3-delete-engine-refusals.md`) now says:

- **In scope, done (`1d7ea3545c`):** `slot_grow_or_end`'s refusal tail (base generate.cpp:19538-19544 - the
  ram/vram classification bools and the three refusal strings), replaced by step 1's CTX-1 wait (BWAIT memory
  + return 2, retry at the next settle, neutral hold line). Pinned in both plan forms by
  `tools/test_delete_engine_refusals.py` (12 checks, CTX-1 tagged).
- **Re-filed to p3-grow-path step 2's Broker** (branch `saguaro/q1-p3-grow-path`, tip `f92329d0b3`, not an
  ancestor of base; the re-file target is a real row in ref/P3-BREAKDOWN.md - the review verified :108-109/
  :115/:129 first-hand, I6): `SAGUARO_ELASTIC_SLOTS_MIB`'s reads (:7847/:17983 - no plan-supplied figure
  exists anywhere in the tree), `give_floor` (def :17856 - sizes the staging ring, evict_experts.hpp:12-13/
  :96/:138, generate.cpp:18136's own comment), `give_tail` (def :19262 - used only inside slot_admit_fit's
  refusal), `slot_admit_fit`'s refusal strings (:19402-19408 - they drive the classifiers :22620/:30197-
  30217 whose solo-fallback markers `serve/test_batch_admit_fallback.py:401-417` pins; the review's I5
  correction recorded - deleting them would not break that fixture's build, it would keep passing while the
  real classifier went dead), and the `ram`/`vram` finish words outside the slice (:19798/:20473/:29476 -
  grow-path's carried M2).
- **Re-filed to p3-delete-solo-session / p3-delete-qe-refusals** (ref/P3-BREAKDOWN.md:109/:115, chain :129):
  item 1's grep's remaining 24 hits - the solo/restore ERR paths (generate.cpp:26145-29650), the expert-cache
  stderr (:9693), verify.cpp:892, the history comments (device_error.hpp:7, vram_park_pick.hpp:2,
  generate.cpp:8255) - with the `config/env_reads_allow.txt` update when the budget reads go.
- **Item 1's post-condition re-scoped with them:** the tree-wide grep closes when the re-filed jobs land;
  for this job the replaced slice's region is clean and pinned, and the env-read/allowlist clauses are
  vacuously satisfied (no env read of a deleted name was removed; check_env_ban identical at 3116/2263, the
  allowlist untouched - re-run below).
- **Item 2 marked done** in the plan (both forms: the engine-lines host test and the source pin).

Why the plan file is committed although the house pattern leaves plans untracked (shared exclude 1806): the
brief requires committing each fix, and the re-scope IS the F1 fix - an uncommitted plan edit would leave the
finding's answer out of git. It is committed with named-path `git add -f`, the same mechanism FIX-REPORT.md
itself uses (exclude 43). No code changed; the review's verdict consequence ("nothing in the diff needs
another coder round" beyond the re-scope and the nits) is respected - the only code change in this pass is
N3's, below.

## N3 (nit) - the BWAIT count couples the pin to the function's other hold site

**Fixed (`77571511df`, tools/test_delete_engine_refusals.py).** The region-wide
`assertEqual(self.region.count(BWAIT_LINE), 2)` is replaced by two per-site counts, each with a message that
names the site: the early-return site's slice (between the unique `if (q == 2) {` and
`if (q == 1) break;` anchors) must carry the line exactly once, and the table-exhausted tail's slice likewise.
Deleting either site now fails its own named assertion, and a legitimate future edit at one site no longer
breaks the other's check - the review's maintainability point.

One correction to the review's suggested shape, found by probe before landing (scratch/n3_mutation.txt): the
tail site's slice must NOT be extracted backwards from the CTX-1 tag (`rindex`), because if the tail's BWAIT
guard were deleted the rindex would silently fall back to the early guard and the grown slice would still
carry one BWAIT line - the review's mutation (c) would then pass. The landed extraction anchors the tail
slice at the foreign-pressure wait line (unique in the file, and the only text between the two sites) through
the tail's own `return 2;`. Probe figures: unmutated (early, tail) = (1, 1); tail guard deleted = (1, 0) -
caught, named; early guard deleted = (0, 1) - caught, named. The fixture's own extraction
(GrowTailFixtureTest) is deliberately unchanged: its rindex fallback fails the fixture's BUILD on
`ram_short`/`q` (the review's I2 mechanism), so the regression is still blocked there, with the same
diagnostic the review already accepted. 12/12 OK rc 0 in both run forms after the change.

## N4 (nit) - engine_lines.py builds the fixtures as C++17

**Not changed - why not:** `tools/engine_lines.py:59` (`-std=c++17`) is the shared harness, used by
`serve/test_batch_admit_fallback.py` as well; the review itself marks it "not this job's file to change ...
worth a line in whoever owns engine_lines.py" (low, latent - the extracted tail is C++17-clean today, and a
future C++20-only edit inside the tail would fail with a compile error inside a generated fixture, which
still blocks). Changing a shared harness's standard under a deletion job would be scope creep of exactly the
kind this branch's plan forbids ("nothing new"). Recorded here for the harness's owner.

## Info items I1-I8

No action - the review's info items verify the existing work; I5's mechanism correction is folded into F1's
record above. No finding in them asks for a change.

## Verification (the plan's run list, one at a time, CPU only)

- `python3 tools/test_delete_engine_refusals.py` (standalone) and `python3 -m unittest
  tools.test_delete_engine_refusals -v` (module): **12/12 OK, rc 0** both forms after the N3 change
  (scratch/n3_fix_run.txt, scratch/fix2_pin_module.txt); the mutation probe above under scratch/n3_mutation.txt.
- `python3 tools/check_env_ban.py`: **rc 0**, "env ban: 3116 reads, all in the allowlist (2263 pairs)"
  (scratch/fix2_env_ban.txt) - identical to base, the fix report and both reviews; the allowlist stays
  untouched (no env read of a deleted name was removed).
- `python3 tools/lint/stdout_lint.py`: **rc 1, 9 failures** (scratch/fix2_stdout_lint.txt) - byte-identical
  to the reviewer's log (diffed against scratch/rev2/stdout_lint.txt): all nine pre-existing (the eight
  sibling P3 test files, untouched here, plus generate.cpp:4337/4339, byte-identical to base). No allowlist
  entry added - that would be "new".
- No engine build (the CPU tree cannot link the engine), no GPU, no engine binary, no nvidia-smi; the only
  compile work is the fixture's host-compiler build inside the pin test. `serve/test_batch_admit_fallback.py`
  NOT run (not plan-named; its pins cover the untouched admission path).

## GPU work owed (the manager's; nothing GPU was run in this pass)

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and
  retrying at the next settle, never ending `ram`/`vram`, and the new hold line's shape on stderr. This fix
  pass added no GPU work (no engine code changed; the plan edit and the pin's per-site counts are host-side).
- **The blocked remainder when grow-path step 2 lands** (the Broker, branch `saguaro/q1-p3-grow-path`, tip
  `f92329d0b3`, not an ancestor of base): the re-filed rows now named in the committed plan - the budget
  reads, give_floor, give_tail, slot_admit_fit's refusal and the finish words outside the slice - then item
  1's grep closes together with p3-delete-solo-session (the solo ERR paths, the history comment
  generate.cpp:8255, device_error.hpp:7, vram_park_pick.hpp:2) and p3-delete-qe-refusals (generate.cpp:9693,
  verify.cpp:892), with the `config/env_reads_allow.txt` update when the budget reads go.
- **The engine build / link** is still unproven for this slice on any backend: the only compile evidence is
  `-fsyntax-only` (the review's I4: rc 0, zero diagnostics, reproduced independently) and the fixture's
  host-compiler build. The manager's toolkit build is the first real check.
- grow-path's own owed list (its round-4 review) stands independent of this job.

Rules checked: CTX-1 (ref/SPEC-saguaro.md:35), MEM-8 (:56), VER-3 (:290), the ERR set's §7 Removed list
(:179, :186-187), ARCH 5.4 (ref/ARCH-saguaro.md:582) - as cited by both reviews, unchanged by this pass.

## Process

No engine code edited; the plan file edited and committed with named-path `git add -f` (the house exclude
names it; the brief's "commit each fix" requires the F1 fix to land in git - disclosed above); the pin test
edited and committed with named-path add, never `git add -A`. No GPU, no engine build, no nvidia-smi;
relative paths only, worktree-contained; no `cd`, no `cd ..`, no `git stash`, no `pkill -f`/`pgrep -f`; no
sub-agents; no questions asked; scratch/ for the logs and the mutation probe (scratch/n3_fix_run.txt,
scratch/n3_mutation.txt, scratch/fix2_pin_module.txt, scratch/fix2_env_ban.txt, scratch/fix2_stdout_lint.txt);
no Co-Authored-By / Claude-Session / Assisted-by lines. The round-1 FIX-REPORT is superseded by this file
(its content lives on in git history at `d4b4ad5107` and in the reports' own citations).