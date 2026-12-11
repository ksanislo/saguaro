# loop-guard-repeats: REVIEW-RESULT

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff cb90505ea78a094e505ebac9670cd532de7a625f..HEAD` (4 commits: `f4061fcc94` serve/loop_guard.py,
`07dab50860` serve/test_loop_guard.py, `09284e27e7` CHANGELOG.md, `eb5ac83014` REPORT) against
PLAN-loop-guard-repeats.md and REPORT-loop-guard-repeats.md. Read-only review; no code edited. No correctness bugs
found; the nits below are notes for the record, none blocks the merge.

## Checklist (each item verified, not assumed)

- **Correctness - no bugs found.** Traced the new `collapse()` logic line by line
  (serve/loop_guard.py:605-683):
  - The keep-exception (`asked`/`q_at`, serve/loop_guard.py:606, 642, 645): the current turn `u` is recorded before
    the check but excluded by `j < u`; every turn index in `asked[k]` is an already-processed user turn or `-1`, and
    `q_at` holds an entry for both (`{-1: ""}` at serve/loop_guard.py:606, filled at :626) - no KeyError possible;
    `_answerless` only runs when `q` is truthy, so `seg >= 0` and the slice is in range.
  - The floor (`_answerless`/`pend`, serve/loop_guard.py:574-577, 617-623, 662-663, 671-674, 676-682): the flush at
    a user message happens before `pend`/`seg` are reset (:617 before :627), so it always judges the turn that just
    ended; the recorded `at` offset places a restored whole-out message at its position in the turn's span;
    `paras -= cut_n` is exact because an answerless turn's messages had all their content pieces cut; both flush
    sites carry the `q and` guard, so empty turns stay cut (item 2); the final flush (:676) covers a list ending
    mid-turn. The round-cut path records `pend` too (:662-663) - consistent.
  - `talk(k)` and `k in this` still cut unconditionally and are checked before the keep-exception
    (serve/loop_guard.py:645), so inside-one-answer repeats and loop talk are cut as ever; the old code's
    inside-message cut (via `seen`) is reproduced exactly.
  - Verified empirically, not just by reading: `scratch/verify_old_vs_new.py` (gitignored) runs the plan's case
    through the base commit's `collapse` (extracted with `git show`, loaded from scratch) and HEAD's. OLD: the
    3-asks case keeps 1 answer and orphans questions at turns 2 and 3 (paras=4); the 3-different-questions case
    keeps 1 answer and orphans 2 (paras=2). NEW: both keep all 3 answers, no orphans, `collapse` returns None.
    The item-2 shapes still cut under NEW (collapse non-None, inside-answer copy gone). Prefix stability
    (`collapse(msgs[:k])` a prefix of `collapse(msgs)` for every echoing k): no mismatches under either version.
- **Feature OFF: unchanged, byte-identical path.** The diff touches only `collapse()`'s body, its docstring, and the
  new `_answerless` helper - no module-level code, and `echoes()`, the generation-side guards
  (`LoopDetector`/`LoopGuard`/`ToolSafeGuard`) and the tool machinery are untouched. The only caller of `collapse()`
  in the tree is `server._collapse` (serve/server.py:7183), called only under `if on:` (serve/server.py:6611-6616),
  and it returns `messages` unchanged when `collapse` returns None (serve/server.py:7184-7185) - which is exactly
  the new "loop seen but nothing is a cuttable loop" outcome. With `SAGUARO_LOOP_GUARD=0` / `"loop_guard": false`
  the new code never runs.
- **Locks, threads, stdout.** No locks, threads or `print`s added in serve/loop_guard.py; `collapse()` stays a pure,
  single-threaded prompt construction. The `status_lock` and the one print in `_collapse` (serve/server.py:7186-7190)
  are pre-existing and unchanged - no nested acquire, no new output line to interleave.
- **Generated file.** `serve/qfn_engine.py` is not in the diff (git-verified) and contains zero references to
  `loop_guard`/`collapse`/`_answerless`/`ECHO_MIN` (grep count 0), so the generator path is not involved and none
  is owed. (`engines/qfn/serve/server.py` and `tools/saguaro/extract_qfn_engine.py` do not exist in this worktree -
  see nit 1.)
- **Tests really exercise the change.** Ran the plan's one test module, once, `nice -n 19
  /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_loop_guard`, CPU only, no GPU: **Ran 73 tests in 9.6s -
  OK** (the 67 existing plus the 6 new `RepeatedQuestions`), matching the report. The old-vs-new run above proves
  the two item-1 tests discriminate: the base commit's code fails them (answers cut, questions orphaned), so
  `test_the_same_question_asked_again_keeps_its_answer` and `test_a_cut_never_orphans_a_question` pin the fix; the
  three item-2 tests are regression guards that pass under both versions, pinning that the fix does not over-keep.
  The tests build their chats inline - no file I/O, no GPU, no mocks of the code under test.
- **No paths outside the repo, no secrets.** The only `/data/llm` string in the diff is the provenance comment in
  the test class docstring (serve/test_loop_guard.py:1033-1035) - documentation of why the case was rebuilt, no
  runtime access. No secrets/tokens/keys anywhere in the diff. `scratch/` is gitignored (.gitignore:22) and holds
  only the two probe scripts plus this review's `old_loop_guard.py`/`verify_old_vs_new.py`; the worktree is clean
  (`git status` empty).
- **Commits and changelog.** Four commits, each naming exactly one file (verified per-commit); no
  Co-Authored-By/Claude-Session/Assisted-by lines in any message. CHANGELOG.md:22-24 adds one bullet in a new
  `### Saguaro 1.3.6 (unreleased)` section above the tagged rc4 section - the credits link above it is intact
  (CHANGELOG.md:19, `github.com/` present; the diff is +4/-0, so the report's near-miss was indeed restored).

## Findings by severity

### Blocking

None.

### Nits / for the record (no action required to merge)

1. **REPORT-loop-guard-repeats.md:32-34** names `engines/qfn/serve/server.py` and
   `tools/saguaro/extract_qfn_engine.py` as "untouched", but neither path exists in this worktree (the qfn engine
   source is not checked out here). The conclusion - no generated file involved - is independently correct (see
   checklist above); only the report's wording overstates what is in the tree.
2. **serve/loop_guard.py:642** - `asked` records the turn of a paragraph even when that paragraph is cut, so a
   paragraph cut under Q2 can justify keeping it under a later Q2 repeat. Deliberate per the report's open question
   4 and consistent with the plan's rule ("the question asked again"); noted so the behaviour is on record.
3. **serve/loop_guard.py:617,676** - the `q and` floor guard resolves the plan's item-1b-vs-item-2 collision by
   keeping a single-paragraph answer to a *different* question (the cut is undone) rather than cutting it and
   orphaning the question. Defensible reading (the plan's "never leave a user turn without any answer text after
   it" is absolute), documented with a one-line rollback in the report's open question 2, and pinned by
   `test_a_cut_never_orphans_a_question` (serve/test_loop_guard.py:1078-1088). If the manager prefers those repeats
   cut, the report says exactly where to change.
4. **serve/loop_guard.py:647** - `cut_n += f == "content"` leans on bool-as-int; `if f == "content": cut_n += 1`
   would read clearer. Style only.
5. **serve/loop_guard.py:588,683** - `None` from `collapse()` now also means "a loop was seen but nothing of it is
   cuttable" (the keep/floor logic restored or kept everything), while the docstring's enumeration reads "no loop,
   nothing to leave out, or above COLLAPSE_MAX_CHARS". Behaviour is correct for every caller (None -> prompt as it
   is, serve/server.py:7184-7185; the `collapsed` counter rightly stays put); a clause in the docstring would keep
   the enumeration honest.
6. **serve/test_loop_guard.py:1033-1035** - the docstring's `/data/llm/bench` reference is a comment only; fine as
   provenance, flagged here solely because the brief lists "no paths outside the repo" as a check.

## GPU checks left to the manager

None owed: the change is pure-Python prompt construction, the test module ran CPU-only on the mock engines, and no
build step is involved. Optionally - as the report also suggests - a served-chat smoke on any card (ask the same
question three times, watch the model answer the last one) would confirm the fix end-to-end; nothing in the diff is
GPU-bound.

## What this review ran

- `nice -n 19 /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_loop_guard` - 73 tests, OK (one module,
  CPU only).
- `scratch/verify_old_vs_new.py` (gitignored) - base-vs-HEAD `collapse` comparison and prefix-stability probe on
  the plan's case shapes; results quoted under "Correctness" above.
- Read-only git/grep checks: diff contents, per-commit file lists, caller/gating trace in serve/server.py,
  serve/qfn_engine.py reference count, ignore/exclude status of scratch/ and this file.