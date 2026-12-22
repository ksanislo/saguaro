# FIX-REPORT-foreign-saves-keep

Fixes for REVIEW-RESULT.md (the re-review after the FIX cycle, verdict MERGE-WITH-NITS). That review
found **no FIX-FIRST ground** (F1 was fixed in f32b0a944 and verified), so the only work left was the
nits: N6 (the stale arch14 proposal wording) is fixed - the one cheap one; N1 and N4 are not changed,
with the reason each; the carried open question stays the manager's design call. This report replaces
the previous FIX-REPORT.md (the last cycle's is preserved in its commit, 2343b9471). Every change is
committed on `saguaro/q1-foreign-saves-keep`; nothing pushed (the manager's job). No BLOCKED.md:
nothing required is blocked - N1 is a non-blocking nit the plan does not require and that both review
cycles placed with the manager.

CPU only throughout - no card touched, no GPU test run here (they are listed at the end).

## Findings -> what changed or why not

### FIX-FIRST - none

The review's FIX-FIRST section is empty: F1 (`ondisk-formats.md:190`) is fixed (f32b0a944) and its
repo-wide sweep found no remaining doc line claiming QFN saves are dropped at start. Nothing to fix.

### N1 - no server text for the two new wire events (`serve/qfn_engine.py:846`) - NOT CHANGED (the brief forbids the only available edit)

`session_event_text` maps `deleted`/`foreign` but has no line for the new `kept_aside` / `moved_back`
events (emitted at `session_dir.cpp:289,346`), so they get no human-readable server line - unknown
events return `None`. They still ride the event log.

The brief forbids editing `serve/qfn_engine.py` by hand and names `engines/qfn/serve/server.py` +
`tools/saguaro/extract_qfn_engine.py` as the source and generator - and **neither exists in this
worktree** (re-verified this cycle: `engines/qfn/serve/` is absent; no `extract_qfn_engine.py` exists
anywhere in the tree at HEAD). This cycle established *why* they are absent: commit 3b064de7d
(an ancestor of HEAD, 2026-12-05, "QFN: serve/qfn_engine.py is the source; delete Strata's dead
server") deliberately deleted `engines/qfn/serve` and the generator and made `serve/qfn_engine.py`
the directly-edited source - the file's own header (`serve/qfn_engine.py:1-3`) says "This file is the
source: edit it directly", and `tools/lint/err_lint.py:48-51` calls it the "hand-edited source".

So the brief's rule is inoperable here as written, and the only way to add the two lines is the edit
the brief forbids ("never hand-edit serve/qfn_engine.py"). Both review cycles placed this with the
manager, the plan does not require it, and REPORT-foreign-saves-keep.md:105-111 already flags it.
Left to the manager; per the repo's current position the one-line follow-up goes directly into
`serve/qfn_engine.py` - a `kept_aside` / `moved_back` arm in `session_event_text` beside the `deleted`
arm at `:889-898`. Not a BLOCKED.md item: a non-blocking nit, not a required plan step. No commit.

### N4 - exists-then-rename is a TOCTOU (`session_dir.cpp:280`, `:339-340`) - NOT CHANGED (deliberate; the review agrees)

The review re-verified the window is moot: `open()` is single-threaded at start (the writer thread
begins at `:398`, after both the move-back and keep-aside phases) and the session dir has one owner
process. The atomic alternative (`link()`+`remove()` instead of `rename()`) fails on volumes without
hard-link support where `rename()` still works - switching would trade a moot race for a real failure
mode. The review's verdict is "Left as-is"; the previous cycle gave the same reason. Concurred; no
commit.

### N6 - the arch14 design-proposal doc's QFN wording is stale (`docs/design/arch14/D-handshake.md:69`, `:285-287`) - FIXED

Two places still described the pre-1.4 world:

- `:69` - the `profiles` row's "today's source it replaces" cell said today the server "says 'sessions
  reset' instead of letting files vanish" - false for QFN since 1.4, whose saves are kept aside, not
  dropped.
- `:285-287` - the B.3 migration-hook bullet said the QFN engine-version-bound digest
  (`engines/qfn/src/core/conversation_file.cpp:960`) "keeps its behaviour, declared" - inaccurate for
  the same reason (the review's exact complaint).

Reworded both the way `ondisk-formats.md`'s `:99`/`:190` rows were reworded (the F1 pattern) - the
identity binding stays, the drop does not:

> `:69` cell: nothing — today a mismatch is only answered at open(): QFN keeps the save aside instead
> of letting it vanish (foreign-saves-keep (1.4) moves it to `foreign/<identity>/` and restores it when
> the identity returns), the other engines' saves still vanish

> `:285-287` parenthetical: ... keeps its binding, declared — and since foreign-saves-keep (1.4) a
> mismatched QFN save is moved to `foreign/<identity>/` and restored when the identity returns, not
> dropped; "vanish silently" is the other engines' behaviour today).

The proposal's future-feature text (the `profiles.session` handshake field, the migration hook's
design) is otherwise untouched - it is a design document, and the review only asked that its QFN
wording stop contradicting 1.4. Commit `4d989a748`. One file, two places.

### Open question carried from the REPORT (not a finding, not changed)

A moved-back save keeps its original mtime, so one kept aside past the live area's 7-day `max_age`
default is removed by the live rule at the next `open()`. This follows the plan literally ("Keep the
existing LRU/age rules for the live area unchanged" / "restore as usual"); REPORT-foreign-saves-keep.md:98-104
flags it. A design call for the manager, not a defect against the plan - left untouched.

## Checks re-run after the fixes (CPU only; no card touched)

This cycle's change is docs-only (`4d989a748` touches one `.md` file), but the plan's checks were run
at the post-fix HEAD anyway. All under `scratch/`, one at a time:

1. **session_dir_test** (the plan's module): `cmake --build scratch/build-cpu --target
   session_dir_test` -> rc 0 (ninja: no work to do - the binary is up to date);
   `TMPDIR=scratch/tmpdir ctest --test-dir scratch/build-cpu -R ^session_dir_test$` -> **1/1 passed,
   6.63 s**; direct run from the worktree root: **224 checks passed**, rc 0, no temp left behind - the
   review's numbers confirmed. (One environment artefact: ctest runs the test with cwd = the build
   dir, so the relative `TMPDIR` resolves inside it; the empty `scratch/build-cpu/scratch/tmpdir` the
   review's run used was not on disk, and the first attempt aborted on the missing directory before
   any test code ran - recreated it, then the run above. Nothing to do with the branch's code.)
2. **CUDA sm_75 build**: incremental rebuild of the review's fresh dir `scratch/review2-cuda` (arch
   75, nvcc 13.1, the toolchain ggml - `third_party/llama.cpp` absent, as the REPORT says):
   `cmake --build scratch/review2-cuda --target saguaro-qfn` -> **rc 0** (ninja: no work to do),
   `qfn/saguaro-qfn` linked (117,792,024 bytes - identical to the review's). The fresh-dir build
   itself was verified twice at this exact HEAD by the review (f94016f5c: rc 0, 252 steps, no new
   warnings), and the only commit since is docs-only, so a full fresh re-build would prove nothing new.
   **Not run** - no card time (below).
3. **HIP syntax check**: `python3 tools/hip_syntax_check.py --rocm
   /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch
   gfx1201 -j 16` -> **rc 0** - "engines/qfn 264 of 264, ggml 56 of 56, models/ 17 of 17, runtime/ 6
   of 6, scratch 6 of 6, src/ 186 of 186, tests/ 75 of 75, tools/ 2 of 2 HIP compiles clean for
   gfx1201" (612 files; log `scratch/fix-hip.log`) - matches the review exactly.
4. **check_non_linux**: `python3 tools/check_non_linux.py --ggml-dir
   /data/llm/toolchains/llama.cpp-3cf03257` -> **rc 0**; stub syntax 15 of 17 compile, the two skips
   (`pool.cpp`, `generate.cpp`) are this box's missing headers (environmental, as the review says);
   backend definitions 642 declared / 564 called / all defined in CUDA, HIP, Metal (log
   `scratch/fix-nonlinux.log`).

## GPU / card work left to the manager (none run here, per the rules)

- This cycle's change is a docs reword - no code at all. (The branch's code is pure host code: no
  CUDA/HIP/Metal source touched; the HIP check compiles it clean, the sm_75 build links it.)
- `saguaro-qfn` (sm_75) is **built but not run**: on a card, start QFN with `--session-dir`, change
  the identity (a config/model change, or drop/re-add `--mtp`), confirm the saves move to
  `foreign/<identity>/` and back, and that the age/size caps remove the oldest with a line (the
  REPORT's list, unchanged).
- The full **CPU ctest suite** and the **GPU-linked ctest entries**; the **Metal build** and the Mac
  end-to-end (the reported 37-conversation / 61 GB case) - not buildable here.
- The **N1 one-line follow-up** (server text for `kept_aside`/`moved_back`) - wherever the manager
  places it; see the N1 section above for the exact spot.

## Commits

- `4d989a748` - N6: the arch14 D-handshake proposal's two QFN lines reworded (the binding stays, the
  drop does not).

(The earlier cycles' fixes - `f32b0a944` F1, `10d98374c` N2/N3/N5 - are in the history; this report
replaces the previous FIX-REPORT.md, preserved in `2343b9471`.)

No `git add -A`, no attribution lines, no push. Relative paths for every command except the checks'
own toolchain paths the brief names; build dirs, logs and temp under `scratch/`; test modules run one
at a time; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked.