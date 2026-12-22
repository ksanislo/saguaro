# REVIEW-RESULT-foreign-saves-keep

VERDICT: FIX-FIRST

Diff reviewed: `git diff 1929e4d48d9486c000e798cce12d943005587def..HEAD` (commits 8c3dfd664 code+tests,
7129a12e0 docs, b6030fe1b REPORT) against PLAN-foreign-saves-keep.md and REPORT-foreign-saves-keep.md.
The code and the tests are sound and every check the plan names passes (I ran all four myself, below).
FIX-FIRST on one ground only: the plan's docs item ("Update the docs that say saves are dropped ... or
wherever") is not fully carried out - one such doc line remains, in a file the docs commit already edited.

## Findings

### FIX-FIRST

- **F1 - a doc that says saves are dropped was not updated: `docs/design/arch14/ondisk-formats.md:190`.**
  The plan requires "Update the docs that say saves are dropped (docs/USING.md / SESSIONS or wherever)".
  `docs/design/arch14/ondisk-formats.md:190` (the "What drops a file" table) still says, for QFN:
  "QFN sessions bind the engine version in the config digest: **every engine bump drops every session, by
  design** | qfn | **Keep the behaviour**; declare it in the handshake so the server can say 'sessions
  reset' instead of letting files vanish". That is now false and contradicts the shipped change: the docs
  commit 7129a12e0 updated the *parallel* row for the very same fact (`conversation_file.cpp:960`) in the
  same file's earlier table - `docs/design/arch14/ondisk-formats.md:99` now reads "An engine bump no longer
  drops the sessions: foreign-saves-keep (1.4) moves them to `foreign/<identity>/`..." - and the section
  prose at `:87-90` too. Line 190 was missed. A required item missing is FIX-FIRST whatever the reason
  (REVIEW-BRIEF's binding rule). Fix: reword `:190` the way `:99` was reworded (the identity binding stays;
  the drop no longer does).

### Nits (non-blocking; none changes the verdict)

- **N1 - the two new wire events have no server text.** `serve/qfn_engine.py:846` (`session_event_text`)
  maps `deleted`/`foreign` (which the cap removals ride) but has no line for the new `kept_aside` /
  `moved_back` events (`serve/qfn_engine.py:846-899`: unknown events return `None`, so they get no
  human-readable server line; they still ride the event log). The plan does not require it and the REPORT
  flags it (`REPORT-foreign-saves-keep.md:105-111`). The coder's hands were tied: the harness rule's
  generator sources (`engines/qfn/serve/server.py`, `tools/saguaro/extract_qfn_engine.py`) do not exist in
  this worktree (verified), and the file's own header says "This file is the source: edit it directly".
  Manager may place a one-line follow-up.
- **N2 - age-cap line can print "0 days".** `engines/qfn/src/core/session_dir.cpp:1699`:
  `o_.foreign_max_age.count() / 24` is integer hours/24 - a `foreign_max_age` below 24 h says "0 days".
  Cosmetic; the default (336 h -> 14 days) is right.
- **N3 - size-cap line can print "0 MiB".** `engines/qfn/src/core/session_dir.cpp:1703-1704`: a cap below
  1 MiB prints "0 MiB". Cosmetic.
- **N4 - exists-then-rename is a TOCTOU.** `engines/qfn/src/core/session_dir.cpp:280` (move back) and
  `:339-340` (keep aside) check `fs::exists(dest)` then `fs::rename`, which on POSIX overwrites an existing
  destination. `open()` is single-threaded at start (the writer thread begins at `:398`, after both
  phases) and the session dir has one owner process, so the window is moot in practice; noted for
  completeness only.
- **N5 - the kept-aside summary is a batch summary.** `engines/qfn/src/core/session_dir.cpp:367-373`: a
  batch mixing a model-change file and a config-change file says "model and config fingerprints changed"
  though no single file changed both. A fair reading of the plan's one-line requirement; noted only.

### Verified clean (the brief's checks)

- **Correctness.** The identity reader (`session_dir.cpp:111-141`) mirrors the real header checks exactly:
  magics `STRSESS\x01` / `SAGSLOG\x01` match `conversation_file.cpp:51` / `session_log.cpp:75`; versions
  1/2 (session) and 3 (log) match `conversation_file.cpp:53-54` / `session_log.cpp:76`; model at +16,
  config at +24, `session_hash64(h, 56, 0)` at +56 match `conversation_file.cpp:1512-1515` and
  `session_log.cpp:414,449-455`. The folder name parse (`:44-53`) matches the `%016llx-%016llx` writer
  (`:39-43`, 33 chars, `s[16] == '-'`). A damaged/unknown file is deleted as before (`:333,350-355`), the
  q36 and stray-`.tmp` sweeps are untouched (`:297-317`).
- **Behaviour with the feature OFF unchanged.** There is no toggle - the plan makes the behaviour
  unconditional - but with no foreign files the new code only iterates a missing `foreign/` root (no
  side effect) and `cap_foreign_locked()` is a no-op; every file that used to be deleted still is, unless
  its identity is readable and foreign (the change itself). The live area's rules are untouched:
  `enforce_caps_locked()` is unchanged (`session_dir.cpp:379`), and `usage_locked()` counts only regular
  files directly in the dir, so `foreign/` sits outside the live cap and gets its own (default = the
  folder's cap, `:1678`) - exactly the plan's "size (default = the session dir's own byte cap)".
- **Locks / threads / stdout.** `cap_foreign_locked()` runs under `mu_` (taken at `:374`, called at `:380`)
  and takes no lock inside - no nested acquire of the non-reentrant `mu_`. The move-back (`:288-289`) and
  keep-aside (`:345-346`) phases lock `mu_` one at a time, before the writer/preload/reader threads start
  (`:398+`); all new `say()` lines happen in `open()` before any thread exists, so no stdout interleaving.
- **Generated file.** `serve/qfn_engine.py` is NOT in the diff - untouched, as required (and N1 above is
  the only place it would need a change, which the plan does not require).
- **Tests really exercise the change.** The replaced case ("foreign files are deleted", base
  `session_dir_test.cpp:291-293`) asserted the old behaviour the plan changes; the new block
  (`session_dir_test.cpp:293-486`) asserts the new one and would fail on the base code: kept aside with the
  one log line, moved back + restored on the matching identity, config-only change, the age cap (20-day-old
  goes, fresh stays, longer cap keeps it, the removal is said), the size cap (oldest goes, said), a
  half-moved set loads and both conversations restore, a damaged file is deleted. Net 201 -> 224 checks -
  no assertion weakened. The `fs::temp_directory_path()` use is this file's pre-existing pattern (base
  lines 147, 332, 367).
- **Other engines.** Verified the REPORT's claim: nothing under `src/` or `include/maya/` includes
  `strata/core/session_dir.hpp` (the maya-side mentions are comment-only, e.g.
  `include/maya/program/bg_writer.hpp:8-31` "a small engine-neutral copy"); IK2 keeps its own
  `load_folder` age/identity rule (`src/ik2/ik2_convs.hpp:292-294`). The plan allows listing them instead
  of porting, and REPORT-foreign-saves-keep.md:48-58 does exactly that.
- **No paths outside the repo, no secrets** in the diff; commits carry no Co-Authored-By / session lines.

## Plan conformance

| # | Plan item | Status |
|---|---|---|
| 1 | Foreign saves moved to `<session-dir>/foreign/<identity>/` (rename, no copy) | done (8c3dfd664, `session_dir.cpp:329-349`) |
| 2 | One log line "N saved conversations kept aside (identity changed: <what>)" | done (8c3dfd664, `session_dir.cpp:367-373`) |
| 3 | A later start with that identity moves them back and restores as usual | done (8c3dfd664, `session_dir.cpp:264-292`) |
| 4 | Kept-aside area capped by age (default 14 d) and size (default = the folder's cap), oldest first, log line on delete | done (8c3dfd664, `session_dir.cpp:1636-1709`, `session_dir.hpp:149-154`) |
| 5 | Live area's LRU/age rules unchanged | done (8c3dfd664; `enforce_caps_locked` untouched) |
| 6 | QFN: the one shared file for CUDA/HIP/Metal | done (8c3dfd664, `engines/qfn/src/core/session_dir.cpp`) |
| 7 | Other engines' session dirs: same rule if they share the code, else listed in REPORT | done (they do not share `SessionDir` - verified; listed in REPORT:48-58) |
| 8 | `session_dir_test` cases: kept aside, moved back on matching identity, age cap, size cap, crash mid-move (half-moved set loads) | done (8c3dfd664, `session_dir_test.cpp:293-486`; 224 checks pass) |
| 9 | Update the docs that say saves are dropped (USING.md / SESSIONS or wherever) | **missing** (USING.md:343-350 and ondisk-formats.md:87-90,99-100 done in 7129a12e0; `ondisk-formats.md:190` still says every engine bump drops every session - F1) |
| 10 | CHANGELOG 1.4.0 bullet | done (7129a12e0, CHANGELOG.md:94-101) |
| 11 | Check: CPU ctest | done - verified by me (below) |
| 12 | Check: CUDA sm_75 build (new dir) | done - verified by me (below) |
| 13 | Check: HIP syntax check | done - verified by me (below) |
| 14 | Check: check_non_linux | done - verified by me (below) |
| 15 | Commit per piece on the local branch (push is the manager's job) | done (8c3dfd664, 7129a12e0 on saguaro/q1-foreign-saves-keep) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not present in this worktree).

## Checks I ran myself (CPU only; no card touched)

Run one at a time, in order, all under `scratch/`:

1. **session_dir_test** (the plan's module): `cmake --build scratch/build-cpu --target session_dir_test`
   (ninja: no work to do - built at HEAD) then `ctest --test-dir scratch/build-cpu -R ^session_dir_test$`
   with `TMPDIR` pointed inside the worktree (the test uses `fs::temp_directory_path`; its pre-existing
   pattern): **1/1 passed, 6.87 s**; direct run: **224 checks passed**, rc 0, no temp left behind - the
   REPORT's numbers confirmed.
2. **CUDA sm_75 build, new dir** `scratch/review-cuda`: configured rc 0 (Ninja, Release,
   `-DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
   -DMAYA_ENABLE_CUDA=ON -DMAYA_NATIVE_EXPERTS=ON -DSAGUARO_QFN=ON
   -DSAGUARO_QFN_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257` - the worktree's
   `third_party/llama.cpp` is absent, as the REPORT says; the sanctioned toolchain dir stands in). Built
   `saguaro-qfn`: **rc 0**, 252 steps; `qfn/saguaro-qfn` linked (117,791,928 bytes - byte-identical size to
   the REPORT's), `session_dir.cpp.o` 428,240 bytes; only the pre-existing `iq_kernels.cu` warnings.
   **Not run** - no card time (below).
3. **HIP syntax check**: `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
   --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`: **rc 0** - "engines/qfn 264 of
   264, ggml 56 of 56, models/ 17 of 17, runtime/ 6 of 6, scratch 6 of 6, src/ 186 of 186, tests/ 75 of
   75, tools/ 2 of 2 HIP compiles clean for gfx1201" (612 files) - matches the REPORT exactly.
4. **check_non_linux**: `python3 tools/check_non_linux.py --ggml-dir
   /data/llm/toolchains/llama.cpp-3cf03257`: **rc 0** - stub syntax 15 of 17 compile, the two skips
   (`pool.cpp`, `generate.cpp`) are this box's missing headers (environment skips, as the REPORT says);
   backend definitions 642 declared / 564 called / all defined in CUDA, HIP, Metal.

## GPU / card work left to the manager (none run here, per the rules)

- The change is pure host code (no CUDA/HIP/Metal source touched; the HIP check compiled it clean).
- `saguaro-qfn` (sm_75) is **built but not run**: on a card, start QFN with `--session-dir`, change the
  identity (config/model change, or drop/re-add `--mtp`), confirm the saves move to `foreign/<identity>/`
  and back, and that the age/size caps remove the oldest with a line (the REPORT's list, unchanged).
- The full **CPU ctest suite** and the **GPU-linked ctest entries**; the **Metal build** and the Mac
  end-to-end (the reported 37-conversation / 61 GB case) - not buildable here.

## Open question carried from the REPORT (not a finding)

A moved-back save keeps its original mtime, so one kept aside past the live area's 7-day `max_age` default
is removed by the live rule at the next `open()`. This follows the plan literally ("Keep the existing
LRU/age rules for the live area unchanged" / "restore as usual"); the REPORT flags it (REPORT:98-104).
A design call for the manager, not a defect against the plan.