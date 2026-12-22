# REVIEW-RESULT-foreign-saves-keep (re-review after the FIX cycle)

VERDICT: MERGE-WITH-NITS

Diff reviewed: `git diff 1929e4d48d9486c000e798cce12d943005587def..HEAD` (commits 8c3dfd664 code+tests,
7129a12e0 docs, b6030fe1b REPORT, c87916bee the previous FIX-FIRST review, f32b0a944 the F1 fix,
10d98374c the nit fixes, 2343b9471 FIX-REPORT) against PLAN-foreign-saves-keep.md,
REPORT-foreign-saves-keep.md and FIX-REPORT.md. The previous review's one FIX-FIRST ground (F1, the
stale `docs/design/arch14/ondisk-formats.md:190` row) is fixed and verified; the three nit fixes (N2/N3/N5)
are correct and the tests' exact strings still hold. Every check the plan names passes under my own runs
(all four, below; CPU only, no card touched). No required item is missing or deferred.

## Findings

### FIX-FIRST

None. The F1 docs row (`ondisk-formats.md:190`) now reads "An engine bump no longer drops the sessions:
foreign-saves-keep (1.4) moves them to `foreign/<identity>/` ..." (commit f32b0a944, verified), matching
the parallel `:99` row. A repo-wide sweep found no remaining doc line claiming QFN saves are dropped at
start (the only "sessions reset" mentions left are the arch14 design-proposal doc, N6 below).

### Nits (non-blocking; none changes the verdict)

- **N1 - the two new wire events have no server text** (carried from the previous review, still open).
  `serve/qfn_engine.py:846` (`session_event_text`) maps `deleted`/`foreign` (which the cap removals ride)
  but has no line for `kept_aside` / `moved_back`; unknown events return `None`, so they get no
  human-readable server line (they still ride the event log). The plan does not require it. The coder's
  hands are genuinely tied: the harness rule forbids editing `serve/qfn_engine.py` by hand and names
  `engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py` as source+generator - I verified
  both are absent from this worktree (`engines/qfn/serve/` does not exist; `tools/saguaro/` has no
  `extract_qfn_engine.py`). Manager may place a one-line follow-up where those sources live.
- **N4 - exists-then-rename is a TOCTOU** (carried, deliberately not fixed). `session_dir.cpp:280`
  (move back) and `:339-340` (keep aside) check `fs::exists(dest)` then `fs::rename`. The window is moot:
  `open()` is single-threaded at start (the writer thread begins at `:398`, after both phases) and the
  session dir has one owner process. FIX-REPORT's reason for not switching to `link()`+`remove()` (fails
  on volumes without hard links where `rename` works) is sound. Left as-is.
- **N6 - the arch14 design-proposal doc's QFN wording is now partly stale** (new, minor).
  `docs/design/arch14/D-handshake.md:69` and `:285` still describe the handshake `profiles` field as how
  the server says "sessions reset" instead of letting files vanish, and `:285` says the QFN
  engine-version-bound digest "keeps its behaviour, declared". That is a proposal document for a future
  feature, not a doc saying saves are dropped today (the plan's docs item targets the latter, and
  `ondisk-formats.md` - the doc that did say it - is fixed), but the "keeps its behaviour" phrasing is
  now inaccurate for QFN. An optional follow-up reword for the manager; not required by the plan.
- **Open question carried from the REPORT (not a finding).** A moved-back save keeps its original mtime,
  so one kept aside past the live area's 7-day `max_age` default is removed by the live rule at the next
  `open()`. This follows the plan literally ("Keep the existing LRU/age rules for the live area
  unchanged" / "restore as usual"); REPORT-foreign-saves-keep.md:98-104 flags it. A design call for the
  manager, not a defect against the plan.

### Verified clean (the brief's checks, first-hand this round)

- **The fixes themselves.** F1: `ondisk-formats.md:190` reworded (f32b0a944, diff read). N2: the age line
  now prints whole days only when the cap is a whole number of days, else hours
  (`session_dir.cpp:1698-1701`) - the default 336 h still says "14 days". N3: the size line has the GiB /
  MiB / KiB / bytes tiers (`session_dir.cpp:1705-1708`). N5: the mixed-batch arm says "model and/or
  config fingerprints changed" (`session_dir.cpp:368`); the tests' exact-string assertions
  (`session_dir_test.cpp:351`, `:375`) use the unchanged single-kind arms ("model fingerprint changed" /
  "config fingerprint changed") - grep-verified, they hold.
- **Correctness (re-checked at HEAD).** The identity reader (`session_dir.cpp:111-141`) mirrors the real
  header checks: magics `STRSESS\x01` / `SAGSLOG\x01` match `conversation_file.cpp:51` /
  `session_log.cpp:449`; versions 1/2 (session, `conversation_file.cpp:53-54`) and 3 (log,
  `session_log.cpp:76,454`); model at +16, config at +24, `session_hash64(h, 56, 0)` at +56 match
  `conversation_file.cpp:1512-1515` and `session_log.cpp:414,450`. The folder-name parse
  (`session_dir.cpp:95-104`, 33 chars, `s[16] == '-'`) matches the `%016llx-%016llx` writer
  (`:90-94`). `cap_foreign_locked()` reads `cap_bytes_`, which `enforce_caps_locked()` ->
  `make_room_locked()` -> `cap_locked()` sets just before it (`session_dir.cpp:1574`, called at `:379`
  before `:380`) - the "default = the folder's own cap" is the freshly evaluated one, as the plan says.
- **Behaviour with the feature OFF unchanged.** No toggle (the plan makes it unconditional); with no
  foreign files the new code only iterates a missing `foreign/` root (no side effect) and
  `cap_foreign_locked()` is a no-op. The live area's rules are untouched (`enforce_caps_locked` unchanged);
  `usage_locked()` counts only regular files directly in the dir, so `foreign/` sits outside the live cap.
- **Locks / threads / stdout.** `cap_foreign_locked()` runs under `mu_` (lock_guard at `session_dir.cpp:374`,
  call at `:380`) and takes no lock inside - no nested acquire of the non-reentrant `mu_`. The move-back
  (`:288-289`) and keep-aside (`:345-346`) phases each lock `mu_` one at a time, before the writer/preload/
  reader threads start (`:398+`); all new `say()` lines happen in `open()` before any thread exists - no
  stdout interleaving.
- **Generated file.** `serve/qfn_engine.py` is NOT in the diff - untouched, as required.
- **Tests really exercise the change.** The replaced case asserted the old delete behaviour the plan
  changes; the new block (`session_dir_test.cpp:293-486`) asserts the new one: kept aside with the one log
  line, moved back + restored on the matching identity, config-only change kept aside and moved back, the
  age cap (20-day-old goes, fresh stays, longer cap keeps it, the removal is said), the size cap (oldest
  goes, said), a half-moved set loads and both conversations restore, a damaged file is deleted. 224
  checks pass; none weakened.
- **Other engines.** Verified the REPORT's claim: nothing under `src/` or `include/maya/` includes
  `strata/core/session_dir.hpp` (grep-clean; the maya-side mentions are comment-only, e.g.
  `include/maya/program/bg_writer.hpp:8-14`). The plan allows listing them instead of porting, and
  REPORT-foreign-saves-keep.md:48-58 does exactly that.
- **No paths outside the repo, no secrets** in the diff (it touches only repo files); commits carry no
  Co-Authored-By / Claude-Session / Assisted-by lines (grep-verified).

## Plan conformance

| # | Plan item | Status |
|---|---|---|
| 1 | Foreign saves moved to `<session-dir>/foreign/<identity>/` (rename, no copy) | done (8c3dfd664, `session_dir.cpp:329-349`) |
| 2 | One log line "N saved conversations kept aside (identity changed: <what>)" | done (8c3dfd664, `session_dir.cpp:367-373`; mixed-batch wording fixed in 10d98374c) |
| 3 | A later start with that identity moves them back and restores as usual | done (8c3dfd664, `session_dir.cpp:264-292`) |
| 4 | Kept-aside area capped by age (default 14 d) and size (default = the folder's cap), oldest first, log line on delete | done (8c3dfd664, `session_dir.cpp:1636-1716`, `session_dir.hpp:149-154`; unit tiers fixed in 10d98374c) |
| 5 | Live area's LRU/age rules unchanged | done (8c3dfd664; `enforce_caps_locked` untouched) |
| 6 | QFN: the one shared file for CUDA/HIP/Metal | done (8c3dfd664, `engines/qfn/src/core/session_dir.cpp`) |
| 7 | Other engines' session dirs: same rule if they share the code, else listed in REPORT | done (they do not share `SessionDir` - re-verified; listed in REPORT:48-58) |
| 8 | `session_dir_test` cases: kept aside, moved back on matching identity, age cap, size cap, crash mid-move (half-moved set loads) | done (8c3dfd664, `session_dir_test.cpp:293-486`; 224 checks pass, re-run by me) |
| 9 | Update the docs that say saves are dropped (USING.md / SESSIONS or wherever) | done (7129a12e0: USING.md:343-350, ondisk-formats.md:87-91,99-100; the missed :190 row fixed in f32b0a944; sweep found no stale line left) |
| 10 | CHANGELOG 1.4.0 bullet | done (7129a12e0, CHANGELOG.md:94-101) |
| 11 | Check: CPU ctest | done - verified by me (below) |
| 12 | Check: CUDA sm_75 build (new dir) | done - verified by me, fresh dir (below) |
| 13 | Check: HIP syntax check | done - verified by me (below) |
| 14 | Check: check_non_linux | done - verified by me (below) |
| 15 | Commit per piece on the local branch (push is the manager's job) | done (8c3dfd664, 7129a12e0, f32b0a944, 10d98374c on saguaro/q1-foreign-saves-keep; not pushed - the manager's job) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not present in this worktree).

## Checks I ran myself (CPU only; no card touched)

Run one at a time, in order, all under `scratch/`:

1. **session_dir_test** (the plan's module): `cmake --build scratch/build-cpu --target session_dir_test`
   (ninja: no work to do - the tree is up to date at HEAD; binary newer than the sources) then
   `TMPDIR=scratch/tmpdir ctest --test-dir scratch/build-cpu -R ^session_dir_test$`: **1/1 passed,
   6.71 s**; direct run: **224 checks passed**, rc 0, no temp left behind - the REPORT's numbers
   confirmed.
2. **CUDA sm_75 build, fresh new dir** `scratch/review2-cuda`: configured rc 0 (Ninja, Release,
   `-DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
   -DMAYA_ENABLE_CUDA=ON -DMAYA_NATIVE_EXPERTS=ON -DSAGUARO_QFN=ON
   -DSAGUARO_QFN_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257` - the worktree's
   `third_party/llama.cpp` is absent, as the REPORT says). Built `saguaro-qfn`: **rc 0**, 252 steps;
   `qfn/saguaro-qfn` linked (117,792,024 bytes - identical to the FIX-REPORT's); `session_dir.cpp.o`
   compiled with no warning or error (the only warnings are the pre-existing kernel ones). **Not run** -
   no card time (below).
3. **HIP syntax check**: `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
   --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`: **rc 0** - "engines/qfn 264 of
   264, ggml 56 of 56, models/ 17 of 17, runtime/ 6 of 6, scratch 6 of 6, src/ 186 of 186, tests/ 75 of
   75, tools/ 2 of 2 HIP compiles clean for gfx1201" (612 files) - matches the REPORT and FIX-REPORT.
4. **check_non_linux**: `python3 tools/check_non_linux.py --ggml-dir
   /data/llm/toolchains/llama.cpp-3cf03257`: **rc 0** - stub syntax 15 of 17 compile, the two skips
   (`pool.cpp`, `generate.cpp`) are this box's missing headers (environment skips, as the REPORT says);
   backend definitions 642 declared / 564 called / all defined in CUDA, HIP, Metal.

## GPU / card work left to the manager (none run here, per the rules)

- The change is pure host code (no CUDA/HIP/Metal source touched; the HIP check compiled it clean, the
  sm_75 build linked it).
- `saguaro-qfn` (sm_75) is **built but not run**: on a card, start QFN with `--session-dir`, change the
  identity (a config/model change, or drop/re-add `--mtp`), confirm the saves move to `foreign/<identity>/`
  and back, and that the age/size caps remove the oldest with a line (the REPORT's list, unchanged).
- The full **CPU ctest suite** and the **GPU-linked ctest entries**; the **Metal build** and the Mac
  end-to-end (the reported 37-conversation / 61 GB case) - not buildable here.

## Process notes

This re-review wrote only this file (REVIEW-RESULT.md); no code, doc or report edited. Every check above
was run by me this round, not taken on the FIX-REPORT's word. Relative paths for every command except the
checks' own toolchain paths the brief names; build dirs, logs and temp under `scratch/`; the test module
run one at a time; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked;
no attribution lines; no `git add -A`; no push (the manager's job). No BLOCKED.md: no required step is
blocked - the only thing left undone (N1, server text for the two new events) is a nit the plan does not
require and the previous review already placed with the manager.