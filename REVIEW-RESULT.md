# REVIEW-RESULT-foreign-saves-keep (third review, at 2ee900551)

VERDICT: MERGE

Diff reviewed: `git diff 1929e4d48d9486c000e798cce12d943005587def..HEAD` on `saguaro/q1-foreign-saves-keep`
(8c3dfd664 code+tests, 7129a12e0 docs, b6030fe1b REPORT, c87916bee review 1, f32b0a944 F1 fix,
10d98374c nit fixes, 2343b9471 FIX-REPORT, f94016f5c review 2, 4d989a748 N6 fix, 2ee900551 FIX-REPORT)
against PLAN-foreign-saves-keep.md, REPORT-foreign-saves-keep.md and FIX-REPORT.md. Every claim below
was verified first-hand this round - the code read in full, the claims re-checked with my own greps and
runs, and all four plan checks re-run by me (CPU only, no card touched). Every plan item is done; no
required item is missing or deferred; no test was weakened (the replaced case asserted the delete
behaviour the plan changes; its 24 replacements assert the new one, 201 -> 224 checks). The previous
cycle's verdict was MERGE-WITH-NITS over N1/N4/N6: N6 (the last one that would have prompted a commit)
is fixed and verified (4d989a748), and what remains (N1, N4, the mtime question) are documented
no-actions both earlier cycles already placed with the manager - hence MERGE. No BLOCKED.md.

## Findings

### FIX-FIRST

None.

### Remaining nits / open items (no action required from the coder; placed with the manager)

- **N1 - the two new wire events have no server text** (`serve/qfn_engine.py:846` `session_event_text`).
  It maps `deleted`/`foreign` (which the cap removals ride) but has no arm for `kept_aside` /
  `moved_back` (emitted at `session_dir.cpp:289,346`); unknown events return `None`
  (`serve/qfn_engine.py:899`), so they get no human-readable server line (they still ride the event
  log). The plan does not require it - its logging item is the engine's own line, which is implemented.
  The coder's hands are genuinely tied, re-verified this round: the harness rule forbids hand-editing
  `serve/qfn_engine.py` and names `engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py`
  as source+generator - `engines/qfn/serve/` does not exist, no `extract_qfn_engine.py` exists anywhere
  in the tree, and commit 3b064de7d (ancestor, 2026-12-05) deliberately deleted both and made
  `serve/qfn_engine.py` the directly-edited source (its header `serve/qfn_engine.py:1-3`: "This file is
  the source: edit it directly"; `tools/lint/err_lint.py:48-51`: "hand-edited source"). The one-line
  follow-up (a `kept_aside`/`moved_back` arm beside the `deleted` arm at `:889-898`) is the manager's
  to place; FIX-REPORT.md:21-41 names the exact spot.
- **N4 - exists-then-rename is a TOCTOU** (`session_dir.cpp:280` move-back, `:339-340` keep-aside:
  `fs::exists(dest)` then `fs::rename`). Moot: `open()` is single-threaded at start - the writer thread
  begins at `:398`, after both phases - and the session dir has one owner process. The `link()`+
  `remove()` alternative fails on volumes without hard links where `rename` works; FIX-REPORT's reason
  to leave it is sound. Left as-is, concurred.
- **Open question carried from the REPORT (a design call, not a defect).** A moved-back save keeps its
  original mtime, so one kept aside past the live area's 7-day `max_age` default is removed by the live
  rule at the next `open()`. This follows the plan literally ("Keep the existing LRU/age rules for the
  live area unchanged" / "restore as usual"); REPORT-foreign-saves-keep.md:98-104 flags it. The 14-day
  foreign cap bounds only saves that are never moved back. Manager's call whether move-back should
  refresh the mtime.

### Verified clean (first-hand this round)

- **The identity reader mirrors the real header checks exactly** (`session_dir.cpp:117-141`): magics
  `STRSESS\x01` / `SAGSLOG\x01` match `conversation_file.cpp:51` / `session_log.cpp:75`; versions 1/2
  for session files (`conversation_file.cpp:53-54` `kVersion`/`kVersionSplit`, checked at `:1516`) and
  3 for the log (`session_log.cpp:76,454`); model at +16, config at +24, header hash at +56 equal to
  `session_hash64(h, 56, 0)` - the writers put them exactly there
  (`conversation_file.cpp:1011-1019`, `session_log.cpp:409-413`; the real readers check the same
  `conversation_file.cpp:1514-1515`). `SessionFileIdentity{model,config}` is the shared struct
  (`conversation_file.hpp:27-29`). The folder-name parse (`session_dir.cpp:103-112`: 33 chars, `s[16]
  == '-'`, both halves fully consumed) matches the `%016llx-%016llx` writer (`:96-100`).
- **The size-cap default is the folder's own freshly evaluated cap** (`session_dir.cpp:1668`):
  `cap_foreign_locked()` runs at `:380`, directly after `enforce_caps_locked()` at `:379`, which sets
  `cap_bytes_` via `make_room_locked` -> `cap_locked` (`:1586-1589`, `:1556-1575`) - as the plan says
  ("default = the session dir's own byte cap").
- **Locks / threads / stdout.** `cap_foreign_locked()` runs under `mu_` (lock_guard `session_dir.cpp:374`,
  call `:380`) and acquires nothing inside - no nested acquire of the non-reentrant `mu_`
  (`session_dir.hpp:396`). The move-back (`:271-294`) and keep-aside (`:329-349`) phases each lock
  `mu_` one at a time, and both run before the writer/preloader/reader threads start (`:398+`); every
  new `say()` line happens in `open()` before any thread exists - no stdout interleaving. `note_locked`
  calls match its signature `(what, tokens, bytes, ms, why)` (`session_dir.cpp:1440`).
- **Behaviour with no foreign files is unchanged.** No toggle (the plan makes it unconditional); with
  no `foreign/` the move-back loop iterates a missing root (error code set, empty, no side effect) and
  `cap_foreign_locked()` is a no-op (empty list, 0 <= cap, no removals, empty-folder sweep a no-op).
  The live area is untouched: `enforce_caps_locked()` (age/max_files/LRU) is not modified by the diff,
  and `usage_locked()` (`session_dir.cpp:1537-1546`) counts only regular files directly in the dir, so
  `foreign/` sits outside the live cap; the scan skips the `foreign/` directory itself (`:318`). The
  q36-log sweep (`:309-316`) and the stray-`.tmp` sweep (`:300-306`) are unchanged. A file whose
  identity cannot be read is deleted exactly as before (`:329-355`: the keep-aside branch requires a
  readable identity AND a non-runtime one; rename failure falls through to the old drop path).
- **Generated file untouched.** `serve/qfn_engine.py` is not in the diff (the diff's file list:
  CHANGELOG.md, FIX-REPORT.md, REPORT/REVIEW-RESULT, docs/USING.md, docs/design/arch14/{D-handshake,
  ondisk-formats}.md, session_dir.hpp/.cpp/_test.cpp).
- **Tests really exercise the change** (`session_dir_test.cpp:293-486`): the old single
  "foreign files are deleted" check (the behaviour the plan changes) is replaced by 24 checks - kept
  aside with the one log line (`:340-364`, exact string `:351`), moved back + restored via `fetch`
  (`:345-368`), config-only change kept aside and moved back (`:366-377`), the age cap (20-day-old
  goes, fresh stays, longer cap keeps it, the removal is said; `:379-401`), the size cap (oldest goes
  past `foreign_max_bytes`, said; `:403-437`), a half-moved set loads and both conversations restore
  (`:438-469`), a damaged file is deleted not kept aside (`:470-482`). The asserted log strings match
  the implementation's arms (`session_dir.cpp:368-370` single-kind arms unchanged by the N5 fix; the
  mixed arm "model and/or config" is not asserted by any single-kind test - grep-verified). Net +23
  checks; none weakened.
- **Other engines do not share `SessionDir`** - re-verified: no `#include` of `session_dir.hpp`
  anywhere outside `engines/qfn` (grep exit 1); every maya-side mention is a comment
  (`include/maya/program/bg_writer.hpp:8-43` - "a small engine-neutral copy"; `exit_save.hpp:5`);
  `docs/USING.md:397-400` records the separate save paths. The plan allows listing them instead of
  porting, and REPORT-foreign-saves-keep.md:48-58 does exactly that (naming IK2/DS4/GLM/MM3/Hy4's own
  delete paths).
- **Docs sweep.** No doc line left claiming QFN saves are dropped at start: the `:69` and `:285-287`
  D-handshake proposal lines (review 2's N6) are reworded accurately (4d989a748 - the binding stays,
  the drop does not, "vanish silently" is the other engines' behaviour), `ondisk-formats.md:87-91,
  96-97,187-190` and `USING.md:343-351` say the new behaviour, and the CHANGELOG 1.4.0 bullet
  (`CHANGELOG.md:94-101`) matches. `docs/WIRE.md:248` does not enumerate `sess_event` values, so the
  two new events need no wire-doc change.
- **No paths outside the repo, no secrets** in the diff (code, tests, docs, reports only; all read in
  full); no Co-Authored-By / Claude-Session / Assisted-by lines in any branch commit (grep-verified).

## Plan conformance

| # | Plan item | Status |
|---|---|---|
| 1 | Foreign saves moved to `<session-dir>/foreign/<identity>/` (same fs, a rename, no copy) | done (8c3dfd664, `session_dir.cpp:329-349`) |
| 2 | One log line "N saved conversations kept aside (identity changed: <what>)" | done (`session_dir.cpp:367-372`; pluralised; mixed-batch wording fixed 10d98374c) |
| 3 | A later start with that identity moves them back and restores as usual | done (`session_dir.cpp:264-294`; move-back precedes the scan, so they index and restore like any file) |
| 4 | Foreign area capped by age, default 14 days | done (`session_dir.hpp:151` `foreign_max_age{24*14}`; `session_dir.cpp:1656-1667`) |
| 5 | Capped by size, default = the session dir's own byte cap | done (`session_dir.hpp:152` `foreign_max_bytes=0` -> `cap_bytes_`, `session_dir.cpp:1668`, freshly evaluated at `:379-380`) |
| 6 | Oldest first, with a log line when it deletes | done (size cap sorts oldest-first `session_dir.cpp:1670-1679`; one line per kind `:1687-1699`; unit tiers fixed 10d98374c) |
| 7 | Existing LRU/age rules for the live area unchanged | done (`enforce_caps_locked` untouched by the diff; `usage_locked` leaves `foreign/` outside the live cap) |
| 8 | QFN: the one shared file for CUDA/HIP/Metal | done (`engines/qfn/src/core/session_dir.cpp` is the shared file; header note `session_dir.hpp:5-8`; the HIP check compiles it, the sm_75 build links it) |
| 9 | Other engines' session dirs: same rule if they share the code, else listed in REPORT | done (they do not share `SessionDir` - re-verified, comment-only mentions; listed REPORT:48-58) |
| 10 | Test: kept aside | done (`session_dir_test.cpp:340-364`) |
| 11 | Test: moved back on the matching identity | done (`:345-368` model, `:366-377` config-only; both restore) |
| 12 | Test: the age cap | done (`:379-401`: 20-day-old goes, fresh stays, longer cap keeps it, said) |
| 13 | Test: the size cap | done (`:403-437`: oldest goes past `foreign_max_bytes`, said) |
| 14 | Test: crash mid-move (rename atomic per file; half-moved set still loads) | done (`:438-469`: one file in the dir + one in `foreign/` -> both move back and restore) |
| 15 | Update the docs that say saves are dropped (USING.md / SESSIONS or wherever) | done (7129a12e0: USING.md:343-351, ondisk-formats.md; the missed :190 row fixed f32b0a944; the D-handshake lines fixed 4d989a748; my sweep found no stale line left) |
| 16 | CHANGELOG 1.4.0 bullet | done (7129a12e0, `CHANGELOG.md:94-101`) |
| 17 | Check: CPU ctest | done - re-run by me (below) |
| 18 | Check: CUDA sm_75 build (new dir) | done - re-run by me, fresh dir `scratch/review3-cuda` (below) |
| 19 | Check: HIP syntax check | done - re-run by me (below) |
| 20 | Check: check_non_linux | done - re-run by me (below) |
| 21 | Commit per piece on the local branch; CPU only, no card time | done (8c3dfd664 code+tests, 7129a12e0 docs, then the review-cycle commits on `saguaro/q1-foreign-saves-keep`; not pushed - the manager's job; no card used anywhere) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not present in this worktree).

## Checks I ran myself (CPU only; no card touched)

Run one at a time, in order, under `scratch/`:

1. **session_dir_test** (the plan's module): `cmake --build scratch/build-cpu --target
   session_dir_test` -> rc 0 (ninja: no work to do; the binary is newer than every source - the two
   commits since the last code build are docs-only). `TMPDIR=scratch/tmpdir ctest --test-dir
   scratch/build-cpu -R '^session_dir_test$'` -> **1/1 passed, 6.61 s**. Direct run from the worktree
   root: **224 checks passed**, rc 0, `scratch/tmpdir` empty afterwards - the REPORT/FIX-REPORT numbers
   confirmed.
2. **CUDA sm_75 build, fresh new dir** `scratch/review3-cuda`: configured rc 0 (Ninja, Release,
   `-DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
   -DMAYA_ENABLE_CUDA=ON -DMAYA_NATIVE_EXPERTS=ON -DSAGUARO_QFN=ON
   -DSAGUARO_QFN_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257` - the worktree's
   `third_party/llama.cpp` is absent, as the REPORT says, so ggml comes from the sanctioned toolchain,
   the same `--ggml` the HIP check uses). Built `saguaro-qfn`: **rc 0**, 252 steps; `qfn/saguaro-qfn`
   linked (**117,792,024 bytes** - identical to the FIX-REPORT's); `session_dir.cpp.o` compiled with no
   warning or error. Every warning line in the log (287) is in a pre-existing kernel file under
   `src/kernels/cuda/` - the branch touches no `.cu`/`.cuh` (diff-verified) and zero warnings mention
   `session_dir`. **Not run** - no card time (below). Log: `scratch/review3-cuda-build.log`.
3. **HIP syntax check**: `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
   --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`: **rc 0** - "engines/qfn 264 of
   264, ggml 56 of 56, models/ 17 of 17, runtime/ 6 of 6, scratch 6 of 6, src/ 186 of 186, tests/ 75 of
   75, tools/ 2 of 2 HIP compiles clean for gfx1201" (612 files) - matches the REPORT and FIX-REPORT
   exactly. Log: `scratch/review3-hip.log`.
4. **check_non_linux**: `python3 tools/check_non_linux.py --ggml-dir
   /data/llm/toolchains/llama.cpp-3cf03257`: **rc 0** - stub syntax 15 of 17 compile, the two skips
   (`pool.cpp`, `generate.cpp`) are this box's missing headers (environmental skips, as the REPORT
   says); backend definitions 642 declared / 564 called / all defined in CUDA, HIP, Metal. Log:
   `scratch/review3-nonlinux.log`.

## GPU / card work left to the manager (none run here, per the rules)

- The change is pure host code (no CUDA/HIP/Metal source touched; the HIP check compiled it clean, the
  sm_75 build linked it). No new GPU test was added.
- `saguaro-qfn` (sm_75) is **built but not run**: on a card, start QFN with `--session-dir`, change the
  identity (a config/model change, or drop/re-add `--mtp`), confirm the saves move to
  `foreign/<identity>/` and back, and that the age/size caps remove the oldest with a line.
- The full **CPU ctest suite** and the **GPU-linked ctest entries**; the **Metal build** and the Mac
  end-to-end (the reported 37-conversation / 61 GB case) - not buildable here.
- The **N1 one-line follow-up** (server text for `kept_aside`/`moved_back`), wherever the manager places
  it - FIX-REPORT.md:39-41 names the exact spot (`session_event_text`, beside the `deleted` arm).

## Process notes

This review wrote only this file (REVIEW-RESULT.md) and committed it (named-path `git add`, the house
pattern); no code, doc or report edited. Every check above was run by me this round, not taken on the
FIX-REPORT's word. Relative paths for every command except the checks' own toolchain paths the brief
names; build dirs, logs and temp under `scratch/`; the test module run one at a time; no GPU test
binary, engine or nvidia-smi run; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no
questions asked; no attribution lines; no `git add -A`; no push (the manager's job). No BLOCKED.md: no
required step is blocked - the only thing left undone (N1) is a non-blocking nit the plan does not
require, whose one available edit the harness rule forbids and whose sources are absent, verified.