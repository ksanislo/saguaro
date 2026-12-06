# REVIEW-RESULT — saguaro/q1-int-133, diff e5150222706d099517e7ca3e62d399fc6e90acc2..HEAD (1010a1084)

MERGE-WITH-NITS

Reviewed 2026-12-05, read-only, CPU-only host (nothing that touches a card was run; the GPU
batch is listed at the end for the manager). The diff is 71 files, +5249/-431: the int-133
integration merged onto dev 1.3.4 (`cf4a397e9`, prior-session work whose review-133 findings
were already fixed in `ca009c6a3`), the pa10 read-beat merge (`b30ed8835`), two hand-written
fix commits (`981b4f8dc` auto slot-cap defaults, `ed5a3b062` read-ahead byte cap), and the
REPORT (`1010a1084`). Checked against PLAN-int-133.md and REPORT-int-133.md; every report
claim I could check holds (details under each check below). No correctness bug found; the
findings are one stale doc row, three nits, and notes for the follow-up work the report
correctly leaves open.

## Findings

### MINOR

1. `docs/FEATURES.md:486` — the "[contract] Folder cap (disk-following)" row still says
   `SAGUARO_GLM_SLOT_GB` = 16 fixed, `SAGUARO_DS4_SLOT_GB` = 16 fixed, `MM3_SLOT_GB` = 64
   fixed, `SAGUARO_IK2_SLOT_GB` = 64 fixed (four "no —" cells). Since `981b4f8dc` all four
   default to auto (the disk decides), i.e. they now follow the contract the row says they
   lack. Ken's ruling (PLAN-int-133.md:97 "Docs rows updated") updated the SETTINGS.md rows
   (:117, :1908) and HY4-FLASH.md:114-115 but missed this one. Docs-only; one row to fix.

### NIT

2. `serve/qfn_engine.py:4162` — stale comment: "the engine caps it (SAGUARO_DS4_SLOT_GB,
   2 here, 16 in the engine)"; the engine default is auto now, not 16. Flagged by the report
   (open question 2), which also leaves the `setdefault("SAGUARO_DS4_SLOT_GB", "2")`
   (`:4157`, `:4165`) overriding the engine's auto default on the server-run DS4 path as the
   manager's call — verified as described: it is a deliberate small per-run cap and a config
   or the shell still wins over it.
3. `include/maya/program/read_beat.hpp:57` — `last_t_` (rid → last beat time) gains one entry
   per rid and is never erased: a long-running server accumulates an entry per request for the
   engine's whole life (~50-100 B/rid). The belt and rate-limit logic itself is correct
   (:37-47, per-rid limit, belt resets on a new rid or `new`, `done` never walks back). Suggest
   erasing a rid's entry when its read ends (the engines know) or bounding the map.
4. `tests/restore_test.cpp:285-333` (`test_read_ahead_cap`) — covers the mechanism well
   (refusal at the cap, held at the cap not past it, `Deferred::release` holds the cap-blocked
   item, take frees room and reposts, the reposted read lands and releases; I traced the
   implementation against every assertion and they hold), but not: the repost after a FAILED
   read (`restore.hpp:319-325` drop path → `:325`), the repost after `forget()`
   (`:295-302`), and that `take`'s own post is uncapped (`:283-284`). Small gaps.

### NOTE (for the follow-up work, not defects of this diff)

5. MAJOR (e) part 2 / wiring — a liveness gap to close when the cap is wired into the
   engines: the cap is dormant today (no engine calls `set_cap` — verified across `src/`), but
   once wired, a cap-blocked request in `Deferred` (MM3 `mm3_main.cpp:1812-1813`, DS4
   `ds4_main.cpp:2734`) progresses only when a take/forget/land event frees room
   (`restore.hpp:342-351` fires only from `take` :280, `forget` :301, `land` :325). If `held_`
   sits at the cap on landed read-ahead no live request will take — a request cancelled between
   release and take, or a slot kept but never revisited — the deferred request waits
   indefinitely (MM3's loop keeps polling at `mm3_main.cpp:1995-2004`). GLM degrades gracefully
   (its `pending` skip and `restore_wait_pending` check only `in_flight`,
   `generate.cpp:4221`, `:5313-5317`, so a cap-blocked request is admitted and reads its own
   file through `take`'s uncapped synchronous path — the design's stated behaviour), and GLM's
   speculative want (`generate.cpp:3977`, "the bytes wait for whoever takes that file") is
   exactly the pinned-byte case. The wiring work should forget a cancelled request's read-ahead
   (or let a waiting request's read preempt read-ahead / post over the cap once it is the only
   waiter). Also `take` can post a path still in `cap_blocked_` (`restore.hpp:283-284`),
   leaving a stale entry — self-correcting (the next `repost_blocked`/`want` clears or
   re-inserts it; it only defers other waiters for the same path, which are correctly waiting
   on that same read); at most a wasted stat and one map entry.
6. The plan's open items are correctly left to the manager with analysis that checks out
   (REPORT "Left to the manager"): full sm_75/sm_61 builds (host-bound); MAJOR (e) part 2
   (STOP dropping a deferred request — the analysis at `mm3_main.cpp:273-282`, `:1812`,
   `:2004` matches the code I read); plan item 5 (GLM/DFlash error-exit window commits — the
   self-healing analysis is verified: `win_pipe_begin` drops an uncommitted provision with
   keep=1 at the next begin, `glm_window.cu:1659-1664`, and `win_prov_commit` is idempotent,
   `:2049-2053`, so the reviewer's fix is a refinement, not a leak fix); Ken's ledger and
   llama-swap guarantee rulings (PLAN-int-133.md:99-115 — no ledger code exists anywhere in
   the tree; correctly scoped as its own task); push and the card batch.

## Checks (per the brief)

- **Correctness bugs**: none found. `cap_setting` (session_cap.hpp:145-150) matches Ken's
  ruling: unset → `def_gib` (0 here = auto), `"auto"` → 0 = the disk decides, an explicit
  number caps, an explicit ≤0 → `kNone` = off (`Folder::off()` :188, `cap_of` :63-80). All
  five engines wire it consistently (GLM `generate.cpp:1436`/`:1581`, DS4 `ds4_main.cpp:994`/
  `:1438`, Hy4 `hy4_main.cpp:827`/`:915`, MM3 `mm3_main.cpp:514`/`:758` — `mm3::env` prepends
  `SAGUARO_` (`mm3_env.hpp:9-11`), IK2 `ik2_main.cu:14362`/`:14557`); the setup writes no
  fixed `*_SLOT_GB` (verified: `saguaro.py` writes `--session-dir-gib auto`/`0` for QFN and
  `*_SLOT_DIR` only). `held_` accounting is consistent across land/take/forget
  (`restore.hpp:277`/`:298`/`:316`; `land` adds only what it keeps, `:311` continues first).
  The beat's belt/rate-limit is correct and the server's per-rid belt (`server.py:2280-2288`)
  catches any walk-back across interleaved rids. `drop_flag` (`saguaro.py:5260-5270`) replaces
  the cap's `--session-dir-gib auto` instead of appending a second value (the ca009c6a3 fix;
  the dangling-flag-at-end edge is unreachable from the setup's own writes). The merge's
  prior-session fixes are all in: the four `restores.in_flight || landed` busy marks
  (`generate.cpp:1736-1737` incl. the `slot_exit_clock` protection :1713-1717/:5686,
  `ds4_main.cpp:1143`, `mm3_main.cpp:574`, `ik2_main.cu:14399`), the seq_grow fix in BOTH
  `slot_load` overloads (`glm_fast_path.cu:10332`, `:10653`), the post-save room counting a
  background write's `.tmp` once (`generate.cpp:1845-1858`), the THINK_CLOSED `reclose` gate +
  anthropic `late_close` skip (a37c32aed), and the ds4_pool one-caller-at-a-time lock
  (`ds4_pool.hpp:54-64`, `:143-144`).
- **Feature OFF unchanged (byte-identical paths)**: verified. The read-ahead cap defaults to 0
  and gates every new path (`want` :264 `if (cap_ && ...)`, `repost_blocked` :343
  `if (!cap_) return`, `cap_blocked_` always empty → `Deferred::release` :373 behaves exactly
  as before); no engine calls `set_cap`. The late-close parser path is gated on
  `self.late_close`, default False (`frontend.py:1655`, `:2037-2058`). The pa10 merge is
  purely additive (`cf4a397e9..b30ed8835`: 652 insertions, 0 deletions — every existing engine
  line stays byte-identical; lenient `startswith` consumers ignore an RHB line, e.g.
  `tools/ds4/slot_keep_test.py:149-203`). The cap-default change only affects runs with saves
  on (the ruling's intent); runs without a slot folder never read the cap.
- **Locks / threads / stdout interleaving**: no nested acquire of a non-reentrant lock.
  `ReadBeat`: one `mu_` around belt + rate-limit + a single `printf` + `fflush`
  (`read_beat.hpp:36-52`); the GLM batched path takes `pp_mu` → ReadBeat's `mu_`
  (`generate.cpp:2361-2369`) and nothing takes them in the reverse order; a beat is one printf
  call under stdio's FILE lock, so it cannot interleave mid-line with the engines' other stdio
  writers; the beat threads (GLM's Reader, DS4/Ling progress callbacks) are the same threads
  that already print the PP line beside it. `Restores`: serve-thread-only state (documented
  :237-238); `Pool::mu_` is taken sequentially only (`live_paths` :180-187, `find` :131-136;
  `read_ahead`/`repost_blocked` call them one at a time, no re-entry). `ds4_pool`'s new
  `call_mu_`: try_to_lock → lock, no self-deadlock, consistent `call_mu_` → `mu_` order, the
  warning prints once. `_route` puts outside `_routes_lock` (`server.py:2038-2042`).
- **Generated file**: `serve/qfn_engine.py` +1 line in the merge ("stray" reason,
  `session_event_text`) is exactly the change 7729ceb06 regenerated from the then-source
  `engines/qfn/serve/server.py`; dev's `e8fe38481` deleted the generator
  (`tools/saguaro/extract_qfn_engine.py`) and `engines/qfn/serve/` (verified absent), making
  `serve/qfn_engine.py` the source — the standing regenerate rule is stale for this tree, as
  the report documents (REPORT-int-133.md:41-46). The C++ companion (stray `.tmp` purge,
  `engines/qfn/src/core/session_dir.cpp:167`) and its tests came in with the merge;
  `session_dir_test` 174 checks pass at HEAD. Nothing in the diff hand-edits a generated file
  against its source.
- **Tests exercise the change**: yes. `test_read_ahead_cap` (restore_test.cpp:285-333)
  exercises the cap end-to-end (gaps: NIT 4); `session_cap_test` 97/97 pins `cap_setting`;
  `read_beat_test` covers the line format, per-rid rate limit, belt and the warm no-print;
  `serve.test_server`'s GlmLateClose (231 tests OK at HEAD) covers the THINK_CLOSED/late-close
  gates; `SessionSaves` + `test_session_saves` cover `drop_flag`; the ik2 merge resolution is
  covered by `test_setup_ik2` (passes, incl. the kept `SAGUARO_IK2_SLOT_DIR` assertion).
- **No paths outside the repo, no secrets**: scanned every added line of the diff. The only
  absolute paths are the REPORT's own worktree references, doc placeholders (`<install>/...`),
  and a pre-existing test-fixture constant (`tools/test_setup_qfn.py` LiveT4Parity's expected
  args, `/opt/llm/var/...`; the diff only adds `--session-dir-gib auto` to the expected list).
  No credential-like strings.

## Tests re-run here (CPU only, one module at a time — all pass)

C++ (the plan's tests.yml lines and hand-compiled modules, built per tests.yml/CMakeLists):
`restore_test` ok (4 engines, -Wall -Wextra -Werror clean, incl. the new cap case);
`session_cap_test` 97/97; `read_beat_test` OK; `exit_save_test` ok; `prompt_chunks_test` ok
(6 engines); `session_dir_test` 174 checks; `session_log_test` 77 checks; `glm_verify_commit_test`
6 cases; `glm_memory_test` ok; `ds4_cpu_prepare_rows_test` + stub ok; `ds4_read_group_test` ok;
`ling_unit_test` ALL (with the merge's new -Iinclude line); `hy4_tp_summer_test` PASS;
`ds4_serve_wire_test` ALL; `mm3_serve_wire_test` ALL; `ds4_pool_test` 5000 all passed;
`mm3_state_gate_test` ok; `ik2_tier_test` ok.

Python (venv, TMPDIR inside the worktree): `serve.test_read_rate_beats` 17 OK;
`serve.test_read_rate` 35 OK; `serve.test_read_rate_per_second` + `_replay` + `_true` 28 OK;
`serve.test_ds4_reclose` 9 OK; `serve.test_server` 231 OK; `tools/test_setup_qfn` 187 OK
(1 skip); `tools/test_setup_qwen4` + `test_setup_ik2` 169 OK; `tools/test_setup_mm3` +
`test_setup_hy4` 70 OK; `tools/test_settings_doc` + `test_models_doc` + `test_api_doc` 15 OK;
`tools/check_hip_compat.py` rc 0; `tools/check_pre75.py` rc 0; `py_compile` clean on
`serve/server.py`, `serve/qfn_engine.py`, `saguaro.py`. I did not re-run the whole 92-module
serve suite here (the plan's one-process run previously timed out under box load); the
coder's 92/92 log is in the worktree (`scratch/serve-suite.log`), and the two commits after
that run (`981b4f8dc`, `ed5a3b062`) touch no `.py` file (verified with `git show --stat`), so
the result holds at HEAD — and I re-ran the modules covering the changed behaviour.

## GPU tests left to the manager (none run here)

From the plan's "Card tests needed" and the report's list:

- GLM: disk take-back of a 30K+ slot (the seq_grow fix), SLOT_FAST save + exit save under the
  cap, late close on /v1/chat and /v1/messages streams, `glm_verify_commit` on card; plus the
  MAJOR (e) part-2 STOP-while-a-read-is-pending, and the item-5 provisional-window error-path
  commit smoke (if carried).
- DS4: background restore read + cap with a read in flight; exit saves; STOP while a read is
  pending (MAJOR (e) part 2).
- MM3: same as DS4 + QUIT with running requests (saves-exit A2); + STOP-while-a-read-pending.
- Hy4 / IK2 / Ling: save under cap, restart restores, exit save budget; Ling `.tmp` purge at
  start; with the new auto defaults, each engine's folder cap resolving to the disk-decides
  value and an explicit `*_SLOT_GB` still capping; the `hy4_kernels_test` model-sized
  `dfly_expand_keys` case (#1384).
- QFN (T4 + P40 sm_61): equal prompt chunks (p3), Mac F5 `.sessionlog` mapped read, pk1
  `q8_one_copy_parity` on P40, Qwen4 thinking stream (THINK_CLOSED gate) on OpenAI +
  Anthropic streams.
- HIP (mortar): smoke each engine on port 8091+ per the mortar protocol.
- pa10: one card smoke per engine that the web graph shows a long read live (the RHB beats).
- Builds (plan item 1): the full sm_75 build of the merged tree, and the sm_61 QFN build (this
  host's CUDA dropped Pascal; needs an older toolkit, e.g. mangonel's 12.9).
- Push `saguaro/q1-int-133` (no upstream configured), then the card batch.