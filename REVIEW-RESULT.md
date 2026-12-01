# Review (round 2) - L2 Ling-3.2-air: pause, stack print, saved conversations (base 79c236a23..771730f6e)

MERGE-WITH-NITS

Scope: `git diff 79c236a23bd0c81a315c735bde6ee645b8a344ac..HEAD` (11 files, +781/-291) - the three steps plus
the previous review round (79c236a..eff85f49e, verdict FIX-FIRST) and its four fix commits, all in this range.
Code read, not edited; the plan's CPU modules re-run at HEAD (below); nothing was run on a card.

## Round-1 findings: all resolved

1. HIGH (`keep_args` first-vs-last) - fixed in 3e8659bfd, verified independently here:
   `scratch/review2-keep-args-check.py` replays the module's exact lists through the live `keep_args`
   (saguaro.py:4353-4371) - 12/12 ok: `test_a_setup_again_keeps_the_users_choices`' old
   `[... --restore-dir <default>, ..., --restore-dir /r]` now keeps `/r` at one occurrence, `test_the_config`'s
   rerun keeps the default with no churn, a single hand folder still replaces it, the dangling-`--restore-dir`
   and absent-flag cases are safe. The LAST rule matches the engine's own loop (ling_main.cu:1708 is a plain
   assignment in the arg chain, so the last occurrence wins on the wire). `--restore-dir`/`--restore-dir-max-mb`
   were already in LING_KEPT_FLAGS (saguaro.py:10090-10092). The module itself was not run here (not a module
   the plan names) - the manager's CPU run should see 33 OK (1 skip).
2. MEDIUM (snapshot cache RAM) - fixed in b2d54b510: `ling::sys::restore_snapshot_ram_bytes`
   (ling_restore.hpp:704-712) counts states + convs + MLA lat/kpe + index - checked field-by-field against
   `RestoreSnapshotData` (ling_restore.hpp:47-56: `mla_lat` bytes, `mla_kpe` uint16 words, matching the
   multipliers). The serve loop counts it at startup for the disk-loaded points (ling_main.cu:1003) and on every
   push (:1041-1059): oldest evict first past the budget (:1055-1058), one deeper than the whole budget stays
   disk-only, said once (:1042-1050); the `max_snaps == 0` guard at :1026 precedes the eviction loops, so no
   pop of an empty deque. The unmeasured path (avail_after == 0) keeps the old count-only rule (:975).
   READY words unchanged.
3. LOW (one prefix rule, newest wins the tie) - fixed in 8fa425b70: `pics_match_prefix` / `deepest_prefix_snap`
   now in ling_restore.hpp:715-741; the skip is `sp.tokens.size() < best_len`, so an equal-depth later match
   replaces the earlier (newest wins), and both serve sites call it (ling_main.cu:1149/:1153 reuse, :1282
   cut-read keep). The tie unit test passes here.
4. LOW (CPU unit tests) - fixed in 3d9018f57: `test_default_restore_dir` (tests/ling_unit_test.cpp:338) and
   `test_prefix_snap_rule_and_ram_bytes` (:356) - 14 PASS here. Non-tautological by construction: the tie case
   needs `< best_len`, and the old `<= best_len` skip returns the older entry.
   Findings 4 (unread `pause_keep`) and 6 (handler precedent) stand as round 1 accepted them; nit 7's report
   line refs spot-checked against HEAD (READY :994, cut-read :1277-1299, trace :41-62/:1594-1597,
   default_restore_dir ling_restore.hpp:696, saguaro.py:10161) and match.

## New findings (none blocking)

1. LOW - `keepread` can still be said where no read can be kept (ling_main.cu:994). The word is conditioned on
   `max_snaps > 0 || !rdir.empty()`, but `push_snap` refuses everything when `max_snaps == 0` (:1026) - disk
   included - so on a PC with a restore folder (now the step-3 default, written into every config by
   saguaro.py:10161) but no measured snapshot headroom, READY says `keepread` while the cut-read keep at
   :1282 can never find a point. No regression (base READY said `stop pause` and server.py:1602 already sets
   `keeps_stopped_read` from `pause`), and it is the sibling of the report's open question 3 (an unwritable
   folder says the word too, before the first save fails); but with the default folder this corner is now the
   norm on low-RAM PCs. Gate the word on `max_snaps > 0`, or let the disk persist run when only slots fail.
2. LOW - the stdin reader now starts after the disk load (ling_main.cu:994-1010, base had `in.start()` right
   after READY at 79c236a23:929-930). READY still prints first, so the driver may send its first GEN while the
   engine is loading up to the 2 GiB restore-folder cap with nobody draining stdin; the driver's write blocks
   for that (bounded) time before the reader starts. Move `ServeLines::start()` back before the load (the load
   touches no `in` state) or print READY after it.
3. INFO - `pause_keep` is stored and reset but never read (ling_main.cu:632/:652/:1093): documented as landing
   as a plain pause because every full read already snapshots its prompt (:1309). Accepted as round 1 finding 4;
   the server's first-slice `keep` (server.py:2560-2570) therefore behaves as a plain pause on Ling, which is
   what the comment at :627-629 says it does.
4. INFO - `keep_args`' last-occurrence rule is shared by the other four callers (saguaro.py:7030, :7625,
   :9257, :9782). The engine loops checked (ling_main.cu:1618-1726, engines/qfn generate.cpp:2955,
   src/program/generate.cpp:5488) all assign each occurrence, so the last is the effective value everywhere;
   only a config that named a kept flag twice could see a setup-again keep a different value than before.
5. INFO - no test reads Ling's READY words or the PAUSE wire (grep: neither serve/test_server.py nor tests/
   cite `keepread` or Ling pause), so the wire/keep behaviour is covered only by the card list below. With the
   no-GPU rule that is inherent; a driver-side test that feeds the engine's READY line into the Engine parser
   would close the words part cheaply on the next round.

## Checks (brief)

- Behaviour OFF unchanged: a serve run with `--restore-dir ""` or no snapshot headroom prints READY byte-
  identical to base (:994 emits `READY <ctx> stop pause` when both are empty/zero), the cancelled-read path
  clears + resets as before when `deepest_prefix_snap` finds nothing (:1291-1297), `push_snap` refuses as
  before, and the pause stderr lines fire only when a PAUSE was received (:1288/:1295/:1570). Non-serve paths
  gain only the fatal handler, which restores SIG_DFL and re-raises (:59-60), so exit codes and the server's
  death handling are unchanged; the watchdog's `::_exit(3)` path (ling_main.cu:908) never enters it.
- Locks/threads/stdout: no new mutexes; ServeLines' `mu` is still taken once per thread with no nesting;
  `stop`/`wrap`/`pause`/`pause_keep` are atomics reset per request (:1090-1093) like `stop`/`wrap` before;
  only the main thread writes stdout, and every new log line goes to stderr after the DONE flush (:1570-1572).
- PAUSE wire: the solo driver sends exactly `PAUSE` / `PAUSE keep` (server.py:2565-2570 - `rid` only when
  `multi`, which Ling's READY never says); the parser matches exactly those (ling_main.cu:651-656); `can_pause`
  comes from the `pause` word (:1599) as before.
- Generated file: the range touches neither `serve/` nor `engines/` (empty `git diff --stat`), so
  serve/qfn_engine.py stayed generator-owned; nothing in the diff requires a re-extract.
- No paths outside the repo, no secrets: the diff's added absolute paths are only test fixtures
  (`/models/...`, `/m/...` in ling_unit_test.cpp) and the generic `<model folder>` prose; 15 commits carry no
  Co-Authored-By / Claude-Session / Assisted-by trailers.

## What ran here (CPU only, one module at a time; logs under scratch/)

| what | result | log |
| --- | --- | --- |
| `ninja saguaro-ling` (sm_75, scratch/l2-cfg) | rc=0, up to date (no code commit after 3d9018f57; "no work to do") | review2-engine-build.log |
| `ninja ling_unit_test ling_mv_heads_test ling_gu_clamp_test` | rc=0 | review2-tests-build.log |
| `ling_unit_test` | 14 PASS, `ALL ling_unit_test PASSED`, rc=0 | review2-unit-test.log |
| `ling_mv_heads_test` | `ALL ling_mv_heads_test PASSED`, rc=0 | review2-mv-heads-test.log |
| `ling_gu_clamp_test` | `480 cases (0 types not run), 0 results differ from ggml-cpu's dot - OK`, rc=0 | review2-gu-clamp-test.log |
| `python -m unittest serve.test_server` (venv, mock engine) | Ran 197, OK, rc=0 | review2-test-server.log |
| `tools/check_hip_compat.py` over the changed sources | rc=0, mappings complete | review2-hip-compat.log |
| `py_compile` saguaro.py, tools/test_setup_ling.py, tools/hip_syntax_check.py, serve/server.py | clean | console |
| keep_args replay (this review) | 12 checks, 0 failures | review2-keep-args-check.py |

## Left to the manager (never run here - no GPU work was done)

Built but NOT run in scratch/l2-cfg: `ling_kernels_test`, `ling_mixed_gu_test`, `ling_mv_heads_parity_test`.

1. The report's card list, unchanged and still valid: (1) end-to-end pause through a Ling config - READY line
   `READY <ctx> stop pause keepread`, the `ling pause:` stderr lines on read/answer cuts, no
   `ERR unsupported command 'PAUSE'`, continuation PP with `reused` > 0; (2) the keep point exact - cut a
   >16K read, the same prompt resumes from the deepest cut mark, and a full multi-turn chat with cuts stays
   bit-identical to one without; (3) the default folder - `.lingrp` files appear under
   `<model folder>/saguaro-ling/restore-points` after the step-3 config runs, a restart reuses them, the 2 GiB
   cap evicts oldest first, `--restore-dir ""` writes nothing; (4) `kill -SEGV` shows the trace and the exit
   code survives; (5) L0's owed card tests (mv_heads_parity first, kernels, mixed_gu, end-to-end gen);
   (6) the two-GPU cut-and-continue equals the single-GPU answer.
2. CPU items this review could not run under the plan's module list: `python -m unittest tools.test_setup_ling`
   (expect 33 OK, 1 skip with the two touched assertions) and the rest of the serve suite
   (`serve/test_new_engines_ui.py` - report open question 5: the config now always carries `--restore-dir`).
3. The HIP syntax check the step-4 arm enabled (report step 4: `tools/hip_syntax_check.py --rocm <toolchain>
   --ggml <llama.cpp> --arch gfx1100/gfx1201 src/ling/*.cu src/hy4/ds4/ds4_iq_cpu.cpp`) - CPU work, no card,
   no ROCm copy on this box.
