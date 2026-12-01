# Review - L2 Ling-3.2-air: pause, stack print, saved conversations (base 79c236a23..eff85f49e)

FIX-FIRST

Scope reviewed: `git diff 79c236a23bd0c81a315c735bde6ee645b8a344ac..HEAD` (8 files, +324/-23) against
`PLAN-l2-ling-server-parity.md` and `REPORT-l2-ling-server-parity.md`. Code read, not edited; the plan's CPU
test modules re-run (below); nothing was run on a card.

## Findings

### 1. HIGH - the diff breaks tools/test_setup_ling.py; the report's pass claim for it is wrong

Step 3 writes `--restore-dir <model folder>/saguaro-ling/restore-points` into **every** Ling config
(saguaro.py:10158). `test_a_setup_again_keeps_the_users_choices` simulates the user's own folder by
**appending** a second pair to the written config's args (tools/test_setup_ling.py:523), and `keep_args`
(saguaro.py:4353) reads the **first** occurrence: `v = old[old.index(flag) + 1]` (saguaro.py:4360) finds the
setup-written default, sees it equals the new value, keeps it and drops the user's `/r` - the untouched
assertion at tools/test_setup_ling.py:532 (`== "/r"`) then fails. Reproduced by replaying the real
`keep_args` source on the test's exact lists (scratch/review-keep-args-check.py): kept
`['--cpu-threads 12']`, `--restore-dir` stays the default. At base this passed (no default was written, so
`/r` was the only occurrence). The report's open question 1 ("the manager's CPU run should see 33 OK
(1 skip) again") is therefore wrong - that run sees a FAIL. The module was never run here or by the coder
(not plan-named), which is how this slipped. Fix either way: make the test change the written entry's value
in place (that is the real user-edit case), or make `keep_args` prefer the last occurrence.

### 2. MEDIUM - with the folder now on by default, RAM held by in-memory snapshots can blow the measured headroom: the budget counts no MLA-row bytes

`max_snaps` is sized from `model.kda_snapshot_bytes()` (ling_main.cu:965-976), which counts only the KDA
state + conv bytes (ling_model.cu:4852-4860). But every `push_snap` passes
`persist_disk || !rdir.empty()` as `include_mla` (ling_main.cu:1046), and with `restore_dir` non-empty -
now the default for every serve run (ling_main.cu:1755) - that is always true, so every snapshot also
carries the per-token MLA rows (ling_model.cu:4888-4894: n_tok x (lat row + kpe) x n_mla_layers, the
dominant term on long prompts) while the deque is capped by COUNT (<=24, ling_main.cu:1053), never by
bytes. At base with no folder, only the cut-mark snapshots (:1248, `persist_it`) carried MLA rows; the
full-read (:1313) and every answer-end (:1562) snapshot was KDA-only. Now each of the up-to-24 snapshots
can be many times the `snap_bytes` the `avail_after` headroom (ling_main.cu:966-974) was measured with -
against the plan's own house rule ("context not in use costs nothing", elastic memory). Results are
unaffected (host RAM only), but the estimate should include the MLA term or cap by bytes; the report does
not mention this growth that its default introduces.

### 3. LOW - `deepest_prefix_snap` picks the OLDEST of two equal-length prefix matches; the reuse rule picks the newest

ling_main.cu:1029 skips `sp.tokens.size() <= best_len` (first-found wins a tie) while the normal reuse loop
at :1151 uses `> best_len` (last-found wins). Token content of a tie is forced equal by the prefix match,
but the `pics` filter (:1031) can tie with different snapshot states; a cut read then stands at the older
state where the next request (live mismatch) would have restored the newer. Align the tie rule with :1151.

### 4. LOW - `pause_keep` is parsed, stored and reset, never read (ling_main.cu:632, :652, :1087)

Deliberate per the report ("what the snapshot at every full read's end already is", ling_main.cu:624-632,
:986-987), and the engine never distinguishes `PAUSE` from `PAUSE keep`. Acceptable as documented wire
parity with the hy4/GLM words, but it is dead state in this engine.

### 5. LOW - no automated test exercises any of the new engine paths

Nothing in tests/ or serve/ reads Ling's READY words or drives PAUSE/cut-read (the report admits it,
REPORT:52-53); `serve/fake_solo_parity_engine.py:20` still prints `READY 8192 stop pause` without `keepread`
and `serve.test_server`'s mocks print `READY 4096 stop`. The re-run CPU unit tests cover the OS layer,
mv_heads and the gate/up clamp - not `serve_loop`, `deepest_prefix_snap` or `default_restore_dir`. Only the
manager's card list (REPORT "What a card test must check" 1-3) exercises them. `default_restore_dir`
(ling_restore.hpp:695) and the prefix rule are pure enough for a CPU unit test; worth one before the next
round. This is also the gap that let finding 1 through.

### 6. INFO - fatal handler is unconditional and the keep-path restore can throw outside the try; both match existing precedent

The SIGSEGV/BUS/ABRT/FPE/ILL handlers (ling_main.cu:41-62, registered :1598-1601) are installed for every
run, not gated on serve - QFN does exactly the same (engines/qfn/src/program/generate.cpp:2833-2846,
:2851-2853); the copy is faithful, keeps exit-code semantics (`SIG_DFL` + `raise`), leaves the SIGINT/SIGTERM
handler (:889-890) and the watchdog's `_exit(3)` (:908) untouched, and the non-async-signal-safe caveat is
copied with it (:47-50). The keep branch's `model.restore_kda_snapshot(sp)` (ling_main.cu:1289) sits outside
the request's try block and can throw (ling_model.cu:4909-4923) - but the base reuse path at :1160 has the
identical exposure, and disk points are validated at load; not a regression.

### 7. NIT - the report's file:line references drifted from HEAD (written before commit a531d0362)

"flags reset at every request start (:1061-1064)" -> ling_main.cu:1084-1087; "cut marks ... pushed at
ling_main.cu:1236" -> :1241-1248; "the snapshot every full read takes at its end (:1289)" -> :1313;
"struct comment :601-609" -> :624-632; "ServeLines (:595)" -> :618; the skip-save log lines ":1010-1013,
:1040-1043" -> ling_main.cu:996, :1049-1051. The substance of each claim checks out.

## What checks out (with evidence)

- **The PAUSE wire**: `PAUSE` / `PAUSE keep` are consumed on the stdin thread before the queue
  (ling_main.cu:651-656), so the base symptom (`ERR unsupported command` from :1080) cannot recur; the
  strings are exactly what `pause()` writes for a solo engine (serve/server.py:2568-2570), and `can_pause`
  / `keepread` are read as READY words (serve/server.py:1599, :1611-1613) - Ling was already believed to
  keep stopped reads at base (:1602, the word `pause` predates this diff), the engine just lied; now it
  doesn't. `pause`/`stop` flags arm atomics only, land through the existing `stop` the prefill stop_flag
  (ling_model.cu:3467, :3790/:3910/:3918/:4019) and the decode tick (ling_main.cu:1389) watch, and are
  reset per request (:1084-1087). DONE/PP wire format unchanged (:1279, :1571).
- **The read-keep**: `deepest_prefix_snap` (:1023-1037) mirrors the normal reuse rule (:1147-1157) - strict
  prefix plus the same pics rule; the keep point is always a completed snap boundary, never the dirty
  mid-block abort position; `restore_kda_snapshot` (ling_model.cu:4903-4949) is the same restore the reuse
  path uses, and it sets `mtp_tokens_`/`rope_delta_`/`images_` consistently with `live_tokens = sp.tokens`;
  a cut before the first restore point falls back to the base clear+reset (:1295-1300); prefill error paths
  return before the branch (:1251-1275), unchanged.
- **The answer-keep**: on cancel the committed model state equals `live_tokens` in both decode loops - plain
  (:1402-1414) and speculative (`commit_window` then pushes, :1508-1509) - the last emitted-but-uncommitted
  token is excluded in base and HEAD alike, so the continuation's prefix match and `reused` are consistent.
- **Feature OFF**: `--restore-dir ""` plus a machine without snap headroom prints the base's
  `READY %d stop pause` byte-identically (:988 prints `keepread` only when `max_snaps > 0 || !rdir.empty()`
  - no word lies, the ik2 rule serve/server.py:1656-1658 cites); cut reads then clear+reset exactly as
  before; the two new stderr lines fire only on an actual `pause`; non-serve runs never get the default
  folder (:1755).
- **Locks / threads / stdout**: no new mutexes; control lines are handled on the stdin thread before
  `mu` is taken (ling_main.cu:647-664) - no nested acquire of the non-reentrant lock; flags are atomics;
  stdout has one writer, and every new message goes to stderr after the DONE's `fflush`
  (:1292-1300, :1574-1576) - no line interleaving with the protocol. Moving `ServeLines.start()` after
  READY + the disk-point load changes nothing (bytes sit in the pipe; the driver speaks only after READY).
- **Generated file**: `serve/qfn_engine.py`, `serve/server.py` and `engines/` are not in the diff at all
  (read-only, per the report) - nothing bypassed `tools/saguaro/extract_qfn_engine.py`.
- **Step 4 prep**: the `src/ling` arm (tools/hip_syntax_check.py:43-45) mirrors the CMake target's defines
  (`MAYA_DS4_IQ_ONLY DS4_IQ_MIN_FORMS MAYA_LING_SWIGLU`, CMakeLists.txt:1174) and its include order with
  src/ling first (CMakeLists.txt:1167); `execinfo.h` is guarded `__linux__` and is not a CUDA header, so
  `tools/check_hip_compat.py`'s scan (CUDA names/headers only) stays green as the coder reported.
- **Setup paths**: the engine default folder == the config folder (ling_restore.hpp:695-697 vs
  saguaro.py:10158 with `home = gguf.parent`, saguaro.py:10288); a hand-set `--restore-dir` wins via the
  pre-existing `LING_KEPT_FLAGS` (saguaro.py:10087-10089) - for single-occurrence configs, the real-world
  case (finding 1 covers the duplicate case); missing folders are created at first save
  (ling_restore.hpp:342), unwriteable ones skip with the existing log line; docs/LING.md section 7 matches
  the behaviour.
- **Repo/secrets/trailers**: no path outside the repo and no secret appears in the diff; `git log` bodies
  carry no Co-Authored-By / Claude-Session / Assisted-by lines; `scratch/` is not committed.

## What this review ran (CPU only, one module at a time, all under scratch/)

| what | result | log |
| --- | --- | --- |
| `ninja -n` over the four targets in `scratch/l2-cfg` | up to date at eff85f49e ("no work to do") | console |
| `scratch/l2-cfg/ling_unit_test` | `ALL ling_unit_test PASSED`, rc=0 | scratch/review-unit-test.log |
| `scratch/l2-cfg/ling_mv_heads_test` | `ALL ling_mv_heads_test PASSED`, rc=0 | scratch/review-mv-heads-test.log |
| `scratch/l2-cfg/ling_gu_clamp_test` | 480 cases, 0 differ from ggml-cpu (AVX1 rows), rc=0 | scratch/review-gu-clamp-test.log |
| `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_server` | Ran 197, OK, rc=0 | scratch/review-test-server.log |
| `keep_args` replay on the test's lists (finding 1) | user's `/r` dropped - assertion :532 would fail | scratch/review-keep-args-check.py |

## Left for the manager (never run here - they touch a card, or the ROCm copy this box lacks)

All of REPORT "What a card test must check": 1 the end-to-end pause (`READY ... stop pause keepread`, the
`ling pause:` log lines, no `ERR unsupported command`, continuation `reused` > 0), 2 the keep point
bit-identical to an uncut run (cut >16K prompt at a mark, resend; below-first-mark cut loses as before),
3 the default restore points (folder fills with `.lingrp`, restart reuses, 2 GiB cap, `""` writes nothing),
4 `kill -SEGV` shows the `saguaro: FATAL signal 11` trace with the death code intact, 5 L0's owed
`ling_mv_heads_parity_test` / `ling_kernels_test` / `ling_mixed_gu_test` / end-to-end generation, 6 the
two-card cut-and-continue; plus the HIP syntax check on gfx1100/gfx1201 (needs `--ggml` passed explicitly,
REPORT open question 4). Add to the list: `python -m unittest tools.test_setup_ling` - expect the finding-1
FAIL until step-3's interaction with `keep_args` is fixed.
