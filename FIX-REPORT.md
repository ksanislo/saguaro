# FIX-REPORT - C1 card checks, REVIEW-RESULT findings (branch saguaro/q1-c1-card-checks)

Ten findings, ten fixes, one commit each (c89568235..b31b948ec on top of the report commit 9f96e4465).
All work stayed in tools/card_tests/ - no serve/, src/, engines/ or docs file touched, serve/qfn_engine.py
in no diff, no extract_qfn_engine.py run owed. CPU only: test_card_checks.py run one module at a time after
every fix (36 -> 44 tests, OK each time), py_compile clean on all five modules, no GPU touched.

## MEDIUM

1. Stale log/session evidence across re-runs (false PASS) - FIXED (c89568235).
   CardServer now takes its log marks at the FIRST start() (serve_mark / engine_mark = log_mark of
   serve.log and engine.log before the Popen) and answers read_serve_log() / read_engine_log() from them -
   the shipped log_mark/read_log pair, now actually used. restart() does NOT re-take the marks, so
   save_restore still sees its own run's save line (before the restart) and its own read-back line (after
   it) while the previous run's lines stay below the mark. pause.py, save_restore.py and elastic_start.py
   read through the marks instead of read_log(path) from byte 0. write_test_config clears out/sessions per
   run (layer_pause.sh's rm -rf, done with rmtree+mkdir since the folder must exist after): park_build's
   filler is deterministic, so turn 2 can no longer read back the PREVIOUS run's saved file while this
   run's engine saved nothing. CPU test: a re-run over the same --out finds no old conversation, and a tool
   reading before any start sees nothing, not an old log.

2. elastic_start.py nvidia-smi figures lost on a multi-GPU box - FIXED (c91410293).
   parse_smi_values(out) splits on whitespace (nvidia-smi csv,noheader,nounits prints one row per GPU), so
   "123\n456" answers [123.0, 456.0] instead of one non-numeric token, an empty vals, a rocm-smi fallback
   that finds nothing on a CUDA box, and a "no VRAM figure" FAIL on a healthy start. The function is pure,
   so the CPU test pins the 2-GPU string without touching a card.

## LOW

3. pause.py: a failed cut request burned 15 minutes - FIXED (cb6cb9587).
   fire() wraps the normal request in try/except and records normal["err"]; the 900 s wait loop breaks on
   "err" as well as "t1"; res["normal_error"] rides to pause_verdict, which names it in the FAIL line
   ("the normal request that cut it did not answer (RuntimeError: HTTP 500 ...)"). CPU test feeds the
   recorded failure.

4. elastic_start.py OFF test substring-loose; said_on dead - FIXED (db9141027), picked BOTH ways:
   the OFF words are the engines' own (kv=off - src/ling/ling_model.cu:1259; "off:" / "rows off" -
   src/hy4/hy4_model.cu:4312), the loose " off" substring is gone so a future "... dropout off" elastic
   line cannot false-FAIL; and said_on is used, not deleted: the PASS/FAIL line says "said on: True/False".
   It stays evidence rather than a check because an elastic start may say nothing at all (the tool's own
   docstring) - only an OFF line condemns. CPU test: "kv=on yarn=off, expert dropout off" is not an off line.

5. elastic_start.py before/after from different sources - FIXED (52a3fbc35), named the mismatch:
   elastic_verdict FAILs with "the before/after figures come from different sources (metrics vs nvidia-smi)
   - not comparable" when the two vram_used calls answered from different sources, instead of judging an
   engine-parts sum against a whole-card used figure as a grow. CPU test pins it.

6. save_restore.py vs the engines' save gates - FIXED (71aa4779f), grepped and named:
   readback_evidence also greps the gate note both engines print (hy4_main.cpp:983 "conversations are not
   saved with KV streaming or a drafter loaded (HY4_SLOT_DIR ignored)", mm3_state_gate.hpp:31-32 the --tp /
   drafter words, both ending "<FAMILY>_SLOT_DIR ignored") into gate_line; with no read-back line and a
   gate line present the FAIL says "the engine says it saves no conversations: <the engine's own line>"
   instead of blaming the restart. CPU test feeds the recorded hy4 gate line.

## NIT

7. --help described the helper, not the tool - FIXED (6469729c0). parse_common takes desc now and each tool
   passes its own __doc__ (first line). CPU test runs each tool --help (no server, no card): the tool's own
   words in, "one helper" out.

8. end_marker.py dead r.get("content") - FIXED (cf6561290): the check is `not r["tail"]`, which is what it
   always was (marker_evidence rows carry the tail, never a content key).

9. cardrun.py bare --session-dir IndexError - FIXED (7da556c09): test_config leaves the bare flag for the
   engine's own words instead of indexing past the end; ensure_slot_dir (save_restore's slot step, the same
   hazard one line later, not named in the review but fixed with it) gives the flag its value under --out,
   the --kv-streaming lesson. CPU test pins both.

10. cardrun.py stop() never waited the launcher - FIXED (b31b948ec): after the port-owner cleanup,
    proc.wait(10) reaps the launcher we Popen'd (kill + a second short wait if it somehow lingers). No CPU
    test (needs a live process); the py_compile row covers the module.

## CPU runs (this fix pass)

- tools/card_tests/test_card_checks.py - the only test module the plan names - run one module at a time
  after every fix: 37, 38, 39, 40, 41, 42, 43, 43, 44, 44 tests, OK every time.
- py_compile clean on cardrun.py, pause.py, save_restore.py, end_marker.py, elastic_start.py.
- No GPU touched: no CUDA/HIP binaries, no engine, no nvidia-smi run (the multi-GPU parse is pinned on a
  recorded string). Nothing outside the worktree.

## GPU rows left to the manager (unchanged from REPORT-c1-card-checks.md / the review)

- pause.py both modes (--mode answer, --mode read) on a pause-capable engine (READY says pause).
- save_restore.py on maya-mm3 (streamed and resident, the 86f5d7663 repro with --kv-streaming on, drafter
  off/on), saguaro-hy4 (the gate row: --kv-streaming on must now name the HY4_SLOT_DIR-ignored line),
  saguaro-ik2, saguaro-ds4 and a QFN config.
- end_marker.py on saguaro-ling (the l10 re-run) plus one row per family.
- elastic_start.py on saguaro-ling HIP (the l11 row) and the CUDA regressions (T4 - MEDIUM 2's multi-GPU
  parse now fixed, re-run the row), plus the smi-fallback rows (an engine that prints no VRAM lines).
- The stop-by-port-owner check after an orphaned engine child (and now: no zombie launcher left behind).
