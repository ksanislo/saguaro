# REVIEW-RESULT - C1 card checks (git diff c9d5bd9f5..HEAD, branch saguaro/q1-c1-card-checks, re-review after the fix pass)

MERGE-WITH-NITS

The previous round's ten findings are all fixed and pinned by tests (c89568235..b31b948ec, FIX-REPORT.md);
`test_card_checks.py` now runs **44 tests, OK** (re-run here, CPU only). What remains is one narrow
slow-FAIL residue of the LOW 3 class plus five wording/edge nits - none can turn a FAIL into a PASS.

## Previous findings - verified fixed

1. MEDIUM 1 stale evidence - FIXED: CardServer takes serve_mark/engine_mark at the FIRST start only
   (cardrun.py:308,317-319), read_serve_log/read_engine_log read from them (cardrun.py:327-334), restart()
   keeps them (cardrun.py:383-389), and write_test_config clears out/sessions per run (cardrun.py:399-404,
   layer_pause.sh:80's rule). Pinned by test_card_checks.py:86-100. The necessity is real: serve.log opens
   "ab" (cardrun.py:320) and the engine log "a" (serve/server.py:1672).
2. MEDIUM 2 multi-GPU nvidia-smi - FIXED: parse_smi_values splits on whitespace (elastic_start.py:70-74);
   test pins "123\n456" -> [123.0, 456.0] (test_card_checks.py:420-424), no card touched.
3. LOW 3 failed cut burned 15 min - FIXED: fire() records normal["err"] (pause.py:129-132), the wait loop
   breaks on it (pause.py:145), pause_verdict names it (pause.py:70-72); test :237-246. (Residue: finding 1 below.)
4. LOW 4 loose OFF words / dead said_on - FIXED: off = kv=off / "off:" / "rows off" (elastic_start.py:49),
   matching the engines' own lines (src/ling/ling_model.cu:1259, src/hy4/hy4_model.cu:4312); said_on rides
   the line (elastic_start.py:51,133); test :374-379.
5. LOW 5 mixed sources - FIXED: elastic_verdict FAILs naming both sources (elastic_start.py:121-125); test :401-410.
6. LOW 6 save gates - FIXED: GATE_RE greps "SLOT_DIR ignored" (save_restore.py:47,60-64) and the FAIL names
   the engine's own words (save_restore.py:75-79), matching src/hy4/hy4_main.cpp:983 and
   src/mm3/mm3_state_gate.hpp:31-32; test :292-306.
7. NIT 7 --help - FIXED: parse_common takes desc (cardrun.py:410-417), each tool passes its own __doc__;
   test runs each --help and pins the tool's words in, "one helper" out (test_card_checks.py:436-451).
8. NIT 8 dead content key - FIXED: the empty-answer check is `not r["tail"]` (end_marker.py:53).
9. NIT 9 bare --session-dir - FIXED: test_config leaves it (cardrun.py:101-102), ensure_slot_dir gives it
   its value (cardrun.py:127-130); test :102-109.
10. NIT 10 zombie launcher - FIXED: stop() waits the Popen'd launcher, kill + second wait (cardrun.py:370-380).

## LOW

1. **pause.py:145-146 - the 900 s wait also burns when the cut was never fired.** In answer mode the cut
   fires only at exactly `n == a.fire_at` (pause.py:136, the hand run's shape, ref/pause_check.py:54); if
   the low answer ends shorter than --fire-at (reachable: --fire-at above --max-tokens, or a terse model),
   `fired` is never set, so neither "t1" nor "err" can ever appear and main sleeps the full 900 s before
   the FAIL - which then says "the normal request that cut it did not answer" (pause.py:72) although it
   was never sent. Break the wait when the low stream has ended and `not fired.is_set()` (read mode's
   Timer always fires, so this is answer-mode only), and say "the cut was never fired".

## NIT

2. **elastic_start.py:18 vs :126 - docstring promises more than the check does.** The docstring says "the
   grow prefers the engine's own `kv` part, else the card's used bytes", but elastic_verdict always
   compares `used` (:126); the kv figures only ride the evidence line (:129-131). The metrics `used` is
   the gpu_map parts sum including kv (serve/gpu_map.py:142), so the behaviour is defensible - fix the
   words or the check.
3. **cardrun.py:407 - `tc["exe"]` KeyErrors on a config without an "exe" key** (surfaces as one
   `FAIL: KeyError: 'exe'`, rc 1). family_of (:68) and test_exe (:87) both use .get and tolerate a missing
   exe, so the helper is inconsistent with itself. Real card configs always carry exe (serve/server.py:11213),
   so the impact is cosmetic.
4. **elastic_start.py:37 - GROW_RE's `back a` alternative over-matches** unrelated lines ("gives ... back
   a", "take it back a"), inflating the grow-lines count printed as evidence. Evidence only, never a check.
5. **cardrun.py:152-163 - raise_context only raises an EXISTING --ctx/--max-context.** A config carrying
   neither gets no raise from `--ctx N` (the flag is never appended). context_guard (:166) then says so
   BEFORE the request - the plan's lesson (never shrink under the prompt) holds - but the tool cannot fix
   such a config itself.
6. **save_restore.py:95-100 - set_kv_streaming rewrites only the first --kv-streaming**; a config with two
   keeps the second as-is (kv_streaming_guard still refuses a bare one at start, cardrun.py:314-316).

## Checked clean (the brief's checklist)

- **Diff scope / feature OFF:** `git diff --stat c9d5bd9f5..HEAD` = the six tools + REPORT + FIX-REPORT,
  1717 insertions, nothing else. No serve/, src/, engines/, docs or CHANGELOG file touched - every shipped
  path is byte-identical with the feature off. **serve/qfn_engine.py is in no diff**: the report's "no
  extract_qfn_engine.py run owed" is true.
- **Locks:** the new code takes no locks at all; pause.py's threads share only GIL-atomic dict/list writes
  and a threading.Event (pause.py:118-141) - no nested acquire anywhere.
- **Threads / stdout:** only the main thread prints; the fire thread writes no line; the PASS/FAIL is one
  flushed line (cardrun.py:426-429). No interleaving.
- **Generated file:** serve/qfn_engine.py untouched (see scope above).
- **Tests really exercise the change:** ran `/opt/llm/saguaro/.venv/bin/python tools/card_tests/test_card_checks.py`
  - **44 tests, OK** (the FIX-REPORT's count is exact); py_compile clean on all five modules; a missing
  config answers one `FAIL: FileNotFoundError ...` line, rc 1. Every fix except NIT 10 has a pinning test
  (NIT 10's absence of a CPU test is documented in FIX-REPORT.md). No GPU touched: the readiness test binds
  a localhost fake /health, parse_smi_values is pinned on a recorded string, vram_from_smi is never called.
- **Log wording the regexes rely on, re-verified against the sources:** serve/server.py:6779/6781/6789-6790
  (`a low answer paused at N tokens for a normal-priority request` / `a low prompt read paused at X of Y
  prompt tokens`, PRIORITY_NAMES low/normal at :383), :6584-6585 (`continued: K of Y tokens reused`),
  :6595-6596 (numberless wording); serve/qfn_engine.py:669-689 + :1123 (`[saguaro] sessions: saved/reading
  ... back from disk/switched to ... from disk`); src/mm3/mm3_main.cpp:821 and src/hy4/hy4_main.cpp:948
  (`read back a saved conversation of N tokens in T s`); src/ling/ling_model.cu:1259 (`ling elastic: kv=on/off`);
  src/hy4/hy4_model.cu:4312 (`NOTE elastic KV rows off:`). The READY words `pause`/`keepread` the FAIL
  messages name are real (serve/server.py:1703,1805).
- **Supporting server facts:** /tokenize returns count + max_model_len (serve/server.py:6175); CTX_SLACK = 8
  (serve/server.py:286) equals context_guard's slack; /metrics carries gpu_map with per-card `parts`
  (serve/server.py:5737, serve/gpu_map.py:142); the request `priority` field exists (serve/server.py:379);
  serve.server takes --config/--port (:11213,:11224); child_env passes cfg["env"] to the engine
  (:3332,:3341-3342), so the moved slot folders reach it. END_MARKERS (cardrun.py:56-61) match the server's
  stop lists (:3737-3763). Slot-env spellings match the engines: mm3_env.hpp:10-13 reads SAGUARO_MM3_SLOT_DIR
  then MM3_SLOT_DIR (cardrun.py:106 moves both), hy4_main.cpp:981 (HY4_SLOT_DIR), ik2_main.cu:13398 and
  ds4_main.cpp:1363 (SAGUARO_ spelling). health_status (cardrun.py:200-216) is health.sh's rule exactly.
- **No paths outside the repo, no secrets:** everything writes under --out (default scratch/<tool>, guarded
  against "" / "." / ".."); the test copy drops api_key (cardrun.py:95) and the run config is only read
  (pinned by test_card_checks.py:79); the only secret in the diff is the test's own "secret" placeholder.
- **Commits:** six step commits matching the plan's numbering, the report, ten fix commits (one per finding),
  the fix report; no Co-Authored-By / Claude-Session / Assisted-by trailers in any body.

## GPU rows left to the manager (none run here, per the plan)

pause.py both modes on a pause-capable engine; save_restore.py on maya-mm3 (streamed and resident, the
86f5d7663 repro with --kv-streaming on, drafter off/on), saguaro-hy4 (the gate row must now name the
HY4_SLOT_DIR-ignored line), saguaro-ik2, saguaro-ds4, a QFN config; end_marker.py on saguaro-ling (l10
re-run) plus one row per family; elastic_start.py on saguaro-ling HIP (l11) and the CUDA regressions (T4 -
the multi-GPU parse is now fixed, re-run the row), the smi-fallback rows; the stop-by-port-owner check
after an orphaned engine child.
