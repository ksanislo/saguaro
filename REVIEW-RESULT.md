# REVIEW-RESULT - T4 park_beside.sh (diff d3b0d484..f67bb9e7c vs PLAN/REPORT-t4-park-beside-test.md)

MERGE-WITH-NITS

Scope reviewed: `git diff d3b0d484e4b57ea509837157cb745dd5bba9c1d9..HEAD` = four new files only -
`tools/card_tests/park_beside.sh` (227 lines), `tools/card_tests/park_beside_stream.py` (368),
`tools/card_tests/test_park_beside.py` (311), `REPORT-t4-park-beside-test.md`. The card test runs on the
manager's box; nothing in `serve/`, `src/`, `engines/` is touched, so `serve/qfn_engine.py` needs no
re-extract and there is no feature-off path to regress. The plan's named test module was re-run here:
`/opt/llm/saguaro/.venv/bin/python tools/card_tests/test_park_beside.py` -> **Ran 24, OK** (1.6 s), and
`bash -n tools/card_tests/park_beside.sh` is clean - both matching the report's table (REPORT:61-64).

## Findings

### Low

1. **`--from` slices one line too wide** - `park_beside.sh:163-164` passes `wc -l <log` (the number of lines
   already there) and `park_beside_stream.py:218,222` keeps every line `n >= frm`, so the LAST line written
   before the arm's clock opens is scanned as if it were the arm's. park.sh's equivalent slice is
   `tail -n +$((START + 1))` (park.sh:137,150) - line `START+1` onward. Harmless for park/restore lines
   (none can exist before A is first asked) but a start-up NOTE that happens to be the log's last line at
   the count (the mm3 pool NOTE, `PATTERNS["mm3"]["offthread"]`, park_beside_stream.py:204) would mark
   `offthread=1` from a line that predates the arm - and in the OFF arm that weakens the very arm
   distinction the test is about. The unit test pins the helper's own semantics (`[4]` keeps line 4,
   test_park_beside.py:162-166); the shell should pass `LOG_FROM + 1` / `SRV_FROM + 1`, or the helper
   should treat `--from` as a count. (A 0-line log still scans everything either way - correct.)

2. **A dead on-arm reports FAIL, not CHECK** - `park_beside.sh:220` reads `restore=` only from `on.evid`,
   and `verdict()` fails on that before ever looking at the arms (`park_beside_stream.py:281-283`). A card
   where B streamed no tokens therefore prints `VERDICT FAIL - conversation A never restored`, while the
   report promises "a dead arm is CHECK" (REPORT:73); the test pins the CHECK case only with
   `restored=1` fed by hand (test_park_beside.py:205-207), which the real wiring can't produce for a dead
   arm. The printed per-arm numbers (`max_gap ?`) still expose the truth, so this mislabels the verdict
   rather than misjudging it. Ordering the empty-gap CHECK ahead of the FAIL (or taking `--restored` from
   either arm) would fix the message.

3. **Between arms nobody kills a wedged holder** - the per-arm stop is `kill $SRV_PID; wait; sleep 2`
   (`park_beside.sh:190-194`) and the next arm only WAITS for the port, up to 60 s, then aborts with
   "stop the server on it first" (`park_beside.sh:139-143`); the kill-the-holder loop lives only in
   `cleanup()` on EXIT (`park_beside.sh:85-90`). Normally the server's own atexit/SIGTERM handler ends the
   engine child (serve/server.py:10317-10361), but the script's own header (park_beside.sh:25-26) is written
   around children that outlive their launcher - in exactly that case arm 2 fails blaming an outside server
   it could have reaped itself. park.sh has the same loop but starts one server per run and cannot collide
   with itself. Calling the holder-kill inside the free-port loop would close it.

### Nits

4. `evidence --from` is never driven through the CLI in the tests - only `scan_logs` is called directly
   (test_park_beside.py:163) - so finding 1's shell-side wiring is exactly the untested seam.
5. `restore_reused_max` is the max over ALL restore lines in the slice, not A's line specifically
   (park_beside_stream.py:228-235); safe here (A is 16000 tokens, B/C are 200-token one-word chats that
   never park) but worth one docstring clause.
6. The ds4 `offthread` regexes (`park_beside_stream.py:197`) match wording from an unmerged S8 report, not
   code in this tree - verified: no `park still landing`/`card reads queued` string exists in src/ yet.
   Self-declared (REPORT open question 2, REPORT:99-103) and degrades to `offthread=0` with the real lines
   still printed, so it is an acknowledged assumption, not a defect. Likewise the S7 pool NOTE wording
   matches ref/REPORT-s7-mm3-park-offthread.md:179 word for word, and the S8 `waited N ms for a park still
   landing` matches ref/REPORT-s8-ds4-park-offthread.md:259.

## Checklist (brief's list, each checked)

- **Behaviour with the feature OFF unchanged**: structurally true - the diff adds files under
  `tools/card_tests/` and a report only (`git diff --name-only` shows zero serve/src/engines paths); the
  engines are not recompiled, `serve/qfn_engine.py` untouched, so no generator (`tools/saguaro/
  extract_qfn_engine.py`) run was owed.
- **Generated file policy**: `serve/qfn_engine.py` not in the diff; consistent with the no-source-change claim (REPORT:5-6).
- **Locks**: none taken anywhere in the new code - no nested acquire of a non-reentrant lock is possible.
- **Threads / stdout interleaving**: the one thread (park_beside_stream.py:109-129) only POSTs and mutates
  the shared `state` dict; it prints nothing, `main()` prints after `th.join` (park_beside_stream.py:134),
  and the server's output is redirected to a file (park_beside.sh:145). No interleaved stdout.
- **Tests really exercise the change**: 24/24 re-run green; `collect()` is driven end-to-end over a real
  socket against a fake SSE server including the trigger semantics (test_park_beside.py:213-290); the
  engine note strings the regexes target match the actual format strings in this tree (src/ds4/ds4_main.cpp:1133,1221,
  src/mm3/mm3_main.cpp:543,575 - plain `%zu`, so `\d+` matches; the comma-grouped "149,134" form belongs to
  the qfn engine's separate text and is refused by the engine-kind gate anyway).
- **No paths outside the repo, no secrets**: everything writes under `--out` (default scratch/, git-ignored);
  the install's config is only read; `api_key` is dropped from the test copy (park_beside.sh:129); no key,
  token or absolute foreign path in the new files (the /opt/llm venv mention at test_park_beside.py:16 is a
  run instruction in a docstring).
- **Plan coverage**: every numbered step maps - park.sh shape + port 8093 + own session dir/logs +
  SAGUARO_TEST_EXE + holder-kill (park_beside.sh:45,79-90,110-137); A=SIZE via park_build.py, answered
  briefly, B max_tokens 600 stream=true (park_beside.sh:166-178); C fired at token 50 from a side thread
  (park_beside_stream.py:127-129) with A re-sent as its restore (park_beside.sh:185-187); during-vs-before
  gaps and the evidence lines (park_beside.sh:196-205); two arms with SAGUARO_DS4_PARK_GB=0 /
  SAGUARO_MM3_PARK_MB=0 and the PASS rule (park_beside.sh:18-21,68-69,208-222); engine kind from the config's
  exe with a polite refusal (park_beside.sh:59-74); fake-log/fake-timings parsing test with no GPU
  (test_park_beside.py). Exec bits follow the house convention (park/park_build are 755, test files 644), and
  scratch/ artifacts stayed out of the commits.

## Note for the card run

The report's open questions 1-6 (solo-engine empty during-window -> CHECK, GAP_RATIO reading, mm3
`--parallel` parking nothing, early-ending B, park tail past B's last token) are honest limitations of a
test that measures a manager-side card from a box without one; none blocks merge, and finding 1 is the one
worth fixing before mangonel reads the evidence lines, so an OFF arm cannot borrow an ON arm's start-up NOTE.
