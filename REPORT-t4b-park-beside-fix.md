# REPORT-t4b-park-beside-fix - the two design faults the first park_beside card run found

Plan: `PLAN-t4b-park-beside-fix.md` (+ its MiniMax addendum), working from `ref/ds4-run1.out` and
`ref/mm3-run1.out`. Everything changed is under `tools/card_tests/`; no engine source and no
`serve/qfn_engine.py` was touched.

## What changed

### 1. A's re-send now reuses (fault: "prompt 16009 tokens = 0 reused" in BOTH arms)

`park_beside.sh` no longer builds `a2.json` with `park_build.py` - that re-solved the filler for the
3-message body (asked 16000, built 16009 in 3 messages, 67047 characters where a.json's first message had
67037), so the prompt's prefix differed and the engine read all 16009 tokens again. A's follow-up is now
built in one small python step inside `run_arm`: a.json's `messages` EXACTLY + one assistant message with
the answer the server actually returned for A (kept from the first call, as before) + one short user
question, with a.json's body fields kept. The engine's own request line confirms it: the restore check
(`scan_logs`) now also reads `prompt T tokens = R reused + S read in M ms` lines and treats the LAST one
(A's re-send is the run's last request) with R > 0 as the restore, in addition to any restore NOTE
(`took back a ... ; N new tokens to read` / `read back a saved conversation of N tokens`). Run-1's
`request 4: prompt 16009 tokens = 0 reused` still says restore=0; a reused line says restore=1.

### 2. The park is forced mid-stream (fault: nothing parked while B streamed; A was set aside after B)

`run_arm` reads the engine's conversations-at-once count N - the config's `--parallel N` (also
`--parallel=N`), else the engine's start-up line `serve: N conversations at once (--parallel)`, else 1 -
and fires k = N - 1 short 200-token conversations C1..Ck (A and B hold the other two slots; N + 1
conversations overflow). They are built as `c1.json..cN.json` and all sent CONCURRENTLY from their own
threads when B's TRIGGER-th token lands (`collect()` takes a list of C bodies; the timings keep
`c_sent`/`c_done`/`c_ok`/`c_err` with c_sent = the first send and add `n_c`/`c_list`).

Confirmation, not assumption: `stats` (now given `--engine`/`--engine-log`) parses the launcher's
`2026-11-30 07:45:57.121` stamps off the arm's log and checks a park NOTE lands INSIDE B's stream window
(`park_midstream`): ds4 stamps where its park lands; per the addendum, MiniMax prints the background
park's NOTE at the NEXT request, so there the park's time is C's arrival - a NOTE inside the window (the
inline park, off arm) or two NOTEs with C arriving inside it (deferred print + end-of-run save, on arm)
confirm it. `park_inside=0/1` lands in the arm's `.stats`; the verdict PASSes only with `park_inside=1`
and says **INCONCLUSIVE** (a new verdict kind, printed with why) when no park was confirmed beside the
stream. The ds4 run-1 shape (NOTE after B ended) is an explicit unit test.

### 3. The gap stats separate C's prompt reads (fault: the 3.7 s max in both arms was C's own read)

From the timestamped request lines (same regex as the restore check) stats marks each read's window - the
line ends it, `in M ms` is its length - and reports the during-window gaps that do NOT overlap any of
them: `outside_n / outside_max_gap / outside_p99_gap` in the `.stats` file and an "outside a prompt read"
line on the card. The verdict's ratio test compares those outside-read gaps (falling back to the overall
max only for an older stats file), so the arms are separated by what the park itself costs B, not by
C's 200-token read.

### Addendum (MiniMax)

- (a) the evidence scan now takes the WHOLE per-arm log (`--from` dropped from the shell call; each arm's
  `engine.log`/`server.log` is created fresh for it): the start-up NOTE
  `conversations are set aside off the serve thread, into 4.0 GB of pooled RAM (SAGUARO_MM3_PARK_MB)` is
  written before the arm's first request, which is why run 1 printed `offthread: NOT found`; the fake
  `MM3_LOG` now carries the real wording and a test pins it. (This also retires the T4 review's
  "too-wide --from slice" nit - the mechanism stays for the CLI seam and its tests.)
- (b) the NOTE's stamp is never used as MiniMax's park time - `park_midstream`'s mm3 rule above.
- (c) the header documents why both arms showed ~3 s maxima at 16000 (a 0.7 s / 1.26 GB park hides under
  C's ~3 s read) and what to run: **SIZE=120000 for DeepSeek** (a 16K conversation saves 0.03 GB in 0.0 s
  - the park matters at large sizes) and **SIZE=100000 for MiniMax**, with usage examples. SIZE default
  stays 16000.
- The T4 review's other open nit went in too: a dead arm (no streamed tokens) verdicts CHECK instead of
  FAIL even when nothing restored; FAIL now means both arms streamed and A's re-send reused nothing.

## Files

- `tools/card_tests/park_beside.sh` - header rewritten to the T4b design; NCONV/k probe; C1..Ck build +
  concurrent fire; a2 built from a.json exactly; `stats --engine/--engine-log`; whole-log evidence;
  verdict gets `--park-inside` (from `on.stats`).
- `tools/card_tests/park_beside_stream.py` - `collect()` fires a LIST of C bodies concurrently
  (`c_list`, `n_c`); `parse_ts`, `PROMPT_RX`, `overlaps`; `scan_logs` also returns `prompt_reused_last`,
  `windows`, `park_times` and counts a restore off the last request line; `stats(timings, windows)` +
  `park_midstream`; `stats_lines`/`print_stats` gained the outside column and the park line; `verdict`
  takes `park_inside`, compares outside-read gaps, adds INCONCLUSIVE and the dead-arm CHECK order.
- `tools/card_tests/test_park_beside.py` - 39 tests (was 24): outside-window stats, read-window/park-time
  extraction, the six `park_midstream` cases (both engines, run-1's late NOTE), restore-by-request-line
  (run-1's 0-reused vs the fixed reused), the real MiniMax start-up NOTE, multi-C collection, the new
  verdict rules, and a CLI stats-over-fake-timed-log end-to-end.

## Runs

- `/opt/llm/saguaro/.venv/bin/python tools/card_tests/test_park_beside.py` -> **Ran 39, OK** (was 24;
  no GPU, no server - one class runs a fake SSE server on localhost).
- `bash -n tools/card_tests/park_beside.sh` -> clean.
- The polite refusal re-checked with a scratch config naming a non-ds4/mm3 exe (declines, exit 1);
  `CFG=missing` still refused. The NCONV probe checked against a `--parallel 4` config (-> 4) and against
  a fake start-up line (-> 2).
- No card run from this box: the arms need a loaded DS4/MiniMax card (they ran on the other machine;
  the outputs read back are unchanged in shape - `.stats` just grows the outside/park keys, `.evid` is
  unchanged).

## Commits

- `bcdf691c7` - the three files above. One commit for plan items 1-3 + the addendum: all four edits land
  in the same three files (shared scan/verdict/CLI regions) and only the final state is green, so the
  per-item commits the plan sketches cannot be split without dead intermediate states.
- this report, force-added (`REPORT-*.md` rides in the common repo's `.git/info/exclude`, the house way).

## Open questions

1. k = N - 1 assumes A and B each hold exactly one slot at the moment C's arrive. If a conversation with
   a finished-but-still-bound answer counts differently, the overflow may need one more C; the
   `INCONCLUSIVE` verdict (not a silent PASS) is the guard, and the card prints N and k per arm.
2. The mm3 two-NOTEs rule (deferred print + end-of-run save) could false-positive if some MiniMax build
   saves two different conversations without ever evicting A; run 1 saw exactly the 2-NOTE shape with A
   evicted, and a NOTE stamped inside the window (the inline/off arm) takes priority.
3. The read windows and park times exist only if the launcher's stamped copy of each engine line reaches
   the log - run 1 shows both stamped and plain copies of NOTEs; if request lines ever come through only
   unstamped, stats marks nothing and the verdict says INCONCLUSIVE rather than inventing windows.
4. The stamps are read with local-time `mktime` and compared to the client's `time.time()` - same host and
   clock in both run-1 dumps; a run spanning a DST change could skew a window by an hour.
5. Whether the assistant turn A is re-sent with tokenizes back to exactly what the engine read (thinking
   blocks, EOS conventions) - if not, reuse may drop below the assistant turn, but the system+user prefix
   still reuses, so R stays > 0.
6. GAP_RATIO now reads the outside-read gaps; at SIZE 16000 a DS4 park (0.03 GB, 0.0 s) may leave the
   arms similar and CHECK is then the honest answer - the 120000/100000 runs are the ones the header
   points at.
