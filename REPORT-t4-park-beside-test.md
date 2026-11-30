# REPORT - T4 (1.2.5): park_beside.sh - does a decoding chat keep streaming while another conversation parks?

The card test the S7/S8 reports asked for ("the manager's card test is exactly the case it needs: a park
beside a decoding chat", ref/REPORT-s8-ds4-park-offthread.md; "the background park's NOTE ... the request
boundary it lands on", ref/REPORT-s7-mm3-park-offthread.md).  Nothing in `src/`, `serve/` or `engines/`
changed: this is `tools/card_tests/` only, so `serve/qfn_engine.py` needed no re-extract.

| commit | what |
|---|---|
| 947214040 | step 1: `tools/card_tests/park_beside_stream.py` - the streaming client, the gap stats, the log evidence, the verdict |
| bb4f5a335 | step 2: `tools/card_tests/park_beside.sh` - the card test itself, park.sh's shape, two arms |
| c00b6362f | step 3: `tools/card_tests/test_park_beside.py` - the parsing on a fake log + fake timings (no GPU) |
| (this) | the mode fix (the helper is executable like `park_build.py`) and this report |

## What the test does (the plan's steps, mapped)

1. **Load once per arm.** park.sh's shape: a TEST COPY of the newest `saguaro-<model>.json` (or `CFG=`), its
   own `PORT` (default 8093), its own `--session-dir` / `*_SLOT_DIR` and its own `log` under `--out`
   (default `scratch/park-beside-card`); the install's files are only read, the api_key is dropped,
   `SAGUARO_TEST_EXE=` selects a built engine, whatever still holds the port is killed on exit, and the
   readiness poll stops at a `failed` load (health.sh).  Conversation A is `park_build.py` at `SIZE`
   tokens (default 16000, measured through `/tokenize`) answered in one word; B is a short prompt asked
   for a long answer (`max_tokens 600`, `stream=true`).
2. **The park beside the stream.** `park_beside_stream.py` streams B, times every content chunk, and the
   moment B's `TRIGGER`-th (50) token has landed POSTs conversation C from a side thread - the third
   conversation that makes the engine set A aside (or, on an engine that parks only at the switch, that
   switch already happened and C queues behind B; the plan's alternative is taken too: **A is re-sent
   after C**, which is its restore).  B's token arrival times, and C's send/answer times, are the record.
3. **The report.** Per arm: B's max and p99 inter-token gap **during the park window** (a gap belongs to
   the window its arrival lands in; the window opens at C's send) against **before** it; the engine/server
   log lines that prove which path ran - ds4: `waited N ms for a park still landing` and the engine's last
   stderr line counting conversations set aside with their card reads queued, plus the park NOTE
   (`saved a N-token conversation`) and the restore line (`took back a N-token conversation ... ; M new
   tokens to read`, reused = N-M); mm3: the pool NOTE (`set aside off the serve thread, into X GB of
   pooled RAM`), the background park's NOTE (`saved a conversation of N tokens`, which lands at the next
   request) and `read back a saved conversation of N tokens` for A's restore.  The engine copy is stopped
   *before* the evidence is read, so the engine's end-of-run stderr line is inside the slice.
4. **Two arms, one invocation.** `ARMS="on off"`, each a fresh load; the off arm sets
   `SAGUARO_DS4_PARK_GB=0` (ds4) / `SAGUARO_MM3_PARK_MB=0` (mm3) in the test copy's env - the byte-identical
   escape hatch both reports document.  The verdict prints both arms' max/p99 and says **PASS** when the on
   arm's max inter-token gap is below `GAP_RATIO` (0.6) times the off arm's *and* A restored at least one
   token; **FAIL** when A never restored; **CHECK** otherwise (including the honest case where the park
   never landed inside B's stream at all - a solo engine parks at the switch - which the during-window
   column and the evidence lines show).
   Engine kind comes from the config's exe (`ds4`/`mm3` substring); any other engine is refused politely
   (the refusal prints the reason and exits 1 without touching `--out`).

## Files

- `tools/card_tests/park_beside.sh` (new, executable) - the orchestrator: config copy, two arms, A/B/C/A-again.
- `tools/card_tests/park_beside_stream.py` (new, executable) - `stream` (SSE client + C trigger + timings),
  `stats` (gap max/p99 before vs during the park window, nearest-rank p99), `evidence` (log slice -> which
  path ran, reused tokens), `verdict` (PASS/CHECK/FAIL).  Importable for the test.
- `tools/card_tests/test_park_beside.py` (new) - the plan's parsing test with fake inputs.
- `REPORT-t4-park-beside-test.md` (this, force-added as the house does for REPORT-*).

No engine, server or protocol file changed; `git add` covered exactly these paths (scratch fakes stayed out).

## Tests run, one module at a time

| module | how | result |
|---|---|---|
| `tools/card_tests/test_park_beside.py` | `/opt/llm/saguaro/.venv/bin/python tools/card_tests/test_park_beside.py` | **Ran 24, OK** (1.6 s) |
| `bash -n tools/card_tests/park_beside.sh` | syntax | clean |
| the refusal path | `CFG=<a hy4 config> ./park_beside.sh --out scratch/t4/out-hy4` | polite refusal, exit 1, nothing written |
| the config writer half | the script's own heredoc against fake ds4/mm3 configs | `--session-dir`/`*_SLOT_DIR` redirected, port/log set, api_key dropped, the off arm gets `SAGUARO_DS4_PARK_GB=0` |

The 24 tests cover: `parse_sse` (content chunks are the tokens; comments, role-only, usage-only and
garbage are not; `[DONE]` ends); `stats` (the window split at C's send by the arrival a gap lands on, max
and p99 before/during, no-window and empty cases, nearest-rank p99 pinned - one stall in 100 gaps does not
move p99, two do); `scan_logs` over fake ds4 and mm3 logs (park-still-landing, card-reads-queued, the pool
NOTE, park NOTE, restore lines, the `--from` slice, a NOTE reaching both files counted once, a zero-token
read-back is not a restore); `verdict` (PASS needs both halves, not-much-better is CHECK, no-restore is
FAIL, a dead arm is CHECK, `GAP_RATIO` moves the line); `collect()` end to end against a fake SSE server
(times recorded, C fired only once the trigger-th token landed and answered while B was still streaming,
no-C path, the `main()` timings file).

Not run here, by the plan's own scope (no GPU on this box): the real card run.  That is mangonel's:
`./tools/card_tests/park_beside.sh` against the S7/S8 engines, with the built candidates via
`SAGUARO_TEST_EXE=`.

## What the card will read back

Everything lands under `--out`: per arm `timings.json`, `<arm>.stats` (key=value gaps), `<arm>.evid`
(offthread/park_note/restore/restore_reused flags), the arm's `engine.log` and `server.log`; at the end the
verdict line with both arms' numbers.  A PASS on a `--parallel` ds4/mm3 card means: with the mover on, B's
worst inter-token gap while the engine made room for C stays near its steady pace, while the inline arm
shows the park's device-drain and file write as a multi-second stall in the same window - and A comes back
reusing its tokens either way.

## Open questions

1. **The during-window can be empty on a solo engine.** Solo DS4 parks A in B's own `prompt_begin` (before
   B's first token) and queues C behind B, so no gap can land "during"; the verdict then leans on the
   overall max gap and says CHECK unless something moved the stream.  Should the script add a `--parallel`
   nudge to the test copy's args when the config runs one conversation at a time, so the eviction-park the
   test is about actually overlaps B's decode?  That changes the arm's shape from the installed config, so
   it was left a manual `CFG=` call.
2. **The S8 end-of-run line's exact wording is assumed, not matched.** S8 is not merged into this tree, so
   the evidence regexes follow the report's phrasing (`... set aside ... queued`, `for a park still
   landing`); if the merged line reads differently, one entry in `PATTERNS["ds4"]["offthread"]` widens.
   A miss shows up as `offthread=0` with the arm's real park/restore lines still printed, so the run is
   readable either way.
3. **PASS needs both halves, per the plan.** "Well below" is `GAP_RATIO` = 0.6 of the off arm's max gap -
   the manager can rerun the comparison at any ratio (`GAP_RATIO=0.5 ./tools/card_tests/park_beside.sh`
   re-reads nothing; the arms must rerun, but `stats`/`verdict` are standalone modes over the written
   files, so a rerun with the same `--out` is one line).
4. **mm3 under `--parallel` may park nothing at all** (`SlotStore::note` says conversations are saved with
   KV streaming only; `models.py:706` notes `--parallel` implies no KV streaming).  On such a card both
   arms behave like the inline arm and the verdict is CHECK with `park_note=0` printed - a statement about
   the engine's mode, not a test failure.
5. **B's prompt is a list, and a model that finishes the list early ends the stream early.** 600 tokens
   against "1 to 400, one per line" was chosen to stay under most packs' answer caps while overflowing the
   trigger by an order of magnitude; a model that stops at ~400 still streams >300 tokens past token 50,
   so the window keeps its 150-gap meaning.  A model that stops *before* token 50 makes `c_fired=false`
   and the verdict CHECKs loudly rather than lying.
6. **The park window's end is B's last token, not the park's finish.** The engine does not print a park
   "done" line on the stream's clock, so `during` = C-sent until B ends; if the park outlives B (a big A,
   a slow SSD), its tail lands after the stream and only shows up in the evidence and in A's restore time -
   matching what S8 open question 6 says to read.
