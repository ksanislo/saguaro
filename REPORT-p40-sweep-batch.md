# REPORT-p40-sweep-batch

Issue #4's reporter (ref/issue-4-comment-1215.md) could not measure a `--batch` (parallel > 1) config on 1.3.9:
with the batch slots serving every request, the engine's `saguaro serve: prompt N tokens = ... generated in ...`
summary line never comes, `wait_summary()` waited out its 1800 s on every request (their DENSE_F32/MMQ_DIRECT
sweep sat 10 minutes on the warm-up and was stopped). This run ported their tested patch, unit-tested it, and
checked the other card harnesses for the same assumption. No GPU was touched: no engine run, no nvidia-smi load.

## What changed

### Step 1 - tools/card_tests/p40_sweep.sh (commit 5881b2c774, "patch from issue #4")

- `match_summary(text)` added next to the `SUMMARY` regex in the measure() python: the `serve:` line still
  matches first (single-request configs read exactly as before); when it misses, it waits for the slot's
  `saguaro batch: slot S's answer done (...): M generated in Y ms (Z tok/s)` line (written last, so the request
  is done), takes that slot's **latest** `slot S admitted beside the decoding slots: N prompt tokens (R reused)
  read in X ms` line **before** the done, and returns the same 8 groups the `serve:` line gave (read tok/s =
  (N - R) / X). `BATCH_READ` / `BATCH_DONE` regexes; wait_summary()'s loop calls `match_summary` instead of
  `SUMMARY.search`; its 0.5 s settle, offset handling and stop message are unchanged. Ported from the reporter's
  diff in the issue comment, credited in the commit.
- Checked against the engine's current log formats, per the plan:
  - admitted line: `engines/qfn/src/program/generate.cpp:16483` (`adm_first`) - matches `BATCH_READ`;
  - answer-done line: `engines/qfn/src/program/generate.cpp:16523` (`bdone_say`, the serve: line's batch
    counterpart) - matches `BATCH_DONE`; note it is written **only when the slot produced a token**
    (`sl.produced <= 0` returns), so a zero-token answer has no done line and wait_summary stops the run after
    its 1800 s (deliberate: better than reading another request's figures);
  - serve: summary: `engines/qfn/src/program/generate.cpp:29154` - unchanged, the existing `SUMMARY` regex still
    matches it including the cancelled read's "N of M" variant;
  - serve/ re-emits neither batch line (grepped serve/server.py and serve/logctx.py: the server writes its own
    `[saguaro] done:` line, serve/server.py:8625, on the shared completion path that handles both the engine's
    DONE and a batch slot's BDONE).
- `bash -n` clean; the extracted region run by hand against the serve:, the two batch, and empty shapes: the
  reporter's own figures reproduce (6,595 tokens read in 6,931 ms -> 951.5).

### Step 2 - tools/test_p40_sweep_summary.py (commit b1e37985c1)

New stdlib-only test, house way (tools/test_p40_sweep_disk.py extracts the shell functions the same way): the
pure `SUMMARY`/`BATCH_READ`/`BATCH_DONE`/`match_summary` region is extracted from the shipped script (between
`SUMMARY = re.compile` and `MODEL = json.load`) and executed, so the test runs the shipped code. 15 tests:

- serve: shape - the 8 groups unchanged (plain, reused, and the cancelled "N of M" read variant; found among
  other log lines);
- batch shape - the two slot lines give the same 8 groups: the reporter's production figures (6,595/6,931 ms ->
  951.5), their 29-token warm-up (-> 79.7), a reused read counted once (8192 with 4096 reused in 4000 ms ->
  1024.0);
- the slot's latest admitted line before its done wins (over an earlier one and another slot's);
- an admitted line after the done, no admitted line, and another slot's admitted line -> None (wait_summary keeps
  waiting rather than reading the wrong request's figures);
- the serve: line wins when both shapes are present (either order); empty / non-matching text -> None;
- EngineFormatTest: generate.cpp still writes the three line shapes verbatim - a reword fails here rather than
  as a 1800 s stall on the card.

### Step 3 - the check: card-1310's runner and bench/ scripts (no code change; findings only)

- `bench/card-1310/arms.py:379` `REUSED_LINE` matches only the `saguaro serve: prompt ... reused` line - the
  same assumption. **Not fatal, and already guarded**: the bench measures from the API's `timings`
  (serve/server.py's request_timings(), which the server builds from the engine's DONE **or BDONE**, so batch
  configs measure fine), and the engine-log reuse assertion degrades to `arms.reused_note()`'s "the '0 reused'
  line was not found - the assertion checked nothing" note with the run kept (run_batch.py:750-757). On a batch
  config every rep would carry that note. A follow-up could widen `REUSED_LINE` to the batch admitted line's
  `(R reused)`; the plan asked to check, not to fix.
- `bench/card-1310/run_batch.py:146` (and card-138's twin at :131) `REQUEST_LINE` matches `[saguaro] done:` OR
  `saguaro serve: prompt ` - safe: the server writes `[saguaro] done:` for every completed request including
  batch-slot answers (the record path explicitly covers "its DONE, or the batch slot's BDONE",
  serve/server.py:8471, print at :8625), so the card's quiet check counts batch traffic.
- `bench/card-138/arms.py` measures from API timings only - no engine-log summary assumption.
- Same assumption elsewhere, outside the plan's scope, noted for the record:
  `tools/card_tests/park_beside_stream.py:300` (`PROMPT_RX` reads the serve: line from the engine log for the
  restore check) and `tools/card_tests/ds4_w4a8_kl.py` (reads the **ds4** engine's serve: line - a different
  binary; whether its batch path writes one was not investigated).

## Files

- tools/card_tests/p40_sweep.sh (step 1, 5881b2c774)
- tools/test_p40_sweep_summary.py (step 2, b1e37985c1 - new)
- REPORT-p40-sweep-batch.md (this file)

## Tests run and their results

- `python3 tools/test_p40_sweep_summary.py` - **15 tests, OK** (the plan's new unit test, both log shapes; run
  once).
- `bash -n tools/card_tests/p40_sweep.sh` - clean (syntax gate on the patched script).
- Manual scratch run of the extracted matcher against the reporter's example figures - reproduced (951.5).
- No other test modules run (the plan names none; the existing tools/test_p40_sweep_disk.py and
  tools/test_p40_sweep_report.py were left to the manager if wanted - the disk one's `--dry-run` cases exercise
  the patched script's option parser, untouched here).

## GPU owed to the manager (none run here)

1. The end-to-end batch sweep the patch is for: a `--batch 8`-style production config through
   `p40_sweep.sh --only SAGUARO_DENSE_F32=1 --pairs 2` (the reporter ran exactly this with the patch: 8 runs,
   exit 0, ~12 minutes), then their 15-pair SIDE_MIXER=2 / FUSE_DECODE=1 / ARGMAX_ROWS_SM61=1 sweep.
2. A parallel-1 config re-run of any arm, to confirm the serve: path still reads as before on the card.
3. A batch-slot answer that ends with zero tokens (the no-done-line edge) - confirm the run stops with the
   wait_summary message rather than hanging elsewhere.

## Open questions

1. On a batch config the sweep's figures come from the batch slot path, so they compare **within** a sweep but
   not against single-request sweep tables (the reporter's caveat, kept).
2. Whether to widen `bench/card-1310/arms.py`'s `REUSED_LINE` to the batch admitted line (every rep of a batch
   config currently carries the "assertion checked nothing" note) - left as a follow-up; the plan said check.
3. The reporter's separate ask - a card-room check before the sweep starts its own server (their
   CUDA-out-of-memory failure when an earlier server held the cards) - is not in this plan and was not done.
4. `park_beside_stream.py`'s `PROMPT_RX` and the ds4 kl tool's serve: line reading have the same assumption on
   batch configs; out of scope here, listed for triage.