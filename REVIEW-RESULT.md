# REVIEW-RESULT - T4b park_beside fix (diff 15a262b..97c1ce9 vs PLAN/REPORT-t4b-park-beside-fix)

**VERDICT: MERGE-WITH-NITS**

Reviewed: `tools/card_tests/park_beside.sh`, `tools/card_tests/park_beside_stream.py`,
`tools/card_tests/test_park_beside.py`, `REPORT-t4b-park-beside-fix.md` (the only four files the diff
touches). Re-ran the plan's test module: `test_park_beside.py` -> Ran 39, OK; `bash -n park_beside.sh`
clean - both match the report.

## Findings by severity

### Medium

1. **`verdict`'s gap pick uses falsiness, not `is None` - a genuine `outside_max_gap=0.000` (or an empty
   outside set) silently reverts to the exact number T4b exists to exclude** -
   `park_beside_stream.py:433`: `_gap(on, "outside") or _gap(on, "max")`. `float("0.000") == 0.0` is falsy,
   and when every during-window gap overlaps a read window `stats()` yields `max=None`, `stats_lines` writes
   `outside_max_gap=` empty (`park_beside_stream.py:253-255`) and `read_kv` drops the key
   (`park_beside_stream.py:402-409`) - either way the code falls back to `max_gap`, the C-read number,
   while the `_gap` docstring (`park_beside_stream.py:412-414`) promises the fallback is "for an older stats
   file" only. Direction: an on-arm that stalled nothing outside reads falls back to its own 3.7 s overall
   max and gets a false CHECK; an off-arm with an empty outside set falls back to its inflated overall max
   and a PASS becomes easier - the latter is the unsafe direction. The same arm also exits CHECK with the
   wrong reason "an arm streamed no tokens" (`park_beside_stream.py:434-436`) when it streamed fine and just
   had no gap outside a read. Fix: `x if x is not None else fb` and distinguish "key absent" (old file) from
   "column present but empty". The identical falsiness in `show()` (`park_beside_stream.py:427-430`) prints
   no "outside the prompt reads" clause for a real `0.000` - cosmetic. Unlikely to bite at real decode rates
   (>= ms gaps), hence not FIX-FIRST.

### Low

2. **restore is credited to whichever prompt line is LAST in the log, not to A's re-send** -
   `park_beside_stream.py:371-377` takes `prompt_events[-1]` and `evidence_lines` turns its `R>0` into
   `restore=1` (`park_beside_stream.py:386`). The plan says "the engine's ... line **for that request**".
   C1..Ck share park_build's identical filler prefix, so one of their lines can carry `R>0`; if A's
   re-send's line ever fails to reach the log (engine died, a 400 the shell only warns about at
   `park_beside.sh:238`, a lost flush), a C line silently stands in and fakes the restore. Narrow window; a
   prompt-size sanity match (last line near A's SIZE) or the request count would close it.
3. **mm3 two-NOTE rule can false-positive, and its NOTE dedup can false-negative** -
   `park_beside_stream.py:226-230`: two stamped NOTEs plus C inside proves "parked beside" even if the two
   NOTEs are two unrelated saves (the report's own open question 2); and `park_seen` dedups by exact
   millisecond (`park_beside_stream.py:344-348`), so two NOTEs stamped in the same ms collapse to one and
   the on-arm reads INCONCLUSIVE.
4. **NCONV probe is timing- and source-fragile** - `park_beside.sh:183-200`: the config probe reads
   `$CFG_SRC`, so a `SAGUARO_TEST_EXE=` build whose default parallelism differs from the config's
   `--parallel` is not seen, and the start-up-line fallback reads `$LOG` immediately after readiness - if
   the engine's log has not flushed that line, NCONV=1 -> K=1, exactly the run-1 one-C shape. The
   INCONCLUSIVE guard catches this, so it degrades honestly, but the card can print N=1/k=1 for a 4-slot
   engine.
5. **Process deviation from the per-step commit instruction** - plan items 1-3 plus the addendum land in a
   single code commit (`bcdf691c7`), where the run brief asked for a commit after each numbered step. The
   report states the deviation and a defensible reason (all four edits land in the same three files and only
   the final state is green, `REPORT-t4b-park-beside-fix.md:94-96`). Noting, not re-litigating.
6. **The two new shell-side steps have no automated coverage, and the multi-C test does not pin
   concurrency** - the a2-from-a.json builder and the NCONV probe live in heredocs inside
   `park_beside.sh:228-237` and `park_beside.sh:183-197`; the report only documents manual spot checks. And
   `test_every_c_fires_at_once_and_all_are_answered` (`test_park_beside.py:396-405`) asserts all C's were
   sent/answered but never asserts their in-flight windows overlap, so "fired CONCURRENTLY" (the plan's
   item-2 mechanism) is exercised in shape, not enforced in timing.

### Nits

7. Stale comment: `park_beside_stream.py:328` says prompt events carry `"window"`; the dict has only
   key/ts/reused.
8. `park_beside.sh:272-274` feeds `--park-inside n/a` whenever the key is missing from `on.stats`, and
   `park_beside_stream.py:442-443` then says "give stats the engine log" even though the shell always gives
   it (the real cause is a stats-less arm) - mildly misleading reason line.
9. Clocks: `parse_ts` (`park_beside_stream.py:304-315`) compares local-`mktime` log stamps against the
   client's `time.time()`; a DST change mid-run or a launcher in another TZ skews every window/park time by
   an hour. Already the report's open question 4 - left as accepted.

## Verified clean

- **Generated file rule / engine paths**: the diff touches only the three `tools/card_tests/` files plus the
  report; `serve/qfn_engine.py`, `engines/qfn/serve/server.py` and all engine source are untouched, so the
  generator rule holds trivially and the engine's feature-OFF behaviour is byte-identical by construction.
  The card test's own OFF path (stats without `--engine/--engine-log`) writes the same key set and numbers
  as before (`test_park_beside.py:138-139`).
- **Locks**: no locks anywhere in the helper; the C threads are daemon, each writes only its own `rec` dict
  (`park_beside_stream.py:130-142`), all are joined with a timeout (`park_beside_stream.py:159-160`).
- **stdout line interleaving**: no worker thread prints; the test's fake-server handler silences
  `log_message` (`test_park_beside.py:366-367`); the shell runs arms sequentially.
- **Plan fidelity**: item 1 - a2 is a.json's messages exactly + the returned answer + one short user message
  (`park_beside.sh:228-237`), restore also read off the last request line (`test_park_beside.py:222-242`);
  item 2 - N from `--parallel`/start-up line, k=N-1 C's of 200 tokens fired concurrently at the trigger
  (`park_beside.sh:210-215`, `park_beside_stream.py:151-155`), park-beside confirmed from stamps, PASS gated
  on `park_inside=1`, INCONCLUSIVE otherwise; item 3 - read windows marked from the stamped request lines,
  outside-the-read gaps reported and compared; addendum (a)(b)(c) - whole-log evidence with the
  `(SAGUARO_MM3_PARK_MB)` start-up NOTE pinned (`test_park_beside.py:159,190`), NOTE stamp never used as
  mm3's park time, `SIZE=120000`/`SIZE=100000` documented (`park_beside.sh:40-47`).
- **Tests really exercise the change**: outside-window stats, window/park-time extraction, all six
  `park_midstream` cases incl. the run-1 late-NOTE shape, restore-by-request-line (0-reused vs reused), the
  multi-C `collect` against a fake server, the new verdict rules incl. INCONCLUSIVE and dead-arm CHECK, and
  a CLI stats-over-fake-timed-log end-to-end - 39 tests, all green here.
- **Housekeeping**: no secrets or outside-repo paths added (scan of the diff's added lines); scratch stays
  under `--out`/`scratch/`; the two commits carry no Co-Authored-By/Claude-Session/Assisted-by lines; the
  report's re-run claims (39 OK, `bash -n`) reproduce exactly.
