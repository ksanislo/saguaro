# REPORT-t1-restore-check-qfn - tools/qwen4/restore_check.py ported to the compiled QFN engine's --serve protocol

Base: saguaro/q1-t1-restore-check-qfn (f53cc6e24). Plan: PLAN-t1-restore-check-qfn.md (t1).

`tools/qwen4/restore_check.py` still drove the removed q36 runtime driver's protocol, so the "many returning
conversations, cold cache, old vs new build" timing (the one F10 needed) could not run on Qwen4 any more. This
port makes the tool start the compiled QFN engine, seed N conversations, restart, send all N next turns at once,
and report per-conversation restore time and recall - in QFN's own batch protocol, with the q36 code gone. Two
commits plus this report:

- 5b6ea0fc2  the port: the q36 driver's protocol, env and flags out; the engine's own lines in.
- de2895d93  the unit tests (a fake engine that speaks the engine's exact line formats, no GPU) and the two bugs
             they exposed, both fixed.

No GPU runs were made (owner rule). Everything below that was measured was measured on the CPU tests; the card
commands for the manager are at the end.

## Why the tool drives the engine's --serve protocol directly

The plan's first option - start the engine through `serve/server.py --engine qfn` - does not exist: server.py's
`--engine` takes only `mock` and `strata` (engines/qfn/serve/server.py:9455). The compiled engine *is* the strata
engine, and `serve/qfn_engine.py` (StrataEngine) drives it over the engine's `--serve` line protocol. So the tool
takes the plan's sanctioned alternative: it starts the compiled engine directly on that same `--serve` protocol,
exactly as qfn_engine.py does. It cannot go through the strata wrapper because the check needs the raw lines
(`BGEN`/`BT`/`BADM`/`BDONE`, `ctx_source=`, `sess_event=`) and direct control of engine restarts, the session
folder and the turn save - the HTTP server adds a layer the check does not want. `serve/qfn_engine.py` is generated
from `engines/qfn/serve/server.py` by `tools/saguaro/extract_qfn_engine.py`; neither was hand-edited (the port adds
no engine behaviour, it only changes what the tool starts and reads).

## What the port changed (q36 protocol -> QFN)

- **Environment.** Removed `SAGUARO_Q36_FIXED_SLOTS`, `SAGUARO_Q36_MTP_BATCH_MAX` and `SAGUARO_Q36_RESTORE_BESIDE`
  - no `SAGUARO_Q36*` key exists anywhere in `engines/qfn` or `serve` (verified). Kept `SAGUARO_NO_LARGEPAGES=1`
  and the `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` card selection.
- **Engine args.** The default `--engine-args` was the q36 driver's `--split-gpus 4 --kv-resident 32768 --mtp 3`;
  it is now `--layer-split auto --kv-resident 32768`. QFN has no `--split-gpus`, and its `--mtp` takes a path
  (generate.cpp:3084/3236 name `--kv-resident` and `--layer-split`), so the q36 integer `--mtp 3` is not a default.
- **Attribution lines.** The q36 "read a saved conversation back ... beside N decode windows" / "read back a saved
  conversation of N tokens (continued at M) in X s" lines are gone. In their place the tool reads the engine's own
  lines and attributes each to its conversation by its prompt length and saved token count (the conversations carry
  their own lengths, so they never collide):
  - `INFO ctx_source=<disk|ram|gpu|none> ctx_reused=<n> ctx_prompt=<n>` (generate.cpp:22129) - the conversation's
    context source and how much of it came back;
  - `INFO sess_event=<read|restored|parked|turn_saved|wrote|dropped|...> sess_tokens=<n> sess_bytes=<n>
    sess_ms=<int> sess_why=<word>` (session_dir.cpp:1080) - every `sess_ms` is an integer (`%.0f`); `read`
    carries `sess_why=prefetch|request` (the folder's pool vs the serve loop reading inline), `restored` carries
    `sess_why=disk|ram`, `turn_saved`/`wrote`/`parked` carry the save/park reasons;
  - the stderr `conversation cache: parked ... ms` / `restored ... ms` lines and the budget line
    (`saguaro serve: conversation cache: ... N MiB for up to M parked conversations`, generate.cpp:11183).
- **The sleeps became `wait_saved`.** The fixed sleeps that waited out the folder's writer are replaced by
  `wait_saved(run, tokens, timeout, tol)`, which waits for the `turn_saved` / `wrote` / `parked` events within
  `--save-timeout` (default 900 s). The turn save happens behind the engine's back (`SAGUARO_TURN_SAVE`, on by
  default, generate.cpp:25439), so a fixed sleep was both too short and too long; the event wait is exact.
- **`alone`.** Seeds A on a throwaway engine, then restarts, so its next turn is a true read-back from disk (not a
  warm in-process hit).
- **`many`.** Gains the recall the item always promised: the conversations' next turns first run once on the live
  engine (the *unbroken* answers - same slots, same batch shape the reload runs in), the engine restarts, and all
  N next turns are sent at once. Per conversation it reports the ctx source, the time to its context line, its
  first token, its read's time and kind (`prefetch` or `request`) and its restore's time, and whether its answer is
  the unbroken run's. `PASS` needs all resumed from disk, the first-send-to-last-context window under
  `--many-ratio` of the total read time (serialized reads give ~1.0), and every answer identical to the unbroken
  one. The answers go into `answers.json` as `M<k>_next_disk_many` and `M<k>_next_unbroken` for `--compare`.

## The two bugs the unit tests exposed (de2895d93)

- **`many` built each conversation's prompt wrong.** It used `rot(starts, k)` - rotating the *list* of the three
  start prompts - so `long_prompt` nested three lists into the ids and the `BGEN` line read `"[248045,..."`. The
  engine's line parser (and the fake's) choke on that. Fixed to `rot(starts[k % len(starts)], k)`: one flat,
  rotated start, so the conversations still diverge early (the rotation is kept) but the ids are a token list.
- **`ram` ran on the shared session folder and could never observe a RAM restore.** A `beside` run leaves a *deeper*
  copy of the conversation in the shared folder (its restore turn's save), and generate.cpp:21626 takes a disk file
  only when it is **strictly deeper** than the slot's hold, the RAM cache and any resume
  (`from_disk > max(resume, slot_tokens, parked.tokens)`); a tie goes to the one already in hand. So in a shared
  folder the slot-6 turn came back from *disk* and the RAM path was never exercised. The item now seeds A into its
  own folder (`sessions-ram`), where the parked copy ties the folder's copy and wins (RAM), making the item
  order-independent. This is a deliberate change from the old tool's "same folder" behaviour - it is what lets the
  item actually see a RAM restore on QFN.

## Files

- `tools/qwen4/restore_check.py` - the port (5b6ea0fc2) and the two fixes (de2895d93).
- `tools/qwen4/test_restore_check.py` - new, 13 tests (de2895d93).
- Unchanged: `serve/qfn_engine.py`, `engines/qfn/serve/server.py`, `tools/qwen4/saves_check.py`,
  `tools/qwen4/mtp_check_prompts.json`.

## Verification (CPU only; no GPU runs)

- **Unit tests** (`tools/qwen4/test_restore_check.py`, 13 tests, all pass, ~22 s; `python -m unittest
  tools.qwen4.test_restore_check -v`). An embedded fake engine speaks the engine's exact `--serve` line formats -
  `INFO`/`READY`, `BGEN` -> `sess_event=read` / `sess_event=restored` / `ctx_source=` / `BADM`, `BT`, `BDONE`,
  `BSTOP`, the turn saves behind the engine's back, the parks and direct writes of a displaced conversation, and the
  session folder in a state file that survives a restart - and its selection matches generate.cpp (a disk file wins
  only when strictly deeper than the slot's hold, the RAM cache and any resume; the RAM cache wins when deeper than
  those; a tie goes to the one already in hand). The items run here: `beside`, `ram`, `alone`, `many` (the seeds,
  the unbroken answers, the restart, the sends at once, the recall), `beside`-then-`ram`, `--compare`, plus the
  engine's line formats pinned against the regexes, the q36 protocol gone from the source, `max_gap` and
  `wait_saved`. `nvidia-smi` is never invoked (`subprocess.run` patched to fail; the idle metric is n/a on a CPU
  box). The tests run with `--long 3000`, not the 110000 default: with 110K-token prompts the fake's prefix match
  and 473 KB `BGEN` parse dominate and its handler threads never reach their read sleeps together, so the
  "parallel" reads staggered ~100 ms apart and the window looked serialized (ratio 1.00); at 3000 tokens every
  conversation is still >= 997 apart (the attribution step) and the reads overlap - ratio ~0.4 parallel, ~1.0
  serialized. Driven in-process, `saves_check.Engine` leaves the subprocess pipes unclosed on `quit()`, so a
  cosmetic `ResourceWarning` can appear at GC; it is pre-existing Engine behaviour, not a test failure (the module
  reports OK).
- **Full tools suite** (`python -m unittest discover -s tools -p "test_*.py"`): `Ran 2193 tests in 573.4 s`,
  `FAILED (failures=11, skipped=32)`. The diff against the pre-change baseline is **exactly one** test -
  `test_setup_dash.Start.test_only_maya_s_tabs_and_starting_maya_before_it_runs` - which is flaky (three isolated
  re-runs: OK, OK, FAILED) and unrelated (`test_setup_dash.py` has no reference to qwen4, restore_check or
  saves_check; this port touches only `tools/qwen4/`). The other 10 failures (test_quality_score, test_rename_upstream,
  test_maya_metal, test_build_py, test_setup_dash.GraphModes, and one KL subtest) are all present in the baseline -
  pre-existing, environment-dependent, none from this port. No regressions.

## The manager's card commands (QFN engine)

Build the engine first (`tools/qfn/build.sh`, e.g. `build/saguaro-qfn`); the model is the one F10's report named -
adjust the path to the box's. `--engine-args` matches the port's default and can be omitted.

```sh
# the new build: all items; 'many' seeds 6 conversations, restarts, and resumes all six at once
python3 tools/qwen4/restore_check.py \
  --model /opt/llm/models/Qwen4-35B-A3B-UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --exe build/saguaro-qfn --gpu 0,1,2,3 --parallel 8 --long 110000 \
  --engine-args '--layer-split auto --kv-resident 32768' \
  --items beside,ram,alone,many --many 6 \
  --work /data/llm/logs/restore-t1-new
# the contrast: the same against an older build's run (its reads serialize, so 'many' fails the ratio by design,
# and its answers are what --compare checks the new build against - the restored text is the same, every answer)
python3 tools/qwen4/restore_check.py --compare \
  /data/llm/logs/restore-t1-old/answers.json /data/llm/logs/restore-t1-new/answers.json
```

A passing run reports, per `M<k>`: `ctx_source=disk` (each attributed), to-ctx and ttft clustered instead of strung
out over the serialized window, the ratio well under `--many-ratio` (default 0.75), the reads `sess_why=prefetch`,
and every answer identical to its unbroken run's. If `many` fails on the ratio with 6 of 6 disk: look for
`sess_why=request` reads in the engine log (a job whose ids never matched - the serve loop then read inline, correct
but serialized) and the folder's read times against `--long` (the ratio's denominator).

## Open questions / notes for the manager

- `serve/server.py --engine` has no `qfn` choice (only `mock`/`strata`, server.py:9455); the tool drives the
  compiled engine's `--serve` protocol directly, as the plan allows. Nothing in `serve/` needed changing.
- `ram` now seeds into its own folder (`sessions-ram`) instead of the shared one - see the fix above. This is the
  one deliberate behaviour change from the old tool, and it is what makes a RAM restore observable on QFN.
- There is no QFN equivalent of q36's `SAGUARO_Q36_FIXED_SLOTS` (no `SAGUARO_Q36*` key exists). If a card recall
  check ever needs deterministic expert-slot routing, that knob is gone on QFN; the port relies on the engine's own
  slot/batch determinism instead, and `--compare` (unbroken vs reloaded answers) is the recall check.
- No GPU runs were made (owner rule); every measurement above is CPU. The card runs - the real `beside,ram,alone,
  many` with `nvidia-smi` idle sampling and the old-vs-new `--compare` - are left to the manager.