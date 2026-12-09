# REVIEW-RESULT - finish-length-check

MERGE-WITH-NITS

Reviewed `git diff ec20e9978..HEAD` (serve/server.py +11, serve/test_qfn_finish_slot.py new, REPORT-finish-length-check.md)
against PLAN-finish-length-check.md and REPORT-finish-length-check.md. Read-only: no code edited, nothing committed but
this file. Relative paths only; no GPU, no engine, no nvidia-smi; temp work under scratch/ (removed after).

## The change, verified

serve/server.py:7867-7877 (HEAD): after the token loop, the salvage and before `if cancel.is_set()` (serve/server.py:7878-7879),
when `finish` is still the opening `"length"` (serve/server.py:7361) and `engine.last` is a dict that is not `engine_last0`
(captured serve/server.py:7397) and its `finish` is `"stop"`, the engine's finish is adopted. Checked point by point:

- Correct for the target class. A slot answer whose last streamed token none of the server's checks reads as the turn's end
  (serve/server.py:7606, 7666, 7714, 7825-7830 in the base tree - all cited lines verified) keeps `finish = "length"` while
  the engine's `BDONE`/`DONE` says `"stop"` (`_parse_done` serve/qfn_engine.py:1485-1488, `_apply_bdone` serve/qfn_engine.py:1883-1890,
  both replace `last` with a fresh dict; the engine prints the slot's stop token right before `BDONE ... stop`,
  engines/qfn/src/program/generate.cpp:16495-16503). The adopted value reaches every consumer that reads `finish` after the
  block: the `ended`/history rows and the done print (serve/server.py:7937, 7979, 8004-8005), the `done` event, and the
  OpenAI `finish_reason` (serve/server.py:8316) / Anthropic `stop_reason` (serve/server.py:8554-8556) mappings.
- Targeted, not a blanket adoption: fires only on the opening `"length"`; the token checks' own `"stop"`/`"error"` and the
  loop guard's `"stop"` are untouched, and an engine `"length"` fails the `== "stop"` test, so a genuine token-limit answer
  stays `"length"` (pinned by the test's control case). `EngineDied`/`ValueError` raise before the block; `GeneratorExit`
  skips it (no yield inside); `cancel` still wins after it (serve/server.py:7878-7879).
- Guards are right: `getattr(self.engine, "last", None)` + `isinstance(eng_last, dict)` cover engines/doubles without a dict
  `last` (the report's `test_loop_guard` AttributeError catch). The identity test matches the figures code's established
  pattern (serve/server.py:7944); every mid-request replacement of `last` on this request's own path keeps it this request's
  - the SAGUARO_SLOT_ADMIT admission figures carry `"finish": "length"` (serve/qfn_engine.py:2667), and
  `own_prompt_figures` (serve/server.py:8044-8052) / `add_carry` (serve/qfn_engine.py:4411-4420) copy `finish` through.
- Behaviour unchanged off the divergence: the block adds no print, no yield, no lock acquisition - event streams, salvage and
  the `THINK_STOP_NOTE` behaviour are byte-identical for every request that does not hit the class; only the recorded and
  returned `finish_reason` changes, and only when the engine said `"stop"` and the checks said nothing.
- No nested lock acquire, no new thread, no stdout line from the block; `engine.last` is read by reference (GIL-atomic
  rebind by the pump), the same as the pre-existing figures read.
- Generated files: serve/qfn_engine.py is untouched by the diff, so the generated-file rule is satisfied trivially. (Note:
  this worktree has no engines/qfn/serve/ and no tools/saguaro/extract_qfn_engine.py, and serve/qfn_engine.py's own header
  says "This file is the source: edit it directly" - the run instructions' generator path belongs to another checkout
  layout. serve/server.py is hand-written source.)
- No paths outside the repo and no secrets in the committed code: the test builds its fake under `tempfile` and resolves
  its root from `__file__` (serve/test_qfn_finish_slot.py:24, 95-97), the established pattern of test_qfn_batch_stats.py.
- Report accuracy: every line citation I checked lands on the cited code in the base tree (server.py:7128-7150, 7361, 7397,
  7606, 7666, 7700-7708, 7714, 7825-7830, 7841, 7932-7933, 8004-8005, 8033, 4080-4097, 4140; qfn_engine.py:1485, 1883;
  generate.cpp:16495-16503 and the `fin = eos ? "stop" : ...` sites).

## The test, verified

serve/test_qfn_finish_slot.py drives a request through the real `StrataEngine` over a fake batch engine (Popen mocked,
CPU only), one slot held busy so the request is admitted to a slot, streamed bytes none in `stop_ids` - exactly the
divergence. I ran it myself, one module, the plan's named test:

- At HEAD: `TMPDIR=scratch /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_qfn_finish_slot -v` - 2 OK (the done
  lines show `(stop, cancel=False)` for the repro and `(length, cancel=False)` for the control).
- Before the fix: I extracted the base tree (`git archive ec20e9978` into scratch/pre), dropped the new test in, and ran
  it - both subtests of `test_a_slot_the_engine_ended_on_stop_is_recorded_stop` fail `AssertionError: 'length' != 'stop'`
  (serve/test_qfn_finish_slot.py:132) and the control passes. The test really exercises the change, in both directions.
- The other modules the report lists (test_server 245, test_loop_guard 67, test_qfn_batch_stats 7, test_qfn_vram_finish 6,
  test_multi 15, test_priority 101) are not plan-named, so I did not re-run them; the block is a lock-free, yield-free
  conditional over a local, which cannot reach the scheduling or loop-guard paths, consistent with the report (including
  its disclosed one-off test_priority timing failure, which this diff cannot produce).

## Findings

No HIGH or MEDIUM findings. LOW:

- N1 (LOW, race, pre-existing pattern): `engine.last` is engine-wide. In batch mode (FIFO capacity = the engine's
  conversations) another request's `DONE`/`BDONE` can replace it between this request's engine generator ending and the
  new check - the window includes the `flush()`/`parser.release()` yields (serve/server.py:7831-7840) on blocked-call or
  Inkling-note turns. A request that genuinely hit `"length"` could then adopt a concurrent request's `"stop"` (or miss
  adopting its own). The identical race already exists for the request's figures (serve/server.py:7944) and the timings
  (`fresh is not before`), so the fix follows the accepted pattern; the common-case window is a few statements with no
  yield, and the impact is one `finish_reason` label. Not blocking; a per-request finish snapshot on the engine side would
  close it for both uses if Ken ever wants it.
- N2 (LOW, unreachable in practice): `engine_last0` is captured before the FIFO queue wait (serve/server.py:7397, before
  `_queue_wait` at serve/server.py:7429), so a predecessor finishing while this request queues makes the identity test true
  before this request's own engine call runs. Harmful only if this request's engine call ends without applying its own
  `DONE`/`BDONE`: the one such path is the SAGUARO_SLOT_ADMIT `BRA 0` early return (serve/qfn_engine.py:2462), whose `why`
  is in practice only `"cancel"` (the engine's `end_read` sites pass `"nonfinite"` or `"cancel"`,
  engines/qfn/src/program/generate.cpp:16841, 16850) - `"nonfinite"` raises `EngineNonFinite` before the block, and
  `"cancel"` means `cancel.is_set()`, so the check at serve/server.py:7878-7879 overwrites any adopted value with
  `"cancel"`. Capturing the identity token inside `_turn` (like `before`) would remove the theoretical gap. Not blocking.
- N3 (LOW, documented tradeoff): the block sits after the salvage (serve/server.py:7841), so a reasoning-only turn whose
  stop token the server missed records `"stop"` without the salvage's `THINK_STOP_NOTE` - an empty turn with finish
  `"stop"` and no note. The report scopes this deliberately (no event-stream change beyond what the plan asked) and leaves
  the move-above-salvage variant as a follow-up. Accepted as documented.

Nits (no action required):

- The plan says "never commit REPORT/PLAN files" while the run instructions said to commit the report; the report's Notes
  disclose the conflict and follow the house way (the shared info/exclude names PLAN- and REPORT-finish-length-check.md -
  confirmed with `git check-ignore --no-index`; the PLAN is left uncommitted, commit e3a8260a4 carries the REPORT only).
  Fine as recorded.
- serve/test_qfn_finish_slot.py:107-108 pokes engine internals (`slot_cv`, `slot_busy[0]`) to force slot admission - white-box
  but consistent with the suite's style; a future slot-picking change could need the test touched.

## GPU runs left to the manager (none run here)

- A real QFN batch-slot run (the mangonel shape: `--batch >= 2`, a parallel admission, an answer the engine ends on its
  stop/EOS) confirming the Monitor row and returned `finish_reason` read "stop"/`"stop"` and agree with the engine's
  `(stop, cancel=False)` log line.
- The same under `SAGUARO_BATCH_WRAP_SPILL` and with a thinking budget that wraps (the `_sliced` continuation, whose merged
  figures the block also reads).
- A tool-call answer in a slot, confirming the `single_tool` close still reads `"stop"` and the salvage is unaffected.

## Commits

7b977dc6d serves the plan's two named artefacts (serve/server.py, serve/test_qfn_finish_slot.py) as one logical change;
e3a8260a4 carries the REPORT only. Named paths, no attribution lines, working tree clean. This review is force-added past
the shared info/exclude that names REVIEW-RESULT.md - the house way.