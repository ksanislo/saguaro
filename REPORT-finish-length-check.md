# finish-length-check - REPORT

Ken 12-08: the Monitor showed a request (mangonel, ~08:27 PST, OpenAI API, prompt 118,755, 458 tokens out,
max 32,000) as finish "Max tokens" (= `finish` `"length"`), while the engine logged the 458-token answer as
`(stop, cancel=False)`. The server's recorded and returned `finish_reason` said the answer hit the token
limit; the engine's own word for it was that it ended on its stop/EOS.

## What changed

`serve/server.py`, `Service._answer` (one block, after the token loop and the salvage, before the cancel
check): when the token-level checks never set `finish` - it is still the opening `"length"` - and this
request's own `DONE`, or the batch slot's `BDONE`, reported `"stop"`, the engine's finish now wins:

```python
eng_last = getattr(self.engine, "last", None)
if finish == "length" and eng_last is not engine_last0 \
        and isinstance(eng_last, dict) and eng_last.get("finish") == "stop":
    finish = "stop"
```

`serve/test_qfn_finish_slot.py` (new): the regression test, CPU only, behind the real `StrataEngine`.

Commit `7b977dc6d` carries both (the fix and its regression test, one logical change). This report is
force-added past the ambient `REPORT-*.md` exclude per the run instructions; `PLAN-finish-length-check.md`
is left uncommitted (see Notes). No attribution lines. No GPU, no engine, no `nvidia-smi`.

## The bug

`Service._answer` opens `finish = "length"` (server.py:7361) and sets `"stop"` only on the paths its own
token-level checks read as the turn's end:

- a stop id in the answer that is not quoted (server.py:7714, `t in self.stop_ids and not quoted`);
- the end-of-turn marker inside the thinking once the restarts are spent (server.py:7666);
- a client stop string, or `single_tool` completing a tool call (server.py:7828-7830, `stopped`);
- the loop guard's `LOOP_STOP` (server.py:7606).

It never consults the engine's own word for how the answer ended. The engine reports that on its `DONE`
line (`StrataEngine._parse_done`, qfn_engine.py:1485) or, for a batch slot, its `BDONE` line
(`_apply_bdone`, qfn_engine.py:1883) - both land in `engine.last["finish"]`, which the request's figures
already read (server.py:7932) but its `finish` does not.

A QFN answer written by a batch slot ends `BT <slot> <tok>` ... `BDONE <slot> <n> stop`. The engine prints
the slot's stop token before the `BDONE` (generate.cpp:16495-16503, 16886-16896, 17257-17269: `fin = eos ?
"stop" : ...` only when the token just emitted is in `o.eos_ids`). So the wire always carries the engine's
stop token right before `BDONE stop`. The divergence is on the server side: if that last streamed token is
one none of the checks above reads as the turn's end, `finish` stays `"length"` while `engine.last["finish"]`
is `"stop"` - the Monitor row and the returned `finish_reason` say "Max tokens", the engine logged "(stop,
cancel=False)". The two come from different sources: the `finish` variable is the server's, the `(stop, ...)`
in the done line is printed from the same variable (server.py:8004-8005) but reflects what the server
*believed*; the engine's `BDONE` - its own word - was `"stop"` all along.

### Why the server's checks can miss the slot's stop token

The token checks read the turn's end off `self.stop_ids` (server.py:7714) and skip a marker inside the
thinking only when it is not the engine's own EOS (`t not in self.eos_ids`, server.py:7663), and treat a
marker as quoted only when it is a stop id but not an EOS id inside a call or code fence (server.py:7711).
For the GLM/Qwen pack tokenizer the `special_ids` hold no `"eos"` word, so `eos_ids` is `stop_ids`
(server.py:4140) and a genuine stop token is never skipped or quoted - the plain path works, which is why
this is intermittent and not every slot answer. The divergence needs the slot's last token to fall outside
what those checks read as the turn's end. The candidate paths, all of them real and all now covered:

- the engine's stop id is not one of this server's `stop_ids` for that vocabulary (a pack whose
  `--eos` differs from the turn-end tokens the server collects at server.py:4080-4097);
- a reasoning restart's continuation tail: the last restart drains the current call's tail to `SEGMENT`
  (server.py:7700-7708) and the continuation is a fresh engine call whose own end the checks must still read;
- an MTP/draft window or a `going_solo` hand-back where the stop token is consumed by the leg that ends the
  request rather than streamed as a token the answer's checks see.

The exact trigger for mangonel's one request is not pinned from the tree alone (it needs the engine's log
lines beside the Monitor row); the fix is deliberately path-independent - it reconciles at the end of
`_answer` whatever ended the answer - so it covers all of them and any not yet seen.

### The other two paths the plan named

- **Reasoning-budget wrap.** The soft close (`_sliced`, server.py:7128-7150) extends `produced` with the
  `</think>` and starts a fresh engine call for the answer; that call's end is read by the same token checks,
  and if one is missed the reconciliation at the end of `_answer` still adopts the engine's finish. No
  separate defect: the wrap's continuation ends like any other answer.
- **Tool-call close.** `single_tool` sets `stopped` on a complete call and `finish = "stop"` (server.py:7825-7830);
  the ordinary path ends on the turn-end token after the call. The salvage that reads a call out of the
  thinking runs only when `finish == "stop"` already (server.py:7841). Neither has a defect beyond the
  general "the server never reads the engine's finish", which the fix closes.

## The fix

The block above, in `Service._answer`, placed after the salvage and before `if cancel.is_set()`:

- It fires only when `finish` is still the opening `"length"` - the token checks set `"stop"`/`"error"`
  themselves on their paths, and `"cancel"`/`"disconnect"` are set later, so a real engine `"length"` (the
  answer hit the token limit) is left `"length"`: the engine's `BDONE`/`DONE` then also says `"length"` and
  the `== "stop"` test fails. The change is targeted, not a blanket adoption.
- `eng_last is not engine_last0` is the identity check `Service` already uses for the request's figures
  (server.py:7932-7933): `engine_last0` is captured before the request (server.py:7397) and `_parse_done`
  / `_apply_bdone` replace `engine.last` with a fresh dict, so the test is true only when *this* request's
  own `DONE`/`BDONE` arrived. A death, an error or a disconnect - where no `DONE` was read - keeps the
  previous request's `engine.last` object and is untouched; `own_prompt_figures` (server.py:8033) copies
  `last` with `dict(last, ...)`, so the `finish` survives that path too.
- `getattr(self.engine, "last", None)` rather than `self.engine.last`: engines without a `last` attribute
  (the test doubles `LoopingEngine`, `Spelled`, `Out`, `SeqEngine`) must not raise. This was caught by
  `test_loop_guard` on the first cut (three `AttributeError`s) and fixed before committing.
- It is placed after the salvage so it changes only the recorded and returned `finish_reason` (the history
  row, the `ended` row, the done line, the OpenAI/Anthropic `finish_reason`), not the event stream. A
  reasoning-only turn whose stop token the server missed therefore records `"stop"` without the salvage's
  `THINK_STOP_NOTE`; that note is cosmetic and the `finish_reason` is what an agent client acts on. Moving
  the reconciliation above the salvage would make the note fire too, at the cost of an event-stream change
  the plan did not ask for - left as a follow-up if Ken wants it.

## The test

`serve/test_qfn_finish_slot.py` drives a request through the real `StrataEngine` over a fake batch engine
(the established pattern of `test_qfn_batch_stats.py`: a subprocess speaking the wire protocol, `Popen`
mocked to run it). The fake answers a `BGEN` with the admission's own token (`T 65`, the GEN-1 leg), its
`DONE` (finish `length`: the admission hit its 1), `BADM 1` (the slot writes the rest), then the slot's
window tokens (`BT 66..69`) and the `BDONE`. One slot is held busy so the request is admitted to a batch
slot, not the solo path. The streamed tokens are ordinary bytes - `A B C D E`, none in the tokenizer's
`stop_ids` - so the server's own checks never set `finish`, exactly the divergence.

- `test_a_slot_the_engine_ended_on_stop_is_recorded_stop` - `--fin stop`: the engine's `BDONE` says stop.
  Asserts `engine.last["finish"] == "stop"`, the returned `finish_reason == "stop"` and the history row
  `("stop", 5)`, for both a plain and a thinking request. **Before the fix this fails `'length' != 'stop'`**
  (confirmed on the tree at `ec20e9978`); after, it passes.
- `test_a_slot_the_engine_ended_at_the_token_limit_stays_length` - `--fin length`: the control. The engine's
  `BDONE` says length, so the answer stays `"length"` - the fix adopts an engine `"stop"`, never turns an
  engine `"length"` into a `"stop"`.

## Verification

CPU only, one module at a time, `/opt/llm/saguaro/.venv/bin/python`, no GPU, no engine, no `nvidia-smi`:

| module | result |
| --- | --- |
| `serve.test_qfn_finish_slot` | 2 OK (the repro fails `'length' != 'stop'` before the fix, passes after) |
| `serve.test_server` | 245 OK |
| `serve.test_loop_guard` | 67 OK (caught the `AttributeError` on the first cut of the fix) |
| `serve.test_qfn_batch_stats` | 7 OK |
| `serve.test_qfn_vram_finish` | 6 OK |
| `serve.test_multi` | 15 OK |
| `serve.test_priority` | 101 OK on the confirming run |

`test_priority` first run showed one failure (`AssertionError: False is not true`); the confirming run was
101 OK. It is a timing `assertTrue` (the FIFO/lock `wait_turn`/`acquire` and the `resumed_from` boundary
checks - none about `finish`), and the fix is a deterministic conditional over `finish_reason` recording
that touches no scheduling path, so it cannot produce an intermittent failure. The `ResourceWarning`s
(unclosed `/proc/stat`, `/proc/cpuinfo` in `telemetry.py`) are pre-existing and unrelated.

No CHANGELOG entry: the plan does not ask for one.

## GPU runs left to the manager

The fix is in the server's finish recording and is covered on CPU. The engine-side confirmation needs the
hardware the report is about:

- a real QFN batch-slot run (the mangonel shape: a parallel request admitted to a slot, `--batch >= 2`, an
  answer the engine ends on its stop/EOS) confirming the Monitor row and the returned `finish_reason` read
  "stop" / `"stop"` and agree with the engine's `(stop, cancel=False)` log line, where before they could
  disagree;
- the same run under `SAGUARO_BATCH_WRAP_SPILL` and with a thinking budget that wraps, to confirm the
  reconciliation holds on the budget-wrap continuation;
- a tool-call answer in a slot, to confirm the `single_tool` close still reads `"stop"` and the salvage is
  unaffected.

## Notes

- **PLAN vs run-instructions commit conflict.** The plan says "never commit REPORT/PLAN files"; the run
  instructions say to write and commit this report. The shared `.git/info/exclude` names both
  `PLAN-finish-length-check.md` and `REPORT-finish-length-check.md` (and `PLAN-*.md` / `REPORT-*.md`), and
  the house way in the recent log (e.g. `35d475ca4`, `ab7ec6f63`, `9b3de928d`) is to force-add the REPORT
  past that ambient exclude "per the run instructions" while leaving the PLAN uncommitted. Followed that:
  this report is force-added, the PLAN is not. If Ken prefers the plan's rule for this task, `git rm
  --cached REPORT-finish-length-check.md` reverts it.
- **Open question.** The exact trigger for mangonel's single request is not pinned from the tree (it needs
  the engine's `BT`/`BDONE` lines beside the Monitor row). The fix is path-independent and the test covers
  the divergence class; if the engine log for that request is still to hand, the slot's last `BT` token id
  against the pack's `stop_ids` would say whether it was the stop-id-outside-`stop_ids` path or a restart /
  MTP / `going_solo` one.
- Scratch repros (`scratch/finish-length-check/`: `repro_bug.py` and the earlier `repro_*.py`) are under the
  ignored `scratch/` and are not committed; `repro_bug.py` is the minimal standalone form of the test's fake.