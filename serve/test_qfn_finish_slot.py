"""PLAN-finish-length-check: a QFN answer written by a BATCH SLOT that the engine ended on stop (its BDONE says
"stop") is recorded and returned with the engine's finish - "stop" - not the server's opening "length".

The divergence: Service._answer opens finish = "length" and sets "stop" only when one of its token-level checks
reads the turn's end (a stop id in the answer, a client stop string, a single tool, the loop guard).  A batch
slot's last token can be one none of those checks reads - here ordinary bytes that are not in the tokenizer's
stop_ids - so the answer ends with finish still "length" while the engine's own word for the slot (its BDONE) is
"stop".  The Monitor row then says "Max tokens" while the engine logged "(stop, cancel=False)" (mangonel, prompt
118,755, 458 tokens out).  The fix in Service._answer lets the engine's finish win when the token checks never
set one, so the recorded finish_reason matches the engine's.

The fake engine below speaks the batch protocol behind the real StrataEngine: a BGEN is answered with the
admission's own token (T, the GEN-1 leg), its DONE (finish "length": the admission hit its 1), BADM 1 (the slot
writes the rest), then the slot's window tokens (BT) and the BDONE.  --fin sets the slot's BDONE finish.  The
tokens are ordinary bytes, never a stop, so the server's own checks never fire.  CPU only: no GPU, no real engine.
"""
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import serve.qfn_engine as qe  # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from serve.server import ByteTokenizer, Service, openai_chunks, openai_collect  # noqa: E402

FAKE = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 0
N = int(args[args.index("--n") + 1]) if "--n" in args else 5
FIN = args[args.index("--fin") + 1] if "--fin" in args else "stop"
lines, quit_ = queue.Queue(), threading.Event()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l == "QUIT":
            quit_.set()
        elif l:
            lines.put(l)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
print(f"INFO engine=0.1.50 batch_slots={slots}", flush=True)
print("READY 262144 stop", flush=True)
active = {}
def window():
    for b in sorted(active):
        left, produced = active[b]
        if not left:
            continue
        t = left.pop(0)
        produced += 1
        print(f"BT {b} {t}", flush=True)
        if not left:
            print(f"BDONE {b} {produced} {FIN} 1.0", flush=True)   # the engine's own word for the slot
            del active[b]
        else:
            active[b] = [left, produced]
        time.sleep(0.01)
while not quit_.is_set():
    try:
        line = lines.get(timeout=0.02)
    except queue.Empty:
        line = ""
    if line and line.startswith("BGEN "):
        f = line.split()
        slot = int(f[1])
        print("T 65", flush=True)                                  # the admission's own token (GEN 1): 'A', not a stop
        print("DONE 1 8 5.0 10.0 length 0 0 0", flush=True)        # the GEN-1 leg hit its 1: finish "length"
        active[slot] = [[66, 67, 68, 69, 70][:max(0, N - 1)], 1]   # the slot writes the rest (B..E), never a stop
        print(f"BADM {slot} 1", flush=True)
        continue
    if not line:
        window()
print("bye", flush=True)
'''


class QfnTok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {}            # (the pack's GGUF keys hold no "eos" word: eos_ids is the stop_ids)


class BatchSlotFinish(unittest.TestCase):
    """The batch-slot answer's recorded finish is the engine's: "stop" when the slot ended on stop, "length" only
    when the engine itself ended it at the token limit."""

    def _ask(self, fin, thinking=False, n_tokens=5):
        """One request answered by a batch slot; -> (returned finish_reason, engine.last finish, history rows)."""
        tok = QfnTok()
        tmp = tempfile.TemporaryDirectory()
        script = Path(tmp.name) / "fake_strata.py"
        script.write_text(FAKE, encoding="utf-8")
        real = qe.subprocess.Popen
        extra = ["--batch", "2", "--n", str(n_tokens), "--fin", fin]
        with mock.patch.object(qe.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            engine = qe.StrataEngine("strata", extra)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.engine_kind = "qfn"
        svc.fifo.set_capacity(2)
        try:
            with engine.slot_cv:
                engine.slot_busy[0] = True          # not alone: the request is admitted to a batch slot, not solo
            body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 32000}
            if thinking:
                body["reasoning_effort"] = "high"
            msgs, schemas, kw = openai_to_messages(body)
            ids, thinking_, max_new = svc.prepare(msgs, schemas, kw, 32000)
            out = openai_collect(openai_chunks(svc, body, ids, thinking_, schemas, max_new, threading.Event()))
            return (out["choices"][0]["finish_reason"],
                    (engine.last or {}).get("finish"),
                    [(r["finish"], r["output_tokens"]) for r in svc.history])
        finally:
            try:
                engine.unload()
            except Exception:
                pass
            tmp.cleanup()

    def test_a_slot_the_engine_ended_on_stop_is_recorded_stop(self):
        # the bug: the engine's BDONE says stop, the streamed bytes are none the server reads as a turn end, so the
        # server's own checks leave finish "length" - the fix lets the engine's finish win
        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                finish, eng_finish, hist = self._ask("stop", thinking=thinking)
                self.assertEqual(eng_finish, "stop")        # the engine's own word for the slot
                self.assertEqual(finish, "stop")            # the returned finish_reason matches the engine
                self.assertEqual(hist, [("stop", 5)])       # and the recorded row does too

    def test_a_slot_the_engine_ended_at_the_token_limit_stays_length(self):
        # the fix is targeted: it adopts the engine's "stop", never turns an engine "length" into a "stop"
        finish, eng_finish, hist = self._ask("length")
        self.assertEqual(eng_finish, "length")
        self.assertEqual(finish, "length")
        self.assertEqual(hist, [("length", 5)])


if __name__ == "__main__":
    unittest.main()