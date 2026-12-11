"""batch-admit-fallback (1.3.4, Paul's P40 at --parallel 2): a batch admission the slot's memory refuses must
never end the answer.  The engine's BADM <slot> 0 carries the refusal - 'ram' (no RAM to pin the slot's
context) or the new 'solo' (no VRAM / no slot budget: the card's expert cache gave all it can) - and the driver
continues the request in the solo session, which still holds the conversation (it read the prompt and made the
first token; its K/V streams from the host with the resident window), saying which refusal it was.  Before,
only 'ram' fell back and a budget refusal ended the request with its one token and finish length - the client
read that as max tokens (every conversation over ~130K on one 24 GB card).

The properties the plan names, CPU-only against a fake engine speaking the compiled engine's lines (PP per
chunk, RDONE, DONE, BADM with the refusal marker, T):
  * admission failure -> fallback: the request goes on and the answer completes;
  * finish reason never 'length' with tokens < max_tokens: the request that ended after 1 token with finish
    length is the bug; the fallback's end is the solo leg's own (stop), with every token counted.
Plus the scope pins: an unmarked BADM 0 (a device refusal - the engine's own word, not a memory one) ends the
request as before; the engine source speaks the marker; and the setup's one-card check (saguaro.py's
qfn_parallel_slot_check) refuses --parallel N where a slot cannot hold the context it allows.

    python -m unittest serve.test_batch_admit_fallback -v
"""
import contextlib
import io
import sys
import tempfile
import threading
import time
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from serve import qfn_engine as QE
from serve.qfn_engine import EngineOutOfVram

FAKE = r'''import sys, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
why = ""
if "--fail-why" in args:
    why = args[args.index("--fail-why") + 1]
log = open(args[args.index("--log") + 1], "a")
def note(s):
    log.write(s + "\n"); log.flush()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
held = []            # what the main session holds: the prompt it read, and every token it fed
made = 0             # the REPLY tokens this conversation has made
REPLY = [11, 12, 257]
CH = 128
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line or line == "STOP" or line.startswith(("BSTOP", "BYIELD")):
        continue
    if line == "QUIT":
        break
    f = line.split()
    ids = [int(x) for x in f[-1].split(",")]
    reuse = 0
    while reuse < min(len(held), len(ids)) and held[reuse] == ids[reuse]:
        reuse += 1
    fresh, got, t0 = len(ids) - reuse, 0, time.time()
    while got < fresh:                       # the read, in chunks (the fallback's re-send reads nothing)
        got = min(fresh, got + CH)
        time.sleep(0.01)
        ms = (time.time() - t0) * 1000
        print(f"PP {reuse + got} {len(ids)} {ms:.0f} {got / max(ms, 1e-3) * 1000:.1f} new_read={got} "
              f"read_ms={ms:.1f} rid=0", flush=True)
    held[:] = ids
    print(f"RDONE rid=0 new={got} ms={(time.time() - t0) * 1000:.1f}", flush=True)
    if f[0] in ("BGEN", "BGENI"):
        slot = int(f[1])
        note(f"BGEN {slot} {len(ids)}")
        if why.startswith("read0:"):                    # its read, through the slot's windows, ended for memory
            held[:] = []
            print(f"DONE 0 {len(ids)} 5.0 0.0 length 0 0 {reuse} 0 0 0 0 0.0 {got}", flush=True)
            print(f"BADM {slot} 0 {why[6:]}", flush=True)
            continue
        print(f"T {REPLY[made]}", flush=True)          # the first token, made in the main session
        made += 1
        held[:] = ids + REPLY[:made]
        print(f"DONE {made} {len(ids)} 5.0 1.0 length 0 0 {reuse} 0 0 0 0 0.0 {got} 0", flush=True)
        print(f"BADM {slot} 0" + (f" {why}" if why else ""), flush=True)   # the slot could not hold it
        continue
    note(f"GEN {len(ids)}")
    gen0 = made
    while made < len(REPLY):                  # the rest of the answer, on the solo path
        print(f"T {REPLY[made]}", flush=True)
        made += 1
        time.sleep(0.01)
    held[:] = ids + REPLY[:made]
    print(f"DONE {made - gen0} {len(ids)} 5.0 1.0 stop 0 0 {reuse} 0 0 0 0 0.0 {got} 0", flush=True)
'''

PROMPT = [1000 + i % 90 for i in range(100)]          # the request's own conversation
MAX_NEW = 8
REPLY = [11, 12, 257]


class BatchAdmitFallback(unittest.TestCase):
    """The driver against the fake engine: what the BADM marker makes of a refused admission."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "requests.log"
        self.script = Path(self.tmp.name) / "fake_qfn.py"
        self.script.write_text(FAKE, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_request(self, why, ids=None, max_new=MAX_NEW, busy_other=False):
        """One request against the fake engine whose admission refuses as `why` ("" : no marker).
        `busy_other`: another slot decodes for a moment, so the fallback cannot go solo yet (the request waits for
        says why).  Returns (tokens, the engine's last figures snapshotted before unload, printed, exception,
        the slot_busy map)."""
        real = QE.subprocess.Popen
        said = io.StringIO()

        def popen(cmd, **kw):
            return real([sys.executable, str(self.script), "--fail-why", why, *cmd[1:]], **kw)

        with mock.patch.object(QE.subprocess, "Popen", popen), \
                contextlib.redirect_stdout(said):
            eng = QE.StrataEngine("saguaro-qfn", ["--batch", "2", "--log", str(self.log)])
            out, raised, last, busy = [], None, {}, []
            try:
                # (PLAN-solo-mode-flag: every request goes to a slot from its first token, so the admission - and
                # the fallback on it - is reached without any solo-vs-slot routing; `other_held`/`main_held` are
                # gone with SAGUARO_SLOT_SOLO.  `busy_other` makes another slot decode for 0.6 s: the fallback's
                # solo leg waits for its end.)
                self.freed_at = None
                if busy_other:
                    eng.slot_busy[1] = True
                    def end():
                        with eng.slot_cv:
                            eng.slot_busy[1] = False
                            self.freed_at = time.monotonic()
                            eng.slot_cv.notify_all()
                    threading.Timer(0.6, end).start()
                try:
                    for t in eng.generate_batched(list(ids if ids is not None else PROMPT), max_new,
                                                  {}, threading.Event()):
                        if t is not None:
                            out.append(t)
                except EngineOutOfVram as e:
                    raised = e
            finally:
                last = dict(eng.last or {})            # (unload() resets it: the figures are taken first)
                busy = list(eng.slot_busy)
                eng.unload()
        return out, last, said.getvalue(), raised, busy

    def test_a_budget_refusal_goes_on_in_the_solo_session(self):
        """The bug's own shape - the slot budget has no room - now falls back: the request reads once, makes
        its first token in the main session, the slot refuses (BADM 0 solo), and the rest of the answer is
        decoded on the solo path.  The request does not end with its one token, and its end is never finish
        length below max_tokens (the plan's two properties, on this one run)."""
        out, last, said, raised, _ = self.run_request("solo")
        self.assertIsNone(raised)
        self.assertEqual(out, REPLY)                            # the whole answer, not its first token
        self.assertLess(len(out), MAX_NEW)                      # (shorter than the budget: the bug's shape
        self.assertNotEqual(last["finish"], "length")           #  would be length with 1 token here)
        self.assertEqual(last["finish"], "stop")                # the solo leg's own end
        self.assertEqual(last["generated"], len(REPLY))         # every token counted, the first leg's included
        log = self.log.read_text().splitlines()
        self.assertTrue([ln for ln in log if ln.startswith("BGEN")], log)
        self.assertTrue([ln for ln in log if ln.startswith("GEN")], log)   # the fallback re-sent it solo
        self.assertIn("batch-admit fallback", said)
        self.assertIn("no VRAM / no slot budget", said)

    def test_a_ram_refusal_still_goes_on_in_the_solo_session(self):
        """The marker that already fell back (no RAM to pin the slot's context) keeps working - same route,
        same completion, and the line says which refusal it was."""
        out, last, said, raised, _ = self.run_request("ram")
        self.assertIsNone(raised)
        self.assertEqual(out, REPLY)
        self.assertEqual(last["finish"], "stop")
        self.assertIn("batch-admit fallback", said)
        self.assertIn("no RAM", said)

    def test_a_refusal_with_another_slot_decoding_waits_for_its_end(self):
        """The main context needs the engine to itself: with another slot decoding the request waits until that one
        ends, then goes on - no error for a moment's shortage - and the slot it held is given back."""
        for why in ("solo", "ram", "read0:solo"):
            out, last, said, raised, busy = self.run_request(why, busy_other=True)
            self.assertIsNone(raised)
            self.assertEqual(out, REPLY)
            self.assertIn("waits for one of 1 running requests", said)
            self.assertIsNotNone(self.freed_at)             # (not before the other one ended)
            self.assertFalse(any(busy))

    def test_a_cancel_while_it_waits_ends_it_and_leaves_the_other_slots_alone(self):
        cancel = threading.Event()
        eng = QE.StrataEngine.__new__(QE.StrataEngine)
        eng.slot_cv, eng.no_room, eng.slot_live = threading.Condition(), 0, [None, {"slot": 1}]
        eng.slot_busy, eng.slot_claims, eng.alive, eng.solo_leg = [True, True], {0, 1}, lambda: True, None
        threading.Timer(0.3, cancel.set).start()
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in eng._leave_slot(0, "solo", cancel, 5):
                pass
        self.assertEqual((eng.slot_busy, eng.slot_claims, eng.no_room), ([False, True], {1}, 0))

    def test_a_read_that_ran_out_of_memory_goes_on_in_the_main_context(self):
        """A prompt read through the slot's windows that the engine ends for memory, before any token: the control
        lines end too (DONE 0, BADM 0 and the reason), and the whole answer comes from the main context."""
        for why in ("solo", "ram"):
            out, last, said, raised, busy = self.run_request("read0:" + why)
            self.assertIsNone(raised)
            self.assertEqual(out, REPLY)
            self.assertEqual(last["finish"], "stop")
            self.assertFalse(busy[0])

    def test_an_unmarked_refusal_ends_the_request_as_before(self):
        """The scope pin: a BADM 0 without a marker is the engine's own word for a failure that is not a
        memory refusal (a device sync, ...) - the request ends as it always did.  Only the memory refusals
        ('ram', 'solo') fall back."""
        out, last, said, raised, _ = self.run_request("")
        self.assertIsNone(raised)
        self.assertEqual(out, [REPLY[0]])                       # its one token, as 1.3.4 ended it
        self.assertEqual(last["finish"], "length")
        self.assertNotIn("batch-admit fallback", said)


NO_ROOM = r'''import queue, sys, threading, time
args = sys.argv[1:]
log = open(args[args.index("--log") + 1], "a")
print("INFO batch_slots=3 slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
q, stop = queue.Queue(), threading.Event()
def read():
    for line in sys.stdin:
        stop.set() if line.strip() == "STOP" else q.put(line.split())
    q.put(["QUIT"])
threading.Thread(target=read, daemon=True).start()
while True:
    f = q.get()
    if not f or f[0] == "QUIT":
        break
    if f[0] not in ("GEN", "BGEN"):
        continue
    ids = f[-1].split(",")
    log.write(f"{f[0]} {ids[0]}\\n"); log.flush()
    if f[0] == "BGEN":                       # no slot ever has room: nothing read
        print(f"DONE 0 {len(ids)} 5.0 0.0 length 0 0 0 0 0 0 0 0.0 0", flush=True)
        print(f"BADM {f[1]} 0 solo", flush=True)
        continue
    stop.clear()
    n = 0
    while n < int(f[1]) and not stop.is_set():
        time.sleep(0.005)
        print(f"T {int(ids[0]) + 1}", flush=True)
        n += 1
    print(f"DONE {n} {len(ids)} 5.0 1.0 {'length' if n == int(f[1]) else 'cancel'} 0 0 0 0 0 0 0 0.0 0 0", flush=True)
'''


class SeveralWithoutRoom(unittest.TestCase):
    """Requests no slot has room for, all at once: the main context answers them one after the other."""

    def run_all(self, n, new):
        with tempfile.TemporaryDirectory() as tmp:
            script, log = Path(tmp) / "fake.py", Path(tmp) / "log"
            script.write_text(NO_ROOM, encoding="utf-8")
            real = QE.subprocess.Popen
            with mock.patch.object(QE.subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                    contextlib.redirect_stdout(io.StringIO()):
                eng = QE.StrataEngine("saguaro-qfn", ["--batch", "3", "--log", str(log)])
                out, took = {}, {}

                def one(k):
                    t0 = time.monotonic()
                    out[k] = [t for t in eng.generate_batched([1000 * k] + PROMPT, new, {}, threading.Event())
                              if t is not None]
                    took[k] = time.monotonic() - t0
                try:
                    th = [threading.Thread(target=one, args=(k,), daemon=True) for k in range(2, 2 + n)]
                    for t in th:
                        t.start()
                    for t in th:
                        t.join(30)
                    state = (eng.no_room, eng.solo_leg, any(eng.slot_busy))
                finally:
                    eng.unload()
            return out, took, state, log.read_text().split("\n")

    def test_one_alone_goes_on_at_once(self):
        out, took, state, _ = self.run_all(1, 10)
        self.assertEqual(len(out[2]), 10)
        self.assertLess(took[2], 2.0)
        self.assertEqual(state, (0, None, False))

    def test_several_do_not_stop_each_other(self):
        out, took, state, log = self.run_all(4, 60)
        self.assertEqual({k: v for k, v in out.items()}, {k: [1000 * k + 1] * 60 for k in range(2, 6)})
        self.assertLess(max(took.values()), 10.0)
        self.assertLessEqual(len([ln for ln in log if ln.startswith("GEN")]), 12)   # (a token a turn would be 240)
        self.assertEqual(state, (0, None, False))


class EngineSpeaksIt(unittest.TestCase):
    """The engine half, pinned at its source (the tests above drive the driver; this says the engine sends
    what they expect)."""

    def test_the_engine_speaks_it(self):
        src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        self.assertIn('err.find("the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no room") != std::string::npos', src)
        self.assertIn('err.rfind("no VRAM is left", 0) == 0', src)
        self.assertIn('adm_ram ? " ram" : adm_solo ? " solo" : ""', src)


class SetupOneCardCheck(unittest.TestCase):
    """The setup half (saguaro.py's qfn_parallel_slot_check): one card does not get --parallel N past its
    slot budget - a slot holds its conversation's whole K/V there (SAGUARO_ELASTIC_SLOTS_MIB a card), and a
    context whose K/V outgrows it is refused with the numbers and the way out."""

    def check(self, **kw):
        import saguaro as maya
        said = []
        with mock.patch.object(maya, "fail", side_effect=lambda msg, hint="": said.append((msg, hint))):
            maya.qfn_parallel_slot_check(**kw)
        return said[0] if said else None

    def base(self, **kw):
        kw.setdefault("shown", "Qwen4-35B-A3B-UD-Q4_K_XL")
        kw.setdefault("par", 2)
        kw.setdefault("ctx", 262144)
        kw.setdefault("kv_bytes", 10560)           # (Qwen4-35B-A3B: 10 QSA layers x 1,056 B, qwen4_fit)
        kw.setdefault("n_cards", 1)
        kw.setdefault("env", {})
        return kw

    def test_one_card_past_its_budget_is_refused(self):
        got = self.check(**self.base())
        self.assertIsNotNone(got)
        msg, hint = got
        self.assertIn("--parallel 2", msg)
        self.assertIn("SAGUARO_ELASTIC_SLOTS_MIB", msg)
        self.assertIn("--parallel 1", hint)       # (the way out: the solo path holds any context)

    def test_a_context_within_the_budget_passes(self):
        self.assertIsNone(self.check(**self.base(ctx=65536)))     # (64K x 10.6 KB ~ 0.7 GB < the 1 GiB default)

    def test_a_raised_budget_passes(self):
        env = {"SAGUARO_ELASTIC_SLOTS_MIB": "4096"}
        self.assertIsNone(self.check(**self.base(ctx=262144, env=env)))

    def test_several_cards_and_parallel_one_pass(self):
        self.assertIsNone(self.check(**self.base(n_cards=2)))     # (each card its own budget)
        self.assertIsNone(self.check(**self.base(par=1)))

    def test_lean_or_off_slots_pass(self):
        """A lean slot holds no VRAM arrays backed from a budget (its K/V is the host's): nothing to refuse."""
        self.assertIsNone(self.check(**self.base(env={"SAGUARO_ELASTIC_SLOTS": "lean"})))
        self.assertIsNone(self.check(**self.base(env={"SAGUARO_ELASTIC_SLOTS": "0"})))


if __name__ == "__main__":
    unittest.main()