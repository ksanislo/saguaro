"""PLAN-room-wait-bound: a request that waits for slot memory must not wait for ever.  serve/qfn_engine.py's
batch-admit fallback (a BADM 0 ram / solo) lets a request no slot has memory for wait until another one ends and
tries a slot again, or go on in the main context when nothing else runs; on a server that is never idle it could
wait without end.  Now, after ROOM_ELDER_TRIES refused tries or ROOM_ELDER_WAIT_S seconds (whichever is first), the
waiting request becomes an elder: new requests that have not started wait behind it, so the running ones end and it
gets the main context; and a prompt that cannot fit the context even alone is refused at once with its sizes.

The properties the plan names, CPU-only against fake engines speaking the compiled engine's lines (the shape of
serve/test_batch_admit_fallback.py's):
  * never-idle server: with requests arriving without end keeping the slots busy, the waiting request still gets the
    main context within its bound - no request starts while its main-context leg runs (they wait behind it), and
    they go on after it ends;
  * several waiting at once: they are answered one after the other, and one that arrives while an elder waits still
    gets its answer;
  * cancel while waiting: the waiting request ends at once, clean and without tokens; a request waiting behind an
    elder cancels at any time too, and the elder's wait is none the worse;
  * too large: a prompt that cannot fit the context even alone ends in a clear error naming the sizes
    (ContextTooLong, the server's context_length_exceeded code), not a wait - one within the context still goes on.

    nice -n 19 /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_room_wait_bound -v
"""
import contextlib
import io
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from serve import qfn_engine as QE
from serve.test_batch_admit_fallback import NO_ROOM, PROMPT

REPLY = [11, 12, 257]

# A server that is never idle: no slot ever has room for the elder's conversation (its prompt starts at 700000+),
# every other BGEN decodes in its slot (its first token on the control lines, then BT lines and a BDONE on the
# slot's), and the main context answers a GEN with the fallback's three tokens.  What each request was is noted in
# the log, in the order the engine ran them.
ELDER_LOAD = r'''import queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
log = open(args[args.index("--log") + 1], "a")
def note(s):
    log.write(s + "\n"); log.flush()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
q, stop = queue.Queue(), threading.Event()
def read():
    for line in sys.stdin:
        s = line.strip()
        if s == "QUIT":
            q.put(["QUIT"]); return
        if s == "STOP":
            stop.set(); continue
        if s and not s.startswith(("BSTOP", "BYIELD")):
            q.put(s.split())
    q.put(["QUIT"])
threading.Thread(target=read, daemon=True).start()
REPLY = [11, 12, 257]
while True:
    f = q.get()
    if not f or f[0] == "QUIT":
        break
    if f[0] not in ("GEN", "BGEN"):
        continue
    ids = [int(x) for x in f[-1].split(",")]
    if f[0] == "BGEN" and ids[0] >= 700000:          # the elder's conversation: no slot ever has room for it
        note(f"REJECT {ids[0]}")
        print(f"DONE 0 {len(ids)} 5.0 0.0 length 0 0 0 0 0 0 0 0.0 0 0", flush=True)
        print(f"BADM {f[1]} 0 solo", flush=True)
        continue
    if f[0] == "BGEN":                                # it fits: it decodes in its slot - its first token on the
        slot, n = int(f[1]), 6                        # control lines, the rest on the slot's, then the BDONE
        note(f"BGEN {ids[0]}")
        print(f"T {REPLY[0]}", flush=True)
        print(f"DONE 1 {len(ids)} 5.0 0.1 length 0 0 0 0 0 0 0 0.0 0 0", flush=True)
        print(f"BADM {slot} 1", flush=True)
        for i in range(1, n):
            time.sleep(0.03)
            print(f"BT {slot} {REPLY[i % len(REPLY)]}", flush=True)
        print(f"BDONE {slot} {n} stop 180.0", flush=True)
        continue
    note(f"GEN {ids[0]}")                             # the main context answers it (the fallback's leg)
    for i in range(3):
        time.sleep(0.03)
        print(f"T {REPLY[i]}", flush=True)
    note(f"DONE solo {ids[0]}")
    print(f"DONE 3 {len(ids)} 5.0 0.1 stop 0 0 0 0 0 0 0 0.0 0 0", flush=True)
'''


def wait_for(predicate, timeout=5.0, step=0.02):
    """Waits until predicate() holds (or the timeout passes); says whether it got there."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def log_lines(log):
    """The fake engines' log lines: they write with a literal \\n (as serve/test_batch_admit_fallback.py's do),
    which is one line to splitlines() - split on both."""
    out = []
    for ln in log.read_text().splitlines():
        out.extend(ln.split("\\n"))
    return [x for x in out if x]


class Request(threading.Thread):
    """One request against the engine, in its own thread: what it yielded, what ended it."""

    def __init__(self, eng, ids, max_new, cancel=None):
        super().__init__(daemon=True)
        self.eng, self.ids, self.max_new = eng, ids, max_new
        self.cancel = cancel if cancel is not None else threading.Event()
        self.out, self.raised = [], None

    def run(self):
        try:
            for t in self.eng.generate_batched(self.ids, self.max_new, {}, self.cancel):
                if t is not None:
                    self.out.append(t)
        except Exception as e:                        # noqa: BLE001 - each test says what it expected
            self.raised = e


def hold_a_slot(eng, slot, for_s):
    """A request runs in `slot` for `for_s` seconds (the driver's own slot state: no engine process behind it)."""
    with eng.slot_cv:
        eng.slot_busy[slot] = True

    def end():
        with eng.slot_cv:
            eng.slot_busy[slot] = False
            eng.slot_cv.notify_all()
    t = threading.Timer(for_s, end)
    t.start()
    return t


class RoomWaitBound(unittest.TestCase):
    """The driver against fake engines: what the room-wait bound makes of a request no slot has memory for."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def start_engine(self, script_text, args):
        """The driver with its engine replaced by `script_text` (its lines as the compiled engine's); every print
        the driver makes is captured, and the engine's own notes go to the log."""
        script = Path(self.tmp.name) / "fake.py"
        script.write_text(script_text, encoding="utf-8")
        log = Path(self.tmp.name) / "log"
        real = QE.subprocess.Popen
        said = io.StringIO()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(
            QE.subprocess, "Popen",
            lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)))
        stack.enter_context(contextlib.redirect_stdout(said))
        eng = QE.StrataEngine("saguaro-qfn", [*args, "--log", str(log)])
        self.addCleanup(eng.unload)
        return eng, said, log

    def drain(self, *requests):
        for r in requests:
            r.join(30)
            self.assertFalse(r.is_alive(), "a request did not end - the wait is not bounded")
            self.assertIsNone(r.raised, f"the request ended with {r.raised!r}")


class NeverIdleServer(RoomWaitBound):
    """Requests arrive without end and keep the slots busy: the waiting request still gets the main context."""

    def test_the_waiting_request_gets_the_main_context_despite_endless_arrivals(self):
        """The plan's own shape: a never-idle server.  Two requests decode over and over (no slot is ever idle for
        long), the elder's conversation is refused every time; after its bound (ROOM_ELDER_WAIT_S here) it is an
        elder, the arrivals wait behind it, the running ones end, and it goes on in the main context - while its leg
        runs no new request starts, and after it they go on."""
        with mock.patch.object(QE.StrataEngine, "ROOM_ELDER_TRIES", 3600), \
                mock.patch.object(QE.StrataEngine, "ROOM_ELDER_WAIT_S", 1.0):
            eng, said, log = self.start_engine(ELDER_LOAD, ["--batch", "3"])
            stop = threading.Event()
            done = []

            def stream():
                while not stop.is_set():
                    r = Request(eng, [1000 * (len(done) % 7 + 1)] + PROMPT, 6)
                    r.start()
                    r.join(30)
                    done.append(r)

            streams = [threading.Thread(target=stream, daemon=True) for _ in range(2)]
            for t in streams:
                t.start()
            time.sleep(0.25)                          # (the slots are busy with them: the server is never idle)
            elder = Request(eng, [777777] + PROMPT, 8)
            elder.start()
            elder.join(30)
            self.assertFalse(elder.is_alive(), "the waiting request waited for ever on a never-idle server")
            self.assertIsNone(elder.raised)
            self.assertEqual(elder.out, REPLY)        # the whole answer, from the main context
            self.assertIn("could not hold this conversation", said.getvalue())   # (the refusals it waited through)
            lines = log_lines(log)
            gen = next(i for i, ln in enumerate(lines) if ln == "GEN 777777")
            end = next(i for i, ln in enumerate(lines) if ln == "DONE solo 777777")
            self.assertGreater(gen, 0)
            bgens = [i for i, ln in enumerate(lines) if ln.startswith("BGEN ")]
            self.assertTrue([i for i in bgens if i < gen], "the server was never idle: requests ran before it")
            self.assertFalse([i for i in bgens if gen < i < end],
                             "a new request started while the elder's main-context leg ran")
            stop.set()
            for t in streams:
                t.join(30)
                self.assertFalse(t.is_alive())
            self.drain(*done)
            self.assertEqual((eng.no_room, eng.room_blocked, eng.solo_leg, any(eng.slot_busy)),
                             (0, 0, None, False))
            self.assertEqual(eng.room_elders, set())


class SeveralWaiting(RoomWaitBound):
    """Requests no slot has room for, all at once: the main context answers them one after the other."""

    def test_several_refused_requests_are_answered_one_after_the_other(self):
        """Three requests wait for room behind a running one (its end frees them); each is refused again on the
        retry, becomes an elder after ROOM_ELDER_TRIES refusals, and is answered in the main context one after the
        other.  A request that arrives while they wait still gets its answer."""
        with mock.patch.object(QE.StrataEngine, "ROOM_ELDER_TRIES", 2), \
                mock.patch.object(QE.StrataEngine, "ROOM_ELDER_WAIT_S", 3600.0):
            eng, said, log = self.start_engine(NO_ROOM, ["--batch", "3"])
            hold_a_slot(eng, 2, 1.2)                  # (one request runs for a moment: the three wait for its end)
            reqs = [Request(eng, [1000 * k] + PROMPT, 40) for k in (2, 3, 4)]
            for r in reqs:
                r.start()
            self.assertTrue(wait_for(lambda: eng.no_room >= 3, timeout=1.1),
                            "the refused requests do not wait for room at once")
            late = Request(eng, [5000] + PROMPT, 40)  # (it arrives while they wait)
            late.start()
            self.drain(*reqs, late)
            for r, k in zip(reqs, (2, 3, 4)):
                self.assertEqual(r.out, [1000 * k + 1] * 40)
            self.assertEqual(late.out, [5001] * 40)
            gens = sorted(ln.split()[1] for ln in log_lines(log) if ln.startswith("GEN "))
            self.assertEqual(gens, ["2000", "3000", "4000", "5000"])   # each answered once, in the main context
            self.assertEqual((eng.no_room, eng.room_blocked, eng.solo_leg, any(eng.slot_busy)),
                             (0, 0, None, False))
            self.assertEqual(eng.room_elders, set())


class CancelWhileWaiting(RoomWaitBound):
    """Cancel and disconnect at any time, as before: the wait ends at once, clean."""

    def test_cancelling_the_waiting_request_ends_it_and_lets_the_others_go_on(self):
        with mock.patch.object(QE.StrataEngine, "ROOM_ELDER_TRIES", 1):
            eng, said, log = self.start_engine(NO_ROOM, ["--batch", "3"])
            hold_a_slot(eng, 1, 2.0)                  # (a request runs: the elder waits for its end)
            cancel = threading.Event()
            elder = Request(eng, [6000] + PROMPT, 10, cancel)
            elder.start()
            self.assertTrue(wait_for(lambda: bool(eng.room_elders)), "the waiting request never became an elder")
            cancel.set()
            elder.join(10)
            self.assertFalse(elder.is_alive())
            self.assertIsNone(elder.raised)
            self.assertEqual(elder.out, [])           # no answer: it was cancelled while it waited
            self.assertEqual((eng.no_room, eng.room_blocked, eng.room_elders), (0, 0, set()))

    def test_a_request_waiting_behind_an_elder_cancels_at_any_time(self):
        with mock.patch.object(QE.StrataEngine, "ROOM_ELDER_TRIES", 1):
            eng, said, log = self.start_engine(NO_ROOM, ["--batch", "3"])
            hold_a_slot(eng, 1, 2.0)
            cancel_e = threading.Event()
            elder = Request(eng, [6000] + PROMPT, 10, cancel_e)
            elder.start()
            self.assertTrue(wait_for(lambda: bool(eng.room_elders)))
            cancel_d = threading.Event()
            late = Request(eng, [5000] + PROMPT, 10, cancel_d)
            late.start()
            self.assertTrue(wait_for(lambda: eng.room_blocked >= 1),
                            "the new request does not wait behind the elder")
            self.assertNotIn("BGEN 5000", log.read_text(), "the request behind the elder started anyway")
            cancel_d.set()
            late.join(10)
            self.assertFalse(late.is_alive())
            self.assertIsNone(late.raised)
            self.assertEqual(late.out, [])
            self.assertTrue(eng.room_elders, "cancelling the one behind the elder ended the elder's wait")
            cancel_e.set()
            elder.join(10)
            self.assertFalse(elder.is_alive())
            self.assertIsNone(elder.raised)
            self.assertEqual((eng.no_room, eng.room_blocked, eng.room_elders), (0, 0, set()))


class TooLarge(RoomWaitBound):
    """A prompt that cannot fit even alone gets a clear error that says so and the size, not a wait."""

    def test_a_prompt_that_cannot_fit_even_alone_is_refused_with_its_sizes(self):
        eng, said, log = self.start_engine(NO_ROOM, ["--batch", "3"])
        eng.max_context = 100                         # (the engine's context: the conversation outgrows it)
        r = Request(eng, [7] * 150, 8)
        r.start()
        r.join(10)
        self.assertFalse(r.is_alive())
        self.assertIsInstance(r.raised, QE.ContextTooLong)
        self.assertIsInstance(r.raised, ValueError)   # (the server ends it as a 400, with this code)
        self.assertEqual(r.raised.code, "context_length_exceeded")
        self.assertIn("150", str(r.raised))
        self.assertIn("100", str(r.raised))
        self.assertEqual(r.out, [])
        self.assertNotIn("waits for one of", said.getvalue())    # (no wait, and no fallback: the error says it
        self.assertNotIn("goes on in the solo session", said.getvalue())   #  outright)
        self.assertFalse(any(eng.slot_busy), "the slot was not given back")

    def test_a_prompt_within_the_context_still_waits_and_is_answered(self):
        eng, said, log = self.start_engine(NO_ROOM, ["--batch", "3"])
        eng.max_context = 100
        r = Request(eng, [7] * 50, 8)                 # (50 + 8 fit the 100: the wait and the fallback stand)
        r.start()
        r.join(10)
        self.assertFalse(r.is_alive())
        self.assertIsNone(r.raised)
        self.assertEqual(r.out, [8] * 8)


if __name__ == "__main__":
    unittest.main()