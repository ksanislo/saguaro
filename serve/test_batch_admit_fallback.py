"""batch-admit-fallback (1.3.4, Paul's P40 at --parallel 2; rewritten for PLAN-solo-loop-removal step 4): a batch
admission the slot's memory refuses - BADM <slot> 0 with 'ram' (no RAM to pin the slot's context) or 'solo' (no
VRAM / no slot budget: the card's expert cache gave all it can) - never ends the answer silently, and the main
context's solo leg to fall back to is gone with the decode loop: the driver frees the slot, waits for a running
request to end (its memory is coming back), then tries a slot again (the prompt reads again into it); with nothing
running to give memory back - the engine's own admission already rested the parked conversations and shrank the
cache before it refused (step 1) - the request fails honestly with EngineOutOfRam / EngineOutOfVram, saying which
refusal it was.  The 1.3.4 bug's shape - a budget refusal ending the request with its one token and finish length,
which the client read as max tokens - must never come back, and neither may the retired solo leg: no GEN/GENI is
ever sent for these requests.

The properties below, CPU-only against a fake engine speaking the compiled engine's lines (PP per chunk, RDONE,
DONE, BADM with the refusal marker, T / BT / BDONE):
  * a refusal with nothing running fails the request honestly (ram -> EngineOutOfRam, solo -> EngineOutOfVram);
  * a refusal with another request running waits for its end, retries the slot, and the answer completes across
    both admissions;
  * an unmarked BADM 0 (a device refusal - the engine's own word, not a memory one) ends the request as before;
  * several requests no slot has room for each fail honestly and leave the engine clean for the next one.
Plus the scope pins: the engine source speaks the marker, and the setup's one-card check (saguaro.py's
qfn_parallel_slot_check) refuses --parallel N where a slot cannot hold the context it allows.

    python -m unittest serve.test_batch_admit_fallback -v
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
from serve.qfn_engine import EngineOutOfRam, EngineOutOfVram

FAKE = r'''import sys, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
why = None
if "--fail-why" in args:
    why = args[args.index("--fail-why") + 1]      # "" : the unmarked BADM (a device refusal, not a memory one)
once = "--fail-once" in args
log = open(args[args.index("--log") + 1], "a")
def note(s):
    log.write(s + "\n"); log.flush()
print(f"INFO batch_slots={slots} slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
held = []            # what the slot holds: the prompt it read, and every token it fed
made = 0             # the REPLY tokens this conversation has made
REPLY = [11, 12, 257]
CH = 128
tries = 0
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
    if f[0] in ("GEN", "GENI"):
        note(f"BROKEN: the driver sent {f[0]} - the solo leg is gone (PLAN-solo-loop-removal step 4)")
        continue
    ids = [int(x) for x in f[-1].split(",")]
    reuse = 0
    while reuse < min(len(held), len(ids)) and held[reuse] == ids[reuse]:
        reuse += 1
    fresh, got, t0 = len(ids) - reuse, 0, time.time()
    while got < fresh:                       # the read, in chunks (the retry's re-read reads nothing new)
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
        tries += 1
        if why is not None and (not once or tries == 1):
            if why.startswith("read0:"):                # its read, through the slot's windows, ended for memory
                held[:] = []
                print(f"DONE 0 {len(ids)} 5.0 0.0 length 0 0 {reuse} 0 0 0 0 0.0 {got}", flush=True)
                print(f"BADM {slot} 0 {why[6:]}", flush=True)
                continue
            print(f"T {REPLY[made]}", flush=True)        # the first token, made before the refusal
            made += 1
            held[:] = ids + REPLY[:made]
            print(f"DONE {made} {len(ids)} 5.0 1.0 length 0 0 {reuse} 0 0 0 0 0.0 {got} 0", flush=True)
            print(f"BADM {slot} 0" + (f" {why}" if why else ""), flush=True)   # the slot could not hold it
            continue
        # the admission goes on in the slot: its first token on the control lines, then the slot's own BT lines
        print(f"T {REPLY[made]}", flush=True)
        made += 1
        held[:] = ids + REPLY[:made]
        print(f"DONE {made} {len(ids)} 5.0 1.0 length 0 0 {reuse} 0 0 0 0 0.0 {got} 0", flush=True)
        print(f"BADM {slot} 1", flush=True)
        want = max(min(int(f[2]) - 1, len(REPLY) - made), 0)   # the tokens the slot still makes for this request
        for _ in range(want):
            time.sleep(0.01)
            print(f"BT {slot} {REPLY[made]}", flush=True)
            made += 1
        print(f"BDONE {slot} {made} {'length' if want == int(f[2]) - 1 else 'stop'} 1.0", flush=True)
        continue
'''

PROMPT = [1000 + i % 90 for i in range(100)]          # the request's own conversation
MAX_NEW = 8
REPLY = [11, 12, 257]


class BatchAdmitFallback(unittest.TestCase):
    """The driver against the fake engine: what the BADM marker makes of a refused admission now that the main
    context's solo leg is gone - wait for room, try a slot again, or fail honestly."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "requests.log"
        self.script = Path(self.tmp.name) / "fake_qfn.py"
        self.script.write_text(FAKE, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def run_request(self, why, ids=None, max_new=MAX_NEW, busy_other=False, fail_once=True):
        """One request against the fake engine whose admission refuses as `why` ("" : the unmarked BADM; None would
        mean no refusal at all, which --fail-why is not given for).  With `fail_once` the retry goes on; without it
        every admission refuses.  `busy_other`: another slot is busy for a moment, so the wait has something to wait
        for (the request waits for it to end and says why).  Returns (tokens, the engine's last figures snapshotted
        before unload, printed, exception, the slot_busy map)."""
        real = QE.subprocess.Popen
        said = io.StringIO()
        extra = ["--fail-why", why] + (["--fail-once"] if fail_once else [])

        def popen(cmd, **kw):
            return real([sys.executable, str(self.script), *extra, *cmd[1:]], **kw)

        with mock.patch.object(QE.subprocess, "Popen", popen), \
                contextlib.redirect_stdout(said):
            eng = QE.StrataEngine("saguaro-qfn", ["--batch", "2", "--log", str(self.log)])
            out, raised, last, busy = [], None, {}, []
            try:
                # (PLAN-solo-mode-flag: every request goes to a slot from its first token, so the admission - and
                # the wait-and-retry on it - is reached without any solo-vs-slot routing; `other_held`/`main_held`
                # are gone with SAGUARO_SLOT_SOLO.  `busy_other` makes another slot busy for 0.6 s: the request's
                # wait ends when that one does - its memory is coming back.)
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
                except EngineOutOfVram as e:            # (EngineOutOfRam is an EngineOutOfVram)
                    raised = e
            finally:
                last = dict(eng.last or {})            # (unload() resets it: the figures are taken first)
                busy = list(eng.slot_busy)
                eng.unload()
        return out, last, said.getvalue(), raised, busy

    def test_a_refusal_with_nothing_running_fails_the_request_honestly(self):
        """The marker's own word: with nothing running there is no memory coming back (the engine's admission
        already rested the parked conversations and shrank the cache before it refused), so the request fails
        EngineOutOfRam / EngineOutOfVram saying which refusal it was - never ending silently with its one token
        and finish length (the 1.3.4 bug's shape), and never sending a GEN (the solo leg is gone)."""
        for why, exc, said_word in (("solo", EngineOutOfVram, "no VRAM / no slot budget"),
                                    ("ram", EngineOutOfRam, "no RAM")):
            with self.subTest(why=why):
                out, last, said, raised, busy = self.run_request(why, fail_once=False)
                self.assertIs(type(raised), exc)
                self.assertEqual(out, [REPLY[0]])                 # the first token the refusal came after
                self.assertIn("could not hold this conversation", said)
                self.assertIn("fails: nothing else runs", said)
                self.assertIn(said_word, said)
                self.assertFalse(any(busy))
                log = self.log.read_text().splitlines()
                self.assertEqual(len([ln for ln in log if ln.startswith("BGEN")]), 1)
                self.assertFalse([ln for ln in log if ln.startswith("GEN")], log)
                self.log.write_text("")

    def test_a_refusal_with_another_slot_decoding_waits_and_tries_a_slot_again(self):
        """With a request running the memory is coming back: the driver waits for its end (saying so), then tries a
        slot again - the prompt reads again into it - and the answer completes across both admissions, its end the
        slot's own (stop), every token counted.  The 'read0:' shape (the slot's windows ended the read for memory
        before any token) takes the same route."""
        for why in ("solo", "ram", "read0:solo", "read0:ram"):
            with self.subTest(why=why):
                out, last, said, raised, busy = self.run_request(why, busy_other=True)
                self.assertIsNone(raised)
                self.assertEqual(out, REPLY)                      # the whole answer, not its first token
                self.assertLess(len(out), MAX_NEW)                # (shorter than the budget: not the bug's shape)
                self.assertEqual(last["finish"], "stop")
                self.assertEqual(last["generated"], len(REPLY))   # every token counted, the first leg's included
                self.assertIn("waits for one of 1 running requests", said)
                self.assertIsNotNone(self.freed_at)               # (not before the other one ended)
                self.assertFalse(any(busy))
                log = self.log.read_text().splitlines()
                self.assertEqual(len([ln for ln in log if ln.startswith("BGEN")]), 2)   # the refusal and the retry
                self.assertFalse([ln for ln in log if ln.startswith("GEN")], log)       # (no solo leg re-sent it)
                self.log.write_text("")

    def test_a_cancel_while_it_waits_ends_it_and_leaves_the_other_slots_alone(self):
        cancel = threading.Event()
        eng = QE.StrataEngine.__new__(QE.StrataEngine)
        eng.slot_cv, eng.no_room, eng.slot_live = threading.Condition(), 0, [None, {"slot": 1}]
        eng.slot_busy, eng.slot_claims, eng.alive = [True, True], {0, 1}, lambda: True
        threading.Timer(0.3, cancel.set).start()
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in eng._leave_slot(0, "solo", cancel, 5):
                pass
        self.assertEqual((eng.slot_busy, eng.slot_claims, eng.no_room), ([False, True], {1}, 0))

    def test_an_unmarked_refusal_ends_the_request_as_before(self):
        """The scope pin: a BADM 0 without a marker is the engine's own word for a failure that is not a
        memory refusal (a device sync, ...) - the request ends as it always did.  Only the memory refusals
        ('ram', 'solo') wait and try again."""
        out, last, said, raised, _ = self.run_request("")
        self.assertIsNone(raised)
        self.assertEqual(out, [REPLY[0]])                       # its one token, as 1.3.4 ended it
        self.assertEqual(last["finish"], "length")
        self.assertNotIn("could not hold this conversation", said)


NO_ROOM = r'''import sys, time
args = sys.argv[1:]
log = open(args[args.index("--log") + 1], "a")
print("INFO batch_slots=3 slot_cache=1 layer_pause=1 slot_admit=1", flush=True)
print("INFO context=262144 kv=int8 kv_resident=0 kv_bytes_token=15360 mtp=0 turbo=0 engine=0.1.49.2", flush=True)
print("READY 262144 stop pause keepread", flush=True)
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line or line == "QUIT" or line.startswith(("STOP", "BSTOP", "BYIELD")):
        continue
    f = line.split()
    if f[0] in ("GEN", "GENI"):
        log.write(f"BROKEN: the driver sent {f[0]} - the solo leg is gone\n"); log.flush()
        continue
    ids = f[-1].split(",")
    log.write(f"BGEN {ids[0]}\n"); log.flush()
    # no slot ever has room: nothing read, the admission refuses with the marker
    print(f"DONE 0 {len(ids)} 5.0 0.0 length 0 0 0 0 0 0 0 0.0 0", flush=True)
    print(f"BADM {f[1]} 0 solo", flush=True)
'''


class SeveralWithoutRoom(unittest.TestCase):
    """Requests no slot has room for, all at once: each waits for the others to end, finds nothing coming back,
    and fails honestly - the retired shape had the main context answer them one after the other; the engine now
    stays clean for the next one instead."""

    def run_all(self, n, new):
        with tempfile.TemporaryDirectory() as tmp:
            script, log = Path(tmp) / "fake.py", Path(tmp) / "log"
            script.write_text(NO_ROOM, encoding="utf-8")
            real = QE.subprocess.Popen
            with mock.patch.object(QE.subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                    contextlib.redirect_stdout(io.StringIO()):
                eng = QE.StrataEngine("saguaro-qfn", ["--batch", "3", "--log", str(log)])
                out, err, took = {}, {}, {}

                def one(k):
                    t0 = time.monotonic()
                    try:
                        out[k] = [t for t in eng.generate_batched([1000 * k] + PROMPT, new, {}, threading.Event())
                                  if t is not None]
                        err[k] = None
                    except EngineOutOfVram as e:
                        out[k], err[k] = [], e
                    took[k] = time.monotonic() - t0
                try:
                    th = [threading.Thread(target=one, args=(k,), daemon=True) for k in range(2, 2 + n)]
                    for t in th:
                        t.start()
                    for t in th:
                        t.join(60)
                    state = (eng.no_room, any(eng.slot_busy), eng.alive())
                finally:
                    eng.unload()
            return out, err, took, state, log.read_text().split("\n")

    def test_one_alone_fails_at_once(self):
        out, err, took, state, log = self.run_all(1, 10)
        self.assertIs(type(err[2]), EngineOutOfVram)
        self.assertEqual(out[2], [])
        self.assertLess(took[2], 5.0)
        self.assertEqual(state, (0, False, True))            # (no_room given back, every slot free, the engine on)
        self.assertTrue([ln for ln in log if ln == f"BGEN {1000 * 2}"], log)
        self.assertFalse([ln for ln in log if ln.startswith(("GEN", "BROKEN"))], log)

    def test_several_do_not_stop_each_other(self):
        out, err, took, state, log = self.run_all(4, 60)
        self.assertTrue(all(type(e) is EngineOutOfVram for e in err.values()))
        self.assertEqual({k: out[k] for k in out}, {k: [] for k in out})
        self.assertLess(max(took.values()), 30.0)
        self.assertEqual(state, (0, False, True))
        for k in range(2, 6):                                 # every request reached an admission
            self.assertTrue([ln for ln in log if ln == f"BGEN {1000 * k}"], log)
        self.assertFalse([ln for ln in log if ln.startswith(("GEN", "BROKEN"))], log)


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
        self.assertIn("--parallel 1", hint)       # (the way out: the one slot holds any context)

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