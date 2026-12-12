"""PLAN-solo-loop-removal step 4 retired lone_in_main: the main context is no longer a home.  Every request - on an
engine whose slots draft (CUDA, HIP) or whose slots draft nothing (a Mac, INFO slot_drafts=0) - decodes in its batch
slot from its first token, and a request left alone decodes at solo speed in place; no GEN/GENI ever goes out for a
batch request and no request moves between the two homes.  (The module keeps its name: it used to pin the feature
this branch retired - what is left worth pinning is that the retired shape never comes back.)

The fake engine's token at position p is 5000 + p, so an answer shows a token lost or repeated by a move.

    python -m unittest serve.test_lone_in_main -v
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

FAKE = r'''import queue, sys, threading, time
args = sys.argv[1:]
opt = lambda k: args[args.index(k) + 1]
log, lag = open(opt("--log"), "a"), float(opt("--lag"))
slots = int(opt("--batch"))
print(f"INFO context=262144 kv=int8 spec=4 mtp_max=8 {opt('--says').replace('+', ' ')} batch_slots={slots} slot_cache=1", flush=True)
print("READY 262144 stop pause keepread", flush=True)
q = queue.Queue()
def read():
    for line in sys.stdin:
        q.put(line.split())
    q.put(["QUIT"])
threading.Thread(target=read, daemon=True).start()
def note(s):
    log.write(s + "\n"); log.flush()
jobs, wait = {}, []             # where ("main" or a slot) -> its answer; admissions not started yet
def say(where, j):
    print((f"T {5000 + j['p']}" if where == "main" else f"BT {where} {5000 + j['p']}"), flush=True)
    j["p"] += 1; j["n"] += 1
while True:
    try:
        f = q.get(timeout=0.004)
    except queue.Empty:
        f = None
    if f == ["QUIT"]:
        break
    if f and f[0] in ("GEN", "GENI", "BGEN", "BGENI"):
        b = f[0][0] == "B"
        ids = f[-1].split(",")
        where = int(f[1]) if b else "main"
        note(" ".join(f[:2] if b else f[:1]) + f" {ids[0]} {len(ids)}")
        if "main" in jobs or wait or where in jobs or (not b and jobs):
            note("BROKEN: the engine is busy")
        j = {"p": len(ids), "n": 0, "max": int(f[2 if b else 1]), "len": len(ids), "end": None}
        wait.append((time.time() + lag, where, j))
    elif f and f[0] in ("STOP", "BSTOP"):
        note(" ".join(f))
        where = int(f[1]) if f[0] == "BSTOP" else "main"
        for w in wait:
            if w[1] == where:
                w[2]["end"] = 0
        if where in jobs and jobs[where]["end"] is None:
            jobs[where]["end"] = time.time() + lag
            for _ in range(2):                      # tokens under way when the stop came
                if jobs[where]["n"] < jobs[where]["max"]:
                    say(where, jobs[where])
    for w in [w for w in wait if w[0] <= time.time()]:
        wait.remove(w)
        _, where, j = w
        jobs[where] = j
        if where != "main":
            print(f"T {5000 + j['p']}", flush=True)
            j["p"] += 1; j["n"] += 1
            print(f"DONE 1 {j['len']} 5.0 1.0 length 0 0 0", flush=True)
            print(f"BADM {where} 1", flush=True)
    for where, j in list(jobs.items()):
        if j["end"] is None and j["n"] < j["max"]:
            say(where, j)
        if j["n"] >= j["max"] or (j["end"] is not None and j["end"] <= time.time()):
            del jobs[where]
            why = "length" if j["n"] >= j["max"] else "cancel"
            print(f"DONE {j['n']} {j['len']} 5.0 1.0 {why} 0 0 0" if where == "main" else
                  f"BDONE {where} {j['n']} {why} 1.0", flush=True)
'''
MAC = "mtp=1+slot_drafts=0"


class Run:
    """One request on its own thread; `at(n)` waits until it has n tokens."""

    def __init__(self, eng, first, new, embeddings=None):
        self.first, self.new, self.out, self.error, self.cancel = first, new, [], None, threading.Event()
        self.th = threading.Thread(target=self.run, args=(eng, embeddings), daemon=True)
        self.th.start()

    def run(self, eng, embeddings):
        try:
            for t in eng.generate_batched([self.first] + [7] * 9, self.new, {}, self.cancel, embeddings):
                if t is not None:
                    self.out.append(t)
            self.last = dict(eng.last or {})
        except Exception as e:      # noqa: BLE001
            self.error = e

    def at(self, n):
        until(lambda: len(self.out) >= n or not self.th.is_alive())
        return self


def until(what, s=20.0):
    end = time.monotonic() + s
    while not what():
        if time.monotonic() > end:
            raise AssertionError("waited too long")
        time.sleep(0.002)


class Case(unittest.TestCase):
    def start(self, says=MAC, lag=0.02, slots=2):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script, self.log = Path(tmp.name) / "fake.py", Path(tmp.name) / "log"
        script.write_text(FAKE, encoding="utf-8")
        self.log.touch()
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), "--says", says, "--lag", str(lag),
                                                       *cmd[1:]], **kw)), contextlib.redirect_stdout(io.StringIO()):
            self.eng = QE.StrataEngine("saguaro-qfn", ["--batch", str(slots), "--log", str(self.log)])
        self.addCleanup(self.eng.unload)
        return self.eng

    def sent(self, first=None):
        """The commands the engine got: 'BGEN 0 1' (the request's first id second-to-last; no lengths), 'BSTOP 0'."""
        out = [" ".join(ln.split()[:-1]) if "GEN" in ln else ln for ln in self.log.read_text().splitlines()]
        return [ln for ln in out if first is None or ("GEN" in ln and ln.split()[-1] == str(first))]

    def no_main_context(self):
        """Nothing of the retired lone_in_main shape went out: no GEN/GENI (the main context's reads), no bare STOP."""
        bad = [ln for ln in self.sent() if ln.split()[0] in ("GEN", "GENI", "STOP")]
        self.assertFalse(bad, self.sent())

    def whole(self, *runs):
        for r in runs:
            r.th.join(20)
            self.assertFalse(r.th.is_alive())
            self.assertIsNone(r.error)
            self.assertEqual(r.out, [5010 + i for i in range(r.new)])
        self.idle()

    def idle(self):
        until(lambda: not any(self.eng.slot_busy))
        e = self.eng
        self.assertEqual((e.waiting, e.no_room, e.admitting, e.ctl.locked()), (0, 0, 0, False))
        self.assertFalse([ln for ln in self.sent() if ln.startswith("BROKEN")], self.sent())


class OneSlotEverywhere(Case):
    """Every request decodes in its slot from its first token - the one-slot truth lone_in_main used to break."""

    def test_a_lone_request_stays_in_its_slot(self):
        """An engine whose slots draft nothing (slot_drafts=0, a Mac): the lone request still answers in its slot,
        undrafted - it does not move to the main context (retired) and is not refused."""
        eng = self.start()
        a = Run(eng, 1, 60)
        self.whole(a)
        self.assertEqual(self.sent(), ["BGEN 0 1"])
        self.assertEqual((a.last["finish"], a.last["generated"]), ("length", 60))
        self.no_main_context()

    def test_a_neighbour_and_alone_again_stay_in_slots(self):
        """Two requests at once each hold their own slot; neither moves to the main context and back."""
        eng = self.start()
        a = Run(eng, 1, 400).at(10)
        b = Run(eng, 2, 20)
        self.whole(a, b)
        self.assertEqual(self.sent(), ["BGEN 0 1", "BGEN 1 2"])
        self.no_main_context()

    def test_a_request_after_neighbours_goes_to_a_slot(self):
        """A request that comes once the others ended takes a slot like any other - never the main context."""
        eng = self.start()
        a = Run(eng, 1, 60)
        b = Run(eng, 2, 5)
        self.whole(a, b)
        seen = len(self.sent())
        self.whole(Run(eng, 3, 40))
        came = self.sent()[seen:]
        self.assertEqual(len([ln for ln in came if "GEN" in ln]), 1)
        self.assertTrue(came[0].startswith("BGEN"), came)
        self.no_main_context()

    def test_pictures_read_into_their_slot_and_stay(self):
        """Step 2: a picture request reads into its slot (BGENI) and stays there - the GENI-then-copy shape is gone."""
        eng = self.start()
        a = Run(eng, 1, 300, "/tmp/pictures").at(5)
        b = Run(eng, 2, 5)
        self.whole(a, b)
        self.assertEqual(self.sent(1), ["BGENI 0 1"])
        self.no_main_context()

    def test_several_at_once(self):
        eng = self.start(slots=3)
        self.whole(*[Run(eng, k, 100 + 40 * k) for k in range(1, 6)])
        self.no_main_context()

    def test_a_cancel_frees_its_slot_and_the_engine_stays_clean(self):
        """A cancelled request BSTOPs its slot, ends at the slot's BDONE, and the next request answers in a slot."""
        eng = self.start(lag=0.3)
        a = Run(eng, 1, 2000).at(5)
        a.cancel.set()
        a.th.join(20)
        self.assertFalse(a.th.is_alive())
        self.assertIsNone(a.error)
        self.assertTrue(a.out)
        self.whole(Run(eng, 2, 40))
        self.assertTrue(any(ln.startswith("BSTOP 0") for ln in self.sent()))
        self.no_main_context()


class SlotsThatDraft(Case):
    def test_every_request_stays_in_its_slot(self):
        """CUDA and HIP (slot_drafts=1), an engine without the word, and one without a drafter at all."""
        for says in ("mtp=1+slot_drafts=1", "mtp=1", "mtp=0+slot_drafts=0"):
            with self.subTest(says=says):
                eng = self.start(says)
                a = Run(eng, 1, 400).at(10)
                b = Run(eng, 2, 20)
                self.whole(a, b)
                self.whole(Run(eng, 1, 60))
                self.assertEqual(self.sent(), ["BGEN 0 1", "BGEN 1 2", "BGEN 1 1"])

    def test_the_engine_says_whether_its_slots_draft(self):
        src = (ROOT / "engines/qfn/src/program/generate.cpp").read_text(encoding="utf-8")
        self.assertIn('" slot_drafts=" + std::to_string(batch_mtp ? 1 : 0)', src)


if __name__ == "__main__":
    unittest.main()