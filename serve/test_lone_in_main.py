"""An engine whose batch slots draft nothing while its main context does (INFO slot_drafts=0 mtp=1: a Mac) answers a
lone request in the main context: it moves to a slot when another request comes and back when it is left alone.  Where
the slots draft, every request stays in its slot and no other command is sent.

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
        """The commands the engine got: 'GEN 1', 'STOP', 'BGEN 0 1' (the request's first id last; no lengths)."""
        out = [" ".join(ln.split()[:-1]) if "GEN" in ln else ln for ln in self.log.read_text().splitlines()]
        return [ln for ln in out if first is None or ("GEN" in ln and ln.split()[-1] == str(first))]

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
        self.assertEqual((e.solo_leg, e.waiting, e.no_room, e.admitting, e.ctl.locked()), (None, 0, 0, 0, False))
        self.assertFalse([ln for ln in self.sent() if ln.startswith("BROKEN")], self.sent())


class LoneInMain(Case):
    def test_alone_from_the_start(self):
        eng = self.start()
        a = Run(eng, 1, 60)
        self.whole(a)
        self.assertEqual(self.sent(), ["GEN 1"])
        self.assertEqual((a.last["finish"], a.last["generated"]), ("length", 60))

    def test_a_second_request_and_alone_again(self):
        eng = self.start()
        a = Run(eng, 1, 400).at(10)
        b = Run(eng, 2, 20)
        self.whole(a, b)
        self.assertEqual(self.sent(), ["GEN 1", "STOP", "BGEN 0 1", "BGEN 1 2", "BSTOP 0", "GEN 1"])
        self.assertEqual((a.last["finish"], a.last["generated"]), ("length", 400))     # every leg's tokens

    def test_it_goes_back_after_every_neighbour(self):
        eng = self.start()
        a = Run(eng, 1, 1500)
        for k in range(2, 6):
            a.at(len(a.out) + 10)
            self.assertEqual(self.sent(1).count("GEN 1"), k - 1)
            Run(eng, k, 5).th.join(20)
            until(lambda: self.sent(1).count("GEN 1") == k)
        self.whole(a)
        self.assertEqual(self.sent(1), ["GEN 1"] + ["BGEN 0 1", "GEN 1"] * 4)

    def test_the_last_tokens_stay_in_the_slot(self):
        eng = self.start()
        a = Run(eng, 1, 60).at(5)
        b = Run(eng, 2, 40)                         # (a has under 32 left when b ends)
        self.whole(a, b)
        self.assertNotIn("BSTOP 0", self.sent())

    def test_one_that_comes_during_the_move_back(self):
        eng = self.start(lag=0.3)
        a = Run(eng, 1, 900).at(5)
        b = Run(eng, 2, 5)
        until(lambda: "BSTOP 0" in self.sent())
        c = Run(eng, 3, 60)
        self.whole(a, b, c)
        self.assertEqual(self.sent(1)[-1], "GEN 1")                     # (alone again once c ended)

    def test_several_at_once(self):
        eng = self.start(slots=3)
        self.whole(*[Run(eng, k, 100 + 40 * k) for k in range(1, 6)])

    def test_pictures_move_to_a_slot_and_stay(self):
        eng = self.start()
        a = Run(eng, 1, 300, "/tmp/pictures").at(5)
        b = Run(eng, 2, 5)
        self.whole(a, b)
        self.assertEqual(self.sent(1), ["GENI 1", "BGENI 0 1"])


class CancelDuringAMove(Case):
    def cut(self, when, b_new=5):
        """a decodes, b comes; a is cancelled once `when(commands)`; both end and the engine is free for the next one."""
        eng = self.start(lag=0.3)
        a = Run(eng, 1, 2000).at(5)
        b = Run(eng, 2, b_new)
        until(lambda: when(self.sent()))
        a.cancel.set()
        a.th.join(5)
        self.assertFalse(a.th.is_alive())
        self.assertIsNone(a.error)
        self.assertEqual(a.out, [5010 + i for i in range(len(a.out))])
        self.whole(b)
        seen = len(self.sent())
        self.whole(Run(eng, 3, 40))
        self.assertEqual(self.sent()[seen:], ["GEN 3"])
        return self.sent()[:seen]

    def test_to_a_slot_while_the_main_context_stops(self):
        self.assertNotIn("BGEN 0 1", self.cut(lambda s: "STOP" in s))

    def test_to_a_slot_while_it_is_admitted(self):
        self.assertEqual(self.cut(lambda s: "BGEN 0 1" in s).count("GEN 1"), 1)

    def test_back_while_the_slot_stops(self):
        s = self.cut(lambda s: "BSTOP 0" in s)
        self.assertEqual((s.count("BSTOP 0"), s.count("GEN 1")), (1, 1))

    def test_back_while_the_main_context_starts(self):
        s = self.cut(lambda s: s.count("GEN 1") == 2)
        self.assertEqual(s[-2:], ["GEN 1", "STOP"])

    def test_a_consumer_that_leaves_while_the_slot_stops(self):
        eng = self.start(lag=0.3)
        gen = eng.generate_batched([1] + [7] * 9, 2000, {}, threading.Event())
        for _ in range(5):
            next(gen)
        b = Run(eng, 2, 5)
        until(lambda: next(gen) is None or "BSTOP 0" in self.sent())
        gen.close()
        self.whole(b)
        self.whole(Run(eng, 3, 40))
        self.assertEqual(self.sent(1), ["GEN 1", "BGEN 0 1"])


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
