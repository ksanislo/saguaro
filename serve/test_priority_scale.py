"""Priority 0 to 9: who starts, who steps aside, whose turn it is; the waiting line alone, no engine, no GPU."""
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from serve.server import FairLock, fair_slice_seconds, fair_slice_setting, request_priority


class Runner(threading.Thread):
    """One request: takes a place, asks on every tick whether to step aside, stands in line again when it did."""

    def __init__(self, f, name, p, log, slice_s=0.0, deaf=False):
        super().__init__(daemon=True)
        self.f, self.name_, self.p, self.log, self.slice_s, self.deaf = f, name, p, log, slice_s, deaf
        self.end = threading.Event()

    def run(self):
        me = self.f.enqueue(1, self.p)
        while not self.f.wait_turn(me, 0.05):
            if self.end.is_set():
                return self.f.leave(me)
        t0 = time.monotonic()
        self.log.append(("run", self.name_))
        while not self.end.is_set():
            time.sleep(0.004)
            if not self.deaf and (self.f.step_aside(self.p) or
                                  self.slice_s and time.monotonic() - t0 >= self.slice_s
                                  and self.f.claim_yield(self.slice_s, level=self.p)):
                me = self.f.yield_place(1, self.p)
                self.log.append(("cut", self.name_))
                while not self.f.wait_turn(me, 0.05):
                    if self.end.is_set():
                        return self.f.leave(me)
                t0 = time.monotonic()
                self.log.append(("go on", self.name_))
        self.f.release(1, self.p)


class Scale(unittest.TestCase):
    def setUp(self):
        self.log, self.all = [], []

    def tearDown(self):
        for r in self.all:
            r.end.set()
        for r in self.all:
            r.join(5)
            self.assertFalse(r.is_alive())
        self.assertEqual((self.f._used, self.f._yields, self.f._held, self.f._claimed), (0, 0, [], set()))

    def add(self, name, p, **kw):
        r = Runner(self.f, name, p, self.log, **kw)
        self.all.append(r)
        r.start()
        time.sleep(0.05)
        return r

    def until(self, what, s=3.0):
        end = time.monotonic() + s
        while what not in self.log and time.monotonic() < end:
            time.sleep(0.005)
        self.assertIn(what, self.log)

    def cuts(self):
        return [n for w, n in self.log if w == "cut"]

    def test_the_lowest_steps_aside_and_the_last_started_of_equals(self):
        self.f = FairLock(4)
        for n, p in (("five", 5), ("two-a", 2), ("two-b", 2), ("three", 3)):
            self.add(n, p)
        eight = self.add("eight", 8)
        self.until(("run", "eight"), 0.5)
        self.assertEqual(self.cuts(), ["two-b"])
        self.add("nine", 9)
        self.until(("run", "nine"), 0.5)
        self.assertEqual(self.cuts(), ["two-b", "two-a"])
        self.add("eight-2", 8)
        self.until(("run", "eight-2"), 0.5)
        self.assertEqual(self.cuts(), ["two-b", "two-a", "three"])
        eight.end.set()
        self.until(("go on", "three"))                                # (the highest of the paused ones first)

    def test_a_free_place_cuts_nobody_and_a_lower_or_equal_one_waits(self):
        self.f = FairLock(3)
        self.add("two", 2)
        self.add("eight", 8)
        self.add("five", 5)
        self.add("five-2", 5)
        self.until(("cut", "two"))                                    # (full: the 5 goes ahead of the 2 ...)
        self.add("five-3", 5)
        self.add("one", 1)
        time.sleep(0.3)
        self.assertEqual(self.cuts(), ["two"])                        # (... but equals and lower ones wait)

    def test_one_place(self):
        self.f = FairLock(1)
        self.add("two", 2)
        five = self.add("five", 5)
        self.until(("run", "five"))
        nine = self.add("nine", 9)
        self.until(("run", "nine"))
        nine.end.set()
        self.until(("go on", "five"))
        five.end.set()
        self.until(("go on", "two"))

    def test_seventeen_on_sixteen(self):
        self.f = FairLock(16)
        for i in range(16):
            self.add(i, 2)
        self.add("house", 8)
        self.until(("run", "house"), 0.5)
        time.sleep(0.2)
        self.assertEqual(self.cuts(), [15])                           # (as many as needed, not one more)

    def test_one_that_continued_rests_and_the_next_one_gives_its_place(self):
        self.f = FairLock(2)
        self.add("a", 2)
        self.add("b", 2)
        h = self.add("h", 8)
        self.until(("run", "h"))
        h.end.set()
        self.until(("go on", "b"))
        self.add("h2", 8)
        self.until(("run", "h2"), 0.5)
        self.assertEqual(self.cuts(), ["b", "a"])

    def test_a_runner_that_cannot_stop_does_not_block_the_waiter(self):
        self.f = FairLock(2)
        self.add("a", 2)
        self.add("picture", 2, deaf=True)
        self.add("h", 8)
        self.until(("run", "h"), 2.5)
        self.assertEqual(self.cuts(), ["a"])

    def test_waiting_moves_up_in_the_line_but_cuts_nobody(self):
        with patch.object(FairLock, "AGE_S", 0.05):
            self.f = FairLock(1)
            five = self.add("five", 5)
            self.add("two", 2)
            time.sleep(0.4)
            self.assertEqual(self.cuts(), [])
            self.assertEqual(self.f.highest_waiting(), 5)             # (3 steps at most)
            self.add("four", 4)
            five.end.set()
            self.until(("run", "two"))
        self.assertEqual(self.f._eff([0, 1, 0.0, False, 6]), 7)       # (never to 8 or 9)
        self.assertEqual(self.f._eff([0, 1, 0.0, False, 8]), 8)

    def test_equals_take_turns_the_longest_running_first(self):
        self.f = FairLock(2)
        self.add("a", 2, slice_s=0.3)
        self.add("b", 2, slice_s=0.3)
        self.add("c", 2, slice_s=0.3)
        self.until(("run", "c"))
        self.assertEqual(self.cuts()[0], "a")
        self.until(("go on", "a"))
        self.assertEqual(self.cuts()[:2], ["a", "b"])

    def test_a_lower_waiter_takes_no_turn_from_a_higher_one(self):
        self.f = FairLock(1)
        self.add("five", 5, slice_s=0.05)
        self.add("two", 2, slice_s=0.05)
        time.sleep(0.4)
        self.assertEqual(self.cuts(), [])


    def test_a_runner_that_ends_with_its_claim_leaves_nothing_behind(self):
        self.f = FairLock(1)
        f, out = self.f, []

        def two():
            f.wait_turn(f.enqueue(1, 2), 1)
            while not f.step_aside(2):
                time.sleep(0.004)
            f.step_aside(2)                                           # (asked twice: counted once)
            out.append(f._yields)
            f.release(1, 2)                                           # (its client left: it never gives the place up)
        t = threading.Thread(target=two)
        t.start()
        time.sleep(0.05)
        self.add("eight", 8)
        t.join(5)
        self.until(("run", "eight"))
        self.assertEqual((out, f._yields), ([1], 0))
        self.add("nine", 9)
        self.until(("run", "nine"))                                   # (and the next one is still let in)

    def test_one_that_just_went_on_keeps_its_place_from_equals_too(self):
        self.f = FairLock(1)
        self.add("two", 2, slice_s=0.02)
        h = self.add("eight", 8)
        self.until(("run", "eight"))
        h.end.set()
        self.until(("go on", "two"))
        self.add("two-b", 2)
        time.sleep(0.3)
        self.assertEqual(self.cuts(), ["two"])


class Settings(unittest.TestCase):
    def test_the_level_of_a_request_is_any_number(self):
        for n in range(10):
            self.assertEqual(request_priority({"_priority": n}), n)
        for bad in (None, True, 10, -1, "2"):
            self.assertEqual(request_priority({"_priority": bad}), 5)

    def test_the_turn_s_length(self):
        keeps = SimpleNamespace(multi=4, can_pause=True)
        with patch.dict("os.environ"):
            __import__("os").environ.pop("SAGUARO_FAIR_SLICE_S", None)
            self.assertEqual(fair_slice_seconds(None, keeps), 60.0)
            self.assertEqual(fair_slice_seconds(0.0, keeps), 0.0)
            self.assertEqual(fair_slice_seconds(20.0, keeps), 20.0)
            self.assertEqual(fair_slice_seconds(None, SimpleNamespace(multi=16, keeps_stopped_read=True)), 60.0)
            for other in (None, SimpleNamespace(multi=0, can_pause=True), SimpleNamespace(multi=4, can_pause=False)):
                self.assertEqual(fair_slice_seconds(None, other), 0.0)
            __import__("os").environ["SAGUARO_FAIR_SLICE_S"] = "7"
            self.assertEqual(fair_slice_seconds(20.0, keeps), 7.0)
        self.assertIsNone(fair_slice_setting({}))
        self.assertEqual(fair_slice_setting({"fair_slice_s": 30}), 30.0)
        for bad in (True, "30", -1):
            with self.assertRaises(ValueError):
                fair_slice_setting({"fair_slice_s": bad})


if __name__ == "__main__":
    unittest.main()
