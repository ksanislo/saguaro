"""serve/test_requests.py - GET /requests (PLAN-request-list-145; the contract is ref/CHOLLA-API.md, "GET /requests"):
the answer's shape against the contract, the two headers that name a request, the row's picture count on every path
that carries one, the ring of 500 and its rev, the sums of
a request the server paused, sliced or cut, an engine that died under it, two requests with one id - and a gateway
polling a thousand times while sixteen chats are live.  Fake engines only: no GPU, no pack, no network.

    python -m unittest serve.test_requests -v
"""
from __future__ import annotations

import io
import json
import os
import random
import string
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import errors, models as M, ranks                         # noqa: E402
from serve.frontend import ChatTemplate                             # noqa: E402
from serve.server import (CLIENT_NAME_MAX, REQ_ID_MAX, REQ_RING, ByteTokenizer, EngineDied, EngineFault,  # noqa: E402
                          EngineStopped, MockEngine, RequestStat, Service, WaitExpired, serve)
from serve.test_fair import ResumingEngine                          # noqa: E402
from serve.test_models import Served                                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# The contract's answer and row, in its own order (ref/CHOLLA-API.md).  A row carries SOME of these keys - "a value
# that is not known is LEFT OUT" - and no others, and in this order: that is the schema test's whole claim.
ANSWER_KEYS = ("rev", "complete", "live", "ended")
ROW_ORDER = ("id", "model", "client", "rank", "state", "at", "stream", "images", "prompt_tokens", "reused",
             "reused_from", "read", "output_tokens", "tok_s", "wait_s", "paused_s", "first_token_s", "read_s",
             "write_s", "others_running", "drafts", "started", "ended_at", "finish", "error_code")
STATES = ("queued", "reading", "writing", "paused", "ended")
FINISHES = ("stop", "length", "tool_calls", "cancelled", "error")
REUSED_FROM = ("card", "ram", "file")
# every code the server may put in error_code: the errors' own codes, and the three words the contract gives
CODES = {k.code for k in errors.KINDS.values() if k.code} | {"engine_crashed", "engine_fault", "model_loading"}


def check_answer(ans: dict) -> dict:
    """The answer's own shape: the contract's four keys and no others, rev an int, complete a bool, both lists of
    rows in the contract's order."""
    check_shape(ans, ANSWER_KEYS, "the answer")
    check_kind(ans.get("rev"), int, "the answer's rev")
    check_kind(ans.get("complete"), bool, "the answer's complete")
    for key in ("live", "ended"):
        check_kind(ans.get(key), list, f"the answer's {key}")
        for row in ans[key]:
            check_row(row)
    return ans


def check_row(row: dict, state=None) -> dict:
    """One row: every key of the contract's list, in its order, of the right kind, and none of them guessed.
    `others_running` is among the contract's keys and is NEVER in a row here - the plan leaves it out (nothing on
    this server measures a mean over time) - so its absence is pinned too, not just its order."""
    check_shape(row, ROW_ORDER, "a row")
    assert row.get("state") in STATES, f"state {row.get('state')!r}"
    if state is not None:
        assert row.get("state") == state, f"state {row.get('state')!r}, wanted {state!r}"
    assert row.get("finish") in FINISHES or "finish" not in row, "finish is one of the contract's five"
    assert row.get("reused_from") in REUSED_FROM or "reused_from" not in row, "reused_from"
    assert "others_running" not in row, "others_running: nothing here measures it, so it is left out"
    assert "error_code" not in row or row["error_code"] in CODES, f"error_code {row.get('error_code')!r}"
    for key in ("id", "client", "model"):
        assert isinstance(row.get(key), str) or key not in row, f"{key} is a string or left out"
    for key in ("rank", "at", "images", "prompt_tokens", "reused", "read", "output_tokens", "ended_at"):
        v = row.get(key)
        assert v is None or (isinstance(v, int) and not isinstance(v, bool)), f"{key} is an int or left out"
    for key in ("tok_s", "wait_s", "paused_s", "first_token_s", "read_s", "write_s"):
        v = row.get(key)
        assert v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0), \
            f"{key} is a non-negative number or left out"
    for key in ("stream", "started"):
        assert isinstance(row.get(key), bool) or key not in row, f"{key} is a bool or left out"
    drafts = row.get("drafts")
    assert drafts is None or (isinstance(drafts, dict) and set(drafts) <= {"offered", "accepted"}), f"drafts {drafts!r}"
    return row


def check_kind(v, kind, what):
    assert isinstance(v, kind) and not (kind is int and isinstance(v, bool)), f"{what}: {type(v).__name__}"


def check_shape(obj: dict, keys: tuple, what: str):
    """The keys of `obj`, in the order `keys` lists them, and no key outside it."""
    assert isinstance(obj, dict), f"{what}: {type(obj).__name__}"
    unknown = [k for k in obj if k not in keys]
    assert not unknown, f"{what}: keys the contract does not have: {unknown}"
    assert list(obj) == [k for k in keys if k in obj], f"{what}: the keys are out of the contract's order"


class Engine(MockEngine):
    """The mock engine with a silence before its first token, and a death at a token the test names: a request can be
    caught holding the engine with nothing written, and an engine can end one under it."""

    def __init__(self, *a, hang_s: float = 0.0, die_at: int | None = None, die_with=None, **kw):
        super().__init__(*a, **kw)
        self.hang_s, self.die_at, self.die_with = hang_s, die_at, die_with

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        if self.die_at == 0 and self.die_with is not None:
            raise self.die_with("the engine ended before it wrote")
        end = time.monotonic() + self.hang_s
        while time.monotonic() < end:                 # (the engine holds the place and says nothing)
            if cancel.is_set():
                return
            time.sleep(0.005)
        for i, t in enumerate(super().generate(ids, max_new, sampling, cancel, embeddings)):
            yield t
            if self.die_with is not None and i + 1 == self.die_at:
                raise self.die_with("the engine ended mid-answer")


class Running:
    """One request on its own thread, collecting what it gets: the row tests need a request that is still running
    while another thread looks at it."""

    def __init__(self, svc, user: str, max_new: int, cancel=None, sampling=None):
        self.svc, self.user, self.max_new = svc, user, max_new
        self.cancel = cancel or threading.Event()
        self.sampling = dict(sampling or {})
        self.text, self.n, self.done, self.error, self.finish_word = "", 0, False, None, None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        try:
            ids, thinking, max_new = self.svc.prepare([{"role": "user", "content": self.user}], None,
                                                      {"enable_thinking": False}, self.max_new)
            gen = self.svc.run(ids, thinking, None, max_new, self.sampling, self.cancel)
            for kind, val in gen:
                if kind == "event" and val.kind == "content":
                    self.text += val.text
                    self.n += 1
                elif kind == "done":
                    self.finish_word = val.get("finish")
            gen.close()
        except BaseException as e:                    # (an engine that died ends the request with it)
            self.error = e
        finally:
            self.done = True

    def wait(self, timeout=60):
        self.thread.join(timeout)
        return self


class Bare(unittest.TestCase):
    """A service on a mock engine and nothing else: the sums, the states and the ring, without HTTP in the way."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.svc = self.make(Engine(self.tok, "hello there"))
        self.env = {k: os.environ.get(k) for k in ("SAGUARO_FAIR_SLICE_S", "SAGUARO_FAIR_READ_S")}

    def tearDown(self):
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def make(self, engine):
        self.svc = Service(engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        return self.svc

    def rows(self, after=None):
        return self.svc.requests_list(after)

    def ended(self):
        return [row for _rev, row in self.svc.req_ring]

    def held(self, timeout=30):
        """Wait until the running request holds the engine (its turn taken, maybe no token yet)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end and self.svc.latest_request not in self.svc.running:
            time.sleep(0.005)
        return self.svc.latest_request in self.svc.running


class Sums(Bare):
    """The plan's step 2: the sums of a request that was paused, sliced, cut while it waited, cut while it read, or
    lost with its engine - and two requests that name the same id."""

    def test_the_finish_of_every_way_a_request_ends(self):
        """The mapping itself, every branch of it: the contract's five words, and no sixth."""
        f, ec = Service._req_finish, Service._req_error_code
        self.assertEqual([f("stop", True, False), f("stop", True, True), f("length", True, False),
                          f("length", False, False), f("cancel", False, False), f("disconnect", True, False),
                          f("length", True, False, ValueError("x")), f("stop", True, False, EngineDied("x"))],
                         ["stop", "tool_calls", "length", "error", "cancelled", "cancelled", "error", "error"])
        self.assertEqual([ec(None, False), ec(EngineStopped("x"), False), ec(EngineFault("x"), True),
                          ec(EngineDied("x"), False), ec(EngineDied("x"), True), ec(WaitExpired("x"), False),
                          ec(ValueError("x"), False)],
                         [None, "model_loading", "engine_fault", "engine_crashed", "engine_fault", "wait_expired",
                          None])

    def test_a_paused_request_s_write_time_excludes_the_pause(self):
        """The contract's rule (ref/CHOLLA-API.md:46) on the row builder directly, with the clocks named: the queue
        is wait_s, the pause is paused_s, and neither is in read_s or write_s - so tokens over write_s is the real
        speed, not the speed spread over the wait."""
        stat = RequestStat()
        stat.queued_at, stat.started, stat.first_token = 100.0, 101.0, 102.0
        stat.paused_read_s, stat.paused_write_s = 0.0, 5.0       # (5 s paused while writing)
        stat.prompt_tokens = 10
        row = self.svc._req_ended_row(stat, 20, "stop", None, {}, 10, None, 110.0, False, True)
        check_row(row)
        self.assertAlmostEqual(row["write_s"], 3.0, places=1)    # (102 -> 110 is 8 s, less the 5 s pause)
        self.assertAlmostEqual(row["paused_s"], 5.0, places=1)
        self.assertAlmostEqual(row["wait_s"], 1.0, places=1)     # (100 -> 101, the queue)
        self.assertAlmostEqual(row["read_s"], 1.0, places=1)     # (101 -> 102, the read)
        self.assertAlmostEqual(row["tok_s"], round(20 / 3.0, 1), places=1)   # (the real speed: 20 over 3 s)

    def test_cancelled_while_it_waited(self):
        """A request its client cut while it was still in line: it never began, so it says so - started false, nothing
        read, nothing written - and its wait is the only time it had.  The cut is `cancelled`, never `error`."""
        self.make(Engine(self.tok, "a" * 200, delay_s=0.02))     # (~4 s: long enough to be caught in line)
        first = Running(self.svc, "the first one", 200).start()
        self.assertTrue(self.held())
        second = Running(self.svc, "the second one", 200).start()
        end = time.monotonic() + 30
        while time.monotonic() < end and not self.svc.waiting:
            time.sleep(0.005)
        cut = second
        cut.cancel.set()
        cut.wait()
        row = self.ended()[-1]                                  # (the cut request's row: first is still running)
        check_row(row, "ended")
        self.assertEqual(row["finish"], "cancelled")
        self.assertFalse(row["started"])
        self.assertEqual((row["read"], row["output_tokens"]), (0, 0))
        self.assertGreater(row["wait_s"], 0.0)
        for gone in ("first_token_s", "read_s", "write_s", "tok_s", "error_code"):
            self.assertNotIn(gone, row)
        first.cancel.set()
        first.wait()

    def test_its_wait_deadline_running_out_is_an_error_the_code_names(self):
        """ERR-10: a request whose own X-Saguaro-Max-Wait ran out while it waited - error, and the code says which."""
        self.make(Engine(self.tok, "a" * 200, delay_s=0.02))
        first = Running(self.svc, "the first one", 200).start()
        self.assertTrue(self.held())
        cut = Running(self.svc, "the one with a deadline", 200, sampling={"_max_wait_s": 0.2}).start()
        cut.wait()
        row = self.ended()[-1]                                  # (the cut request's row: first is still running)
        check_row(row)
        self.assertEqual((row["finish"], row["error_code"]), ("error", "wait_expired"))
        self.assertFalse(row["started"])
        first.cancel.set()
        first.wait()

    def test_cancelled_while_it_was_reading(self):
        """The engine holds the place and says nothing: the request is cut there.  It HAD begun - it holds the engine
        - so started is true, and the time it held the place is its read_s, with nothing written."""
        self.make(Engine(self.tok, "a" * 200, hang_s=3.0))
        one = Running(self.svc, "the reader", 200).start()
        self.assertTrue(self.held())
        live = [r for r in self.rows()["live"] if r["state"] == "reading"]
        self.assertEqual(len(live), 1)
        check_row(live[0], "reading")
        one.cancel.set()
        one.wait()
        row = self.ended()[-1]
        check_row(row)
        self.assertEqual(row["finish"], "cancelled")
        self.assertTrue(row["started"])
        self.assertEqual(row["output_tokens"], 0)
        self.assertNotIn("tok_s", row)
        self.assertGreaterEqual(row.get("read_s", 0.0), 0.0)

    def test_the_engine_died_under_it(self):
        """ERR-14 / ERR-9 by the rule errors.py states: an engine that died before it wrote a word is engine_crashed,
        one that died mid-answer is engine_fault - and the server's own stop is model_loading (ERR-7)."""
        for die_at, want, wrote in ((0, "engine_crashed", False), (2, "engine_fault", True)):
            with self.subTest(die_at=die_at):
                self.make(Engine(self.tok, "a" * 40, die_at=die_at, die_with=EngineDied))
                one = Running(self.svc, "the one that died under", 40).start()
                one.wait()
                self.assertIsInstance(one.error, EngineDied)
                row = self.ended()[-1]
                check_row(row)
                self.assertEqual((row["finish"], row["error_code"]), ("error", want))
                self.assertEqual(row["output_tokens"] > 0, wrote)
        self.make(Engine(self.tok, "a" * 40, die_at=0, die_with=EngineStopped))
        one = Running(self.svc, "the one the server stopped", 40).start()
        one.wait()
        row = self.ended()[-1]
        check_row(row)
        self.assertEqual((row["finish"], row["error_code"]), ("error", "model_loading"))

    def test_a_sliced_request_is_one_row_and_its_pause_is_booked(self):
        """The plan's step 2 end to end: a request the server cut short by a fair slice and then continued is ONE row,
        the seconds it stood in line again are its paused_s, and the poll sees it `paused` while it stands."""
        os.environ["SAGUARO_FAIR_SLICE_S"] = "0.05"
        long = "".join(random.Random(600).choices(string.ascii_letters, k=600))
        self.make(ResumingEngine(self.tok, {"long one": long, "short one": "s" * 400}, delay_s=0.004))
        states, paused_seen = set(), []
        a = Running(self.svc, "long one", 4096).start()
        self.assertTrue(self.held())
        b = Running(self.svc, "short one", 4096).start()
        end = time.monotonic() + 30
        while time.monotonic() < end and (not a.done or not b.done):
            for row in self.rows()["live"]:
                states.add(row["state"])
                if row["state"] == "paused":
                    paused_seen.append(row)
            time.sleep(0.01)
        a.wait()
        b.wait()
        self.assertIn("paused", states, "the slice was never seen while it happened")
        for row in paused_seen:
            check_row(row, "paused")
        rows = self.ended()
        self.assertEqual(len(rows), 2)                      # (one row per request: the slice made no second one)
        sliced = max(rows, key=lambda r: r.get("paused_s", 0))
        self.assertGreater(sliced["paused_s"], 0.0)
        self.assertEqual((sliced["state"], sliced["finish"]), ("ended", "stop"))
        self.assertGreater(sliced["output_tokens"], 0)
        self.assertGreater(sliced["write_s"], 0.0)

    def test_two_requests_with_one_id_are_two_rows(self):
        """The contract's last line of the section: the id names an ATTEMPT, so two requests that name the same one
        are two rows - each with its own rev, and ?after= between them gives exactly the second."""
        self.make(Engine(self.tok, "hello", delay_s=0.0))
        for _ in range(2):
            Running(self.svc, "the same name twice", 8, sampling={"_request_id": "same-id"}).start().wait()
        rows = self.ended()
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["id"] for r in rows], ["same-id", "same-id"])
        revs = [rev for rev, _row in self.svc.req_ring]
        self.assertEqual(len(set(revs)), 2)
        self.assertLess(revs[0], revs[1])
        self.assertEqual([r["id"] for r in self.rows(after=revs[0])["ended"]], ["same-id"])
        self.assertTrue(self.rows(after=revs[1])["complete"])
        self.assertEqual(self.rows(after=revs[1])["ended"], [])

    def test_the_ring_keeps_the_last_500_and_says_when_one_left(self):
        """The contract's "the last 500 kept" and its complete: false when some after <rev> are gone."""
        self.make(Engine(self.tok, "hello"))
        with self.svc.status_lock:
            for i in range(REQ_RING + 20):
                self.svc._req_row_add({"n": i})
        self.assertEqual(len(self.svc.req_ring), REQ_RING)
        ans = self.rows()
        self.assertEqual(len(ans["ended"]), REQ_RING)
        self.assertTrue(ans["complete"])
        self.assertEqual([r["n"] for r in ans["ended"]], list(range(20, REQ_RING + 20)))
        dropped = self.svc._req_dropped
        self.assertGreater(dropped, 0)
        self.assertTrue(self.rows(after=dropped)["complete"])          # (everything after it is still kept)
        self.assertFalse(self.rows(after=dropped - 1)["complete"])     # (the row that left was after it)
        self.assertEqual(len(self.rows(after=dropped - 1)["ended"]), REQ_RING)
        self.assertFalse(self.rows(after=self.svc._req_rev_seed - 1)["complete"])   # (from before the start)
        self.assertFalse(self.rows(after=0)["complete"])

    def test_nothing_that_names_the_request_is_in_a_row(self):
        """The plan's pin at the source: a stat carrying every identifying field a request can have - its key's name,
        its conversation, its session - builds rows that carry none of them (the contract's "no text, no paths, no
        keys, no session ids"), and carry only the contract's keys, in its order."""
        stat = RequestStat()
        stat.id, stat.api, stat.cid = "SESSIONMARKER", "openai", "CONVIDMARKER"
        stat.key_name = "KEYNAMEMARKER"
        stat.conv = SimpleNamespace(id="CONVROWMARKER", priority=None)
        stat.request_id, stat.client, stat.stream = "req-1", "cholla", True
        stat.queued_at, stat.started, stat.first_token = 100.0, 101.0, 102.0
        stat.prompt_tokens, stat.images = 12, 0
        ended = self.svc._req_ended_row(stat, 3, "stop", None, {}, 12, None, 110.0, False, True)
        stat.at_engine = True
        live = self.svc._req_live_row(stat, 110.0)
        for row in (ended, live):
            check_row(row)
            text = json.dumps(row, ensure_ascii=False)
            for marker in ("SESSIONMARKER", "CONVIDMARKER", "KEYNAMEMARKER", "CONVROWMARKER", "/tmp", "strata_"):
                self.assertNotIn(marker, text, f"{marker!r} is in the row")
        self.assertEqual((ended["id"], ended["client"], ended["stream"]), ("req-1", "cholla", True))


class States(Bare):
    """The live rows: /capacity's own words, and the figures a poll reads while a request runs."""

    def test_the_four_words_and_the_counts_they_come_from(self):
        """queued = in the FIFO, nothing read yet; reading / writing = the engine is its.  The same words and the
        same queue count as /capacity (its "queued" is len(waiting), the rows' queued are the waiting ones)."""
        self.make(Engine(self.tok, "a" * 200, hang_s=2.0, delay_s=0.02))   # (holds the engine, writes nothing yet)
        first = Running(self.svc, "the first one", 200).start()
        self.assertTrue(self.held())
        second = Running(self.svc, "the second one", 200).start()
        end = time.monotonic() + 30
        while time.monotonic() < end and not self.svc.waiting:
            time.sleep(0.005)
        ans = self.rows()
        cap = self.svc.capacity()
        check_answer(ans)
        self.assertEqual(len(ans["live"]), 2)
        self.assertEqual([r["state"] for r in ans["live"]], ["reading", "queued"])   # (in the order they queued)
        self.assertEqual(cap["queued"], len(self.svc.waiting))               # (the same count /capacity gives)
        self.assertEqual(cap["queued"], sum(1 for r in ans["live"] if r["state"] == "queued"))
        self.assertEqual(cap["paused"], sum(1 for r in ans["live"] if r["state"] == "paused"))
        queued = ans["live"][1]
        self.assertFalse(queued["started"])
        self.assertEqual(queued["read"], 0)
        self.assertGreaterEqual(queued["wait_s"], 0.0)
        first.cancel.set()
        second.cancel.set()
        first.wait()
        second.wait()

    def test_a_live_row_carries_what_the_row_of_its_kind_carries(self):
        """The same schema as an ended row, and the same key rule: a figure a poll cannot know yet is left out, never
        a zero that reads as one."""
        self.make(Engine(self.tok, "a" * 100, hang_s=1.5, tok_s=50))
        one = Running(self.svc, "the slow one", 100).start()
        self.assertTrue(self.held())
        row = self.rows()["live"][0]
        check_row(row, "reading")
        self.assertTrue(row["started"])
        self.assertGreater(row["prompt_tokens"], 0)
        self.assertEqual(row["output_tokens"], 0)
        self.assertNotIn("tok_s", row)                       # (nothing written yet: no write speed to give)
        self.assertNotIn("ended_at", row)
        self.assertNotIn("finish", row)
        self.assertNotIn("drafts", row)                      # (the engine reports its drafts when it is done)
        one.cancel.set()
        one.wait()


class Naming(Served):
    """The route, the two headers and the answer's shape over HTTP - and the plan's pin: nothing that names the
    request's text or its files is in the answer."""

    PROMPT_MARK = "PROMPTTEXTMARKER"
    ANSWER_MARK = "ANSWERTEXTMARKER"

    def get_requests(self, path="/requests", **kw):
        return self.req("GET", path, **kw)

    def chat(self, text=None, headers=None, stream=False):
        body = {"model": self.svc.model, "messages": [{"role": "user", "content": text or "hi"}],
                "max_tokens": 64}
        if stream:
            body["stream"] = True
            r = urllib.request.Request(self.base + "/v1/chat/completions", method="POST",
                                       headers={"Content-Type": "application/json", **(headers or {})},
                                       data=json.dumps(body).encode())
            with urllib.request.urlopen(r, timeout=30) as resp:
                for _line in resp:
                    pass
            return 200, None
        return self.req("POST", "/v1/chat/completions", body, headers=headers)

    def test_the_answer_is_the_contracts_own(self):
        s, ans = self.get_requests()
        self.assertEqual(s, 200)
        check_answer(ans)
        self.assertEqual(ans, {"rev": ans["rev"], "complete": True, "live": [], "ended": []})
        _s, ans2 = self.get_requests(f"/requests?after={ans['rev']}")
        self.assertEqual((_s, ans2["complete"], ans2["ended"]), (200, True, []))

    def test_a_bad_after_is_a_400_that_says_what_belongs_there(self):
        for path, want in (("/requests?after=abc", 400), ("/requests?after=1.5", 400), ("/requests?after=12abc", 400),
                           ("/requests?after=%20", 400), ("/requests?after=", 200), ("/requests", 200)):
            with self.subTest(path=path):
                s, body = self.get_requests(path)
                self.assertEqual(s, want)
                if want == 400:
                    self.assertEqual(body["error"]["saguaro_code"], "ERR-2")

    def test_the_two_headers_name_the_request(self):
        self.svc.engine = Engine(self.svc.tok, self.ANSWER_MARK, delay_s=0.0)
        s, _b = self.chat(headers={"X-Saguaro-Request-Id": "req_42.x-1", "X-Saguaro-Client": "cholla.gw"})
        self.assertEqual(s, 200)
        _s, ans = self.get_requests()
        check_answer(ans)
        self.assertEqual(len(ans["ended"]), 1)
        row = ans["ended"][0]
        self.assertEqual((row["id"], row["client"]), ("req_42.x-1", "cholla.gw"))
        self.assertEqual(row["model"], self.svc.model)
        self.assertEqual(row["rank"], ranks.RANK_DEFAULT)
        self.assertEqual(row["finish"], "stop")
        self.assertTrue(row["started"])
        self.assertGreater(row["output_tokens"], 0)

    def test_a_header_it_cannot_use_is_ignored_and_never_answered_with(self):
        """The contract's rule for both headers: anything else is ignored - not kept, not trusted, not a 400."""
        self.svc.engine = Engine(self.svc.tok, "hello", delay_s=0.0)
        bad = {"X-Saguaro-Request-Id": "has spaces", "X-Saguaro-Client": "x" * (CLIENT_NAME_MAX + 1)}
        s, _b = self.chat(headers=bad)
        self.assertEqual(s, 200)                                  # (the request runs as if neither were there)
        row = self.get_requests()[1]["ended"][-1]
        self.assertNotIn("id", row)
        self.assertNotIn("client", row)
        _s, _b = self.chat(headers={"X-Saguaro-Request-Id": "x" * (REQ_ID_MAX + 1)})   # (too long: ignored)
        self.assertNotIn("id", self.get_requests()[1]["ended"][-1])
        _s, _b = self.chat(headers={"X-Saguaro-Request-Id": "x" * REQ_ID_MAX})          # (at the limit: kept)
        self.assertEqual(self.get_requests()[1]["ended"][-1]["id"], "x" * REQ_ID_MAX)

    def test_the_id_rides_the_requests_log_line(self):
        buf = io.StringIO()
        self.svc.engine = Engine(self.svc.tok, "hello", delay_s=0.0)
        with redirect_stdout(buf):
            self.chat(headers={"X-Saguaro-Request-Id": "logline-1"})
        self.assertIn("id=logline-1", buf.getvalue())
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.chat()
        done = [ln for ln in buf.getvalue().splitlines() if "[saguaro] done:" in ln]
        self.assertTrue(done, "no done: line captured")
        self.assertNotIn(" id=", done[0])                         # (no id named: the line is exactly what it was)

    def test_a_streaming_request_is_one_row_too(self):
        self.svc.engine = Engine(self.svc.tok, "hello", delay_s=0.0)
        self.chat(headers={"X-Saguaro-Request-Id": "stream-1"}, stream=True)
        row = self.get_requests()[1]["ended"][-1]
        check_row(row)
        self.assertEqual((row["id"], row["stream"], row["finish"]), ("stream-1", True, "stop"))

    def test_nothing_that_names_the_request_is_in_the_answer(self):
        """The plan's pin over HTTP: a marker in the prompt and in the answer, and the whole answer searched for them
        (and for this server's temp folder) - none of them is in it; only the contract's keys are."""
        self.svc.engine = Engine(self.svc.tok, self.ANSWER_MARK, delay_s=0.0)
        self.chat(self.PROMPT_MARK, headers={"X-Saguaro-Request-Id": "pin-1", "X-Saguaro-Client": "pin-client"})
        _s, ans = self.get_requests()
        text = json.dumps(ans, ensure_ascii=False)
        for marker in (self.PROMPT_MARK, self.ANSWER_MARK, str(self.d)):
            self.assertNotIn(marker, text, f"{marker!r} is in the answer")
        check_answer(ans)
        self.assertEqual((ans["ended"][-1]["id"], ans["ended"][-1]["client"]), ("pin-1", "pin-client"))


class Reader:
    """The picture encoder's shape the service drives (test_picture_beside_answer's Reader, trimmed to what prepare's
    picture step needs): encode() answers with an embeddings file of 3 image tokens - no picture is ever decoded and
    no card is touched."""

    def __init__(self, d):
        self.dir = Path(d)
        self.rows = self.dir / "img.sve"
        self.rows.write_bytes(b"rows")

    def encode(self, source):
        return self.rows, 3


class Pictures(unittest.TestCase):
    """The row's `images` figure over HTTP - the contract's row carries the pictures the request carried
    (ref/CHOLLA-API.md).  prepare() counts them on the handler thread; the non-streaming dialects collect the answer
    on the side thread _collect_wait spawns, and run()'s row reads the count on whichever thread the answer runs on -
    so the count has to cross that hop the way the embeddings file does (REVIEW-RESULT F1)."""

    PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}

    def setUp(self):
        tok = ByteTokenizer()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.gpus = mock.patch.object(M, "machine_gpus", return_value=[])
        self.gpus.start()
        self.addCleanup(self.gpus.stop)
        self.svc = Service(MockEngine(tok, "</think>\n\nhello"), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"),
                           vision=Reader(self.tmp.name))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.svc._blocked_stop.set()            # (the card watch's thread stops with the server it watches)
        self.svc._blocked_watch.join(timeout=5)
        self.httpd.shutdown()
        self.httpd.server_close()

    def req(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, method=method, headers=h,
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def chat(self, content, stream=False):
        body = {"model": self.svc.model, "messages": [{"role": "user", "content": content}],
                "max_tokens": 64}
        if stream:
            body["stream"] = True
            r = urllib.request.Request(self.base + "/v1/chat/completions", method="POST",
                                       headers={"Content-Type": "application/json"},
                                       data=json.dumps(body).encode())
            with urllib.request.urlopen(r, timeout=30) as resp:
                for _line in resp:
                    pass
            return 200, None
        return self.req("POST", "/v1/chat/completions", body)

    def test_a_non_streaming_request_that_carried_a_picture_shows_the_count(self):
        """The review's F1: the count prepare() made on the handler thread must reach run()'s row on the side thread
        the non-streaming answer is collected on - the row shows the pictures the request carried, not none."""
        s, _b = self.chat([{"type": "text", "text": "what is this?"}, self.PICTURE])
        self.assertEqual(s, 200)
        row = self.req("GET", "/requests")[1]["ended"][-1]
        check_row(row, "ended")
        self.assertEqual(row.get("images"), 1)

    def test_two_pictures_count_as_two(self):
        s, _b = self.chat([self.PICTURE, self.PICTURE])
        self.assertEqual(s, 200)
        row = self.req("GET", "/requests")[1]["ended"][-1]
        self.assertEqual(row.get("images"), 2)

    def test_a_text_only_request_shows_zero_not_nothing(self):
        """The count is known when there are no pictures: 0, as the streaming row has always shown it - "left out"
        is for a figure that is not known, and this one is."""
        s, _b = self.chat("hi")
        self.assertEqual(s, 200)
        row = self.req("GET", "/requests")[1]["ended"][-1]
        self.assertEqual(row.get("images"), 0)

    def test_a_streaming_request_that_carried_a_picture_too(self):
        """The streaming path reads the count on the handler thread already (run()'s prologue runs there); pinned so
        the two paths cannot drift apart."""
        self.chat([{"type": "text", "text": "what is this?"}, self.PICTURE], stream=True)
        row = self.req("GET", "/requests")[1]["ended"][-1]
        check_row(row, "ended")
        self.assertEqual(row.get("images"), 1)


class Polling(Served):
    """The contract's last line: a thousand calls while sixteen chats are live, under 200 ms each, and the streams
    not held up by them."""

    N_CALLS, N_CHATS = 1000, 16

    def poll(self, times, stop):
        """One thread's share of the polls: (the worst single call, how many it did)."""
        worst, n = 0.0, 0
        while not stop.is_set() and n < times:
            t0 = time.perf_counter()
            s, _b = self.req("GET", "/requests")
            worst = max(worst, time.perf_counter() - t0)
            self.assertEqual(s, 200)
            n += 1
        return worst, n

    def _stream_into(self, box, i, word, max_tokens):
        body = {"model": self.svc.model, "stream": True, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": f"chat {i}"}]}
        r = urllib.request.Request(self.base + "/v1/chat/completions", method="POST",
                                   headers={"Content-Type": "application/json"},
                                   data=json.dumps(body).encode())
        text = ""
        with urllib.request.urlopen(r, timeout=120) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                for choice in json.loads(line[6:]).get("choices") or []:
                    text += (choice.get("delta") or {}).get("content") or ""
        box["text"], box["done"] = text, True

    def test_a_thousand_calls_with_sixteen_live_chats(self):
        word = "".join(random.Random(145).choices(string.ascii_letters, k=40))
        self.svc.fifo.capacity = 1                               # (one at a time: the mock engine's own state is shared)
        # (the model's thinking block is closed before the word, so the word is the ANSWER the stream carries: a bare
        #  script would be read as reasoning and the chat would end with no content - the same opening test_capacity's
        #  marker pin uses.  Each chat then writes for ~0.5 s at 100 tok/s.)
        think_close = "<" + "/think>" + chr(10) * 2            # (the block's close, built so no literal end-of-turn tag sits in the source)
        self.svc.engine = Engine(self.svc.tok, think_close + word, tok_s=100)
        boxes = []
        for i in range(self.N_CHATS):
            box: dict = {}
            t = threading.Thread(target=self._stream_into, args=(box, i, word, 64), daemon=True)
            boxes.append((box, t))
            t.start()
        end = time.monotonic() + 30
        while time.monotonic() < end and len(self.req("GET", "/requests")[1]["live"]) < self.N_CHATS:
            time.sleep(0.01)
        live = self.req("GET", "/requests")[1]
        check_answer(live)
        self.assertEqual(len(live["live"]), self.N_CHATS, "the sixteen chats were not all live at once")
        worst, n = self.poll(self.N_CALLS, threading.Event())
        self.assertEqual(n, self.N_CALLS)
        self.assertLess(worst, 0.2, f"a poll took {worst * 1000:.0f} ms with {self.N_CHATS} chats live")
        for _box, t in boxes:
            t.join(120)
        got = [box.get("text", "") for box, _t in boxes]
        self.assertEqual(sum(1 for g in got if g == word), self.N_CHATS, "a chat's answer was not the word it asked for")
        print(f"\n  GET /requests: {self.N_CALLS} calls, worst {worst * 1000:.1f} ms (the contract allows 200), "
              f"{self.N_CHATS} chats live")

    def test_the_polls_do_not_hold_a_stream_up(self):
        """The same stream, timed alone and timed while a thousand calls go past: the polls copy a ring and build a
        few rows under one lock acquisition, so a chat's tokens are not waiting behind them."""
        word = "".join(random.Random(146).choices(string.ascii_letters, k=60))
        self.svc.engine = Engine(self.svc.tok, word, tok_s=60)           # (~1 s of writing)
        alone = self.stream_span(word, 80)
        stop = threading.Event()
        poller = threading.Thread(target=self.poll, args=(self.N_CALLS, stop), daemon=True)
        poller.start()
        busy = self.stream_span(word, 80)
        stop.set()
        poller.join(120)
        self.assertLess(busy, max(alone * 2.0, alone + 1.0),
                        f"the stream took {busy:.2f} s polled and {alone:.2f} s alone")

    def stream_span(self, word, max_tokens):
        """One streaming request, end to end on this thread's clock."""
        body = {"model": self.svc.model, "stream": True, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": "span"}]}
        r = urllib.request.Request(self.base + "/v1/chat/completions", method="POST",
                                   headers={"Content-Type": "application/json"},
                                   data=json.dumps(body).encode())
        t0 = time.perf_counter()
        with urllib.request.urlopen(r, timeout=120) as resp:
            for _raw in resp:
                pass
        return time.perf_counter() - t0


if __name__ == "__main__":
    unittest.main()