#!/usr/bin/env python3
"""tools/card_tests/test_park_beside.py - park_beside's parsing on fake inputs, no card and no GPU (T4).

The card run (tools/card_tests/park_beside.sh) needs a loaded ds4/mm3 model; its parsing half does not.  This
feeds park_beside_stream.py fake SSE lines, fake token timings, fake engine logs and two fake arms, and pins
what the manager will read off the card:

  parse_sse  - what counts as a token of the streamed answer (delta.content only), comments, [DONE], garbage;
  stats      - the gap split at the park window (a gap belongs to the window its ARRIVAL lands in), max/p99;
  scan_logs  - the S8 lines (a park still landing, conversations set aside with their card reads queued, the
               park NOTE, took back ... new tokens to read) and the S7 lines (the pool NOTE, saved / read back
               a conversation of N tokens), the slice start line honoured, reused tokens counted;
  verdict    - PASS only with the on arm well below the off arm AND A restored; FAIL without a restore;
  collect    - end to end against a fake SSE server: token times recorded, C fired at the trigger-th token.

Run: /opt/llm/saguaro/.venv/bin/python tools/card_tests/test_park_beside.py
"""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import park_beside_stream as PB  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch" / "test_park_beside"


def fake_timings(step=0.05, n=200, stall_at=50, stall=2.0, c=True):
    """200 tokens a steady step apart, one stall between token stall_at-1 and stall_at; the park window
    (c_sent) opens exactly when the stalled token arrives (c="stall") or one step earlier (c="before")."""
    t0 = 1000.0
    times = [t0 + i * step for i in range(stall_at)]
    prev = times[-1] + stall
    times.append(prev)
    times += [prev + i * step for i in range(1, n - stall_at)]
    sent = {"stall": times[stall_at] + 1e-6, "before": times[stall_at] - step / 2, None: None}[c]
    return {"token_times": times, "c_sent": sent, "b_start": t0, "b_end": times[-1]}


class ParseSSE(unittest.TestCase):
    def test_answer_text_is_the_token(self):
        self.assertEqual(PB.parse_sse('data: {"choices":[{"delta":{"content":"hel"}}]}'), "hel")

    def test_role_usage_and_garbage_carry_no_token(self):
        self.assertEqual(PB.parse_sse('data: {"choices":[{"delta":{"role":"assistant"}}]}'), "")
        self.assertEqual(PB.parse_sse('data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}'), "")
        self.assertEqual(PB.parse_sse('data: {"choices":[],"usage":{"total_tokens":7}}'), "")
        self.assertIsNone(PB.parse_sse(": keep-alive"))
        self.assertIsNone(PB.parse_sse(""))
        self.assertIsNone(PB.parse_sse("data: {not json"))

    def test_done(self):
        self.assertEqual(PB.parse_sse("data: [DONE]"), "done")


class Stats(unittest.TestCase):
    def test_window_opens_after_the_stall_landed(self):
        s = PB.stats(fake_timings(c="stall"))            # c_sent just after the stalled gap's arrival
        self.assertEqual(s["n_tokens"], 200)
        self.assertEqual(s["before"]["n"], 50)
        self.assertAlmostEqual(s["before"]["max"], 2.0)   # the stall arrived before c_sent: it is a "before" gap
        self.assertEqual(s["during"]["n"], 149)
        self.assertAlmostEqual(s["during"]["max"], 0.05)

    def test_window_opens_before_the_stall(self):
        s = PB.stats(fake_timings(c="before"))           # c_sent a half step before the stalled token arrives
        self.assertEqual(s["before"]["n"], 49)
        self.assertAlmostEqual(s["before"]["max"], 0.05)
        self.assertEqual(s["during"]["n"], 150)
        self.assertAlmostEqual(s["during"]["max"], 2.0)   # the gap belongs to the window its arrival lands in
        self.assertAlmostEqual(s["during"]["p99"], 0.05)  # p99 of 150 gaps: the stall is the 1-in-150 outlier

    def test_no_c_sent_means_no_window(self):
        s = PB.stats(fake_timings(c=None))
        self.assertEqual(s["during"]["n"], 0)
        self.assertEqual(s["before"]["n"], 199)
        self.assertIsNone(s["during"]["max"])

    def test_empty_and_single(self):
        for timings in ({}, {"token_times": [5.0]}):
            s = PB.stats(timings)
            self.assertEqual(s["all"]["n"], 0)
            self.assertIsNone(s["all"]["max"])
            self.assertIsNone(s["all"]["p99"])

    def test_p99_is_nearest_rank(self):
        self.assertAlmostEqual(PB.p99([0.05] * 99 + [9.0]), 0.05)    # one stall in 100: rank 99 is no stall
        self.assertAlmostEqual(PB.p99([0.05] * 98 + [9.0] * 2), 9.0)  # two: the 99th of 100 is one
        self.assertAlmostEqual(PB.p99([float(i) for i in range(200)]), 197.0)
        self.assertIsNone(PB.p99([]))

    def test_stats_lines_are_key_value(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        out = SCRATCH / "arm.stats"
        st = PB.stats(fake_timings(c="before"))
        rc = PB.main(["stats", "--timings", str(_write_timings("t1.json")), "--out", str(out)])
        self.assertEqual(rc, 0)
        kv = PB.read_kv(str(out))
        self.assertEqual(kv["n_tokens"], "200")
        self.assertAlmostEqual(float(kv["max_gap"]), 2.0, places=3)
        self.assertAlmostEqual(float(kv["during_max_gap"]), 2.0, places=3)
        self.assertEqual(kv["during_n"], "150")


def _write_timings(name: str, timings=None) -> Path:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    p = SCRATCH / name
    p.write_text(json.dumps(timings if timings is not None else fake_timings(c="before")), encoding="utf-8")
    return p


DS4_LOG = """saguaro ds4 serve: GEN 16 [ids]
[saguaro] NOTE saved a 16000-token conversation (2.31 GB in RAM in 0.4 s); 1 in RAM, 0 in sessions-A
saguaro ds4 serve: prompt read: 200 tokens in 1.2 s; slots: 1
saguaro ds4 serve: waited 812 ms for a park still landing
[saguaro] NOTE took back a 16012-token conversation from RAM (0.9 s); 14 new tokens to read
saguaro ds4 serve: parks: 2 conversations set aside with their card reads queued
noise line
"""

MM3_LOG = """saguaro mm3: loaded in 41.0 s
[saguaro] NOTE sessions: conversations are set aside off the serve thread, into 1.0 GB of pooled RAM
[saguaro] NOTE sessions: saved a conversation of 16000 tokens (2.40 GB) in 0.0 s
[saguaro] NOTE sessions: read back a saved conversation of 15991 tokens in 1.2 s
mm3: some other word
"""


class Evidence(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.ds4 = SCRATCH / "ds4.log"
        self.ds4.write_text(DS4_LOG, encoding="utf-8")
        self.mm3 = SCRATCH / "mm3.log"
        self.mm3.write_text(MM3_LOG, encoding="utf-8")

    def test_ds4_lines(self):
        scan = PB.scan_logs([str(self.ds4)], "ds4")
        self.assertTrue(scan["hits"]["offthread"])
        self.assertTrue(any("park still landing" in l for l in scan["hits"]["offthread"]))
        self.assertTrue(any("card reads queued" in l for l in scan["hits"]["offthread"]))
        self.assertEqual(len(scan["hits"]["park_note"]), 1)
        self.assertEqual(len(scan["hits"]["restore"]), 1)
        self.assertEqual(scan["restore_reused_max"], 16012 - 14)
        self.assertEqual(PB.evidence_lines("ds4", scan),
                         ["offthread=1", "park_note=1", "restore=1", "restore_reused=15998"])

    def test_mm3_lines(self):
        scan = PB.scan_logs([str(self.mm3)], "mm3")
        self.assertTrue(any("off the serve thread" in l for l in scan["hits"]["offthread"]))
        self.assertEqual(scan["restore_reused_max"], 15991)
        self.assertEqual(PB.evidence_lines("mm3", scan),
                         ["offthread=1", "park_note=1", "restore=1", "restore_reused=15991"])

    def test_from_line_slices_the_log(self):
        scan = PB.scan_logs([str(self.mm3)], "mm3", [4])      # only the read-back line and the noise remain
        self.assertEqual(scan["hits"]["offthread"], [])
        self.assertEqual(scan["hits"]["park_note"], [])
        self.assertEqual(len(scan["hits"]["restore"]), 1)

    def test_nothing_there_is_reported_as_nothing(self):
        empty = SCRATCH / "empty.log"
        empty.write_text("saguaro ds4 serve: GEN 16 [ids]\n", encoding="utf-8")
        scan = PB.scan_logs([str(empty)], "ds4")
        self.assertEqual(PB.evidence_lines("ds4", scan),
                         ["offthread=0", "park_note=0", "restore=0", "restore_reused=0"])

    def test_missing_log_and_dedup(self):
        both = SCRATCH / "both.log"                          # the same NOTE reaching both files
        both.write_text(DS4_LOG + DS4_LOG, encoding="utf-8")
        scan = PB.scan_logs([str(both), str(SCRATCH / "nope.log")], "ds4")
        self.assertEqual(len(scan["hits"]["park_note"]), 1)  # a line printed twice is still one line
        self.assertEqual(len(scan["hits"]["restore"]), 1)

    def test_a_restore_without_reuse_is_no_restore(self):
        log = SCRATCH / "noreuse.log"
        log.write_text("[saguaro] NOTE read back a saved conversation of 0 tokens in 0.1 s\n", encoding="utf-8")
        scan = PB.scan_logs([str(log)], "mm3")
        self.assertTrue(scan["hits"]["restore"])             # the line is there...
        self.assertEqual(PB.evidence_lines("mm3", scan)[2], "restore=0")   # ...but it reused nothing


class Verdict(unittest.TestCase):
    ON = {"n_tokens": "200", "max_gap": "0.080", "p99_gap": "0.060", "during_max_gap": "0.080", "during_n": "150"}
    OFF = {"n_tokens": "200", "max_gap": "2.400", "p99_gap": "1.100", "during_max_gap": "2.400", "during_n": "150"}

    def test_pass_needs_both_halves(self):
        kind, lines = PB.verdict(self.ON, self.OFF, 1, 0.6)
        self.assertEqual(kind, "PASS")
        self.assertTrue(any("2.400" in l and "0.080" in l for l in lines))   # both arms' numbers printed

    def test_not_much_better_is_a_check(self):
        self.assertEqual(PB.verdict({**self.ON, "max_gap": "1.800"}, self.OFF, 1, 0.6)[0], "CHECK")

    def test_no_restore_fails(self):
        self.assertEqual(PB.verdict(self.ON, self.OFF, 0, 0.6)[0], "FAIL")

    def test_a_dead_arm_checks(self):
        self.assertEqual(PB.verdict({"max_gap": ""}, self.OFF, 1, 0.6)[0], "CHECK")
        self.assertEqual(PB.verdict({}, {}, 1, 0.6)[0], "CHECK")

    def test_gap_ratio_moves_the_line(self):
        self.assertEqual(PB.verdict({**self.ON, "max_gap": "1.800"}, self.OFF, 1, 0.9)[0], "PASS")


class StreamAgainstAFakeServer(unittest.TestCase):
    """collect() end to end: a fake /v1/chat/completions streaming N tokens and answering C after a pause."""

    N = 12

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for i in range(StreamAgainstAFakeServer.N):
                    chunk = {"choices": [{"index": 0, "delta": {"content": f"w{i} "}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.02)
                    if i == 2:
                        self.wfile.write(b": keep-alive\n\n")   # a comment mid-stream: not a token
                        self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                time.sleep(0.05)
                StreamAgainstAFakeServer.owner.c_seen = StreamAgainstAFakeServer.owner.now()
                out = json.dumps({"choices": [{"message": {"content": "here"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        def log_message(self, *a):
            pass

    def setUp(self):
        type(self).owner = self
        self.c_seen = None
        self.now = time.monotonic
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), StreamAgainstAFakeServer.H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.port = self.srv.server_address[1]

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def _b(self):
        return {"model": "m", "messages": [{"role": "user", "content": "go"}], "max_tokens": 600,
                "temperature": 0}

    def test_collect_records_times_and_fires_c_at_the_trigger(self):
        t = PB.collect(self.port, self._b(), {"model": "m", "messages": [], "max_tokens": 1}, 3, 60)
        self.assertEqual(len(t["token_times"]), self.N)      # every content chunk counted, comments not
        self.assertEqual(t["content_chars"], sum(len(f"w{i} ") for i in range(self.N)))
        self.assertTrue(t["c_fired"] and t["c_ok"])
        self.assertGreaterEqual(t["c_sent"], t["token_times"][2])   # fired only once token 3 had landed
        self.assertGreater(t["c_done"], t["c_sent"])
        self.assertLess(t["c_done"], t["b_end"])             # C was answered while B was still streaming
        s = PB.stats(t)
        self.assertEqual(s["during"]["n"] + s["before"]["n"], self.N - 1)

    def test_no_third_conversation_needs_no_third_body(self):
        t = PB.collect(self.port, self._b(), None, 3, 60)
        self.assertEqual(len(t["token_times"]), self.N)
        self.assertFalse(t["c_fired"])
        self.assertIsNone(t["c_sent"])

    def test_main_stream_writes_the_timings_file(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        body = SCRATCH / "b.json"
        body.write_text(json.dumps(self._b()), encoding="utf-8")
        out = SCRATCH / "cli-timings.json"
        rc = PB.main(["stream", "--body-b", str(body), "--out", str(out), "--port", str(self.port),
                      "--trigger", "500", "--max-tokens", "42"])
        self.assertEqual(rc, 0)                              # tokens arrived: 0 is the only failing answer
        t = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(len(t["token_times"]), self.N)
        self.assertFalse(t["c_fired"])                       # trigger 500 never came


class CLISmoke(unittest.TestCase):
    def test_evidence_and_verdict_modes_end_to_end(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        log = SCRATCH / "cli.log"
        log.write_text(MM3_LOG, encoding="utf-8")
        evid = SCRATCH / "arm.evid"
        self.assertEqual(PB.main(["evidence", "--engine", "mm3", "--logs", str(log), "--out", str(evid)]), 0)
        kv = PB.read_kv(str(evid))
        self.assertEqual((kv["offthread"], kv["restore"]), ("1", "1"))
        on, off = SCRATCH / "on.stats", SCRATCH / "off.stats"
        _write_timings("cli-on.json", fake_timings(step=0.05, stall=0.06, c="before"))
        _write_timings("cli-off.json", fake_timings(step=0.05, stall=2.5, c="before"))
        PB.main(["stats", "--timings", str(SCRATCH / "cli-on.json"), "--out", str(on)])
        PB.main(["stats", "--timings", str(SCRATCH / "cli-off.json"), "--out", str(off)])
        self.assertEqual(PB.main(["verdict", "--on", str(on), "--off", str(off), "--restored", "1"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
