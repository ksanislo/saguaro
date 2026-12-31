"""serve/test_start_waits_for_cards.py - PLAN start-waits-for-cards-145 (mangonel 12-30): a START (first start, a
model switch's start, a reload's start) whose plan fits the cards' TOTAL memory but not what is free NOW, while a
foreign process still gives its memory back, WAITS and looks again (every CARD_WAIT_STEP_S, up to CARD_WAIT_S)
saying ONCE who holds how much - instead of planning into a held card and failing for good ("the cards do not hold
the model ... it has 3.11 GiB").  The wait is the ONE card check (card_room_short / ask_plan_cards, what the reload's
_check_card_room asks) with a wait around it; a plan that would not fit EMPTY cards is not waited for (the engine's
own line speaks); when the time runs out the card is still held: CardInUse, the holder named.

The three shapes the plan names, against a scripted card reading (the card cannot be read on a CPU box, and the wait
reads exactly that figure - the telemetry's per-card free memory and the processes holding it):

  * a host that reports little free memory twice, then enough  - the load goes on, the holder named once;
  * a host that never frees                                    - CardInUse with the holder named after CARD_WAIT_S;
  * a host that is too big for the cards                        - no wait at all (the start's own line speaks).

    python -m unittest serve.test_start_waits_for_cards -v
"""
import contextlib
import io
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path[:0] = [str(ROOT)]

from serve import model_host  # noqa: E402
from serve.server import CARD_IN_USE, CardInUse, wait_cards_room, start_plan_query  # noqa: E402
import serve.server as SV  # noqa: E402

CARD_MIB = 24576          # the stand-in's card (24 GiB)
MIB = 1 << 20
MUST_MIB = 8192           # the plan's must-stay need on it (8 GiB)


class ScriptedTelemetry:
    """The start's card wait's stand-in for the telemetry: `free` is the free-MiB figure .sample() returns in order
    (the last one repeats once the list runs out), each over a card of `total_mib` - `holder_pid` holding
    `holder_mib` of it (the foreign process the wait names).  `calls` counts the looks the wait took."""

    def __init__(self, free, total_mib=CARD_MIB, index=0, holder_pid=4242, holder_mib=0):
        self.free = list(free)
        self.total_mib, self.index = total_mib, index
        self.holder_pid, self.holder_mib = holder_pid, holder_mib
        self.calls = 0

    def sample(self):
        i = min(self.calls, len(self.free) - 1)
        free = self.free[i]
        self.calls += 1
        if free is None:
            return {}                          # (the reading cannot say: today's start)
        total = self.total_mib << 20
        used = total - (free << 20)
        procs = {self.holder_pid: self.holder_mib << 20} if self.holder_mib else None
        return {"vram": [{"index": self.index, "pci": None, "name": "fake", "used": used, "total": total,
                          "procs": procs}]}


def plan_cards(must_mib=MUST_MIB, cap_mib=CARD_MIB):
    """The plan's per-card must-stay need as ask_plan_cards answers it: one card, this much must, this much room."""
    return [{"id": 0, "must_mib": must_mib, "cap_mib": cap_mib}]


class StartWaits(unittest.TestCase):
    """wait_cards_room against a scripted plan answer and a scripted card reading.  start_plan_query and
    ask_plan_cards are stood in for (the wait loop is the story); the bounds are shrunk so a test is fast."""

    def wait(self, kind="host", cfg=None, config_path=None, telemetry=None, cards=None, wait_s=5.0, step_s=0.01):
        """wait_cards_room with the plan question and its answer stood in for; returns (result, stdout).
        `result` is None when it went on, the CardInUse when the time ran out (re-raised for the caller to check)."""
        cfg = cfg if cfg is not None else {"engine": "model-host", "exe": "/i/saguaro-model", "pack": "/m/q.gguf"}
        asked = (["/i/saguaro-model", "--plan", "--json"], {"CUDA_VISIBLE_DEVICES": "0"}, None)
        out = io.StringIO()
        with mock.patch.object(SV, "start_plan_query", mock.Mock(return_value=asked)) as sq, \
                mock.patch.object(SV, "ask_plan_cards", mock.Mock(return_value=cards)), \
                mock.patch.object(SV, "CARD_WAIT_S", wait_s), mock.patch.object(SV, "CARD_WAIT_STEP_S", step_s), \
                contextlib.redirect_stdout(out):
            try:
                wait_cards_room(kind, cfg, config_path, telemetry=telemetry)
                err = None
            except CardInUse as e:
                err = e
        return sq, err, out.getvalue()

    # ---- the three shapes the plan names ------------------------------------------------------------------

    def test_a_host_that_reports_little_free_twice_then_enough_goes_on(self):
        """(the mangonel fault, healed: the server before is still giving its memory back - the wait looks, sees the
        card short twice, says once who holds it, and the load goes on when the memory frees.)"""
        tel = ScriptedTelemetry([1024, 1024, CARD_MIB], holder_pid=4242, holder_mib=16384)
        sq, err, out = self.wait(telemetry=tel, cards=plan_cards())
        self.assertIsNone(err, "the load went on once the memory freed")
        self.assertEqual(tel.calls, 3, "it looked three times: short, short, enough")
        self.assertEqual(out.count("held by pid 4242"), 1, "who holds how much is said ONCE")
        self.assertIn("the cards are still being emptied", out)
        self.assertIn("8192 MiB", out, "the plan's must-stay need is in the words")

    def test_a_host_that_never_frees_ends_in_card_in_use_with_the_holder_named(self):
        """(item 2: the time runs out and the card is still held - failed with the holder named, and the load's word
        is the one the next start may retry after START_RETRY_S, never a dead end.)"""
        tel = ScriptedTelemetry([1024], holder_pid=4242, holder_mib=16384)
        sq, err, out = self.wait(telemetry=tel, cards=plan_cards(), wait_s=0.2, step_s=0.05)
        self.assertIsNotNone(err, "the time ran out: CardInUse")
        self.assertIn(CARD_IN_USE, str(err))
        self.assertIn("held by pid 4242", str(err), "the refusal names the holder")
        self.assertIn("16384 MiB", str(err), "... and how much it holds")
        self.assertGreaterEqual(tel.calls, 2, "it looked more than once before giving up")
        self.assertEqual(out.count("held by pid 4242"), 1, "the holder is named once while waiting, then in the refusal")

    def test_a_host_too_big_for_the_cards_is_not_waited_for(self):
        """(item 3: a plan that would not fit EMPTY cards fails at once, as today - the start's own line speaks;
        waiting cannot help, so the wait does not wait.)"""
        tel = ScriptedTelemetry([1024], holder_pid=4242, holder_mib=16384)
        sq, err, out = self.wait(telemetry=tel, cards=plan_cards(must_mib=CARD_MIB + 4096), wait_s=0.2, step_s=0.05)
        self.assertIsNone(err, "no wait: a card that can never hold its must is not waited for")
        self.assertEqual(tel.calls, 1, "one look, and the load goes on to the engine's own refusal")
        self.assertEqual(out, "", "nothing said: the engine's own line will speak")

    # ---- the wait's edges ---------------------------------------------------------------------------------

    def test_no_plan_answer_is_todays_start(self):
        """(an engine whose planner says nothing - no --plan, no per-card must: nothing to measure against, the card
        held or not, today's start.)"""
        tel = ScriptedTelemetry([0], holder_pid=4242, holder_mib=16384)
        sq, err, out = self.wait(telemetry=tel, cards=None)
        self.assertIsNone(err)
        self.assertEqual(tel.calls, 0, "no card reading taken: there was no plan to measure against")
        self.assertEqual(out, "")

    def test_no_card_reading_is_todays_start(self):
        """(the telemetry cannot say - no card readings: nothing to measure against, today's start.)"""
        tel = ScriptedTelemetry([None], holder_pid=4242, holder_mib=16384)
        sq, err, out = self.wait(telemetry=tel, cards=plan_cards())
        self.assertIsNone(err)
        self.assertEqual(tel.calls, 1, "one look, the reading could not say, and the load goes on")
        self.assertEqual(out, "")

    def test_a_card_with_room_is_not_waited_for(self):
        """(the plan fits what is free now: the load goes on at once, nothing said.)"""
        tel = ScriptedTelemetry([CARD_MIB], holder_pid=4242, holder_mib=16384)
        sq, err, out = self.wait(telemetry=tel, cards=plan_cards())
        self.assertIsNone(err)
        self.assertEqual(tel.calls, 1)
        self.assertEqual(out, "")

    def test_the_wait_reads_the_cards_the_environment_names(self):
        """(the plan's device 0 is CUDA_VISIBLE_DEVICES' first, not the driver's 0: a two-card run's wait is read per
        card - the plan's card 0 is the driver's card 2, and the card short there is the one waited for.)"""
        asked = (["/i/saguaro-model", "--plan", "--json"], {"CUDA_VISIBLE_DEVICES": "2,5"}, None)
        cfg = {"engine": "model-host", "exe": "/i/saguaro-model", "pack": "/m/q.gguf"}
        tel = ScriptedTelemetry([1024], index=2, holder_pid=4242, holder_mib=16384)   # card 2 is short
        out = io.StringIO()
        with mock.patch.object(SV, "start_plan_query", mock.Mock(return_value=asked)), \
                mock.patch.object(SV, "ask_plan_cards", mock.Mock(return_value=plan_cards())), \
                mock.patch.object(SV, "CARD_WAIT_S", 0.2), mock.patch.object(SV, "CARD_WAIT_STEP_S", 0.05), \
                contextlib.redirect_stdout(out):
            with self.assertRaises(CardInUse) as ctx:
                wait_cards_room("host", cfg, None, telemetry=tel)
        self.assertIn("card 2 has", str(ctx.exception), "the held card is the one the environment names (2, not 0)")

    # ---- the question each start asks ---------------------------------------------------------------------

    def test_the_model_host_is_asked_with_its_own_command_line(self):
        """(host_args is the whole question - the model host has no --settings-file - as ModelHostEngine's
        plan_question and as the card check ask it.)"""
        cfg = {"engine": "model-host", "exe": "/i/saguaro-model", "pack": "/m/q.gguf", "family": "qfn",
               "gpu": [0], "max_context": 65536}
        with mock.patch.object(SV, "child_env", mock.Mock(return_value={"CUDA_VISIBLE_DEVICES": "0"})):
            cmd, env, cwd = start_plan_query("host", cfg, None)
        self.assertEqual(cmd, model_host.host_args(cfg) + ["--plan", "--json"])
        self.assertEqual(env, {"CUDA_VISIBLE_DEVICES": "0"})
        self.assertIsNone(cwd)

    def test_the_qfn_engine_is_asked_with_the_run_config(self):
        """(the QFN engine reads the run config's settings block: --plan --settings-file <config> --json, in the
        driver's own environment.)"""
        from serve import qfn_engine as QE
        cfg = {"exe": "/run/build/saguaro-qfn", "gpu": [0], "cwd": "/run"}
        with mock.patch.object(QE, "child_env", mock.Mock(return_value={"CUDA_VISIBLE_DEVICES": "0"})):
            cmd, env, cwd = start_plan_query("batch", cfg, "/run/saguaro-qfn.json")
        self.assertEqual(cmd, ["/run/build/saguaro-qfn", "--plan", "--settings-file",
                               "/run/saguaro-qfn.json", "--json"])
        self.assertEqual(env, {"CUDA_VISIBLE_DEVICES": "0"})
        self.assertEqual(cwd, "/run")

    def test_a_line_engine_is_asked_only_with_a_config_its_args_name(self):
        """(a line engine plans with the config its args carry; one whose args name none has no plan to ask - exit 2
        on the real engine - and so today's start.)"""
        cfg = {"exe": "/i/engine", "args": ["--model", "/m/q.gguf", "--settings-file", "/run/cfg.json"]}
        with mock.patch.object(SV, "child_env", mock.Mock(return_value={})):
            cmd, env, cwd = start_plan_query("line", cfg, None)
        self.assertEqual(cmd, ["/i/engine", "--plan", "--settings-file", "/run/cfg.json", "--json"])
        cfg_no = {"exe": "/i/engine", "args": ["--model", "/m/q.gguf"]}
        self.assertIsNone(start_plan_query("line", cfg_no, None), "no --settings-file in the args: no plan to ask")

    def test_a_mock_asks_nothing(self):
        self.assertIsNone(start_plan_query("mock", {"exe": "/i/engine"}, None))
        self.assertIsNone(start_plan_query("host", {}, None))

    # ---- the reload path's wait is bounded too (item 2 on a request's load) ------------------------------

    def test_the_requests_wait_is_bounded_and_the_failure_is_remembered_f2(self):
        """(item 2 on the reload path: a request that waits for a held card does not wait for ever.  After
        CARD_WAIT_S - the server's own bound, the client having set no earlier deadline - it ends as the clean 503
        "trying again in about START_RETRY_S s", and the failure is remembered (F2, as a dead engine's) with the
        holder named: the next request tries again once that has passed, so a card held for good is a retry, never a
        dead end.  ensure_engine stands in for the start (it finds the card held every time)."""
        svc = SV.Service.__new__(SV.Service)              # (the bound's logic alone: no engine, no telemetry needed)
        svc.stopping = False
        svc._start_failure = None
        held = CardInUse(f"card 0 has 1024 MiB free and the load needs 8192 MiB of it, held by pid 4242 (16384 MiB): "
                         f"{CARD_IN_USE}")
        calls = []

        def ensure():
            calls.append(1)
            raise held

        svc.ensure_engine = ensure
        stat = mock.Mock()
        with mock.patch.object(SV, "CARD_WAIT_S", 0.15), mock.patch.object(SV, "queue_ping_seconds", lambda: 0.05):
            with self.assertRaises(SV.EngineDied) as ctx:
                for _ in svc._ensure_engine(None, stat):
                    pass
        self.assertIn("held by pid 4242", str(ctx.exception), "the 503 names the holder")
        self.assertIn("trying again in about", str(ctx.exception), "... and that a request tries again (F2)")
        self.assertIsNotNone(svc._start_failure, "the failure is remembered (F2)")
        self.assertIn("held by pid 4242", svc._start_failure[1], "... with the holder named")
        self.assertGreater(len(calls), 1, "it waited and looked more than once before the bound")

    def test_the_wait_lifts_when_CARD_WAIT_S_is_zero(self):
        """(CARD_WAIT_S = 0 lifts the bound: the wait ends only on the client's own deadline or cancel, as before
        this card - the heartbeat keeps coming, no EngineDied of its own.)"""
        svc = SV.Service.__new__(SV.Service)
        svc.stopping = False
        svc._start_failure = None
        held = CardInUse(f"card 0 has 1024 MiB free: {CARD_IN_USE}")

        def ensure():
            raise held

        svc.ensure_engine = ensure
        cancel = threading.Event()
        stat = mock.Mock()
        got = []

        def run():
            with mock.patch.object(SV, "CARD_WAIT_S", 0), mock.patch.object(SV, "queue_ping_seconds", lambda: 0.02):
                try:
                    for item in svc._ensure_engine(cancel, stat):
                        got.append(item)
                        if len(got) >= 3:                 # (enough heartbeats: the bound would have fired long before)
                            cancel.set()
                except SV.EngineDied:
                    got.append("died")

        th = threading.Thread(target=run, daemon=True)
        th.start()
        th.join(5)
        self.assertFalse(th.is_alive())
        self.assertNotIn("died", got, "no EngineDied of its own: the bound is lifted")
        self.assertTrue(any(k == "wait" for k, _ in got), "the heartbeat keeps coming")
        self.assertIsNone(svc._start_failure, "nothing remembered: the wait ended on the cancel, not a failure")


if __name__ == "__main__":
    unittest.main()