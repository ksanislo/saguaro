"""serve/test_capacity.py - GET /capacity and the installed list (PLAN-serve-capacity-145; the contract is
ref/CHOLLA-API.md): the five states and their mapping, the context figures out of the Monitor's own function
(one source for panel, metrics and this answer), the owner's "advise" block, no chat text, no engine round
trip, no file reads per call, HEAD as well as GET, and the loading page's honest answers while the engine is
not there yet.  Fake engines only: no GPU, no pack, no network.

    python -m unittest serve.test_capacity -v
"""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import capacity, gpu_map  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, Conversation, LoadState, MockEngine, RequestStat, Service,  # noqa: E402
                          serve, serve_loading)

ROOT = Path(__file__).resolve().parents[1]
KBT = 12672          # a position's K/V bytes, QFN Q8's own figure (the Context panel tests' figure)
CTX = 1048576        # 1M positions a slot


def vram_line(dev=0, kv_room=9_000_000_000_000, kv_ram_room=0, parked=0, kv=8_000_000_000, kv_ram=0,
              parked_tok=None, parked_n=None):
    """A `VRAM dev=...` line as the engines re-print them with the K/V budget fields (the Context panel's)."""
    extra = "".join(f" {k}={v}" for k, v in (("parked_tok", parked_tok), ("parked_n", parked_n)) if v is not None)
    return (f"VRAM dev={dev} pci=0000:0{dev + 1}:00.0 total=25296896000 free=751828992 weights=6678575104 "
            f"kv={kv} kv_ram={kv_ram} act=107374182 drafter=0 window=0 pool=15536793108 tail=0 borrow=0 vision=0 "
            f"slots=1231 ctx={CTX} layers=0-45 kv_room={kv_room} kv_ram_room={kv_ram_room} parked={parked}{extra}")


class FakeEngine(MockEngine):
    """The mock engine with the lifecycle and the figures /capacity reads: alive / restart / exit_code, the chat
    slots (multi), the VRAM lines (vram=[] : an engine without memory figures) and the K/V bytes per position."""

    def __init__(self, tok, script="ok", max_context=CTX, multi=2, vram=None, code=137, delay_s=0.0):
        super().__init__(tok, script, max_context=max_context, delay_s=delay_s)
        self.running, self.restarts, self.code = True, 0, code
        self.multi = multi
        self.vram = [gpu_map.parse(vram_line())] if vram is None else list(vram)
        self.info = {**self.info, "kv_bytes_token": KBT, "kv_resident": 0}
        self.holds = set()                                   # (the conversations the engine still holds: QFN's figure)

    def alive(self):
        return self.running

    def holds_conversation(self, cid):
        return cid in self.holds

    def close(self):
        self.running = False

    def restart(self):
        self.restarts += 1
        self.running = True

    def exit_code(self):
        return self.code if not self.running else None


def make_service(engine, model_name="Test-Model-30B-A3B", **kw):
    tok = getattr(engine, "tok", None) or ByteTokenizer()
    svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name=model_name, **kw)
    svc.static_facts = {"slots": max(1, int(getattr(engine, "multi", 0) or 1)), "per_chat": engine.max_context,
                        "images": False}
    return svc


# ------------------------------------------------------------------ the contract's own shape (the small schema
# the plan asks for: the real answers' field names and types against ref/CHOLLA-API.md's /capacity and
# ?installed=1 entries - new fields may come at any time, so a field the contract does not know fails here)

CAPACITY_SCHEMA = {"format": int, "version": str, "started_at": int, "state": str, "model": str, "quant": str,
                   "target": str, "images": bool, "load": dict, "error": dict, "blocked": dict, "slots": dict,
                   "context": dict, "queued": int, "paused": int, "idle_s": int, "unloads_in_s": (int, type(None)),
                   "read_tps": (int, float), "write_tps": (int, float), "bytes_per_token": (int, float),
                   "restore_s_per_100k": dict, "abilities": dict, "priority_range": list, "chats_rev": int,
                   "hardware": dict}
SLOTS_SCHEMA = {"total": int, "busy": int, "advised": int}
CONTEXT_SCHEMA = {"per_chat": int, "advised": int, "total": int, "active": int, "kept": int}
ERROR_SCHEMA = {"code": str, "message": str, "at": (int, float)}
LOAD_SCHEMA = {"since": (int, float), "eta_s": (int, float), "share": (int, float)}
BLOCKED_SCHEMA = {"reason": str, "since": (int, float)}
ABILITIES_SCHEMA = {"images": bool, "video": bool, "tools": bool, "thinking": str, "thinking_levels": list}
ENTRY_SCHEMA = {"id": str, "object": str, "loaded": bool, "aliases": list, "context_length": int,
                "context_advised": int, "slots": int, "images": bool, "quant": str, "abilities": dict,
                "load_s": (int, float), "read_tps": (int, float), "write_tps": (int, float),
                "bytes_per_token": (int, float), "error": dict, "size_bytes": int, "params": str,
                "params_active": str, "family": str}
HARDWARE_SCHEMA = {"cards": list, "ram_total": int, "ram_available": int}
CARD_SCHEMA = {"name": str, "vram_total": int, "vram_used": int, "vram_other": int}


def check_shape(answer, schema, where):
    """Every field of the answer is one the contract knows, with the contract's type (a bool is not a number
    here - the contract's ints are counts, and True is no count)."""
    for k, v in answer.items():
        self_type = schema.get(k)
        assert self_type is not None, f"{where}: field {k!r} is not in the contract"
        if isinstance(v, bool):
            assert self_type is bool, f"{where}.{k}: {v!r} is a bool, the contract says {self_type}"
        else:
            assert isinstance(v, self_type), f"{where}.{k}: {v!r} is not {self_type}"
    return answer


def check_capacity(answer):
    check_shape(answer, CAPACITY_SCHEMA, "/capacity")
    assert answer["state"] in ("ready", "loading", "switching", "unloaded", "failed"), answer["state"]
    for key, sub in (("slots", SLOTS_SCHEMA), ("context", CONTEXT_SCHEMA), ("error", ERROR_SCHEMA),
                     ("load", LOAD_SCHEMA), ("blocked", BLOCKED_SCHEMA), ("abilities", ABILITIES_SCHEMA),
                     ("hardware", HARDWARE_SCHEMA)):
        if key in answer:
            check_shape(answer[key], sub, f"/capacity.{key}")
    return answer


def check_entry(entry):
    check_shape(entry, ENTRY_SCHEMA, "/v1/models?installed=1 entry")
    return entry


# ------------------------------------------------------------------ the pure helpers

class Helpers(unittest.TestCase):

    def test_median_of_nothing_is_nothing(self):
        self.assertIsNone(capacity.median([]))
        self.assertEqual(capacity.median([3, 1, 2]), 2)
        self.assertEqual(capacity.median([True, 2]), 2)          # (a bool is not a measurement)

    def test_valid_int(self):
        self.assertEqual(capacity.valid_int(4), 4)
        self.assertIsNone(capacity.valid_int(True))
        self.assertIsNone(capacity.valid_int("4"))
        self.assertIsNone(capacity.valid_int(0))

    def test_wire_prompt_bytes_counts_the_text_and_drops_the_pictures(self):
        msgs = [{"role": "user", "content": "hi"},
                {"role": "user", "content": [{"type": "text", "text": "look"},
                                             {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]
        n = capacity.wire_prompt_bytes(msgs, None)
        self.assertGreater(n, 0)
        self.assertLess(n, len(json.dumps(msgs)))                # (the picture's base64 is out)
        self.assertIsNone(capacity.wire_prompt_bytes([], None))

    def test_params_of_reads_the_name_only(self):
        self.assertEqual(capacity.params_of("Qwen4-35B-A3B-UD-Q4_K_XL"), ("35B", "3B"))
        self.assertEqual(capacity.params_of("GLM-5.3-Flash"), (None, None))

    def test_advise_facts_never_above_the_real_values(self):
        # (no advice: the share of the real total)
        self.assertEqual(capacity.advise_facts(16, CTX, 16 * CTX, None), {"slots": 16, "context": CTX})
        # (the owner lower: both figures are his)
        self.assertEqual(capacity.advise_facts(16, CTX, 16 * CTX, {"slots": 4, "context": 1000}),
                         {"slots": 4, "context": 1000})
        # (the owner higher: the real values)
        self.assertEqual(capacity.advise_facts(16, CTX, 16 * CTX, {"slots": 99, "context": 10 ** 9}),
                         {"slots": 16, "context": CTX})
        # (bad types: left out, the real values stand)
        self.assertEqual(capacity.advise_facts(16, CTX, 16 * CTX, {"slots": "x", "context": True}),
                         {"slots": 16, "context": CTX})
        # (nothing loaded: only the config's own advice, clamped to per_chat)
        self.assertEqual(capacity.advise_facts(None, CTX, None, {"context": 10 ** 9}), {"context": CTX})
        # (the host cannot back the set context: advised lowers to what it can back)
        self.assertEqual(capacity.advise_facts(16, CTX, 16 * CTX, None, backed=0.5),
                         {"slots": 16, "context": CTX // 2})

    def test_abilities_of_reads_the_template(self):
        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        a = capacity.abilities_of(tpl, images=True, video=False)
        self.assertIs(a["images"], True)
        self.assertIs(a["video"], False)
        self.assertIs(a["tools"], True)
        self.assertIn(a["thinking"], ("always", "switchable", "none"))
        self.assertEqual(capacity.static_abilities(None), {})    # (a config that says nothing: nothing)
        self.assertEqual(capacity.static_abilities(True), {"images": True})


# ------------------------------------------------------------------ the answer itself (no server needed)

class CapacityAnswer(unittest.TestCase):

    def setUp(self):
        self.tok = ByteTokenizer()

    def svc(self, **kw):
        return make_service(FakeEngine(self.tok, **kw))

    def test_the_ready_answer(self):
        out = check_capacity(self.svc(multi=4).capacity())
        self.assertEqual(out["format"], 1)
        self.assertEqual(out["state"], "ready")
        self.assertEqual(out["model"], "Test-Model-30B-A3B")
        self.assertEqual(out["slots"], {"total": 4, "busy": 0, "advised": 4})
        self.assertEqual(out["context"]["per_chat"], CTX)
        self.assertEqual(out["context"]["total"], 4 * CTX)       # (positional: 4 slots x 1M)
        self.assertEqual((out["context"]["active"], out["context"]["kept"]), (0, 0))
        self.assertEqual((out["queued"], out["paused"], out["idle_s"]), (0, 0, out["idle_s"]))
        self.assertEqual(out["priority_range"], [0, 9])
        self.assertNotIn("target", out)
        self.assertNotIn("error", out)

    def test_busy_and_queued_and_paused(self):
        svc = self.svc()
        stat = RequestStat()
        stat.started = time.time()
        stat.prompt_tokens, stat.generated = 100, 5
        stat.paused_for_priority = True
        with svc.status_lock:
            svc.current_requests, svc.running, svc.active = {stat}, {stat}, 1
            svc.status["busy"] = True
            stat2 = RequestStat()
            svc.waiting.add(stat2)
            svc.status["queued"] = 2                             # (the one waiting + the one paused)
        out = check_capacity(svc.capacity())
        self.assertEqual(out["slots"]["busy"], 1)
        self.assertEqual(out["queued"], 1)                       # (waiting, nothing read yet)
        self.assertEqual(out["paused"], 1)                       # (started, waiting to go on)
        self.assertEqual(out["idle_s"], 0)                       # (a request runs or waits)

    def test_active_and_kept_apart(self):
        """One chat answering, one idle held: active is the answering one's, kept the idle's; then both idle."""
        eng = FakeEngine(self.tok, multi=2, vram=[gpu_map.parse(vram_line(parked=10 * KBT, parked_tok=900))])
        eng.holds = {1, 2}                                   # (the engine holds both rows' K/V)
        svc = make_service(eng)
        live = Conversation(1, "openai", "MARKER-asking")
        live.stat = RequestStat()
        live.stat.started, live.stat.prompt_tokens, live.stat.generated = time.time(), 1000, 500
        live.ctx = 1500
        idle = Conversation(2, "openai", "MARKER-idle")
        idle.ctx = 700
        with svc.status_lock:
            svc.convs[live.key], svc.convs[idle.key] = live, idle
        out = check_capacity(svc.capacity())
        self.assertEqual(out["context"]["active"], 1500)
        self.assertEqual(out["context"]["kept"], 700 + 900)      # (the held idle row + the engine's parked)
        live.stat = None                                          # (its turn ended; the engine still holds it)
        out = check_capacity(svc.capacity())
        self.assertEqual(out["context"]["active"], 0)
        self.assertEqual(out["context"]["kept"], 1500 + 700 + 900)

    def test_an_engine_without_memory_figures_says_nothing_it_cannot_know(self):
        out = check_capacity(self.svc(vram=[]).capacity())
        self.assertEqual(out["state"], "ready")
        self.assertEqual(out["context"]["per_chat"], CTX)
        for k in ("total", "active", "kept"):
            self.assertNotIn(k, out["context"])

    def test_the_states_and_their_mapping(self):
        svc = self.svc()
        self.assertEqual(svc.capacity_state()[0], "ready")
        svc.reload = {"state": "running", "from": CTX, "to": CTX // 2, "started": time.time()}
        out = check_capacity(svc.capacity())
        self.assertEqual((out["state"], out["target"]), ("loading", "Test-Model-30B-A3B"))
        svc.reload = None
        svc.model_restart = {"to": "other.json", "model": "Other-Model-8B", "why": "switch", "started": time.time()}
        out = check_capacity(svc.capacity())
        self.assertEqual((out["state"], out["target"]), ("switching", "Other-Model-8B"))
        svc.model_restart = None
        svc.updater = SimpleNamespace(busy=lambda: True)          # (/health's "updating" is loading too)
        self.assertEqual(svc.capacity_state()[0], "loading")
        svc.updater = SimpleNamespace(busy=lambda: False)
        svc.engine.running = False                            # (the idle unload ends the engine, then says so)
        svc.unloaded = True
        out = check_capacity(svc.capacity())
        self.assertEqual(out["state"], "unloaded")
        self.assertNotIn("model", out)                            # (nothing is loaded: no model, no quant)
        self.assertNotIn("quant", out)
        svc.unloaded = False                                      # (and the engine dead without one is failed)
        out = check_capacity(svc.capacity())
        self.assertEqual(out["state"], "failed")
        self.assertNotIn("model", out)
        self.assertEqual(out["error"]["code"], "engine_crashed")
        self.assertIn("exit code 137", out["error"]["message"])
        self.assertIsInstance(out["error"]["at"], float)

    def test_unloaded_keeps_the_static_facts(self):
        svc = self.svc(multi=2)
        svc.engine.running = False                      # (the idle unload ends the engine, then says so)
        svc.unloaded = True
        out = check_capacity(svc.capacity())
        self.assertEqual(out["state"], "unloaded")
        self.assertEqual(out["slots"]["total"], 2)                # (the config's own, also there with nothing loaded)
        self.assertEqual(out["context"]["per_chat"], CTX)

    def test_idle_s_counts_from_the_last_request_end_and_polls_never_reset_it(self):
        svc = self.svc()
        svc.last_request_end = time.time() - 12
        first = svc.capacity()["idle_s"]
        self.assertGreaterEqual(first, 12)
        for _ in range(5):                                        # (polling /capacity, /health, /status, ... never
            time.sleep(0.01)                                      #  resets it: the poll is not a request)
            svc.capacity()
        self.assertGreaterEqual(svc.capacity()["idle_s"], first)
        svc.engine_ready_at = time.time() - 30                    # (a load with no request yet: since the load ended)
        svc.last_request_end = None
        self.assertGreaterEqual(svc.capacity()["idle_s"], 30)

    def test_no_chat_text_in_the_answer(self):
        """A marker in a prompt and an answer: nowhere in the JSON (no chat text, no paths, no keys)."""
        svc = self.svc()
        c = Conversation(1, "openai", "SECRETMARKER-prompt")
        c.stat = RequestStat()
        c.stat.started, c.stat.prompt_tokens = time.time(), 10
        with svc.status_lock:
            svc.convs[c.key] = c
        body = json.dumps(svc.capacity(), ensure_ascii=False)
        self.assertNotIn("SECRETMARKER", body)
        self.assertNotIn(str(ROOT), body)

    def test_advise_lower_higher_and_bad(self):
        svc = self.svc(multi=4)
        svc.advise = {"slots": 2, "context": 4096}
        out = check_capacity(svc.capacity())
        self.assertEqual(out["slots"]["advised"], 2)              # (the owner's, below the real count)
        self.assertEqual(out["context"]["advised"], 4096)
        svc.advise = {"slots": 99, "context": 10 ** 12}
        out = check_capacity(svc.capacity())
        self.assertEqual(out["slots"]["advised"], 4)              # (above the real values: the real ones)
        self.assertEqual(out["context"]["advised"], CTX)
        svc.advise = {"slots": "lots", "context": True}
        out = check_capacity(svc.capacity())
        self.assertEqual(out["slots"]["advised"], 4)              # (a bad type is left out, never guessed)
        self.assertEqual(out["context"]["advised"], CTX)

    def test_unbacked_context_lowers_advised(self):
        svc = self.svc(multi=4)
        svc._context_unbacked = lambda: {"bytes": 1 << 30, "need": 100, "room": 25}   # (a quarter can be backed)
        out = check_capacity(svc.capacity())
        self.assertEqual(out["context"]["advised"], CTX // 4)

    def test_abilities_and_images(self):
        out = check_capacity(self.svc().capacity())
        self.assertIs(out["images"], False)
        self.assertIs(out["abilities"]["tools"], True)
        self.assertIn(out["abilities"]["thinking"], ("always", "switchable", "none"))


# ------------------------------------------------------------------ over HTTP: the route, the key, HEAD

class CapacityHTTP(unittest.TestCase):

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = FakeEngine(self.tok, multi=2)
        self.svc = make_service(self.engine)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path, method="GET"):
        req = urllib.request.Request(self.base + path, method=method)
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read()) if method != "HEAD" else r.status

    def test_get_and_head(self):
        out = check_capacity(self.get("/capacity"))
        self.assertEqual(out["state"], "ready")
        self.assertEqual(self.get("/capacity", method="HEAD"), 200)
        try:
            self.get("/slots", method="HEAD")
            self.fail("HEAD /slots should be a 501")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 501)

    def test_a_key_of_any_right_reads_it(self):
        self.svc.api_key = "k1"
        req = urllib.request.Request(self.base + "/capacity", headers={"x-api-key": "k1"})
        with urllib.request.urlopen(req, timeout=10) as r:
            check_capacity(json.loads(r.read()))
        try:
            urllib.request.urlopen(self.base + "/capacity", timeout=10)
            self.fail("no key should be refused")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 401)

    def test_a_thousand_calls_while_a_fake_answer_streams(self):
        """The plan's: 1,000 calls while a fake answer streams - the time per call, and that the stream is not
        delayed.  The answer never waits on a poll: the poll reads the engine's last figures and the conversation
        table's counts, and holds the status lock only for the copy."""
        slow = FakeEngine(self.tok, script="ok " * 60, delay_s=0.02)
        svc = make_service(slow)
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            done = threading.Event()

            def stream():
                try:
                    for _kind, _ev in svc.run(svc.tok.encode("hi"), False, None, 60, {}, threading.Event()):
                        pass
                finally:
                    done.set()
            t = threading.Thread(target=stream)
            t0 = time.time()
            t.start()
            times = []
            for _ in range(1000):
                c0 = time.time()
                with urllib.request.urlopen(base + "/capacity", timeout=10) as r:
                    json.loads(r.read())
                times.append(time.time() - c0)
            t.join(timeout=60)
            elapsed = time.time() - t0
            self.assertTrue(done.is_set(), "the stream never finished")
            times.sort()
            self.assertLess(times[949], 0.2, "a poll took over 200 ms while a request streamed")
            self.assertLess(elapsed, 60 * 0.02 * 3 + 10, "the stream was delayed by the polls")
        finally:
            httpd.shutdown()
            httpd.server_close()


# ------------------------------------------------------------------ the loading page's answers

class LoadingCapacity(unittest.TestCase):

    def serve_state(self, **kw):
        state = LoadState("Loading-Model-4B", api_key="", port=0, config_path=None, **kw)
        state.static_facts = {"slots": 2, "per_chat": 32768, "images": True, "advise": None}
        httpd = serve_loading(state, port=0)
        return state, httpd, f"http://127.0.0.1:{httpd.server_address[1]}"

    def test_loading_and_switching_and_failed(self):
        state, httpd, base = self.serve_state()
        try:
            out = check_capacity(json.loads(urllib.request.urlopen(base + "/capacity", timeout=10).read()))
            self.assertEqual(out["state"], "loading")
            self.assertEqual(out["target"], "Loading-Model-4B")
            self.assertEqual(out["slots"], {"total": 2, "busy": 0, "advised": 2})
            self.assertEqual(out["context"]["per_chat"], 32768)
            self.assertNotIn("model", out)                        # (nothing is loaded yet)
        finally:
            httpd.shutdown()
            httpd.server_close()
        state, httpd, base = self.serve_state(switching=True)
        try:
            out = check_capacity(json.loads(urllib.request.urlopen(base + "/capacity", timeout=10).read()))
            self.assertEqual(out["state"], "switching")
            self.assertEqual(out["target"], "Loading-Model-4B")
        finally:
            httpd.shutdown()
            httpd.server_close()
        state, httpd, base = self.serve_state()
        try:
            state.fail(RuntimeError("the engine would not start"), "start it with --force")
            out = check_capacity(json.loads(urllib.request.urlopen(base + "/capacity", timeout=10).read()))
            self.assertEqual(out["state"], "failed")
            self.assertIn("the engine would not start", out["error"]["message"])
            self.assertNotIn("code", out["error"])                # (no engine died, no schema problem: no code)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()