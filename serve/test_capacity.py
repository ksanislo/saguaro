"""serve/test_capacity.py - GET /capacity and the installed list (PLAN-serve-capacity-145; the contract is
ref/CHOLLA-API.md): the five states and their mapping, the context figures out of the Monitor's own function
(one source for panel, metrics and this answer), the owner's "advise" block, no chat text, no engine round
trip, no file reads per call, HEAD as well as GET, and the loading page's honest answers while the engine is
not there yet.  Fake engines only: no GPU, no pack, no network.

    python -m unittest serve.test_capacity -v
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import capacity, gpu_map, host_copies, models as M, telemetry  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (BLOCKED_CARDS_HELD, BLOCKED_CARDS_IN_USE, BLOCKED_MESSAGES, CARD_IN_USE,  # noqa: E402
                          ByteTokenizer, CardInUse, Conversation, LoadState, MockEngine, RequestStat, Service,
                          serve, serve_loading, unmanaged_key_warnings)
from serve.test_models import Served, glm_cfg  # noqa: E402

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


class CopyEngine:
    """One copy's engine for the two-copies test (host:glimmer's shape): `parallel` slots, alive, and nothing else
    /capacity reads of a copy engine (multi, max_context, info).  Two of them behind one serve/host_copies.py
    HostCopies are the "two copies" the plan's Tests section names."""

    def __init__(self, cfg, *a, **kw):
        self.multi = int(cfg.get("parallel") or 1)
        self.max_context = int(cfg.get("ctx") or CTX)
        self.info = {}
        self.args = []
        self.proc = self
        self.up = True

    def alive(self):
        return self.up

    def close(self):
        self.up = False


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
BLOCKED_SCHEMA = {"reason": str, "message": str, "since": (int, float)}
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
    for card in (answer.get("hardware") or {}).get("cards") or ():
        check_shape(card, CARD_SCHEMA, "/capacity.hardware.cards")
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
        self.assertEqual(a["thinking"], "switchable")
        tpl.glimmer = True                                       # (always thinks: "off" is only its lowest effort)
        self.assertEqual(capacity.abilities_of(tpl, True, False)["thinking"], "always")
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

    def test_two_copies_count_together(self):
        """The plan's "two copies" (host:glimmer with two copies is one of the named shared hosts): the engine
        here is TWO 2-slot copies behind one serve/host_copies.py HostCopies, whose multi (4) is their sum.
        slots.total is every copy's places together, and slots.busy / queued are the Service-wide answering chats
        and waiting requests - all copies together, never one copy's figure (the regression this pins: a reading
        that took a per-copy number).  The copies' VRAM lines are not aggregated (HostCopies has no vram), so
        context.total/active/kept are LEFT OUT - the plan's "where they are missing: leave the field out"."""
        with tempfile.TemporaryDirectory() as td:
            eng = host_copies.HostCopies({"copies": [[0], [1]], "parallel": 2, "ctx": CTX, "session_dir": td},
                                         make=CopyEngine)
            svc = make_service(eng)
            stat = RequestStat()
            stat.started = time.time()
            with svc.status_lock:
                svc.current_requests, svc.running, svc.active = {stat}, {stat}, 1   # (one copy's chat answering)
                svc.status["busy"] = True
                svc.waiting.add(RequestStat())
            try:
                out = check_capacity(svc.capacity())
                self.assertEqual(out["state"], "ready")
                self.assertEqual(out["slots"], {"total": 4, "busy": 1, "advised": 4})   # (two 2-slot copies)
                self.assertEqual(out["queued"], 1)
                self.assertEqual(out["context"]["per_chat"], CTX)
                for k in ("total", "active", "kept"):
                    self.assertNotIn(k, out["context"])
            finally:
                eng.close()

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

    def test_error_only_while_the_state_is_failed(self):
        """PLAN-capacity-facts-145 step 3: the contract - "error ... failed; ... gone after the next good load".
        The last failure is said only while the state IS failed; a load that starts after it (loading, switching)
        hides it until that load ends.  No GPU."""
        svc = self.svc()
        svc.engine.running = False
        svc.unloaded = False                              # (the engine dead without an unload: failed)
        out = check_capacity(svc.capacity())
        self.assertEqual(out["state"], "failed")
        self.assertIn("error", out)                       # (failed: the last failure is said)
        svc.reload = {"state": "running", "from": CTX, "to": CTX // 2, "started": time.time()}
        out = check_capacity(svc.capacity())
        self.assertEqual(out["state"], "loading")
        self.assertNotIn("error", out)                    # (a load now in flight: the failure is hidden)
        svc.reload = None
        svc.model_restart = {"to": "other.json", "model": "Other-Model-8B", "why": "switch", "started": time.time()}
        out = check_capacity(svc.capacity())
        self.assertEqual(out["state"], "switching")
        self.assertNotIn("error", out)                    # (a switch in flight: still hidden)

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
        """A marker in the prompt: nowhere in the JSON (no chat text, no paths, no keys).  The answer half of the
        plan's pin - a finished turn's text - needs a real turn, so it is pinned end to end in
        test_a_marker_in_the_prompt_and_the_answer_stays_out below."""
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

    def test_the_advised_is_remembered_beside_the_load_times(self):
        """PLAN-capacity-facts-145 step 1: context.advised / context_advised is the LAST KNOWN value of each model
        on this machine, kept beside the remembered load times: sent also while the model is not loaded; a model
        never loaded on this machine gets none; a changed config of that model drops the remembered value."""
        svc = self.svc(multi=4)
        svc.advise = {"context": 4096}                       # (the owner's lower figure: the one computed now)
        out = check_capacity(svc.capacity())
        self.assertEqual(out["context"]["advised"], 4096)
        self.assertEqual(svc._speed_facts()["advised"], 4096)          # (remembered beside the load times)
        svc.engine.running = False
        svc.unloaded = True                                   # (the idle unload ended the engine)
        out = check_capacity(svc.capacity())
        self.assertEqual(out["state"], "unloaded")
        self.assertEqual(out["context"]["advised"], 4096)              # (still sent: the last known value)
        rows = [{"file": "maya-x.json", "path": "/x/maya-x.json", "model": "Test-Model-30B-A3B",
                 "ok": True, "running": False, "used": 1, "static": {"per_chat": CTX}},
                {"file": "maya-y.json", "path": "/x/maya-y.json", "model": "Other-Model-8B",
                 "ok": True, "running": False, "used": 0, "static": {"per_chat": 32768}}]
        by_id = {e["id"]: e for e in capacity.installed_entries(rows, advised_seen=svc._remembered_advised_all())}
        self.assertEqual(by_id["Test-Model-30B-A3B"]["context_advised"], 4096)   # (the remembered figure rides)
        self.assertNotIn("context_advised", by_id["Other-Model-8B"])             # (never loaded: left out)
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "maya-x.json"
            cfg.write_text("{}", encoding="utf-8")
            svc.config_path = str(cfg)
            svc._remember_advised(4096)                        # (remembered under this config's stamp)
            self.assertEqual(svc._remembered_advised(), 4096)
            cfg.write_text('{"max_context": 8192}', encoding="utf-8")   # (the config changed)
            self.assertIsNone(svc._remembered_advised())       # (dropped, for good)

    def test_abilities_and_images(self):
        out = check_capacity(self.svc().capacity())
        self.assertIs(out["images"], False)
        self.assertIs(out["abilities"]["tools"], True)
        self.assertIn(out["abilities"]["thinking"], ("always", "switchable", "none"))

    def test_unloads_in_s_counts_down_only_when_a_model_would_leave(self):
        svc = self.svc()
        self.assertIsNone(check_capacity(svc.capacity())["unloads_in_s"])    # (idle_unload_s 0: stays loaded)
        svc.idle_unload_s = 60
        svc.last_request_at = time.time() - 10
        out = check_capacity(svc.capacity())
        self.assertIsInstance(out["unloads_in_s"], int)
        self.assertTrue(45 <= out["unloads_in_s"] <= 51)
        svc.engine.running = False
        svc.unloaded = True
        self.assertNotIn("unloads_in_s", check_capacity(svc.capacity()))     # (nothing loaded: left out)

    def test_load_names_when_the_load_began(self):
        svc = self.svc()
        self.assertNotIn("load", check_capacity(svc.capacity()))             # (ready: nothing loads)
        t = time.time()
        svc.reload = {"state": "running", "from": CTX, "to": CTX // 2, "started": t}
        out = check_capacity(svc.capacity())
        self.assertEqual(out["load"], {"since": int(t)})                     # (eta_s from this machine's earlier
                                                                              #  loads; share only where the engine
                                                                              #  reports it - here it never does)
        svc.reload = None
        svc.model_restart = {"to": "other.json", "model": "Other-Model-8B", "why": "switch", "started": t - 5}
        out = check_capacity(svc.capacity())
        self.assertEqual((out["state"], out["load"]["since"]), ("switching", int(t - 5)))
        svc.model_restart = None
        svc.updater = SimpleNamespace(busy=lambda: True)                     # (an update is loading too, but no
        self.assertNotIn("load", check_capacity(svc.capacity()))             #  load of its own to name)

    def test_blocked_while_a_foreign_program_holds_the_cards(self):
        svc = self.svc()
        svc.engine.running = False                     # (nothing loaded: the watch looks at the card's memory)
        def held():
            raise CardInUse(f"card 0 has 100 MiB free and the load needs 8000 MiB of it: {CARD_IN_USE}")
        svc._check_card_room = held
        svc._poll_blocked()
        out = check_capacity(svc.capacity())
        self.assertEqual(out["state"], "failed")
        self.assertEqual(out["blocked"]["reason"], BLOCKED_CARDS_IN_USE)   # (the reason is a CODE)
        self.assertEqual(out["blocked"]["message"], BLOCKED_MESSAGES[BLOCKED_CARDS_IN_USE])   # (one sentence, people)
        since = out["blocked"]["since"]
        self.assertIsInstance(since, float)
        svc._poll_blocked()                            # (still held: since stays the first notice's)
        self.assertEqual(svc.capacity()["blocked"]["since"], since)
        svc._check_card_room = lambda: None            # (the memory is back: the block lifts)
        svc._poll_blocked()
        self.assertNotIn("blocked", svc.capacity())
        svc.engine.running = True                      # (the engine running: never blocked, however the check reads)
        svc._check_card_room = held
        svc._poll_blocked()
        self.assertNotIn("blocked", svc.capacity())

    def test_blocked_while_a_hold_reserves_the_cards(self):
        """PLAN-capacity-facts-145 step 2: cards_held - a reservation of the cards, the hold file the start
        already obeys (tools/card_hold.py).  The watch looks for it BEFORE the card's free memory: a reserved card
        refuses the load at once, and the card-room check never runs.  A real hold in a temporary folder - no GPU."""
        import card_hold as CH
        with tempfile.TemporaryDirectory() as td:
            hold_dir = Path(td) / "cards.hold.d"
            hold_dir.mkdir()
            old_dir = os.environ.get(CH.DIR_ENV)
            old_tok = os.environ.pop(CH.TOKEN_ENV, None)      # (not the holder: the server sees the hold)
            os.environ[CH.DIR_ENV] = str(hold_dir)
            room = []
            try:
                CH.take("the 1.4.5 gate", who="manager", cards="all", for_s=600, env={CH.DIR_ENV: str(hold_dir)})
                svc = self.svc()
                svc.engine.running = False                    # (nothing loaded: the watch looks)
                svc.card_hold_cfg = {"gpu": [0]}              # (the config whose cards a hold is checked against)
                svc._check_card_room = lambda: room.append(True)
                svc._poll_blocked()
                out = check_capacity(svc.capacity())
                self.assertEqual(out["blocked"]["reason"], BLOCKED_CARDS_HELD)
                self.assertEqual(out["blocked"]["message"], BLOCKED_MESSAGES[BLOCKED_CARDS_HELD])
                self.assertEqual(room, [])                    # (the card-room check never ran while the hold covered)
                CH.release(env={CH.DIR_ENV: str(hold_dir)})   # (the hold ends: the block lifts)
                svc._poll_blocked()
                self.assertNotIn("blocked", svc.capacity())
                self.assertEqual(room, [True])                # (the card-room check runs once the hold is gone)
            finally:
                if old_dir is None:
                    os.environ.pop(CH.DIR_ENV, None)
                else:
                    os.environ[CH.DIR_ENV] = old_dir
                if old_tok is not None:
                    os.environ[CH.TOKEN_ENV] = old_tok

    def test_the_watch_thread_looks_by_itself(self):
        svc = self.svc()
        svc.engine.running = False
        svc.blocked_poll_s = 0.02
        def held():
            raise CardInUse(f"card 0 has 100 MiB free and the load needs 8000 MiB of it: {CARD_IN_USE}")
        svc._check_card_room = held
        svc.start_blocked_watch()
        try:
            end = time.time() + 5
            while time.time() < end and svc._card_blocked is None:
                time.sleep(0.02)
            self.assertIsNotNone(svc._card_blocked)     # (the thread noticed the block by itself, off the
            self.assertEqual(svc._card_blocked["reason"], BLOCKED_CARDS_IN_USE)     #  request path)
        finally:
            svc._blocked_stop.set()
            svc._blocked_watch.join(timeout=5)
            self.assertFalse(svc._blocked_watch.is_alive())

    def test_note_speeds_records_only_what_the_request_gives(self):
        """The done block's figures (PLAN-serve-capacity-145 step 4): write_tps from a 200+ token answer that ran
        alone, read_tps from a real 4,096+ token read (the engine's own figure, else the server's own span),
        bytes_per_token from the request as sent - a figure the request does not gives records nothing."""
        svc = self.svc()
        stat = RequestStat()
        stat.read_shared, stat.shared_max = False, 1
        stat.read_t0, stat.first_token = 100.0, 102.0
        # (a short answer and a small prompt: nothing recorded)
        svc._note_speeds(stat, 500, 100, 500, None, {}, {"decode_ms": 1000})
        f = svc.speed_facts[svc.model]
        self.assertEqual((list(f["write"]), list(f["read"]), list(f["bpt"])), ([], [], []))
        # (a 250-token answer over 5 s of decode, a 5,000-token read over the engine's 2.5 s, 7,000 wire bytes
        #  over 5,000 prompt tokens: all three)
        svc._note_speeds(stat, 5000, 250, 5000, (5000, 2500), {"_wire_bytes": 7000}, {"decode_ms": 5000})
        self.assertEqual(list(f["write"]), [50.0])
        self.assertEqual(list(f["read"]), [2000.0])
        self.assertEqual(list(f["bpt"]), [1.4])
        # (another chat decoding beside it: nothing - the rates would be a shared clock's)
        stat.shared_max = 2
        svc._note_speeds(stat, 5000, 250, 5000, (5000, 2500), {"_wire_bytes": 7000}, {"decode_ms": 5000})
        self.assertEqual(len(f["write"]), 1)
        # (the server's own span when the engine reports no read figure of its own)
        stat.shared_max, stat.read_shared = 1, False
        svc._note_speeds(stat, 5000, 10, 5000, None, {}, {})
        self.assertEqual(list(f["read"]), [2000.0, 2500.0])       # (5,000 over 102 - 100 = 2 s)
        # (bounded: the last 20 writes, the last 50 prompts)
        for _ in range(30):
            svc._note_speeds(stat, 5000, 250, 0, None, {}, {"decode_ms": 5000})
        self.assertEqual(len(f["write"]), 20)

    def test_the_measured_figures_only_when_known(self):
        svc = self.svc()
        out = check_capacity(svc.capacity())
        for k in ("read_tps", "write_tps", "bytes_per_token"):
            self.assertNotIn(k, out)                              # (nothing measured yet: left out)
        f = svc._speed_facts()
        f["write"].append(48.0)
        f["read"].append(1900.0)
        f["bpt"].append(3.9)
        out = check_capacity(svc.capacity())
        self.assertEqual((out["write_tps"], out["read_tps"], out["bytes_per_token"]), (48.0, 1900.0, 3.9))

    def test_eta_s_from_an_earlier_load_of_the_model(self):
        svc = self.svc()
        svc._speed_facts()["load_s"] = 60.0                       # (this machine loaded this model in 60 s)
        t = time.time()
        svc.model_restart = {"to": "other.json", "model": "Test-Model-30B-A3B", "why": "switch", "started": t - 10}
        out = check_capacity(svc.capacity())
        self.assertEqual(out["state"], "switching")
        self.assertAlmostEqual(out["load"]["eta_s"], 50.0, delta=2)
        svc.model_restart = {"to": "x.json", "model": "Other-Model-8B", "why": "switch", "started": t - 10}
        out = check_capacity(svc.capacity())
        self.assertNotIn("eta_s", out["load"])                    # (no earlier load of the model that is coming)
        svc.model_restart = None
        svc.reload = {"state": "running", "from": CTX, "to": CTX // 2, "started": t - 30}
        out = check_capacity(svc.capacity())
        self.assertAlmostEqual(out["load"]["eta_s"], 30.0, delta=2)   # (a context reload: the same model)

    def test_hardware_from_the_background_reading(self):
        """The contract's "hardware": the telemetry's own sampler's reading - at most 10 s old, never a reading
        this request's path takes; vram_other is the card's used bytes minus this server's own engine's (NVML's
        process list), left out where our own share is not known."""
        svc = self.svc()
        self.assertNotIn("hardware", check_capacity(svc.capacity()))    # (no telemetry: nothing to say)
        svc.engine.proc = SimpleNamespace(pid=4321)
        svc.telemetry = SimpleNamespace(now={
            "sampled_at": time.time(),
            "vram": [{"index": 0, "pci": "0000:01:00", "name": "Tesla T4", "used": 8 << 30, "total": 16 << 30,
                      "procs": {4321: 5 << 30, 9999: 2 << 30}},
                     {"index": 1, "pci": "0000:02:00", "name": "Tesla T4", "used": 1 << 30, "total": 16 << 30,
                      "procs": None}],                                  # (a card NVML lists no processes for: AMD's)
            "ram_total": 64 << 30, "ram_used": 20 << 30})
        out = check_capacity(svc.capacity())
        hw = out["hardware"]
        self.assertEqual(hw["ram_total"], 64 << 30)
        self.assertEqual(hw["ram_available"], 44 << 30)
        card = hw["cards"][0]
        self.assertEqual((card["name"], card["vram_total"], card["vram_used"]), ("Tesla T4", 16 << 30, 8 << 30))
        self.assertEqual(card["vram_other"], 3 << 30)                   # (8 GiB used - the engine's 5 GiB)
        self.assertNotIn("vram_other", hw["cards"][1])                  # (our own share not known: left out)
        svc.engine.procs = [SimpleNamespace(pid=4321), SimpleNamespace(pid=9999)]   # (a copy a card group)
        self.assertEqual(svc.capacity()["hardware"]["cards"][0]["vram_other"], 1 << 30)
        svc.telemetry.now["sampled_at"] = time.time() - 20              # (stale: the sampler died)
        self.assertNotIn("hardware", check_capacity(svc.capacity()))

    def test_vram_other_on_an_amd_card_and_while_unloaded(self):
        """vram_other where NVML lists nothing: KFD's own count of what our engine holds, by the card's GPU id; and
        with the model unloaded everything used is other programs' - once the reading is from after the unload."""
        with tempfile.TemporaryDirectory() as d:
            kfd = Path(d) / "class" / "kfd" / "kfd"
            for n, (gid, ver) in enumerate(((0, 0), (45211, 120001), (6642, 100306))):   # (node 0: the CPU)
                node = kfd / "topology" / "nodes" / str(n)
                node.mkdir(parents=True)
                (node / "gpu_id").write_text(f"{gid}\n")
                (node / "properties").write_text(f"simd_count {2 if ver else 0}\ngfx_target_version {ver}\n")
            (kfd / "proc" / "4321").mkdir(parents=True)
            (kfd / "proc" / "4321" / "vram_45211").write_text(f"{13 << 30}\n")
            self.assertEqual(telemetry.amd_held_by(0, {4321, 77}, d), 13 << 30)
            self.assertIsNone(telemetry.amd_held_by(0, {77}, d))         # (none of ours listed: not known)
            self.assertIsNone(telemetry.amd_held_by(1, {4321}, d))       # (no figure for that card)
            self.assertIsNone(telemetry.amd_held_by(5, {4321}, d))
            svc = self.svc()
            svc.backend = "hip"
            svc.engine.proc = SimpleNamespace(pid=4321)
            svc.telemetry = SimpleNamespace(now={"sampled_at": time.time(), "vram": [
                {"index": 0, "name": "RX 9070 XT", "used": 14 << 30, "total": 16 << 30, "procs": None}]})
            with mock.patch.object(telemetry, "SYSFS", d):
                self.assertEqual(svc.capacity()["hardware"]["cards"][0]["vram_other"], 1 << 30)
            svc.engine.alive = lambda: False
            svc.unloaded, svc.unloaded_at = True, time.time() - 30
            svc.telemetry.now["vram"][0]["used"] = 6 << 30
            self.assertEqual(check_capacity(svc.capacity())["hardware"]["cards"][0]["vram_other"], 6 << 30)
            svc.unloaded_at = time.time()                                # (the reading may still hold our model)
            self.assertNotIn("vram_other", svc.capacity()["hardware"]["cards"][0])

    def test_an_unload_is_never_a_crash(self):
        """/capacity while the engine ends for an unload: ready, then unloaded - no "failed" and no error between."""
        svc, up, seen = self.svc(), [True], []
        svc.engine.alive = lambda: up[0]
        svc.engine.restart = lambda *a: None

        def close():
            seen.append(svc.capacity()["state"])
            up[0] = False
            seen.append(svc.capacity()["state"])
        svc.engine.close = close
        self.assertEqual(svc.unload(), "unloaded")
        self.assertEqual((seen, svc.last_error), (["ready", "unloaded"], None))
        up[0], svc.engine.close = True, mock.Mock(side_effect=OSError("no"))
        self.assertRaises(OSError, svc.unload)
        self.assertFalse(svc.unloaded)                                   # (it did not end: not unloaded)

    def test_display_figures_only_when_known(self):
        """The entry's display-only figures - size_bytes, params, params_active, family - last in order, and a
        value that is not known is left out, never guessed."""
        rows = [{"file": "maya-x.json", "path": "/x/maya-x.json", "model": "Qwen4-35B-A3B-UD-Q4_K_XL",
                 "family": "qwen4", "ok": True, "running": True, "size_bytes": 123,
                 "static": {"images": True}}]
        e = capacity.installed_entries(rows)[0]
        check_entry(e)
        self.assertEqual((e["size_bytes"], e["params"], e["params_active"], e["family"]),
                         (123, "35B", "3B", "qwen4"))
        rows[0].pop("size_bytes")
        rows[0].pop("family")
        rows[0]["model"] = "GLM-5.3-Flash"
        e = capacity.installed_entries(rows)[0]
        check_entry(e)
        for k in ("size_bytes", "params", "params_active", "family"):
            self.assertNotIn(k, e)                                      # (the name says no parameters; the row says
        self.assertEqual(e["id"], "GLM-5.3-Flash")                      #  neither the bytes nor the family)


# ------------------------------------------------------------------ over HTTP: the route, the key, HEAD

class CapacityHTTP(unittest.TestCase):

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = FakeEngine(self.tok, multi=2)
        self.svc = make_service(self.engine)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.svc._blocked_stop.set()            # (PLAN-serve-capacity-145: the card watch's thread stops with the
        self.svc._blocked_watch.join(timeout=5)   #  server it watches)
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
            svc._blocked_stop.set()
            httpd.shutdown()
            httpd.server_close()

    def test_a_marker_in_the_prompt_and_the_answer_stays_out(self):
        """The plan's no-chat-text pin, end to end - the answer half the unit test cannot carry (a Conversation
        row holds no answer text, only the prompt's words).  A marker in the prompt (the request's words) AND in
        the answer (the finished turn's text, which the engine really produced and the client really got): neither
        is anywhere in /capacity's JSON afterwards, however the conversation table fills up.  (The prompt half at
        the unit level is test_no_chat_text_in_the_answer; this one proves the answer side for real.)"""
        eng = FakeEngine(self.tok, script="</think>\n\nSECRETMARKER-answer hello")
        svc = make_service(eng)
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            body = {"model": svc.model, "messages": [{"role": "user", "content": "SECRETMARKER-prompt"}],
                    "max_tokens": 64}
            req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                said = json.loads(r.read())
            self.assertIn("SECRETMARKER-answer", said["choices"][0]["message"]["content"])   # (the answer carried it)
            cap = check_capacity(json.loads(urllib.request.urlopen(base + "/capacity", timeout=10).read()))
            self.assertNotIn("SECRETMARKER", json.dumps(cap, ensure_ascii=False))
        finally:
            svc._blocked_stop.set()
            svc._blocked_watch.join(timeout=5)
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

    def test_load_while_the_engine_loads(self):
        state, httpd, base = self.serve_state()
        try:
            state.pct = 40                                    # (the engine's own load lines through the family's
            out = check_capacity(json.loads(urllib.request.urlopen(base + "/capacity", timeout=10).read()))
            self.assertEqual(out["state"], "loading")         #  milestone table: the last value, 0..100)
            self.assertEqual(out["load"]["since"], int(state.t0))
            self.assertEqual(out["load"]["share"], 0.4)
            state.pct = None
            out = check_capacity(json.loads(urllib.request.urlopen(base + "/capacity", timeout=10).read()))
            self.assertNotIn("share", out["load"])            # (the engine reports no progress: no share)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_head_capacity_with_a_wrong_key_is_a_single_401(self):
        """The review's finding pinned: HEAD /capacity on the loading page with a wrong key sends the 401 and
        nothing after it.  The old code fell through to a 501 after the refusal - a stray status line on the
        connection (the real handler's do_HEAD returns after the refusal; this one does too).  With the right
        key the same HEAD answers 200."""
        state = LoadState("Loading-Model-4B", api_key="k1", port=0, config_path=None)
        state.static_facts = {"slots": 2, "per_chat": 32768, "images": True, "advise": None}
        httpd = serve_loading(state, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=10) as s:
                s.sendall(b"HEAD /capacity HTTP/1.0\r\nHost: saguaro\r\n\r\n")
                data = b""
                while True:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    data += chunk
            self.assertIn(b" 401 ", data.split(b"\r\n", 1)[0], data[:80])   # (one 401 status line, nothing before)
            self.assertNotIn(b"501", data)                                   # (no stray status line after it)
            req = urllib.request.Request(base + "/capacity", method="HEAD", headers={"x-api-key": "k1"})
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(r.status, 200)                              # (the right key: 200, no body)
        finally:
            httpd.shutdown()
            httpd.server_close()


# ------------------------------------------------------------------ ?installed=1 over HTTP (the plan's step 2)

class InstalledList(Served):
    """?installed=1 over HTTP (PLAN-serve-capacity-145 step 2): the contract's entries - the schema pinned above -
    the loaded one first under its request name, aliases inside their entry, and the list steady while the model
    switches or is idle-unloaded (only "loaded" differs).  The round trip of a listed name through _model_gate and
    the 403 of a "none" key are pinned in serve/test_model_api.py; the loading page's own answer below."""

    def test_the_entries_match_the_contract(self):
        self.svc.set_aliases(["flashy"])
        s, b = self.req("GET", "/v1/models?installed=1")
        self.assertEqual(s, 200)
        for e in b["data"]:
            check_entry(e)
        cur = b["data"][0]
        self.assertEqual((cur["id"], cur["loaded"]), ("glm-5.3-flash", True))
        self.assertEqual(cur["aliases"], ["flashy"])                 # (aliases ride in their entry)
        self.assertNotIn("flashy", {m["id"] for m in b["data"]})     # (... never an entry of their own)
        ids = {m["id"]: m for m in b["data"]}
        self.assertEqual(ids["deepseek-v4.1-flash"]["context_length"], 65536)
        self.assertEqual(ids["deepseek-v4.1-flash"]["images"], False)

    def test_the_list_is_steady_while_the_model_switches_or_unloads(self):
        before = self.req("GET", "/v1/models?installed=1")[1]["data"]
        self.svc.model_restart = {"to": "maya-gguf-q8.json", "model": "deepseek-v4.1-flash",
                                  "why": "switch", "started": time.time()}
        during = self.req("GET", "/v1/models?installed=1")[1]["data"]
        self.svc.model_restart = None
        self.svc.engine.alive = lambda: False            # (the idle unload ended the engine)
        self.svc.unloaded = True
        after = self.req("GET", "/v1/models?installed=1")[1]["data"]
        self.assertEqual([m["id"] for m in before], [m["id"] for m in during])
        self.assertEqual([m["id"] for m in before], [m["id"] for m in after])
        self.assertTrue(before[0]["loaded"])
        self.assertTrue(during[0]["loaded"])          # (the loaded model still says loaded through the switch)
        self.assertFalse(after[0]["loaded"])            # (only "loaded" differs once the engine is ended)

    def test_a_dead_engine_puts_its_error_on_the_entry(self):
        self.svc.engine.alive = lambda: False             # (the engine died: /capacity says failed)
        cap = self.req("GET", "/capacity")[1]
        self.assertEqual(cap["state"], "failed")
        data = self.req("GET", "/v1/models?installed=1")[1]["data"]
        self.assertEqual(data[0]["error"], cap["error"])  # (the one source: the entry's error is /capacity's)
        del self.svc.engine.alive                         # (the engine back: a good load clears it)
        data = self.req("GET", "/v1/models?installed=1")[1]["data"]
        self.assertNotIn("error", data[0])
        self.assertTrue(data[0]["loaded"])

    def test_the_loaded_entry_carries_the_measured_figures(self):
        self.svc.model = "glm-5.3-flash"                    # (what main sets: the config's own model_name)
        s, b = self.req("GET", "/v1/models?installed=1")
        cur = b["data"][0]
        cap = self.req("GET", "/capacity")[1]
        self.assertEqual(cur["abilities"], cap["abilities"])    # (the loaded model's own: /capacity's one source)
        self.assertIn("thinking", cur["abilities"])
        other = [m for m in b["data"] if m["id"] != "glm-5.3-flash"][0]
        self.assertEqual(other["abilities"], {"images": False})  # (the others: what their config alone says)
        for k in ("load_s", "read_tps", "write_tps", "bytes_per_token"):
            self.assertNotIn(k, other)                          # (nothing measured of them: left out)
        f = self.svc._speed_facts("glm-5.3-flash")
        f["load_s"] = 42.0
        f["write"].append(48.0)
        f["read"].append(1900.0)
        f["bpt"].append(3.9)
        s, b = self.req("GET", "/v1/models?installed=1")
        cur = [m for m in b["data"] if m["id"] == "glm-5.3-flash"][0]
        check_entry(cur)
        self.assertEqual((cur["load_s"], cur["write_tps"], cur["read_tps"], cur["bytes_per_token"]),
                         (42.0, 48.0, 1900.0, 3.9))
        cap = self.req("GET", "/capacity")[1]
        self.assertEqual((cap["write_tps"], cap["read_tps"], cap["bytes_per_token"]),
                         (cur["write_tps"], cur["read_tps"], cur["bytes_per_token"]))

    def test_the_entry_says_the_bytes_the_config_really_loads(self):
        """size_bytes (the display-only figure): the files this config REALLY loads - the pack's shards, the
        drafter and the picture encoder when it uses them - never the whole folder (the page's own "size" counts
        what the load does not read).  Stat only."""
        pack = self.d / "GLM-5.3-Flash" / "Maya-M" / "pack"
        (pack / "sources.json").write_text(json.dumps({"files": [{"name": "shard.gguf"}]}), encoding="utf-8")
        (pack / "not-loaded.bin").write_bytes(b"y" * 500)          # (in the pack's folder: the load never reads it)
        s, b = self.req("GET", "/v1/models?installed=1")
        cur = [m for m in b["data"] if m["id"] == "glm-5.3-flash"][0]
        self.assertEqual(cur["size_bytes"], 1000)                   # (the shard's bytes - not the folder's)
        self.assertEqual(cur["family"], "glm")


class LoadingInstalledList(unittest.TestCase):
    """The loading page answers ?installed=1 too (PLAN-serve-capacity-145): the same entries the running server
    lists - the config being loaded first - so the gateway's list is steady across the load.  While THIS page
    answers no engine is loaded, so every entry is "loaded": false (PLAN-capacity-facts-145 step 4); a failed
    load leaves its error on the entry."""

    def test_steady_while_the_engine_loads(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pack = d / "pack"
            pack.mkdir()
            (pack / "shard.gguf").write_bytes(b"x" * 10)
            (d / "maya-target.json").write_text(json.dumps(
                {"exe": "/b/maya", "args": ["--glm-pack", str(pack), "--max-context", "65536"],
                 "model_name": "Target-9B"}), encoding="utf-8")
            (d / "maya-other.json").write_text(json.dumps(
                {"exe": "/b/maya", "args": ["--glm-pack", str(pack)], "model_name": "Other-8B"}), encoding="utf-8")
            state = LoadState("Target-9B", api_key="", port=0, config_path=str(d / "maya-target.json"))
            httpd = serve_loading(state, port=0)
            try:
                base = f"http://127.0.0.1:{httpd.server_address[1]}"
                out = json.loads(urllib.request.urlopen(base + "/v1/models?installed=1", timeout=10).read())
                for e in out["data"]:
                    check_entry(e)
                by_id = {m["id"]: m for m in out["data"]}
                self.assertEqual(out["data"][0]["id"], "Target-9B")     # (the config being loaded first)
                self.assertFalse(by_id["Target-9B"]["loaded"])          # (the loading page answers: nothing loaded yet)
                self.assertFalse(by_id["Other-8B"]["loaded"])
                self.assertEqual(by_id["Target-9B"]["context_length"], 65536)
                self.assertNotIn("context_length", by_id["Other-8B"])   # (N1: it names none - left out)
                again = json.loads(urllib.request.urlopen(base + "/v1/models?installed=1", timeout=10).read())
                self.assertEqual(again["data"], out["data"])            # (the 2 s cache: steady)
                # (P125m: the other half of a model switch - the page answers in "switching"; still nothing loaded)
                state_sw = LoadState("Target-9B", api_key="", port=0, config_path=str(d / "maya-target.json"),
                                     switching=True)
                httpd_sw = serve_loading(state_sw, port=0)
                try:
                    base_sw = f"http://127.0.0.1:{httpd_sw.server_address[1]}"
                    sw = json.loads(urllib.request.urlopen(base_sw + "/v1/models?installed=1", timeout=10).read())
                    self.assertFalse(any(m["loaded"] for m in sw["data"]))   # (switching: nothing loaded)
                    self.assertEqual(sw["data"][0]["id"], "Target-9B")
                finally:
                    httpd_sw.shutdown()
                    httpd_sw.server_close()
                state.fail(RuntimeError("the engine would not start"))
                failed = json.loads(urllib.request.urlopen(base + "/v1/models?installed=1", timeout=10).read())
                self.assertFalse(any(m["loaded"] for m in failed["data"]))   # (a failed load: nothing loaded)
                tgt = [m for m in failed["data"] if m["id"] == "Target-9B"][0]
                self.assertIn("the engine would not start", tgt["error"]["message"])
                self.assertNotIn("code", tgt["error"])                       # (no engine died, no schema problem)
                cap = json.loads(urllib.request.urlopen(base + "/capacity", timeout=10).read())
                self.assertEqual(tgt["error"], cap["error"])                 # (the one source)
            finally:
                httpd.shutdown()
                httpd.server_close()


# ------------------------------------------------------------------ the measured figures, end to end (step 4)

class FastEngine(MockEngine):
    """Answers fast with a long answer and reports the engine's own clock as its DONE does (the done block's
    figures) - the speed facts' end-to-end pin.  The answer's words are all different: the loop guard would
    otherwise end the repetition long before the answer's length."""

    def __init__(self, tok, n=250, decode_s=5.0):
        super().__init__(tok, " ".join(f"tok{i}" for i in range(n + 50)))
        self.n, self.decode_s = n, decode_s

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        n = min(self.n, max_new or self.n)
        t0 = time.time()
        for t in self.script[:n]:
            if cancel.is_set():
                return
            yield t
        self.last = {"generated": n, "decode_ms": (self.decode_s + time.time() - t0) * 1000,
                     "prompt_ms": len(ids) * 0.5, "reused": 0}


class SpeedFacts(unittest.TestCase):
    """A real request through the server fills the model's speed facts (PLAN-serve-capacity-145 step 4), and
    /capacity and the loaded entry say them - the same figures from the one source."""

    def setUp(self):
        os.environ.pop("SAGUARO_RESTART_ON_UPDATE", None)
        self.tok = ByteTokenizer()
        self.engine = FastEngine(self.tok)
        self.svc = make_service(self.engine, model_name="glm-5.3-flash")
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.svc.config_path = str(glm_cfg(self.d))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.gpus = mock.patch.object(M, "machine_gpus", return_value=[])
        self.gpus.start()

    def tearDown(self):
        self.gpus.stop()
        os.environ.pop("SAGUARO_RESTART_ON_UPDATE", None)
        self.svc._blocked_stop.set()
        if self.svc._blocked_watch is not None:
            self.svc._blocked_watch.join(timeout=5)
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def test_a_real_request_fills_the_facts(self):
        body = {"model": "glm-5.3-flash", "messages": [{"role": "user", "content": "x" * 4200}],
                "max_tokens": 300}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.assertEqual(r.status, 200)
            r.read()
        f = self.svc.speed_facts["glm-5.3-flash"]
        self.assertEqual(len(f["write"]), 1)
        self.assertAlmostEqual(f["write"][0], 250 / 5.0, delta=2)     # (250 tokens over ~5 s of decode)
        self.assertEqual(len(f["bpt"]), 1)
        self.assertTrue(0.5 < f["bpt"][0] < 2.0)                      # (the request as sent over its tokens)
        cap = json.loads(urllib.request.urlopen(self.base + "/capacity", timeout=10).read())
        self.assertEqual(cap["write_tps"], round(f["write"][0], 1))
        self.assertEqual(cap["bytes_per_token"], round(f["bpt"][0], 1))
        data = json.loads(urllib.request.urlopen(self.base + "/v1/models?installed=1", timeout=10).read())["data"]
        cur = [m for m in data if m["id"] == "glm-5.3-flash"][0]
        self.assertEqual((cur["write_tps"], cur["bytes_per_token"]), (cap["write_tps"], cap["bytes_per_token"]))


# ------------------------------------------------------------------ N2a: the start warning, through main()

WARN_WRAPPER = '''"""scratch: the real serve.server.main() with the mock engine (the N2a start-warning pin)."""
import os
import signal
import sys

for _name in ("SIGINT", "SIGHUP"):
    _sig = getattr(signal, _name, None)
    if _sig is not None:
        signal.signal(_sig, signal.SIG_DFL)

sys.path.insert(0, os.environ["W20_ROOT"])
import serve.server as S  # noqa: E402

sys.argv = ["server.py", "--engine", "mock", "--config", os.environ["W20_CFG"], "--port", os.environ["W20_PORT"]]
sys.exit(S.main())
'''


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StartWarning(unittest.TestCase):
    """N2a (the review of serve-key-rights-145, pinned here): the startup warning for a key with no "manage"
    right - one line per such key, named by its place or its "name", never the key - through the real main()."""

    def test_the_helper_one_line_per_unmanaged_key(self):
        lines = unmanaged_key_warnings([
            {"key": "k-plain", "manage": None, "name": "gateway"},
            {"key": "k-managed", "manage": "none", "name": "reader"},
            {"key": "k-nameless", "manage": None, "name": None},
        ])
        self.assertEqual(len(lines), 2)
        self.assertIn('api_key entry 1 (\'gateway\') has no "manage" right', lines[0])
        self.assertIn('api_key entry 3 has no "manage" right', lines[1])
        for line in lines:
            for key in ("k-plain", "k-managed", "k-nameless"):
                self.assertNotIn(key, line)              # (named by its place or name, never the key)

    def test_the_real_start_prints_them(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cfg = d / "maya-warn.json"
            cfg.write_text(json.dumps({"model_name": "Warn Fake 9B",
                                       "api_key": [{"key": "k-plain", "name": "gateway"},
                                                   {"key": "k-managed", "manage": "none", "name": "reader"}]}),
                           encoding="utf-8")
            wrapper = d / "wrapper.py"
            wrapper.write_text(WARN_WRAPPER, encoding="utf-8")
            port = free_port()
            e = dict(os.environ, W20_ROOT=str(ROOT), W20_CFG=str(cfg), W20_PORT=str(port),
                     SAGUARO_SERVER_LOG="0", SAGUARO_NOTES_DIR=str(d))
            e.pop("SAGUARO_SUPERVISOR", None)
            p = subprocess.Popen([sys.executable, str(wrapper)], env=e, cwd=str(ROOT),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                end = time.monotonic() + 60
                while time.monotonic() < end and p.poll() is None:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                            if r.status == 200:
                                break
                    except urllib.error.HTTPError as err:
                        if err.code != 503:
                            raise                        # (the page is up and says something else: let it fail)
                    except (urllib.error.URLError, ConnectionError, TimeoutError):
                        pass
                    time.sleep(0.15)
                p.kill()
                out = p.communicate(timeout=15)[0]
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=10)
        self.assertIn('[saguaro] warning: api_key entry 1 (\'gateway\') has no "manage" right', out)
        self.assertNotIn("entry 2", out)                  # (the managed key: no warning)
        self.assertNotIn("k-plain", out)                  # (the keys themselves never printed)
        self.assertNotIn("k-managed", out)


if __name__ == "__main__":
    unittest.main()