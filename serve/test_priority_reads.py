"""serve/test_priority_reads.py - P4 step 1: a third level "high" end to end.

The queue's three levels (high / normal / low) and their API field, header and per-key map already existed
(R122, 1.2.5); what step 1 adds is the model-id suffix an agent can set when it cannot set a request field:
"<model>:high" / ":normal" / ":low" carries the queue level on the model id (opencode's provider config, an
OpenAI-compatible client pointed at a model id).  These are the CPU tests for that: the suffix parse, the request
rewrite, and where the level it names sits in the precedence body > header > model-id > key > config.

    /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_priority_reads -v
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (  # noqa: E402
    ByteTokenizer, MockEngine, Service,
    apply_model_priority, model_priority_suffix, priority_reads_on,
    PRIORITY_HIGH, PRIORITY_NORMAL, PRIORITY_LOW,
)

CTX = 4096


def svc() -> Service:
    tok = ByteTokenizer()
    return Service(MockEngine(tok, "</think>\n\nhello", max_context=CTX), tok,
                   ChatTemplate(ROOT / "serve/chat_template.jinja"))


class ModelSuffix(unittest.TestCase):
    def test_each_level_off_the_id(self):
        self.assertEqual(model_priority_suffix("glm-5.3-flash:high"), ("glm-5.3-flash", PRIORITY_HIGH))
        self.assertEqual(model_priority_suffix("glm-5.3-flash:low"), ("glm-5.3-flash", PRIORITY_LOW))
        self.assertEqual(model_priority_suffix("glm-5.3-flash:normal"), ("glm-5.3-flash", PRIORITY_NORMAL))

    def test_case_insensitive(self):
        self.assertEqual(model_priority_suffix("Qwen3.8:HIGH")[1], PRIORITY_HIGH)
        self.assertEqual(model_priority_suffix("qwen:Low")[1], PRIORITY_LOW)

    def test_latest_is_not_a_priority(self):
        # ":latest" belongs to the model matcher, not to the queue level: the name and its absence of a level stand.
        self.assertEqual(model_priority_suffix("glm:latest"), ("glm:latest", None))
        self.assertEqual(model_priority_suffix("glm"), ("glm", None))
        self.assertEqual(model_priority_suffix(""), ("", None))
        self.assertEqual(model_priority_suffix(None), ("", None))

    def test_unknown_suffix_is_left_alone(self):
        # only the three words are read; anything else stays part of the model name (a quant or a tag).
        self.assertEqual(model_priority_suffix("glm:urgent"), ("glm:urgent", None))
        self.assertEqual(model_priority_suffix("glm:latest:high"), ("glm:latest", PRIORITY_HIGH))


class ApplyModelPriority(unittest.TestCase):
    def test_it_rewrites_the_model_and_stashes_the_level(self):
        req = {"model": "glm:high", "messages": []}
        self.assertEqual(apply_model_priority(req), PRIORITY_HIGH)
        self.assertEqual(req["model"], "glm")               # the loaded model still matches the bare name
        self.assertEqual(req["_priority_model"], PRIORITY_HIGH)

    def test_nothing_to_strip(self):
        req = {"model": "glm", "messages": []}
        self.assertIsNone(apply_model_priority(req))
        self.assertEqual(req, {"model": "glm", "messages": []})   # untouched

    def test_idempotent(self):
        req = {"model": "glm:low", "messages": []}
        apply_model_priority(req)
        req["model"] = "glm"                                # a later route re-runs it on the cleaned request
        self.assertEqual(apply_model_priority(req), PRIORITY_LOW)   # the level it found stays
        self.assertEqual(req["model"], "glm")               # and the name is not chopped twice

    def test_absent_model(self):
        self.assertIsNone(apply_model_priority({"messages": []}))
        self.assertIsNone(apply_model_priority({"model": None}))
        self.assertIsNone(apply_model_priority(None))


class Precedence(unittest.TestCase):
    """body "priority" > X-Saguaro-Priority header > a "glm:high" model id > the key's default > the config's
    default > normal; then the key's ceiling caps whatever came of it."""

    def setUp(self):
        self.svc = svc()

    def test_model_id_beats_key_and_config(self):
        req = {"model": "glm:high", "messages": [], "_key_priority": PRIORITY_LOW}
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_HIGH)          # the model id beats the key's default

    def test_header_beats_model_id(self):
        req = {"model": "glm:high", "messages": [], "_priority_header": "low"}
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_LOW)           # the header beats the model id

    def test_body_beats_model_id(self):
        req = {"model": "glm:low", "messages": [], "priority": "high"}
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_HIGH)          # the body beats the model id

    def test_model_id_strips_before_the_match(self):
        # check_request takes the suffix off so the loaded model still matches the id the client sent.
        req = {"model": "glm:high", "messages": []}
        self.svc.check_request(req)
        self.assertEqual(req["model"], "glm")
        self.assertEqual(req["_priority"], PRIORITY_HIGH)

    def test_ceiling_caps_a_model_high(self):
        req = {"model": "glm:high", "messages": [], "_key_max_priority": PRIORITY_LOW}
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_LOW)           # a ceiling caps a model-id "high" too

    def test_no_suffix_is_unchanged(self):
        req = {"model": "glm", "messages": []}
        self.svc.check_request(req)
        self.assertEqual(req["_priority"], PRIORITY_NORMAL)


class PriorityReadsFlag(unittest.TestCase):
    def test_default_off(self):
        self.assertFalse(priority_reads_on({}))

    def test_on_words(self):
        for v in ("1", "on", "TRUE", "yes", " On "):
            self.assertTrue(priority_reads_on({"SAGUARO_PRIORITY_READS": v}), v)

    def test_off_words(self):
        for v in ("0", "off", "false", "no", "", "  "):
            self.assertFalse(priority_reads_on({"SAGUARO_PRIORITY_READS": v}), v)


if __name__ == "__main__":
    unittest.main()
