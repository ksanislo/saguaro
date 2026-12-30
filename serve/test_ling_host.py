"""serve/test_ling_host.py - a saguaro-ling config over the model host (serve/families/ling.py).  CPU only.

The translation's whole story is checked here: every setting the setup writes (and the ones a hand-written config
may carry) is translated, the host's own way, or refused by name - never dropped in silence.  The switch's default
(PLAN-ling-server-144 step 1: saguaro-ling until the card tests pass; one constant flips it), the carries marker
(app/model_host/main.cpp's line, read from the file), and the two server-side parity points the host path needs
(the family's sampling defaults, and no live Turbo for Ling) follow.  The last class moves the whole server onto
the host with SAGUARO_LING_HOST=1 and the toy host standing in for saguaro-model: it refuses the Ling family by
name, and that refusal is the proof the host - not saguaro-ling - was asked to serve (it skips without
MODEL_HOST_TEST_TOY, as serve/test_model_host.py's do).
"""
from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import model_host, server  # noqa: E402
from serve.families import ling  # noqa: E402

TOY = os.environ.get("MODEL_HOST_TEST_TOY")

# what the setup writes for a Maya-S on one card (write_config_ling), and what a hand-written config may add
ARGS = ["--serve", "--gguf", "/m/ling-3.2-air.gguf", "--max-context", "262144", "--kv", "fp16",
        "--drafting", "auto", "--cal-file", "/m/saguaro-ling/ling-calibration.txt",
        "--restore-dir", "/m/saguaro-ling/restore-points"]


def config(**more):
    """A Ling config in a folder of its own with a saguaro-model beside the engine (host_exe finds it there)."""
    d = Path(tempfile.mkdtemp())
    (d / "saguaro-ling").write_bytes(b"x")
    (d / "saguaro-model").write_bytes(b"x " + ling.CARRIES)
    cfg = {"exe": str(d / "saguaro-ling"), "backend": "cuda", "gpu": [0], "args": list(ARGS),
           "tokenizer": "/m/saguaro-ling/tokenizer", "model_name": "Ling-3.2-air", "installer": {"family": "ling"},
           **more}
    return cfg


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class LingHostTranslation(unittest.TestCase):
    def convert(self, cfg, args=None):
        return ling.to_host(cfg, ARGS if args is None else args)

    def test_the_production_shape(self):
        out = self.convert(config())
        line = model_host.host_args(out)
        for flag, value in (("--family", "ling"), ("--pack", "/m/ling-3.2-air.gguf"), ("--devices", "0"),
                            ("--max-context", "262144"), ("--kv", "f16"),
                            ("--draft", "3"),   # (ARGS' --drafting auto -> the host's draft: the family's ceiling,
                                                #  kWindow - 1; the scheduler drafts at any number > 0, capped there)
                            ("--session-dir", "/m/saguaro-ling/host")):
            self.assertEqual(line[line.index(flag) + 1], value, flag)
        # (two-chats-default-144: the production shape carries no --parallel, so the port leaves the key out and
        # the host's own default decides - two chats where the plan has room for two at the full context, else one)
        self.assertNotIn("parallel", out)
        self.assertNotIn("--parallel", line)
        self.assertTrue(model_host.is_model_host(out))
        self.assertNotIn("args", out)                       # (the host's flags are the config's keys)
        self.assertEqual(out["env"][ling.SWITCH], "1")
        self.assertEqual(out["env"]["LING_CAL_FILE"], "/m/saguaro-ling/ling-calibration.txt")
        self.assertEqual(out["gpu"], [0])                   # (the physical cards stay for the server's child_env)

    def test_every_setting_the_setup_writes_is_accounted_for(self):
        """(PLAN-ling-server-144 step 1: every old setting translated or refused BY NAME, never dropped in silence.)
        The setup's own flags (write_config_ling) and the kept ones (LING_KEPT_FLAGS) all land in one of the four."""
        out = self.convert(config(), ARGS + [
            "--gpus", "0,1", "--parallel", "4", "--reserve-gb", "2.0", "--profile", "/r/expert-profile-ling32.bin",
            "--restore-dir-max-mb", "2048"])
        self.assertEqual(out["devices"], [0, 1])
        self.assertEqual(out["parallel"], 4)
        self.assertEqual(out["env"]["LING_PROFILE"], "/r/expert-profile-ling32.bin")
        notes = "; ".join(out["host_notes"])
        for flag in ("--serve", "--reserve-gb", "--restore-dir"):
            self.assertIn(flag, notes, flag)
        self.assertIn("D-060", notes)                       # (step 4: the old saves are dropped, said in one line)

    def test_the_kv_both_ways_and_the_context(self):
        self.assertEqual(self.convert(config(), ["--gguf", "/m/l.gguf", "--kv", "q8"])["kv"], "q8")
        self.assertEqual(self.convert(config(), ["--gguf", "/m/l.gguf", "--kv", "FP16"])["kv"], "f16")
        with self.assertRaises(ValueError):
            self.convert(config(), ["--gguf", "/m/l.gguf", "--kv", "int8"])
        self.assertEqual(self.convert(config(), ["--gguf", "/m/l.gguf", "--ctx", "8192"])["max_context"], 8192)
        self.assertNotIn("kv", self.convert(config(), ["--gguf", "/m/l.gguf"]))   # (absent: the host's f16 default)

    def test_the_engine_reads_its_calibration_and_profile_from_the_environment(self):
        out = self.convert(config(), ["--gguf", "/m/l.gguf", "--cal-file", "/c/cal.txt", "--profile", "/p/prof.bin"])
        self.assertEqual(out["env"]["LING_CAL_FILE"], "/c/cal.txt")
        self.assertEqual(out["env"]["LING_PROFILE"], "/p/prof.bin")
        out = self.convert(config(), ["--gguf", "/m/l.gguf", "--no-profile"])
        self.assertEqual(out["env"]["LING_PROFILE"], "")    # (an empty path loads no profile)

    def test_the_hosts_own_way_is_said_not_dropped(self):
        out = self.convert(config(), ["--gguf", "/m/ling-3.2-air.gguf", "--serve", "--reserve-gb", "2.0",
                                      "--prefill-chunk", "512", "--offload", "auto",
                                      "--lookahead", "off", "--drafting", "off", "--no-ep", "--no-direct",
                                      "--no-auto-sort-gpus", "--pin-ram-gib", "4", "--temp", "0.7"])
        notes = dict(n.split(": ", 1) for n in out["host_notes"] if ": " in n)
        for flag in ("--serve", "--reserve-gb", "--prefill-chunk", "--offload auto", "--lookahead off",
                     "--drafting off", "--no-ep", "--no-direct", "--no-auto-sort-gpus", "--pin-ram-gib", "--temp"):
            self.assertIn(flag, notes, flag)

    def test_what_the_host_does_not_do_is_refused_by_name(self):
        # (unit 4: --drafting mtp / --spec-k / --mtp are translated now, not refused - LingHostDrafting below pins
        #  them.  ports-hip-paths-144 step 2: --ram-cap-gib is translated now too (the host's "expert_ram_gib" -
        #  test_the_ram_cap_gib_below).  What is still refused: the lookup drafter the host does not carry, and an
        #  unknown --drafting value.)
        for extra, flag in ((["--mmi1", "/m/i.mmi1"], "--mmi1"), (["--image", "/m/i.png"], "--image"),
                            (["--vision-dump-emb", "/m/emb.bin"], "--vision-dump-emb"), (["--tp", "2"], "--tp"),
                            (["--drafting", "maybe"], "--drafting"),
                            (["--lookahead", "on"], "--lookahead"), (["--lookup", "1"], "--lookup"),
                            (["--layer-split", "18,32"], "--layer-split"), (["--offload", "cpu"], "--offload"),
                            (["--cpu-threads", "8"], "--cpu-threads"), (["--expert-vram-gib", "4"], "--expert-vram-gib"),
                            (["--prompt", "hi"], "--prompt"), (["--weird"], "--weird")):
            with self.subTest(flag=flag):
                with self.assertRaises(ValueError) as cm:
                    self.convert(config(), ["--gguf", "/m/l.gguf"] + extra)
                self.assertIn(flag, str(cm.exception))

    def test_the_ram_cap_gib_becomes_the_hosts_expert_ram_cap(self):
        # (ports-hip-paths-144 step 2: the setup's RAM answer (--ram-cap-gib, saguaro.py's ling_ram_question) is the
        #  old engine's cap on its RAM expert tier.  The host's plan sizes that store and the config's cap has a key
        #  there now: "expert_ram_gib" -> host_main.cpp's --expert-ram-gib, which caps the family's ask
        #  (host_plan.hpp's cap_expert_ram); the plan grants what the room leaves and models/ling/ling_host.cu:170
        #  hands the grant to the engine as its ram_cap_gib.  The note says so at the load; a bad value is named.)
        out = self.convert(config(), ["--gguf", "/m/l.gguf", "--ram-cap-gib", "12"])
        self.assertEqual(out["expert_ram_gib"], 12.0)
        notes = "; ".join(out["host_notes"])
        self.assertIn("--ram-cap-gib", notes)
        self.assertIn("expert_ram_gib", notes)
        line = model_host.host_args(out)
        self.assertEqual(line[line.index("--expert-ram-gib") + 1], "12.0")
        # the flag is a known new one: an older host drops it with a line, never dies on it (known_args)
        self.assertIn("--expert-ram-gib", model_host.NEW_FLAGS)
        # a value the host cannot read is refused by name, and a negative one too
        for bad in ("abc", "-4"):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as cm:
                self.convert(config(), ["--gguf", "/m/l.gguf", "--ram-cap-gib", bad])
            self.assertIn("--ram-cap-gib", str(cm.exception))
        # a missing value: named, as the engine's parse would not have one either
        with self.assertRaises(ValueError) as cm:
            self.convert(config(), ["--gguf", "/m/l.gguf", "--ram-cap-gib"])
        self.assertIn("--ram-cap-gib", str(cm.exception))
        # absent: no key, the host's own room governs (the behaviour before the key existed)
        self.assertNotIn("expert_ram_gib", self.convert(config()))

    def test_the_engine_environment_goes_along_and_the_old_loops_is_named(self):
        out = self.convert(config(env={"SAGUARO_LING_ELASTIC_KV": "0", "SAGUARO_LING_READ_PIECE": "64",
                                       "SAGUARO_LING_RESTORE_BG": "1"}))
        self.assertEqual(out["env"]["SAGUARO_LING_ELASTIC_KV"], "0")   # (the engine reads it wherever it runs)
        self.assertEqual(out["host_ignored"], ["SAGUARO_LING_READ_PIECE", "SAGUARO_LING_RESTORE_BG"])

    def test_the_short_spelling_and_a_missing_value(self):
        out = ling.to_host(config(), ["-m", "/m/l.gguf"])
        self.assertEqual(out["pack"], "/m/l.gguf")
        with self.assertRaises(ValueError):
            ling.to_host(config(), ["--gguf"])            # (no value: the engine's parse would not have one either)

    def test_the_picture_tower_and_vision_off(self):
        """(ling-pictures-144 unit 5: --mmproj names the tower file the host loads; --vision off turns pictures
        off - the old program's --vision off clears the mmproj path too, src/ling/ling_main.cu:2905.  The host
        config carries the tower as its "mmproj" key, which serve/model_host.py passes to saguaro-model as
        --mmproj, and the host loads Ling's tower from it.)"""
        out = ling.to_host(config(), ["--gguf", "/m/l.gguf", "--mmproj", "/m/mm.gguf"])
        self.assertEqual(out["mmproj"], "/m/mm.gguf")
        self.assertNotIn("--vision off", "; ".join(out["host_notes"]))    # (pictures on: nothing said)
        # --vision off: the host serves no pictures, the mmproj does not go along, and the start says so
        for v in ("off", "0"):
            out = ling.to_host(config(), ["--gguf", "/m/l.gguf", "--mmproj", "/m/mm.gguf", "--vision", v])
            self.assertNotIn("mmproj", out)
            self.assertIn("--vision off", "; ".join(out["host_notes"]))
        # no --mmproj: the host serves no pictures for this start, and the config carries no tower
        self.assertNotIn("mmproj", ling.to_host(config(), ["--gguf", "/m/l.gguf"]))
        # --vision with a value the host does not read, or without its value: refused by name
        with self.assertRaises(ValueError):
            ling.to_host(config(), ["--gguf", "/m/l.gguf", "--vision", "on"])
        with self.assertRaises(ValueError):
            ling.to_host(config(), ["--gguf", "/m/l.gguf", "--vision"])

    def test_a_repeated_flag_takes_its_last_value_wherever_it_stood(self):
        """(REVIEW-RESULT-ling-joined-144 N2: take() reads the flags in the args' order, so a repeated flag must
        ride at its last position with its last value - the engine's sequential parse ends there.)"""
        out = ling.to_host(config(), ["--gguf", "/m/first.gguf", "--ctx", "8192", "--gguf", "/m/last.gguf"])
        self.assertEqual(out["pack"], "/m/last.gguf")
        self.assertEqual(out["max_context"], 8192)


class LingHostDrafting(unittest.TestCase):
    """(unit 4 / PLAN-ling-joined-144 question 4: the engine's MTP drafter is on the model host now, so the old
    drafting settings are translated to the host's "draft" instead of refused by name.  The host's "draft": 0 offers
    none, a number its window clamps to kWindow - 1 - and a value <= 0 turns drafting OFF outright (the scheduler's
    max_draft > 0 gate, runtime/sched/src/host_loop.cpp), so the old program's "drafts by the engine's own window"
    (-1, auto/on/mtp/1) maps to the family's ceiling 3: the loop caps the width at the drafter's own most and the
    plan books 1 + draft cells a row, so 3 matches the engine's window exactly.  The width is fixed at that number -
    Ling's drafter does not weigh it per step (width_by_cost false) - and the notes say what the host really does.
    With none of the settings the host's own default (0) stands: the old program's default for this model, which
    serve/models.py's ling_draft_of also reads as "none".)"""

    def convert(self, args):
        return ling.to_host(config(), ["--gguf", "/m/l.gguf"] + args)

    def test_every_drafting_on_setting_offers_drafts_the_host_actually_runs(self):
        """(REVIEW-RESULT-ling-joined-144 F1: the host's scheduler reads every --draft <= 0 as drafting OFF
        (runtime/sched/src/host_loop.cpp's max_draft > 0 gate), so every setting the old program had draft must
        translate to a number > 0 - this fails on the old -1 mapping, which silently turned drafting off.)"""
        for extra in (["--drafting", "auto"], ["--drafting", "on"], ["--drafting", "mtp"], ["--drafting", "1"],
                      ["--spec-k", "auto"], ["--spec-k", "3"]):
            with self.subTest(extra=extra):
                self.assertGreater(self.convert(extra)["draft"], 0)

    def test_drafting_mtp_on_and_one_offer_the_family_ceiling(self):
        for v in ("mtp", "on", "1"):
            with self.subTest(v=v):
                self.assertEqual(self.convert(["--drafting", v])["draft"], ling.DRAFT_MAX)

    def test_drafting_auto_drafts_at_the_ceiling_and_says_what_the_host_does(self):
        out = self.convert(["--drafting", "auto"])
        self.assertEqual(out["draft"], ling.DRAFT_MAX)
        note = next(n for n in out["host_notes"] if n.startswith("--drafting auto:"))
        self.assertIn("the width is fixed", note)          # (the host does not weigh it per step for Ling)
        self.assertNotIn("DraftWidth", note)
        self.assertIn("no one-start measurement", note)    # (auto's measurement is not the host's to run)

    def test_drafting_off_none_and_zero_offer_none(self):
        for v in ("off", "none", "0"):
            with self.subTest(v=v):
                self.assertEqual(self.convert(["--drafting", v])["draft"], 0)

    def test_an_unknown_drafting_value_is_refused_by_name(self):
        with self.assertRaises(ValueError):
            self.convert(["--drafting", "maybe"])

    def test_spec_k_becomes_the_hosts_draft(self):
        self.assertEqual(self.convert(["--spec-k", "3"])["draft"], 3)
        self.assertEqual(self.convert(["--spec-k", "1"])["draft"], 1)
        self.assertEqual(self.convert(["--spec-k", "0"])["draft"], 0)
        self.assertEqual(self.convert(["--spec-k", "auto"])["draft"], ling.DRAFT_MAX)
        self.assertEqual(self.convert(["--spec-k", "-1"])["draft"], 0)   # (the engine clamps a negative to 0)

    def test_spec_k_over_the_ceiling_is_clamped_as_the_old_program_clamped_at_parse(self):
        """(REVIEW-RESULT-ling-joined-144 N1: the old program clamped --spec-k to kMaxWin - 1 at parse
        (src/ling/ling_main.cu's max(0, min(kMaxWin - 1, atoi))); the host's plan books 1 + draft cells a row while
        the loop caps the width at 3, so an unclamped number would book cells the host never drafts with.)"""
        out = self.convert(["--spec-k", "512"])
        self.assertEqual(out["draft"], ling.DRAFT_MAX)
        note = next(n for n in out["host_notes"] if n.startswith("--spec-k 512:"))
        self.assertIn("clamps 512", note)                 # (the clamp is said, not done in silence)
        self.assertEqual(self.convert(["--spec-k", "4"])["draft"], ling.DRAFT_MAX)

    def test_the_last_of_drafting_and_spec_k_wins_as_the_engine_parse_takes_the_last(self):
        self.assertEqual(self.convert(["--spec-k", "2", "--drafting", "off"])["draft"], 0)
        self.assertEqual(self.convert(["--drafting", "off", "--spec-k", "2"])["draft"], 2)

    def test_a_repeated_flag_takes_its_last_as_the_engine_parse_takes_the_last(self):
        """(REVIEW-RESULT-ling-joined-144 N2: options() folded a repeated flag into a single entry at its FIRST
        position, so --spec-k 2 --drafting off --spec-k 3 translated to draft 0 while the old engine's sequential
        parse ends at 3 (src/ling/ling_main.cu).  A repeat now rides at its last position with its last value.)"""
        self.assertEqual(self.convert(["--spec-k", "2", "--drafting", "off", "--spec-k", "3"])["draft"], 3)
        self.assertEqual(self.convert(["--drafting", "off", "--drafting", "on"])["draft"], ling.DRAFT_MAX)
        self.assertEqual(self.convert(["--drafting", "on", "--drafting", "off"])["draft"], 0)

    def test_mtp_alone_keeps_the_hosts_default_the_old_program_s_own_default(self):
        # (the old program with --mtp alone leaves spec-k at 0 - it loads the block, it drafts nothing; the host
        #  loads the block by default and so keeps its own default of none)
        out = self.convert(["--mtp"])
        self.assertNotIn("draft", out)
        self.assertTrue(any(n.startswith("--mtp:") for n in out["host_notes"]))

    def test_mtp_check_and_the_confidence_cuts_are_said_not_dropped(self):
        out = self.convert(["--mtp-check", "--draft-floor", "0.5", "--draft-cum", "0.25"])
        notes = "; ".join(out["host_notes"])
        for frag in ("--mtp-check", "--draft-floor", "--draft-cum"):
            self.assertIn(frag, notes)
        self.assertNotIn("draft", out)

    def test_with_no_drafting_setting_the_hosts_default_stands(self):
        self.assertNotIn("draft", self.convert([]))       # (the host's own default: 0, none - the old program's)

    def test_lookahead_and_lookup_on_are_still_refused_and_off_is_said(self):
        for extra in (["--lookahead", "on"], ["--lookup", "1"]):
            with self.subTest(extra=extra):
                with self.assertRaises(ValueError):
                    self.convert(extra)
        out = self.convert(["--lookahead", "off", "--lookup", "0"])
        self.assertTrue(any("lookup" in n for n in out["host_notes"]))
        self.assertNotIn("draft", out)


@mock.patch.object(sys, "platform", "linux")   # (the rule of a card's host: a Mac has its own)
class LingHostSwitch(unittest.TestCase):
    def test_the_default_is_the_host_on_one_or_two_nvidia_cards(self):
        d = Path(tempfile.mkdtemp())
        (d / "saguaro-ling").write_bytes(b"x")
        (d / "saguaro-model").write_bytes(b"x " + ling.CARRIES)
        env = {k: v for k, v in os.environ.items() if k != ling.SWITCH}
        for backend, cards, system, want in (("cuda", [0], "linux", True), ("cuda", 0, "linux", True), ("cuda", [0, 1], "linux", True),
                                             ("cuda", [0, 1, 2, 3], "linux", False), ("cuda", "0,1", "linux", True), ("cuda", "0,1,2", "linux", False), ("hip", [0], "linux", False), ("cuda", [0], "win32", False)):
            cfg = {"exe": str(d / "saguaro-ling"), "backend": backend, "gpu": cards, "args": list(ARGS), "installer": {"family": "ling"}}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(sys, "platform", system):
                self.assertEqual(ling.wanted(cfg), want, (backend, cards, system))
                self.assertTrue(ling.wanted(dict(cfg, env={ling.SWITCH: "1"})))
                self.assertFalse(ling.wanted(dict(cfg, env={ling.SWITCH: "0"})))

    def test_the_switch_in_the_config_or_the_shell(self):
        cfg = config(env={ling.SWITCH: "1"})
        self.assertTrue(ling.wanted(cfg))
        self.assertEqual(ling.switch(config(env={ling.SWITCH: "0"})), "0")
        self.assertEqual(ling.switch(config(env={ling.SWITCH: "yes"})), "0")   # (anything not 1 is 0)
        with mock.patch.dict(os.environ, {ling.SWITCH: "1"}):
            self.assertTrue(ling.wanted(config()))

    def test_not_a_ling_config_is_never_moved(self):
        for exe in ("/i/build/saguaro-glm", "/i/build/saguaro-ik2", "/i/build/qfn/saguaro-qfn"):
            self.assertFalse(ling.wanted({"exe": exe, "args": [], "backend": "cuda"}), exe)
        self.assertFalse(ling.wanted(config(backend="metal")))

    def test_the_one_constant_flips_it_where_the_host_carries_the_family(self):
        d = Path(tempfile.mkdtemp())
        (d / "saguaro-ling").write_bytes(b"x")
        host = d / "saguaro-model"
        cfg = {"exe": str(d / "saguaro-ling"), "backend": "cuda", "gpu": [0], "args": list(ARGS),
               "installer": {"family": "ling"}}
        host.write_bytes(b"no marker here")
        with mock.patch.object(ling, "DEFAULT_HOST", True):
            self.assertFalse(ling.wanted(cfg))
            host.write_bytes(b"x " + ling.CARRIES)
            self.assertTrue(ling.wanted(cfg))

    def test_carries_ling_reads_the_file(self):
        d = Path(tempfile.mkdtemp())
        bare = d / "saguaro-model"
        bare.write_bytes(b"ELF not carrying anything")
        self.assertFalse(ling.carries_ling(bare))
        full = d / "saguaro-model-full"
        full.write_bytes(b"ELF " + ling.CARRIES + b" rest")
        self.assertTrue(ling.carries_ling(full))
        self.assertFalse(ling.carries_ling(d / "nowhere"))

    def test_the_marker_is_in_the_hosts_source(self):
        """(serve/families/ling.py's CARRIES and app/model_host/main.cpp's line are one contract.)"""
        src = (ROOT / "app" / "model_host" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn(ling.CARRIES.decode(), src)
        self.assertIn("SAGUARO_HOST_LING", src)

    def test_served_refuses_to_start_rather_than_fall_back_when_asked(self):
        cfg = config(env={ling.SWITCH: "1"}, args=list(ARGS) + ["--tp", "2"])
        with self.assertRaises(ValueError):
            ling.served(cfg, cfg["args"])

    def test_the_asked_host_without_the_family_is_refused_before_anything_launches(self):
        """(small-fixes2-144 item 5's rule, Ling's own served(): SAGUARO_LING_HOST=1 where the installed
        saguaro-model does not carry the family - a 1.4.3 host, or one built without -DSAGUARO_HOST_LING=ON - is
        refused here in plain words, with the way back beside it (serve/server.py's ap.error), rather than started
        to fail inside the engine ("no family 'ling' is registered").  update-from-143-144 step 2: a failed update
        build leaves the host from before in place, and this is the line that install then gets.)"""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        (d / "saguaro-ling").write_bytes(b"x")
        (d / "saguaro-model").write_bytes(b"ELF not carrying the family")
        cfg = {"exe": str(d / "saguaro-ling"), "backend": "cuda", "gpu": [0], "args": list(ARGS),
               "installer": {"family": "ling"}, "env": {ling.SWITCH: "1"}}
        with mock.patch.object(sys, "platform", "linux"):
            with self.assertRaises(ValueError) as cm:
                ling.served(cfg, cfg["args"])
        self.assertIn(ling.SWITCH, str(cm.exception))
        self.assertIn("not built with the ling family", str(cm.exception))
        self.assertIn(str(d / "saguaro-model"), str(cm.exception))
        # (and the way back the server's ap.error puts beside it)
        self.assertIn(ling.SWITCH + "=0", ling.WAY_BACK)
        # (no host at all: host_exe's own plain ValueError, the switch named and the way to repair)
        (d / "saguaro-model").unlink()
        with mock.patch.object(sys, "platform", "linux"):
            with self.assertRaises(ValueError) as cm2:
                ling.served(cfg, cfg["args"])
        self.assertIn(ling.SWITCH, str(cm2.exception))

    def test_served_says_why_when_the_host_cannot(self):
        cfg = config(args=list(ARGS) + ["--tp", "2"])   # (DEFAULT_HOST below: wanted where carried)
        with mock.patch.object(ling, "DEFAULT_HOST", True):
            out, why = ling.served(cfg, cfg["args"])
        self.assertIs(out, cfg)
        self.assertIn("--tp", why)

    def test_host_exe_finds_the_hosts_own(self):
        cfg = config()
        self.assertEqual(ling.host_exe(cfg), str(Path(cfg["exe"]).parent / "saguaro-model"))
        self.assertEqual(ling.host_exe(config(host_exe="/elsewhere/saguaro-model")), "/elsewhere/saguaro-model")
        d = Path(tempfile.mkdtemp())
        (d / "saguaro-ling").write_bytes(b"x")
        with self.assertRaises(ValueError) as cm:
            ling.host_exe({"exe": str(d / "saguaro-ling")})
        self.assertIn(ling.SWITCH, str(cm.exception))


class LingHostSavedChats(unittest.TestCase):
    """(update-from-143-144 step 3: saguaro-ling's saved chats on the model host.  The host IGNORES the old
    .lingrp restore points - never reads them, never fails on them, and says so in one plain line at the start
    (D-060: saves are a cache) - and keeps its own conversation store in a folder beside them, under the host's
    own size cap (the session cap: the disk's figures less what is kept free, --session-gib /
    --session-keep-free-gb; the old engine's --restore-dir-max-mb is named in the line, never applied)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        (self.tmp / "saguaro-ling").write_bytes(b"x")
        (self.tmp / "saguaro-model").write_bytes(b"x " + ling.CARRIES)
        self.restore = self.tmp / "restore-points"
        self.restore.mkdir()
        (self.restore / "chat-1.lingrp").write_bytes(b"old saved conversation")
        (self.restore / "chat-2.lingrp").write_bytes(b"another one")

    def cfg(self, **more):
        return {"exe": str(self.tmp / "saguaro-ling"), "backend": "cuda", "gpu": [0],
                "args": ["--serve", "--gguf", str(self.tmp / "L.gguf"), "--restore-dir", str(self.restore),
                         "--restore-dir-max-mb", "2048"],
                "installer": {"family": "ling"}, **more}

    def test_the_old_saved_chats_are_ignored_not_read_nor_failed(self):
        cfg = self.cfg()
        before = {p.name: p.read_bytes() for p in sorted(self.restore.iterdir())}
        out = ling.to_host(cfg, cfg["args"])
        # (the host's command line carries no --restore-dir: the old folder is never handed to it, so nothing
        #  there is read and nothing there can fail the start)
        line = model_host.host_args(out)
        self.assertNotIn("--restore-dir", line)
        # (the conversion reads nothing and changes nothing there: the chats are as they were - a rollback to
        #  saguaro-ling finds them untouched)
        self.assertEqual({p.name: p.read_bytes() for p in sorted(self.restore.iterdir())}, before)
        # (and the start says so, in one plain line: ignored, not lost - D-060)
        notes = "; ".join(out["host_notes"])
        self.assertIn("not read on the model host", notes)
        self.assertIn("D-060", notes)
        self.assertIn(str(self.restore), notes)
        self.assertIn("--restore-dir-max-mb 2048", notes)   # (the old engine's cap is named, not applied)

    def test_the_hosts_own_store_is_a_folder_beside_and_its_cap_the_hosts(self):
        cfg = self.cfg()
        out = ling.to_host(cfg, cfg["args"])
        # (the host's session folder: <model folder>/saguaro-ling/host, a sibling of the old restore-points)
        store = str(self.tmp / "saguaro-ling" / "host")
        self.assertEqual(out["session_dir"], store)
        line = model_host.host_args(out)
        self.assertEqual(line[line.index("--session-dir") + 1], store)
        # (a config's own session_dir wins, and the cap keys ride as the host's flags: the host's cap is its
        #  session cap - the disk's free space less what is kept free, app/model_host/host_main.cpp's defaults -
        #  never the old engine's --restore-dir-max-mb)
        out2 = ling.to_host(self.cfg(session_dir="/s/elsewhere", session_gib=8, session_keep_free_gb=20), cfg["args"])
        line2 = model_host.host_args(out2)
        self.assertEqual(line2[line2.index("--session-dir") + 1], "/s/elsewhere")
        self.assertEqual(line2[line2.index("--session-gib") + 1], "8")
        self.assertEqual(line2[line2.index("--session-keep-free-gb") + 1], "20")


class LingHostServerParity(unittest.TestCase):
    def test_the_familys_sampling_defaults_reach_the_host_path(self):
        """(the host branch reads HOST_DEFAULTS_KEY where the line branch reads model_defaults: Ling's row must be
        the model's own numbers, temperature 1.0 / top_p 0.95 / top_k 20 - tools/maya_quants.py's MODEL_DEFAULTS.)"""
        cfg = {"engine": "model-host", "exe": "/i/build/saguaro-model", "family": "ling"}
        self.assertEqual(server.host_sampling_defaults(cfg), {"temperature": 1.0, "top_p": 0.95, "top_k": 20})

    def test_ling_has_no_live_turbo_on_the_host_either(self):
        """(NO_LIVE_TURBO is keyed by family; the host's engine_kind is "host:<family>" - Ling's engine has no
        Turbo wherever it runs, and the page must say so on the host path too.)"""
        for kind, want in (("ling", "Ling-3.2-air"), ("host:ling", "Ling-3.2-air"), ("host:glimmer", None),
                           ("host:qfn", None), ("glm", None)):
            self.assertEqual(server.Service.no_live_turbo(
                SimpleNamespace(engine_kind=kind, engine=None, model_name_pretty=None)), want, kind)


class LingHostSamplingParity(unittest.TestCase):
    """(PLAN-ling-server-144 step 2: sampling the same as saguaro-ling's through the server.  The host's bgen
    sampling table (serve/model_host.py's _sampling_kv) mirrors the line driver's GEN keys (StrataEngine.
    sampling_keys, serve/server.py) - the same key names, the same top_k cap of 64, the same penalty window; a
    drift between the two would move an answer on one path and not the other.)"""

    CORE = ("temperature", "top_p", "top_k", "min_p", "penalty_repeat", "penalty_freq", "penalty_present",
            "penalty_last_n", "seed")

    def line(self, sampling):
        """sampling_keys' GEN line as {key: number}, the core sampling keys only."""
        out = {}
        for w in server.StrataEngine.sampling_keys(sampling).split():
            k, _, v = w.partition("=")
            if k in self.CORE:
                out[k] = float(v)
        return out

    def host(self, sampling):
        return {k: float(v) for k, v in model_host._sampling_kv(sampling, ()).items() if k in self.CORE}

    def test_the_sampled_request_encodes_the_same(self):
        s = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05, "seed": 7}
        self.assertEqual(self.line(s), self.host(s))
        self.assertEqual(self.host(s), {"temperature": 1.0, "top_p": 0.95, "top_k": 20.0, "min_p": 0.05, "seed": 7.0})

    def test_the_top_k_cap_agrees(self):
        for tk, want in ((0, 64), (50, 50), (100, 64), (1, 1)):
            s = {"temperature": 0.8, "top_k": tk}
            self.assertEqual(self.line(s)["top_k"], want, tk)
            self.assertEqual(self.host(s)["top_k"], want, tk)

    def test_the_penalty_window_agrees(self):
        pen = {"repetition_penalty": 1.1}
        for pln, want in ((-1, server.PENALTY_WINDOW_MAX), (128, 128), (None, 64), (5, 5)):
            s = {**pen, "temperature": 0.8, "penalty_last_n": pln}
            self.assertEqual(self.line(s).get("penalty_last_n"), want, pln)
            self.assertEqual(self.host(s).get("penalty_last_n"), want, pln)
            self.assertEqual(self.line(s).get("penalty_repeat"), 1.1, pln)
            self.assertEqual(self.host(s).get("penalty_repeat"), 1.1, pln)

    def test_penalty_last_n_zero_sends_no_penalty_on_either(self):
        """(docs/SETTINGS.md: penalty_last_n 0 is "no penalties at all".  The line driver sends no penalty key for
        it - and before ling-server-144 step 2 the host's table sent the penalty over its 64 default, a request the
        two paths answered differently.  Both now send none.)"""
        s = {"temperature": 0.8, "repetition_penalty": 1.1, "frequency_penalty": 0.5, "penalty_last_n": 0}
        self.assertNotIn("penalty_repeat", self.line(s))
        self.assertNotIn("penalty_last_n", self.line(s))
        self.assertNotIn("penalty_repeat", self.host(s))
        self.assertNotIn("penalty_last_n", self.host(s))
        self.assertNotIn("penalty_freq", self.host(s))
        # ... while a window the request names still goes out on both
        s2 = {**s, "penalty_last_n": 64}
        self.assertEqual(self.line(s2)["penalty_last_n"], 64)
        self.assertEqual(self.host(s2)["penalty_last_n"], 64)

    def test_greedy_is_greedy_on_both(self):
        # the line driver says temperature=0; the host's table leaves temperature out ("no temperature = greedy") -
        # and neither sends the sampled path's top_p / top_k / min_p with it
        self.assertEqual(self.line({"temperature": 0}), {"temperature": 0.0})
        self.assertEqual(self.host({"temperature": 0}), {})
        self.assertEqual(self.line({}), self.host({}))
        for s in ({"temperature": 0, "top_p": 0.9, "top_k": 30}, {"top_p": 0.9, "top_k": 30}):
            self.assertNotIn("top_p", self.host(s))
            self.assertNotIn("top_k", self.host(s))


@unittest.skipUnless(TOY and Path(TOY).exists(), "MODEL_HOST_TEST_TOY names no built saguaro-model-toy")
class LingHostWiring(unittest.TestCase):
    def test_the_server_moves_a_ling_config_onto_the_host(self):
        """SAGUARO_LING_HOST=1: the server translates the saguaro-ling config and starts the model host with it.
        The toy host with the Ling marker appended stands in for saguaro-model: it refuses the Ling family by name - and that refusal, in the
        load's own words, is the proof the host (not saguaro-ling) was asked to serve.  Without serve/server.py's
        wiring this start would reach for the config's saguaro-ling instead and never say the host's line."""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, ignore_errors=True)
        host = d / "saguaro-model"
        host.write_bytes(Path(TOY).read_bytes() + b" " + ling.CARRIES)   # (an ELF keeps running with bytes after it)
        os.chmod(host, 0o755)
        cfg = {"exe": str(d / "saguaro-ling"), "backend": "cuda", "gpu": [0],
               "args": ["--serve", "--gguf", str(d / "ling.gguf"), "--max-context", "4096", "--kv", "fp16"],
               "installer": {"family": "ling"}, "tokenizer": "bytes", "model_name": "ling-tiny",
               "log": str(d / "engine.log"), "host_exe": str(host)}
        (d / "cfg.json").write_text(json.dumps(cfg))
        port = free_port()
        with open(d / "server.log", "wb") as lf:
            proc = subprocess.Popen([sys.executable, str(ROOT / "serve/server.py"), "--config", str(d / "cfg.json"),
                                     "--port", str(port)], stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, SAGUARO_SERVER_LOG="0", SAGUARO_LING_HOST="1"), cwd=str(ROOT))
            try:
                health = {}
                end = time.time() + 90
                while time.time() < end and health.get("status") not in ("ok", "failed"):
                    try:
                        c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                        c.request("GET", "/health")
                        health = json.loads(c.getresponse().read() or b"{}")
                    except (OSError, ValueError):
                        pass
                    time.sleep(0.3)
                log = (d / "server.log").read_text()
                self.assertIn("the model host (saguaro-model) serves this Ling-3.2-air config", log)
                self.assertIn("no family 'ling' is registered", log + json.dumps(health))
                self.assertEqual(health.get("status"), "failed")   # (the toy serves no Ling: the start ends, said)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(30)
                    except subprocess.TimeoutExpired:
                        proc.kill()


if __name__ == "__main__":
    unittest.main()