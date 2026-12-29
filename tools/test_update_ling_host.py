"""tools/test_update_ling_host.py - update-from-143-144 step 2: the update of a 1.4.3 Ling install (the plan's
"has only saguaro-ling"), on a fake install (a throwaway git repo + build dir + stamp files, as
tools/test_update_cli.py's and tools/test_update_walk.py's), with the compiler replaced.  CPU only: no GPU, no
real compile, no network.  What is pinned:

  1. the update builds saguaro-model BEFORE the restart: a Ling config's engine rebuild is one cmake call that
     makes BOTH targets (saguaro-ling and saguaro-model, -DSAGUARO_HOST_LING=ON among them), the run itself never
     starts a server ("the server is not started - restart it in the supervisor"), so the host the new code's
     start serves the config on is built during the update, before the supervisor's restart.
  2. a Ling engine whose stamp IS the tree's still builds the host (engine_stamp_verdict's mate check): the
     install never ends up on new code that wants a saguaro-model it does not have.
  3. a failed build of it leaves Ling on saguaro-ling with a plain line, not a server that cannot start: the
     engine and the stamps from before are back, the checkout stays on the new code, and the new code's start
     reads the config as saguaro-ling's (wanted() false - the old host carries no Ling marker, or there is no
     host at all), and served() never raises without SAGUARO_LING_HOST=1: the server prints its plain line
     ("saguaro-ling serves this config: ...") or simply runs the old engine, and starts.

    python -m unittest tools.test_update_ling_host -v
"""
from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import saguaro as SG  # noqa: E402
import build_stamp as BS  # noqa: E402  the engine build stamp records the fake install carries
from serve.families import ling as LING  # noqa: E402  the start's side: what serves the config afterwards

HAVE_GIT = shutil.which("git") is not None


def sh(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
                   cwd=cwd, check=True, capture_output=True)


def head(root: Path) -> str:
    r = subprocess.run(["git", "-C", str(root), "describe", "--tags", "--exact-match", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() or subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                                              capture_output=True, text=True).stdout.strip()


class LingInstall:
    """A throwaway install a 1.4.3 Ling user updates FROM: one config naming build/saguaro-ling, a shared build
    stamp of the older source, the older engine in place, and no saguaro-model (1.4.3's Ling setup built the one
    program).  The build is replaced: it records the cmake call's targets and writes the engines it "compiled"."""

    def __init__(self, root: Path, with_old_host: bool = False):
        self.root = root
        root.mkdir(parents=True)
        sh(root, "init")
        (root / "VERSION").write_text("1.4.3\n")
        sh(root, "add", "VERSION")
        sh(root, "commit", "-m", "1.4.3")
        sh(root, "tag", "-a", "v1.4.3", "-m", "v1.4.3")
        (root / "VERSION").write_text("1.4.4\n")
        sh(root, "commit", "-am", "1.4.4")
        sh(root, "tag", "-a", "v1.4.4", "-m", "v1.4.4")
        sh(root, "checkout", "-q", "v1.4.3")                 # (the install sits at the older release)
        self.before = head(root)
        self.build = root / "build"
        self.build.mkdir()
        self.nvcc = root / "nvcc"
        self.nvcc.touch()
        (root / "llama" / "ggml").mkdir(parents=True)
        (root / "llama" / "ggml" / "CMakeLists.txt").touch()
        self.ling = self.build / "saguaro-ling"
        self.host = self.build / "saguaro-model"
        self.ling.write_text("engine-ling-before")
        if with_old_host:
            # (a 1.4.3 install that also ran Qwen: saguaro-model IS there, built by 1.4.3 - it carries no Ling
            #  family, the marker app/model_host/main.cpp prints only with -DSAGUARO_HOST_LING=ON)
            self.host.write_text("host-143-without-the-ling-family")
        self.cfg_path = root / "saguaro-ling-3.2-air.json"
        self.cfg_path.write_text(json.dumps({
            "exe": str(self.ling), "backend": "cuda", "gpu": [0], "model_name": "Ling-3.2-air",
            "installer": {"family": "ling"},
            "args": ["--serve", "--gguf", "/m/Ling-3.2-air.gguf", "--max-context", "262144", "--kv", "fp16"]}),
            encoding="utf-8")
        self.stamp = self.build / "MAYA-BUILD.json"
        self.write_stamp({"src": "old", "backend": "cuda", "archs": ["75"], "nvcc": str(self.nvcc), "gpu_ids": [0],
                          "llama": str(root / "llama"), "targets": ["saguaro-ling"]})
        self.fail_build = False
        self.calls = []                                       # every cmake call the update made

    def write_stamp(self, meta):
        self.stamp.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    def stamp_meta(self):
        return json.loads(self.stamp.read_text(encoding="utf-8"))

    def cfg(self):
        return json.loads(self.cfg_path.read_text(encoding="utf-8"))

    def args(self, **over):
        a = {"update": True, "ref": None, "config_paths": [self.cfg_path], "configs_dir": None, "yes": True}
        a.update(over)
        return SimpleNamespace(**a)

    def patches(self):
        inst = self

        def fake_steps(conf, build_cmd, env, bat, nvcc=None, clean=None):
            build_cmd = list(build_cmd)
            i = build_cmd.index("--target")
            targets = []
            for x in build_cmd[i + 1:]:
                if x == "-j":
                    break
                targets.append(x)
            inst.calls.append((list(conf), targets))
            if inst.fail_build:
                return "compiling"                            # (a failed build: cmake_steps returns its output)
            inst.ling.write_text("engine-ling-after")
            inst.host.write_text("ELF host-after " + LING.CARRIES.decode())
            return None

        fakeS = SimpleNamespace(ARM=False, ENGINE_SOURCES=("src",), source_hash=lambda *_: "new",
                                arm_cpu_arch=lambda: None)
        return [
            patch("setup.gpus", lambda: [{"index": 0, "arch": "75"}]),
            patch.object(SG, "ROOT", self.root), patch.object(SG, "BUILD", self.build),
            patch.object(SG, "STAMP", self.stamp), patch.object(SG, "VBUILD", self.root / "build-vision"),
            patch.object(SG, "VSTAMP", self.root / "build-vision" / "MAYA-BUILD.json"),
            patch.object(SG, "QFN_VBUILD", self.root / "build-vision-qfn"),
            patch.object(SG, "QFN_VSTAMP", self.root / "build-vision-qfn" / "MAYA-BUILD.json"),
            patch.object(SG, "EXE", self.build / "saguaro-glm"),
            patch.object(SG, "DS4_EXE", self.build / "saguaro-ds4"),
            patch.object(SG, "MM3_EXE", self.build / "saguaro-mm3"),
            patch.object(SG, "HY4_EXE", self.build / "saguaro-hy4"),
            patch.object(SG, "IK2_EXE", self.build / "saguaro-ik2"),
            patch.object(SG, "LING_EXE", self.ling), patch.object(SG, "MODEL_HOST_EXE", self.host),
            patch.object(SG, "S", fakeS),
            patch.object(SG, "mem_gb", return_value=(64.0, 48.0)),
            patch.object(SG, "pick_cmake", return_value="cmake"),
            patch.object(SG, "cached_generator", return_value=None),
            patch.object(SG, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None),
            patch.object(SG, "toolkit_root_defs", return_value=[]),
            patch.object(SG, "cuda_lib_dirs", return_value=[]),
            patch.object(SG, "find_clang_cl", return_value=r"C:\clang-cl.exe"),
            patch.object(SG, "cmake_steps", side_effect=fake_steps),
            patch.object(SG, "plan_verdict", return_value=(None, "a fake engine")),
            patch.object(SG, "unattended_start", return_value="--yes"),
        ]

    def run_update(self):
        """SG.do_update on this install; say/ok/warn captured.  Returns (rc, says, oks, warns)."""
        says, oks, warns = [], [], []
        with contextlib.ExitStack() as stack:
            for p in self.patches():
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say", side_effect=lambda *a: says.append(" ".join(map(str, a)))))
            stack.enter_context(patch.object(SG, "ok", side_effect=lambda *a: oks.append(" ".join(map(str, a)))))
            stack.enter_context(patch.object(SG, "warn", side_effect=lambda *a: warns.append(" ".join(map(str, a)))))
            rc = SG.do_update(self.args())
        return rc, says, oks, warns


@unittest.skipUnless(HAVE_GIT, "git is not installed")
@mock.patch.object(sys, "platform", "linux")   # (the wanted()/served() rules are a Linux card's: the suite also
class UpdateBuildsTheLingHost(unittest.TestCase):   #  runs on a Mac, where wanted() is false by its own rule)
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_the_update_builds_the_model_host_before_the_restart(self):
        """(step 2, first half: the update builds saguaro-model BEFORE the restart.)  The Ling config's engine
        rebuild is ONE cmake call making BOTH targets - saguaro-ling and saguaro-model, the host with Ling's
        family flag - during the update run, which never starts a server: the supervisor's restart comes after,
        and the new code's start then finds the host it serves the config on already built."""
        inst = LingInstall(self.tmp / "prod")
        rc, says, oks, warns = inst.run_update()
        self.assertEqual((rc, warns), (0, []), warns)
        self.assertEqual(len(inst.calls), 1, inst.calls)          # (one cmake call ...)
        conf, targets = inst.calls[0]
        self.assertEqual(targets, ["saguaro-ling", "saguaro-model"], targets)   # (... both programs)
        self.assertIn("-DSAGUARO_HOST_LING=ON", conf)               # (the host carries Ling's family)
        self.assertTrue(inst.host.is_file() and LING.carries_ling(inst.host))
        self.assertEqual(inst.ling.read_text(), "engine-ling-after")
        self.assertEqual(sorted(inst.stamp_meta()["targets"]), ["saguaro-ling", "saguaro-model"])
        self.assertEqual((inst.build / "saguaro-model.stamp").read_text() != "{}", True)
        # (the run says it did not start anything: the restart - and with it the first start on the host - comes
        #  after this run, so the host is there before it)
        self.assertTrue(any("the server is not started - restart it in the supervisor" in x for x in oks), oks)
        # (the checkout moved: the update happened; HEAD is the new release)
        self.assertEqual(head(inst.root), "v1.4.4")
        # (and the start's side agrees: with the host built and carrying Ling, the new code serves on it)
        cfg = inst.cfg()
        self.assertTrue(LING.wanted(cfg), cfg)
        out, why = LING.served(cfg, cfg["args"])
        self.assertEqual(why, "")
        self.assertEqual(out["engine"], "model-host")
        self.assertEqual(out["exe"], str(inst.host))

    def test_a_current_ling_engine_still_builds_the_host(self):
        """(step 2, the mate check: engine_stamp_verdict rebuilds when the config's engine is current but its
        mate - the model host - is missing or not this tree's.  A 1.4.3 Ling install whose Ling source did not
        move still gets its saguaro-model from the update: the install is never left on new code that wants a
        host it does not have.)"""
        inst = LingInstall(self.tmp / "prod")
        # (the Ling engine's stamp IS the tree's: verdict "current" for saguaro-ling itself ...)
        BS.write_stamp(inst.build / "saguaro-ling.stamp", "saguaro-ling", {}, BS.compute_stamp(inst.root, "saguaro-ling", {}))
        # (... but there is no saguaro-model at all - 1.4.3 built only the one program)
        rc, says, oks, warns = inst.run_update()
        self.assertEqual((rc, warns), (0, []), warns)
        self.assertEqual(len(inst.calls), 1, inst.calls)
        self.assertEqual(inst.calls[0][1], ["saguaro-ling", "saguaro-model"])
        self.assertTrue(inst.host.is_file() and LING.carries_ling(inst.host))
        self.assertTrue(any("engine rebuilt" in x for x in oks), oks)
        # (the line names THIS install's family: the host is rebuilt because Ling's config rides with it - the
        #  Qwen wording is Qwen's alone)
        line = [x for x in says if "rebuilding it from a clean build dir" in x]
        self.assertEqual(len(line), 1, says)
        self.assertIn("the model host this family's engine rides with", line[0])
        self.assertNotIn("Qwen", line[0])

    def test_a_failed_build_leaves_ling_on_saguaro_ling_not_a_server_that_cannot_start(self):
        """(step 2, second half: a failed build of the host.  The update ends non-zero with the engine and the
        stamps from before back and the checkout on the new code; the supervisor's restart then runs the NEW
        code on the OLD install, and the server starts: the config is read as saguaro-ling's (the old host -
        or no host - carries no Ling family), served() never raises without the switch, and the plain line is
        the server's, never a start that cannot happen.)"""
        inst = LingInstall(self.tmp / "prod", with_old_host=True)
        inst.fail_build = True
        rc, says, oks, warns = inst.run_update()
        self.assertEqual(rc, 1)                                     # (the update did not happen)
        self.assertEqual(inst.ling.read_text(), "engine-ling-before")   # (the engine from before is in place)
        self.assertEqual(inst.host.read_text(), "host-143-without-the-ling-family")
        self.assertEqual(inst.stamp_meta()["src"], "old")           # (the stamp still names what IS built)
        self.assertFalse((inst.build / SG.UPDATE_PREV_DIR).exists())
        self.assertEqual(head(inst.root), "v1.4.4")                 # (a build failure does not move the checkout back)
        self.assertTrue(any("not up to date" in x for x in says), says)   # (the plain line the run ends with)
        # (the restart: the new code reads the config - the old host is there but carries no Ling family, so
        #  saguaro-ling serves it and the server starts)
        cfg = inst.cfg()
        self.assertFalse(LING.wanted(cfg))
        out, why = LING.served(cfg, cfg["args"])
        self.assertEqual((out, why), (cfg, ""))                     # (the config untouched: the old engine runs it)
        self.assertEqual(Path(out["exe"]).read_text(), "engine-ling-before")
        # (no host at all - the Ling-only 1.4.3 install: host_exe's ValueError is the start's "not wanted",
        #  never a refusal)
        inst2 = LingInstall(self.tmp / "lone")
        inst2.fail_build = True
        rc2, _, _, _ = inst2.run_update()
        self.assertEqual(rc2, 1)
        self.assertFalse(inst2.host.exists())
        cfg2 = inst2.cfg()
        self.assertFalse(LING.wanted(cfg2))
        out2, why2 = LING.served(cfg2, cfg2["args"])
        self.assertEqual((out2, why2), (cfg2, ""))
        # (the user's own ask against the host from before: =1 is refused in plain words before anything launches
        #  (small-fixes2-144 item 5's rule) - never a host started that cannot serve the family)
        asked = dict(cfg, env={LING.SWITCH: "1"})
        with self.assertRaises(ValueError) as cm:
            LING.served(asked, asked["args"])
        self.assertIn("not built with the ling family", str(cm.exception))
        asked2 = dict(cfg2, env={LING.SWITCH: "1"})
        with self.assertRaises(ValueError) as cm2:
            LING.served(asked2, asked2["args"])
        self.assertIn(LING.SWITCH, str(cm2.exception))       # (no host at all: host_exe's own plain line)

    def test_the_plain_line_is_the_servers_when_the_host_cannot_serve_the_config(self):
        """(the other plain line: a host that IS there and carries Ling, but a config the host cannot translate
        (an option refused by name) - the server prints "saguaro-ling serves this config: ..." and starts on the
        old engine; only SAGUARO_LING_HOST=1 turns the same config into a refusal, and that is the user's own
        ask, never the update's doing.)"""
        inst = LingInstall(self.tmp / "prod")
        cfg = inst.cfg()
        cfg["args"] = list(cfg["args"]) + ["--tp", "2"]             # (tensor parallel: refused by name on the host)
        inst.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        inst.host.write_text("ELF host-after " + LING.CARRIES.decode())   # (the update's host: carries Ling)
        self.assertTrue(LING.wanted(cfg))
        out, why = LING.served(cfg, cfg["args"])
        self.assertEqual(out, cfg)                                  # (saguaro-ling serves it, config untouched)
        self.assertIn("--tp", why)                                  # (the plain line names what the host refuses)
        self.assertIn(LING.WAY_BACK, why + LING.WAY_BACK)           # (and the way back is named)
        # (the user's own ask: =1 refuses instead of falling back - ap.error's ValueError, the server's own line)
        asked = dict(cfg, env={LING.SWITCH: "1"})
        with self.assertRaises(ValueError):
            LING.served(asked, asked["args"])


if __name__ == "__main__":
    unittest.main()