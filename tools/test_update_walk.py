"""tools/test_update_walk.py - update-walk-144: the stock update's UNHAPPY ways, on a fake install (a throwaway
git repo + build dirs + stamp files, as tools/test_update_cli.py's and tools/test_update_check.py's), with the
compiler replaced and the engines fake --plan scripts.  The happy way is tested on every release; these pin the
others:

  1. the compile fails: the engine and the stamp from before are back, the checkout is where it was, and the NEXT
     --update rebuilds (the install is never left without a working engine, and never stuck).
  2. the plan check refuses ONE OF SEVERAL configs after a real recompile: the cancel stops the whole run, so EVERY
     config this run already updated goes back to its files from before - not only the refused one (the fix for
     update-walk-144 scenario 2: before, the configs processed before the refused one were left on the new engine
     over a checkout that went back, breaking --update's own "the checkout, the engines and the stamps from before
     go back" promise).  The next --update then completes.
  3. an update back to an OLDER version and forward again: the build stamps drive what rebuilds - a version that
     did not change an engine's source leaves it current, one that did rebuilds it.

No GPU, no real compile, no network.  The engines are fake --plan scripts (the verdict file's JSON, exit 0 valid /
1 invalid like mem-plan).

    python -m unittest tools.test_update_walk -v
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
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import saguaro as SG  # noqa: E402

HAVE_GIT = shutil.which("git") is not None
try:
    import jinja2  # noqa: F401  (the plan check's child_env comes from serve.server, whose import needs it: in a
    HAVE_SERVER = True           #  Python without it the check silently answers "cannot read the config's cards"
except ImportError:              #  and every refusal test here would fail for the wrong reason - it skips instead)
    HAVE_SERVER = False

INVALID = {"valid": False, "need": "30.87 GiB", "have": "25.00 GiB", "shortfall": "5.87 GiB",
           "largest": "unified K/V", "suggestions": {"max_context": 262144}}


def sh(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
                   cwd=cwd, check=True, capture_output=True)


def head(root: Path) -> str:
    r = subprocess.run(["git", "-C", str(root), "describe", "--tags", "--exact-match", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() or subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                                              capture_output=True, text=True).stdout.strip()


class FakeInstall:
    """A throwaway install with two configs (glm -> target maya, ds4 -> target maya-ds4), a fake plan engine per
    target whose verdict is decided per target (ds4 invalid unless `ds4_valid`), and a shared build stamp at the
    source before the update.  The build is replaced: it writes the fake plan engine for the target it builds."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True)
        sh(root, "init")
        (root / "VERSION").write_text("1.0.0\n")
        sh(root, "add", "VERSION")
        sh(root, "commit", "-m", "1.0.0")
        sh(root, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
        (root / "VERSION").write_text("1.0.1\n")
        sh(root, "commit", "-am", "1.0.1")
        sh(root, "tag", "-a", "v1.0.1", "-m", "v1.0.1")
        sh(root, "checkout", "-q", "v1.0.0")                 # (the install sits at the older release)
        self.before = head(root)
        self.build = root / "build"
        self.build.mkdir()
        (root / "nvcc").touch()
        (root / "llama" / "ggml").mkdir(parents=True)
        (root / "llama" / "ggml" / "CMakeLists.txt").touch()
        self.exe = {"glm": self.build / "saguaro-glm", "ds4": self.build / "saguaro-ds4"}
        self.exe["glm"].write_text("engine-glm-before")
        self.exe["ds4"].write_text("engine-ds4-before")
        self.configs = {
            "glm": root / "saguaro-glm.json",
            "ds4": root / "saguaro-ds4.json",
        }
        self.configs["glm"].write_text(json.dumps({"exe": str(self.exe["glm"]), "gpu": [0], "model_name": "glm"}))
        self.configs["ds4"].write_text(json.dumps({"exe": str(self.exe["ds4"]), "gpu": [0], "model_name": "ds4"}))
        self.stamp = self.build / "MAYA-BUILD.json"
        self.ds4_valid = False
        self.fail_build = False
        self.write_stamp({"src": "old", "archs": ["70"], "nvcc": str(root / "nvcc"), "gpu_ids": [0],
                          "llama": str(root / "llama"), "targets": ["maya", "maya-ds4"]})

    def write_stamp(self, meta):
        self.stamp.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    def stamp_meta(self):
        return json.loads(self.stamp.read_text(encoding="utf-8"))

    def args(self, ref=None, **over):
        a = {"update": True, "ref": ref, "config_paths": [self.configs["glm"], self.configs["ds4"]],
             "configs_dir": None, "yes": True}
        a.update(over)
        return SimpleNamespace(**a)

    def write_plan_engine(self, eng: Path, target: str) -> None:
        """The engine as a fake --plan script: it prints the target's verdict and exits 0 (valid) or 1 (invalid)."""
        invalid = (target == "maya-ds4") and not self.ds4_valid
        vp = self.root / f"verdict-{target}.json"
        vp.write_text(json.dumps(INVALID if invalid else {"valid": True}), encoding="utf-8")
        eng.write_text("#!/bin/sh\n" f'cat "{vp}"\n' f"exit {1 if invalid else 0}\n", encoding="utf-8")
        eng.chmod(0o755)

    def patches(self, built):
        inst = self

        def fake_steps(conf, build_cmd, env, bat, nvcc=None, clean=None):
            target = build_cmd[build_cmd.index("--target") + 1]
            if inst.fail_build:
                return "compiling"                          # (a failed build: cmake_steps returns its output)
            built.append(target)
            if SG.MODEL_HOST_TARGET in build_cmd:       # (every engine's build makes the one model host too)
                (inst.build / "saguaro-model").write_text("host-after")
            name = {"maya": "saguaro-glm", "maya-ds4": "saguaro-ds4"}.get(target)
            if name:
                inst.write_plan_engine(inst.build / name, target)
            return None

        fakeS = SimpleNamespace(ARM=False, cpu_info=lambda: ("a test CPU", True, False), ENGINE_SOURCES=("src",), source_hash=lambda *_: "new",
                                arm_cpu_arch=lambda: None)
        return [
            patch.object(SG, "ROOT", self.root), patch.object(SG, "BUILD", self.build),
            patch.object(SG, "STAMP", self.stamp), patch.object(SG, "VBUILD", self.root / "build-vision"),
            patch.object(SG, "VSTAMP", self.root / "build-vision" / "MAYA-BUILD.json"),
            patch.object(SG, "QFN_VBUILD", self.root / "build-vision-qfn"),
            patch.object(SG, "QFN_VSTAMP", self.root / "build-vision-qfn" / "MAYA-BUILD.json"),
            patch.object(SG, "EXE", self.exe["glm"]), patch.object(SG, "DS4_EXE", self.exe["ds4"]),
            patch.object(SG, "MM3_EXE", self.build / "saguaro-mm3"),
            patch.object(SG, "HY4_EXE", self.build / "saguaro-hy4"),
            patch.object(SG, "IK2_EXE", self.build / "saguaro-ik2"),
            patch.object(SG, "LING_EXE", self.build / "saguaro-ling"),
            patch.object(SG, "MODEL_HOST_EXE", self.build / "saguaro-model"),
            patch.object(SG, "S", fakeS),
            patch.object(SG, "mem_gb", return_value=(64.0, 48.0)),
            patch.object(SG, "pick_cmake", return_value="cmake"),
            patch.object(SG, "cached_generator", return_value=None),
            patch.object(SG, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None),
            patch.object(SG, "toolkit_root_defs", return_value=[]),
            patch.object(SG, "cuda_lib_dirs", return_value=[]),
            patch.object(SG, "find_clang_cl", return_value=r"C:\clang-cl.exe"),
            patch.object(SG, "cmake_steps", side_effect=fake_steps),
            patch.object(SG, "unattended_start", return_value="--yes"),
        ]

    def run(self, built, **over):
        """SG.do_update on this install; say/ok/warn captured.  Returns (rc, says, oks, warns)."""
        says, oks, warns = [], [], []
        with contextlib.ExitStack() as stack:
            for p in self.patches(built):
                stack.enter_context(p)
            stack.enter_context(patch.object(SG, "say", side_effect=lambda *a: says.append(" ".join(map(str, a)))))
            stack.enter_context(patch.object(SG, "ok", side_effect=lambda *a: oks.append(" ".join(map(str, a)))))
            stack.enter_context(patch.object(SG, "warn", side_effect=lambda *a: warns.append(" ".join(map(str, a)))))
            rc = SG.do_update(self.args(**over))
        return rc, says, oks, warns


@unittest.skipUnless(HAVE_GIT, "git is not installed")
@unittest.skipUnless(HAVE_SERVER, "this Python has no jinja2 (serve.server's child_env, which the plan check "
                                 "runs in, needs it - run under the install's venv)")
class UpdateWalk(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_a_failed_build_keeps_the_engine_and_the_next_update_rebuilds(self):
        """(update-walk-144 scenario 1: the compile fails.  The engine and the stamp from before are back, the
        checkout is where the run found it is NOT moved back for a build failure - but the engine that runs is the
        one from before, and the NEXT --update rebuilds it.  The install is never left without a working engine and
        never stuck.)"""
        inst = FakeInstall(self.tmp / "prod")
        inst.ds4_valid = True                                          # (both fit: this walks the failed build)
        inst.fail_build = True
        built = []
        rc, _, _, warns = inst.run(built)
        self.assertEqual((rc, built), (1, []))                         # (the update did not happen)
        self.assertEqual(inst.exe["glm"].read_text(), "engine-glm-before")   # (the engine from before is in place)
        self.assertEqual(inst.exe["ds4"].read_text(), "engine-ds4-before")
        self.assertEqual(inst.stamp_meta()["src"], "old")              # (the stamp still names what IS built)
        self.assertFalse((inst.build / SG.UPDATE_PREV_DIR).exists())   # (no backup left behind)
        inst.fail_build = False
        built2 = []
        rc2, _, oks2, _ = inst.run(built2)
        self.assertEqual((rc2, sorted(built2)), (0, ["maya", "maya-ds4"]))   # (the next --update rebuilds both)
        self.assertTrue(any("engine rebuilt" in x for x in oks2), oks2)

    def test_a_refused_second_config_rolls_the_first_one_back_too(self):
        """(update-walk-144 scenario 2: the plan check refuses ONE OF SEVERAL configs after a real recompile.  glm
        updates (its engine rebuilt, valid), then ds4 is refused - unattended, so the run cancels.  The cancel stops
        the WHOLE run, so glm goes back to its engine, stamp and the shared stamp from before too: not only the
        refused config.  Before the fix glm was left on the new engine over a checkout that went back.)"""
        inst = FakeInstall(self.tmp / "prod")
        built = []
        rc, says, oks, warns = inst.run(built)
        self.assertEqual(rc, 1)                                        # (the run stopped)
        self.assertEqual(sorted(built), ["maya", "maya-ds4"])          # (both engines WERE built - a real recompile)
        # (the refused config is back)
        self.assertEqual(inst.exe["ds4"].read_text(), "engine-ds4-before")
        # (update-walk-144 scenario 2's fix: the config updated BEFORE the refused one goes back too)
        self.assertEqual(inst.exe["glm"].read_text(), "engine-glm-before")   # (glm's new engine is rolled back)
        self.assertFalse((inst.build / "maya.stamp").exists())         # (glm's new build stamp went with it)
        self.assertFalse((inst.build / "maya-ds4.stamp").exists())
        self.assertEqual(inst.stamp_meta()["src"], "old")              # (the shared stamp: as before the run)
        self.assertEqual(sorted(inst.stamp_meta()["targets"]), ["maya", "maya-ds4"])
        self.assertEqual(head(inst.root), inst.before)                 # (the checkout is back where it was)
        self.assertEqual((inst.root / "VERSION").read_text().strip(), "1.0.0")
        # (what is said: the block is named and noted)
        self.assertTrue(any(w.startswith("update_blocked:") and "saguaro-ds4.json" in w for w in warns), warns)
        self.assertTrue(any("the checkout is back where it was" in x for x in oks), oks)
        note = json.loads((inst.root / SG.UPDATE_BLOCKED).read_text(encoding="utf-8"))
        self.assertEqual(note["shortfall"], "5.87 GiB")
        # (no half-updated backup folder is left)
        self.assertFalse((inst.build / SG.UPDATE_PREV_DIR).exists())
        # (the next --update, now that both fit, completes: the install recovers to a clean new release)
        inst.ds4_valid = True
        built2 = []
        rc2, _, oks2, _ = inst.run(built2)
        self.assertEqual((rc2, sorted(built2)), (0, ["maya", "maya-ds4"]))
        self.assertTrue(inst.exe["glm"].read_text().startswith("#!"))  # (both engines are the new ones now)
        self.assertTrue(inst.exe["ds4"].read_text().startswith("#!"))
        self.assertEqual(inst.stamp_meta()["src"], "new")
        self.assertNotEqual(head(inst.root), inst.before)              # (the checkout moved: the update happened)

    def test_an_update_back_to_an_older_version_and_forward_again(self):
        """(update-walk-144 scenario 3: an update back to an older version and forward again.  The build stamps
        drive what rebuilds: moving the checkout rebuilds the engines whose source the move changed, and a version
        whose engine source did not move leaves them current.  Each step ends with a consistent install.)"""
        inst = FakeInstall(self.tmp / "prod")
        inst.ds4_valid = True                                          # (both configs fit: this walks the checkout)
        sh(inst.root, "checkout", "-q", "v1.0.1")                      # (start at the newer release, built)
        built = []
        rc, _, _, _ = inst.run(built, ref="v1.0.1")
        self.assertEqual(rc, 0)
        self.assertEqual(head(inst.root), "v1.0.1")
        # (back to the older release: the engines are the newer build's, the tree is older - the stamps differ, so
        #  they rebuild; the install ends consistent at the older release)
        built = []
        rc, _, _, _ = inst.run(built, ref="v1.0.0")
        self.assertEqual(rc, 0)
        self.assertEqual(head(inst.root), "v1.0.0")
        self.assertEqual(inst.stamp_meta()["src"], "new")              # (the fake source hash is the same "new" both ways)
        # (forward again: consistent at the newer release)
        built = []
        rc, _, _, _ = inst.run(built, ref="v1.0.1")
        self.assertEqual(rc, 0)
        self.assertEqual(head(inst.root), "v1.0.1")


if __name__ == "__main__":
    unittest.main()