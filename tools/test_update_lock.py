"""tools/test_update_lock.py - update-lock-144, the two updates-at-once and full-disk fixes (rows 3a and 3e of
update-walk-144), on a fake install (a throwaway git repo + build dirs + stamp files, as tools/test_update_cli.py's)
where a fake install is needed:

  1. the folder lock: two `./saguaro.sh --update` or setup runs in one folder race on the checkout, the build
     folder and the backups.  One lock for both, held by the process - it goes when the process ends, also on
     kill -9 (the OS closes the fd; no stale lock to clear), on Linux, macOS and Windows.  The second run says
     who holds it and ends without changing anything (exit 1).  A first start that compiles counts too: the
     setup runs - --setup, a rebuild, a calibrate that builds, a first run with nothing installed - take the
     same lock, and --update takes it in do_update (its re-exec keeps the held fd, so the lock never dips).
     A plain start of an installed config takes none (the server compiles nothing, and an --update under a
     running server is the stock flow - the start lets the lock go before it serves).
  2. the full disk: the backup copy of the engine (stage_update_prev) sits outside the per-config try, so a
     full disk used to end the run in a traceback.  Now: one plain line naming the free and the needed space,
     the engine from before stays (the old version still starts), the config is not updated, the run goes on.

No GPU, no real compile, no network.

    python -m unittest tools.test_update_lock -v
"""
from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import saguaro as SG  # noqa: E402

HAVE_GIT = shutil.which("git") is not None


def sh(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
                   cwd=cwd, check=True, capture_output=True)


def head(root: Path) -> str:
    r = subprocess.run(["git", "-C", str(root), "describe", "--tags", "--exact-match", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() or subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                                              capture_output=True, text=True).stdout.strip()


class FakeInstall:
    """A throwaway install (tools/test_update_cli.py's, the single-config half): a git repo (two commits, two
    release tags, the checkout at the older one), a build/ with the engine, the shared stamp, and the config
    naming the engine."""

    card = "75"          # the install's card 0, a T4

    def __init__(self, root: Path):
        self.root = root
        self.ext = ".exe" if SG.WIN else ""
        root.mkdir(parents=True)
        sh(root, "init")
        (root / "VERSION").write_text("1.0.0\n")
        sh(root, "add", "VERSION")
        sh(root, "commit", "-m", "1.0.0")
        sh(root, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
        (root / "VERSION").write_text("1.0.1\n")          # (the "new code" a git pull brings)
        sh(root, "commit", "-am", "1.0.1")
        sh(root, "tag", "-a", "v1.0.1", "-m", "v1.0.1")
        sh(root, "checkout", "-q", "v1.0.0")              # (the install sits at the older release)
        self.build = root / "build"
        self.build.mkdir()
        self.nvcc = root / "nvcc"
        self.nvcc.touch()
        (root / "llama" / "ggml").mkdir(parents=True)
        (root / "llama" / "ggml" / "CMakeLists.txt").touch()
        self.exe = self.build / f"saguaro-glm{self.ext}"
        self.exe.write_text("engine-glm-before")
        self.config = root / "saguaro-glm.json"
        self.config.write_text(json.dumps({"exe": str(self.exe), "gpu": [0], "model_name": "glm"}))
        self.stamp = self.build / "MAYA-BUILD.json"
        self.write_stamp({"src": "old", "archs": ["70"], "nvcc": str(self.nvcc), "gpu_ids": [0],
                          "llama": str(root / "llama"), "targets": ["maya"]})

    def write_stamp(self, meta):
        self.stamp.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    def args(self, **over):
        a = {"update": True, "ref": None, "config_paths": [], "configs_dir": None}
        a.update(over)
        return SimpleNamespace(**a)

    def patches(self, built):
        """saguaro.py's globals pointed at this install; cmake replaced (the build recorded)."""
        def fake_steps(conf, build_cmd, env, bat, nvcc=None, clean=None):
            target = build_cmd[build_cmd.index("--target") + 1]
            built.append(target)
            if SG.MODEL_HOST_TARGET in build_cmd:       # (every engine's build makes the one model host too)
                (self.build / "saguaro-model").write_text("host-after")
            if target == "maya":
                (self.build / ("saguaro-glm" + self.ext)).write_text("engine-maya-after")
            return None

        fakeS = SimpleNamespace(ARM=False, cpu_info=lambda: ("a test CPU", True, False), ENGINE_SOURCES=("src",), source_hash=lambda *_: "new",
                                arm_cpu_arch=lambda: None)
        return [
            patch("setup.gpus", lambda: [{"index": 0, "arch": self.card}]),   # (not this machine's own cards)
            patch.object(SG, "ROOT", self.root), patch.object(SG, "BUILD", self.build),
            patch.object(SG, "STAMP", self.stamp), patch.object(SG, "VBUILD", self.root / "build-vision"),
            patch.object(SG, "VSTAMP", self.root / "build-vision" / "MAYA-BUILD.json"),
            patch.object(SG, "QFN_VBUILD", self.root / "build-vision-qfn"),
            patch.object(SG, "QFN_VSTAMP", self.root / "build-vision-qfn" / "MAYA-BUILD.json"),
            patch.object(SG, "EXE", self.exe), patch.object(SG, "DS4_EXE", self.build / "saguaro-ds4"),
            patch.object(SG, "MM3_EXE", self.build / "saguaro-mm3"),
            patch.object(SG, "HY4_EXE", self.build / "saguaro-hy4"),
            patch.object(SG, "IK2_EXE", self.build / "saguaro-ik2"),
            patch.object(SG, "LING_EXE", self.build / "saguaro-ling"),
            patch.object(SG, "MODEL_HOST_EXE", self.build / "saguaro-model"),
            patch.object(SG, "S", fakeS),
            patch.object(SG, "mem_gb", return_value=(64.0, 48.0)),
            patch.object(SG, "pick_cmake", return_value="cmake"),
            patch.object(SG, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None),
            patch.object(SG, "toolkit_root_defs", return_value=[]),
            patch.object(SG, "cuda_lib_dirs", return_value=[]),
            patch.object(SG, "find_clang_cl", return_value=r"C:\Program Files\LLVM\bin\clang-cl.exe"),
            patch.object(SG, "cmake_steps", side_effect=fake_steps),
            patch.object(SG, "cached_generator", return_value=None),
        ]


class LockTestBase(unittest.TestCase):
    def setUp(self):
        self._drop_lock()   # (start clean: in a single-process `unittest discover` run an earlier module's
                            #  do_update / main left this process's SAGUARO_INSTALL_LOCK marker set, and
                            #  acquire_install_lock would then read the folder as this process's own lock and
                            #  hand back None instead of taking it - so every test here begins with the marker
                            #  cleared and any held fd closed)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.addCleanup(self._drop_lock)

    def _drop_lock(self):
        """Close any lock this test's process took (the fd is the marker's value)."""
        fd = os.environ.pop(SG.INSTALL_LOCK_ENV, None)
        if fd is not None:
            try:
                os.close(int(fd))
            except (ValueError, OSError):
                pass

    def acquire(self):
        fd = SG.acquire_install_lock()
        self.addCleanup(self._drop_lock)
        return fd

    def lock_file(self):
        return self.tmp / SG.INSTALL_LOCK


class TestTheFolderLock(LockTestBase):
    def setUp(self):
        super().setUp()
        p = patch.object(SG, "ROOT", self.tmp)
        p.start()
        self.addCleanup(p.stop)

    def test_the_lock_names_its_holder_and_a_second_take_is_refused(self):
        fd = self.acquire()
        self.assertIsInstance(fd, int)
        note = json.loads(self.lock_file().read_text(encoding="utf-8"))
        self.assertEqual(note["pid"], os.getpid())               # (the holder is named: pid, the command, when)
        self.assertIsInstance(note["argv"], str)
        self.assertGreater(note["time"], 0)
        # (a second process: no marker of this process's held fd - the take is refused, saying who holds it)
        os.environ.pop(SG.INSTALL_LOCK_ENV, None)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as cm:
                SG.acquire_install_lock()
        self.assertEqual(cm.exception.code, 1)                   # (ends without changing anything)
        text = out.getvalue()
        self.assertIn("pid", text)
        self.assertIn(str(os.getpid()), text)
        self.assertIn("running", text.lower())
        os.environ[SG.INSTALL_LOCK_ENV] = str(fd)                # (restore for the cleanup's close)

    def test_the_same_process_holding_it_goes_on_with_it(self):
        self.acquire()
        # (do_update's re-exec: the marker says this process holds the fd already - no second take, no refusal)
        self.assertIsNone(SG.acquire_install_lock())
        SG.release_install_lock()
        self.assertNotIn(SG.INSTALL_LOCK_ENV, os.environ)        # (released: the marker and the fd are gone)
        fd = self.acquire()                                      # (and the folder takes again)
        self.assertIsInstance(fd, int)

    @unittest.skipUnless(hasattr(signal, "SIGKILL"), "no SIGKILL on this platform")
    def test_the_lock_goes_when_the_holding_process_is_killed(self):
        # (kill -9: the OS closes the fd and the lock goes with it - no stale lock, nothing to clear by hand)
        code = ("import sys, time, pathlib\n"
                f"sys.path.insert(0, {str(ROOT)!r}); sys.path.insert(0, {str(ROOT / 'tools')!r})\n"
                "import saguaro\n"
                f"saguaro.ROOT = pathlib.Path({str(self.tmp)!r})\n"
                "saguaro.acquire_install_lock()\n"
                "time.sleep(60)\n")
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for _ in range(600):                                 # (up to 30 s for the child's saguaro import)
                if self.lock_file().exists() and str(p.pid) in self.lock_file().read_text(encoding="utf-8"):
                    break
                time.sleep(0.05)
            else:
                self.fail("the child never took the lock")
            os.kill(p.pid, signal.SIGKILL)
            p.wait(timeout=10)
            fd = self.acquire()                                  # (the folder is free again)
            self.assertIsInstance(fd, int)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=10)
            for pipe in (p.stdout, p.stderr):
                if pipe is not None:
                    pipe.close()

    def test_do_update_refuses_while_another_run_holds_the_folder(self):
        if not HAVE_GIT:
            self.skipTest("git is not installed")
        inst = FakeInstall(self.tmp / "prod")
        out = io.StringIO()
        with contextlib.ExitStack() as stack:
            for pt in inst.patches([]):
                stack.enter_context(pt)
            # (the first run holds THIS folder's lock: ROOT is the install's, so the lock file lands beside it)
            self.acquire()
            os.environ.pop(SG.INSTALL_LOCK_ENV, None)            # (as the second process: no marker here)
            stack.enter_context(contextlib.redirect_stdout(out))
            with self.assertRaises(SystemExit) as cm:
                SG.do_update(inst.args())
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("pid", out.getvalue())
        self.assertEqual(head(inst.root), "v1.0.0")              # (the second run changed nothing: no checkout)
        self.assertEqual(inst.exe.read_text(), "engine-glm-before")   # (no engine touched, no backup left)
        self.assertFalse((inst.build / SG.UPDATE_PREV_DIR).exists())

    def test_which_runs_want_the_lock(self):
        base = {"setup": False, "rebuild": False, "repack": False, "gguf_dir": None, "model": None,
                "model_dir": None, "download_model": False, "calibrate": False, "speed_calibration": False,
                "check": False, "preview": False, "report": False, "bench": False, "import_model": None}

        def want(have=None, **over):                             # have: what configs() lists (None = nothing)
            a = SimpleNamespace(**{**base, **over})
            with patch.object(SG, "configs", return_value=[] if have is None else have):
                return SG.install_lock_wanted(a)

        self.assertTrue(want(setup=True))                        # (a setup run)
        self.assertTrue(want(rebuild=True))
        self.assertTrue(want(calibrate=True))                    # (the tuning builds the engine)
        self.assertTrue(want())                                  # (a first start: nothing installed - setup runs)
        self.assertFalse(want(have=[ROOT / "x.json"]))           # (a plain start of an installed config: none)
        self.assertTrue(want(have=[ROOT / "x.json"], model="glm"))   # (but a model named: the setup runs)
        self.assertFalse(want(check=True))                       # (the reads-only runs: none)
        self.assertFalse(want(preview=True))
        self.assertFalse(want(bench=True))
        self.assertFalse(want(report=True))
        self.assertFalse(want(import_model="/some/folder"))      # (import alone changes no checkout or build)


class TestTheFullDiskBackup(LockTestBase):
    def setUp(self):
        super().setUp()
        if not HAVE_GIT:
            self.skipTest("git is not installed")
        self.inst = FakeInstall(self.tmp / "prod")

    def run_update(self, **patches):
        built = []
        out = io.StringIO()
        with contextlib.ExitStack() as stack:
            for pt in self.inst.patches(built):
                stack.enter_context(pt)
            for pt in patches.values():
                stack.enter_context(pt)
            stack.enter_context(contextlib.redirect_stdout(out))
            rc = SG.do_update(self.inst.args())
        return rc, out.getvalue(), built

    def test_a_full_disk_says_one_plain_line_and_keeps_the_old_engine(self):
        # (the disk has no room for the backup copy: the run ends on this config with one plain line naming the
        #  free and the needed space - not a traceback - the engine from before stays (the old version still
        #  starts) and no half-written copy is left.  free=0 is under any file's size, so the space check refuses
        #  before any copy starts - the copy2 tripwire below must never fire.)
        tiny = SimpleNamespace(total=0, used=0, free=0)
        rc, text, built = self.run_update(
            disk=patch("shutil.disk_usage", return_value=tiny),
            copy=patch("shutil.copy2", side_effect=AssertionError("no copy may start on a full disk")))
        self.assertEqual(rc, 1)                                  # (the config is not updated)
        self.assertEqual(built, [])                              # (nothing was built)
        self.assertIn("needs", text)
        self.assertIn("free", text)
        self.assertNotIn("Traceback", text)
        self.assertEqual(self.inst.exe.read_text(), "engine-glm-before")   # (the old engine is in place)
        self.assertFalse((self.inst.build / SG.UPDATE_PREV_DIR).exists())  # (no half-written copy left)

    def test_a_copy_that_fails_midway_says_the_same_line(self):
        # (the space check passed and the disk filled before the copy finished (another program's doing): the
        #  copy's OSError becomes the same one plain line, and the config is not updated)
        rc, text, built = self.run_update(
            copy=patch("shutil.copy2", side_effect=OSError(errno.ENOSPC, "No space left on device")))
        self.assertEqual(rc, 1)
        self.assertEqual(built, [])
        self.assertIn("needs", text)
        self.assertIn("free", text)
        self.assertNotIn("Traceback", text)
        self.assertEqual(self.inst.exe.read_text(), "engine-glm-before")
        self.assertFalse((self.inst.build / SG.UPDATE_PREV_DIR).exists())

    def test_a_free_disk_still_backs_up_and_updates(self):
        # (the fix changes nothing on a disk with room: the update completes as before)
        rc, text, built = self.run_update()
        self.assertEqual(rc, 0)
        self.assertEqual(built, ["maya"])
        self.assertEqual(self.inst.exe.read_text(), "engine-maya-after")


if __name__ == "__main__":
    unittest.main()