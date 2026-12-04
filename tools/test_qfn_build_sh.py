"""tools/test_qfn_build_sh.py - tools/qfn/build.sh's new --cuda / --arch options and its Pascal guard
(issue #1 item 1): the reporter reached for this internal T4 build script, found it hardcoded to CUDA 13.1 and
sm_75, and CUDA 13 dropped Pascal.  The script now takes --cuda <toolkit folder or nvcc> and --arch <list>, and
refuses an arch below 75 on a CUDA 13 toolkit with the reason and where the 12.x toolkit lives - before the
llama.cpp guard, before any cmake runs.  A fake nvcc of each release drives the pairs; nothing builds, no GPU,
no network.

    python -m unittest tools.test_qfn_build_sh -v
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_SH = ROOT / "tools" / "qfn" / "build.sh"
SCRATCH = ROOT / "scratch" / ("test-qfn-build-sh-%d" % os.getpid())

NVCC_13 = '#!/bin/sh\necho "Cuda compilation tools, release 13.1, V13.1.78"\n'
NVCC_128 = '#!/bin/sh\necho "Cuda compilation tools, release 12.8, V12.8.61"\n'


def setUpModule():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    for name, body in (("nvcc13", NVCC_13), ("nvcc128", NVCC_128)):
        p = SCRATCH / name
        p.write_text(body, encoding="utf-8")
        p.chmod(0o755)


def tearDownModule():
    import shutil
    shutil.rmtree(SCRATCH, ignore_errors=True)


def run(*args):
    p = subprocess.run(["bash", str(BUILD_SH), *[str(a) for a in args]],
                       capture_output=True, text=True, timeout=60)
    return p.returncode, p.stdout + p.stderr


class CudaArch(unittest.TestCase):
    def test_pascal_on_cuda_13_is_refused_with_the_reason(self):
        rc, out = run(SCRATCH / "b-pascal13", "--cuda", SCRATCH / "nvcc13", "--arch", "61")
        self.assertNotEqual(rc, 0)
        self.assertIn("CUDA 13 dropped Pascal", out)
        self.assertIn("cuda-toolkit-12-8", out)            # (the reason names where 12.x lives, #1)
        self.assertIn("nvidia-cuda-toolkit", out)          # (Ubuntu's own 12.0 package too)
        self.assertFalse((SCRATCH / "b-pascal13").exists())  # (refused before anything is made)

    def test_pascal_on_cuda_12_passes_the_gate(self):
        """12.8 + arch 61: the toolkit/arch pair is accepted; the script only then reaches the llama.cpp guard
        (there is no third_party/llama.cpp checkout in this worktree, so that is where it stops)."""
        rc, out = run(SCRATCH / "b-pascal12", "--cuda", SCRATCH / "nvcc128", "--arch", "61")
        self.assertNotEqual(rc, 0)
        self.assertNotIn("dropped Pascal", out)
        if not (ROOT / "third_party" / "llama.cpp" / "ggml" / "CMakeLists.txt").exists():
            self.assertIn("no llama.cpp checkout", out)   # (this is where the script stops next: past the guard)

    def test_default_stays_turing(self):
        """No options: the measured T4 pair (CUDA 13.1 + sm_75) is not touched by the guard."""
        rc, out = run(SCRATCH / "b-t4")
        self.assertNotIn("dropped Pascal", out)
        self.assertTrue("no llama.cpp checkout" in out or "no nvcc at" in out, out)   # (reached past the guard)

    def test_mixed_arch_list_refuses_too(self):
        rc, out = run(SCRATCH / "b-mixed", "--cuda", SCRATCH / "nvcc13", "--arch", "61,75")
        self.assertNotEqual(rc, 0)
        self.assertIn("CUDA 13 dropped Pascal", out)

    def test_cuda_takes_a_folder_or_the_binary(self):
        rc, out = run(SCRATCH / "b-folder", "--cuda", SCRATCH, "--arch", "61")   # SCRATCH/bin missing: no nvcc there
        self.assertNotEqual(rc, 0)
        self.assertIn("no nvcc at", out)
        rc, out = run(SCRATCH / "b-binary", "--cuda", SCRATCH / "nvcc13", "--arch", "70")
        self.assertIn("CUDA 13 dropped Pascal", out)        # (Volta: the same guard)

    def test_bad_arch_says_so(self):
        rc, out = run(SCRATCH / "b-bad", "--arch", "banana")
        self.assertNotEqual(rc, 0)
        self.assertIn("not a CUDA architecture", out)

    def test_help_lists_the_options(self):
        rc, out = run("--help")
        self.assertEqual(rc, 0)
        self.assertIn("--cuda", out)
        self.assertIn("--arch", out)


    def test_the_note_sends_users_to_the_setup(self):
        """issue #1 item 9: the reporter found this internal script by searching the repo and hand-built with it;
        its header now says plainly that users build with ./saguaro.sh --setup (and what the setup does for them)."""
        head = "\n".join(BUILD_SH.read_text(encoding="utf-8").splitlines()[:14])
        self.assertIn("USERS build with the setup", head)
        self.assertIn("./saguaro.sh --setup", head)
        self.assertIn("all sm_6x ask for CUDA", head)


class UsesTheGivenToolkit(unittest.TestCase):
    def test_cmake_lines_use_cuda_and_arch_placeholders(self):
        """The engine and the vision configure take $NVCC and $ARCHS (the old script hardcoded 13.1 and 75 in both
        lines - the hand-built P40 had to retype them)."""
        text = BUILD_SH.read_text(encoding="utf-8")
        self.assertIn("-DCMAKE_CUDA_COMPILER=$NVCC \\", text)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=$ARCHS -DSAGUARO_ENABLE_CUDA=ON", text)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=$ARCHS -DCMAKE_CUDA_COMPILER=$NVCC", text)   # (the vision line)


class SpacesInArchList(unittest.TestCase):
    def test_arch_list_with_spaces_reaches_cmake_whole(self):
        """Review nit: --arch "61, 70" passed the numeric gate (the ${ARCHS//;/ } word-split hides the space) but
        the unquoted $ARCHS in the cmake lines then split into a malformed -DCMAKE_CUDA_ARCHITECTURES=61; and a
        stray 70 argument - while the setup's --cuda-arch accepts spaces.  The spaces are stripped after parsing
        now; driven through with a fake cmake and ninja on PATH (and a fake GGML so the script reaches the
        configure), the args arrive as one whole list."""
        fake = SCRATCH / "fakebin"
        fake.mkdir(exist_ok=True)
        (fake / "cmake").write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a" >> "$FAKE_CMAKE_LOG"; done\n',
                                    encoding="utf-8")
        (fake / "ninja").write_text('#!/bin/sh\nd=$2\nmkdir -p "$d"\ntouch "$d/saguaro-qfn"\n', encoding="utf-8")
        for p in (fake / "cmake", fake / "ninja"):
            p.chmod(0o755)
        ggml = SCRATCH / "fakeggml" / "ggml"
        ggml.mkdir(parents=True, exist_ok=True)
        (ggml / "CMakeLists.txt").write_text("", encoding="utf-8")
        log = SCRATCH / "cmake-args.txt"
        log.unlink(missing_ok=True)
        env = dict(os.environ, PATH="%s:%s" % (fake, os.environ.get("PATH", "")),
                   QFN_GGML_DIR=str(SCRATCH / "fakeggml"), FAKE_CMAKE_LOG=str(log))
        p = subprocess.run(["bash", str(BUILD_SH), str(SCRATCH / "b-spaces"),
                            "--cuda", SCRATCH / "nvcc128", "--arch", "61, 70"],
                           capture_output=True, text=True, timeout=60, env=env)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        args = log.read_text(encoding="utf-8").splitlines()
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=61;70", args)
        self.assertNotIn("70", args)                                   # (pre-fix: the list split, stray arg left)
        self.assertFalse([a for a in args if a.endswith("61;")], args)   # (pre-fix: the malformed -D half)


class HostCompilerChoice(unittest.TestCase):
    """F3 item 2: for CUDA 12.x the script picks the newest host compiler the toolkit takes (the setup's table,
    saguaro.cuda_gcc_max queried through python - not retyped), the way saguaro.host_order does: the PC's default
    g++ newer than the cap -> build with g++-<cap> when it is installed, or name the package to install instead of
    letting nvcc fail mid-compile.  Fake cmake/ninja/g++ on PATH drive it; nothing builds, no GPU."""

    NVCC_120 = '#!/bin/sh\necho "Cuda compilation tools, release 12.0, V12.0.140"\n'
    NVCC_126 = '#!/bin/sh\necho "Cuda compilation tools, release 12.6, V12.6.77"\n'

    def drive(self, name, nvcc_body, gxx_major, gpp_installed, arch="61"):
        d = SCRATCH / name
        d.mkdir(exist_ok=True)
        nvcc = d / "nvcc"
        nvcc.write_text(nvcc_body, encoding="utf-8")
        nvcc.chmod(0o755)
        fake = d / "fakebin"
        fake.mkdir(exist_ok=True)
        (fake / "cmake").write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a" >> "$FAKE_CMAKE_LOG"; done\n',
                                    encoding="utf-8")
        (fake / "ninja").write_text('#!/bin/sh\nd=$2\nmkdir -p "$d"\ntouch "$d/saguaro-qfn"\n', encoding="utf-8")
        (fake / "g++").write_text('#!/bin/sh\n[ "$1" = -dumpversion ] && echo %d.2.0\nexit 0\n' % gxx_major,
                                  encoding="utf-8")
        if gpp_installed:
            (fake / "g++-12").write_text('#!/bin/sh\nexit 0\n', encoding="utf-8")
        for p in fake.iterdir():
            p.chmod(0o755)
        ggml = d / "ggml" / "ggml"
        ggml.mkdir(parents=True, exist_ok=True)
        (ggml / "CMakeLists.txt").write_text("", encoding="utf-8")
        log = d / "cmake-args.txt"
        log.unlink(missing_ok=True)
        env = dict(os.environ, PATH="%s:%s" % (fake, os.environ.get("PATH", "")),
                   QFN_GGML_DIR=str(d / "ggml"), FAKE_CMAKE_LOG=str(log))
        p = subprocess.run(["bash", str(BUILD_SH), str(d / "build"), "--cuda", str(nvcc), "--arch", arch],
                           capture_output=True, text=True, timeout=60, env=env)
        return p.returncode, p.stdout + p.stderr, (log.read_text(encoding="utf-8").splitlines() if log.exists() else [])

    def test_cuda_120_with_a_newer_default_gxx_builds_with_gpp_12(self):
        """The P40 build: CUDA 12.0 (cap g++ 12) on a PC whose default g++ is 13 -> -DCMAKE_CUDA_HOST_COMPILER=g++-12."""
        rc, out, args = self.drive("hc-120", self.NVCC_120, 13, True)
        self.assertEqual(rc, 0, out)
        self.assertIn("-DCMAKE_CUDA_HOST_COMPILER=g++-12", args)
        self.assertIn("building with g++-12", out)

    def test_cuda_120_without_gpp_12_names_the_package(self):
        rc, out, args = self.drive("hc-missing", self.NVCC_120, 13, False)
        self.assertNotEqual(rc, 0)
        self.assertIn("install g++-12", out)
        self.assertIn("apt-get install -y g++-12", out)
        self.assertFalse(args)                                   # (refused before cmake)

    def test_cuda_126_takes_gpp_14_so_a_default_13_is_left_alone(self):
        """12.6's cap is g++ 14: default g++ 13 fits, no host compiler picked (and none asked for)."""
        rc, out, args = self.drive("hc-126", self.NVCC_126, 13, False)
        self.assertEqual(rc, 0, out)
        self.assertFalse([a for a in args if "HOST_COMPILER" in a], args)

    def test_cuda_13_has_no_cap_pinned(self):
        """CUDA 13: cuda_gcc_max pins no ceiling (the setup probes); the script leaves the default g++."""
        rc, out, args = self.drive("hc-131", NVCC_13, 13, False, arch="75")
        self.assertEqual(rc, 0, out)
        self.assertFalse([a for a in args if "HOST_COMPILER" in a], args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
