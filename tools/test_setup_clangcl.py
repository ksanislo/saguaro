"""tools/test_setup_clangcl.py - the Windows compiler pick (the 12-08 hand build, made stock): clang-cl (LLVM) is
found under Program Files or on PATH and named as the C and C++ compiler of the saguaro-qfn configure line - while
nvcc's host code stays Visual Studio's cl (no -DCMAKE_CUDA_HOST_COMPILER) - a Windows QFN build without clang-cl
stops saying exactly how to get LLVM (winget install -e --id LLVM.LLVM), the picture reader's line takes clang-cl
too, and a CUDA toolkit CUDA_PATH points at (one unpacked outside Program Files) is a candidate as given.  No GPU,
no network, no Windows needed: WIN and the probes are mocked; Linux and Mac lines are asserted unchanged.

    python -m unittest tools.test_setup_clangcl -v
"""
from pathlib import Path
import io
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402
import build as B  # noqa: E402


class ClangClFound(unittest.TestCase):
    """find_clang_cl: LLVM's folder under Program Files first, then PATH, else None."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.program_files = self.root / "Program Files"
        self.program_files.mkdir()
        self.on_path = self.root / "some-bin" / "clang-cl"
        self.on_path.parent.mkdir()
        self.on_path.touch()

    def find(self, *, installed=True, on_path=True):
        if installed:
            llvm = self.program_files / "LLVM" / "bin"
            llvm.mkdir(parents=True)
            (llvm / "clang-cl.exe").touch()
        with patch.dict(os.environ, {"ProgramFiles": str(self.program_files)}), \
                patch.object(maya.shutil, "which", return_value=str(self.on_path) if on_path else None) as which:
            result = maya.find_clang_cl()
        return result, which

    def test_program_files_copy_is_found_and_path_is_not_consulted(self):
        result, which = self.find()
        self.assertEqual(result, str(self.program_files / "LLVM" / "bin" / "clang-cl.exe"))
        which.assert_not_called()

    def test_path_is_the_fallback(self):
        result, which = self.find(installed=False)
        self.assertEqual(result, str(self.on_path))
        which.assert_called_once_with("clang-cl")

    def test_neither_says_none(self):
        result, which = self.find(installed=False, on_path=False)
        self.assertIsNone(result)
        which.assert_called_once_with("clang-cl")


class WindowsQfnLine(unittest.TestCase):
    """compile_engine's configure line on Windows: the QFN target takes clang-cl for C and C++, CUDA's host stays
    cl; the other targets and every non-Windows build are the line they were."""

    def line(self, *, win, target, clang_cl="C:\\LLVM\\bin\\clang-cl.exe", host_compiler=None):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            build_dir, stamp = root / "build", root / "build" / "MAYA-BUILD.json"
            build_dir.mkdir()
            got = []

            def fake_steps(conf, build_cmd, env, bat, nvcc=None):
                got.append(conf)
                return None

            quiet = [patch.object(maya, n, lambda *x, **k: None) for n in ("say", "ok")]
            for q_ in quiet:
                q_.start()
            try:
                with patch.object(maya, "WIN", win), \
                        patch.object(maya, "BUILD", build_dir), patch.object(maya, "STAMP", stamp), \
                        patch.object(maya, "pick_cmake", return_value="cmake"), \
                        patch.object(maya, "cached_generator", return_value=None), \
                        patch.object(maya, "venv_tool", return_value=None), \
                        patch.object(maya, "toolkit_root_defs", return_value=[]), \
                        patch.object(maya, "cuda_lib_dirs", return_value=[]), \
                        patch.object(maya, "mem_gb", return_value=(31.0, 24.0)), \
                        patch.object(maya.shutil, "which", return_value=None), \
                        patch.object(maya, "find_clang_cl", return_value=clang_cl) as find, \
                        patch.object(maya, "cmake_steps", side_effect=fake_steps):
                    maya.compile_engine([75], [0], "C:\\CUDA\\bin\\nvcc.exe", host_compiler, root / "llama",
                                        "src-sha", target=target)
            finally:
                for q_ in quiet:
                    q_.stop()
        return got[0], find

    def test_the_windows_qfn_line_names_clang_cl_for_c_and_cxx(self):
        conf, find = self.line(win=True, target=maya.QFN_TARGET)
        self.assertIn("-DCMAKE_C_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)
        self.assertIn("-DCMAKE_CXX_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)
        self.assertIn("-DCMAKE_CUDA_COMPILER=C:\\CUDA\\bin\\nvcc.exe", conf)
        self.assertNotIn("-DCMAKE_CUDA_HOST_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)
        find.assert_called_once()

    def test_cuda_s_host_code_stays_cl_on_windows(self):
        """nvcc's host compiler is not named at all (no --host-compiler on Windows): cl in the vcvars64
        environment takes it - the 12-08 build's split (C++ by clang-cl, CUDA's host by cl)."""
        conf, _ = self.line(win=True, target=maya.QFN_TARGET)
        self.assertFalse([c for c in conf if c.startswith("-DCMAKE_CUDA_HOST_COMPILER")], conf)

    def test_the_other_windows_targets_keep_visual_studio(self):
        conf, find = self.line(win=True, target="maya")
        self.assertFalse([c for c in conf if "clang-cl" in c], conf)
        find.assert_not_called()

    def test_linux_and_mac_lines_are_unchanged(self):
        conf, find = self.line(win=False, target=maya.QFN_TARGET)
        self.assertFalse([c for c in conf if "clang-cl" in c], conf)
        find.assert_not_called()
        conf, _ = self.line(win=False, target="maya", host_compiler="g++-12")
        self.assertIn("-DCMAKE_CUDA_HOST_COMPILER=g++-12", conf)

    def test_a_windows_qfn_build_without_clang_cl_says_how_to_get_llvm(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            build_dir = root / "build"
            build_dir.mkdir()
            quiet = [patch.object(maya, n, lambda *x, **k: None) for n in ("say", "ok")]
            for q_ in quiet:
                q_.start()
            try:
                with patch.object(maya, "WIN", True), patch.object(maya, "BUILD", build_dir), \
                        patch.object(maya, "STAMP", build_dir / "MAYA-BUILD.json"), \
                        patch.object(maya, "pick_cmake", return_value="cmake"), \
                        patch.object(maya, "cached_generator", return_value=None), \
                        patch.object(maya, "venv_tool", return_value=None), \
                        patch.object(maya, "toolkit_root_defs", return_value=[]), \
                        patch.object(maya, "mem_gb", return_value=(31.0, 24.0)), \
                        patch.object(maya, "find_clang_cl", return_value=None), \
                        patch.object(maya.S, "UI", None), patch("sys.stdout", new=out):
                    with self.assertRaises(SystemExit):
                        maya.compile_engine([75], [0], "C:\\CUDA\\bin\\nvcc.exe", None, root / "llama", "src-sha",
                                            target=maya.QFN_TARGET)
            finally:
                for q_ in quiet:
                    q_.stop()
        self.assertIn("winget install -e --id LLVM.LLVM", out.getvalue())


class WindowsVisionLine(unittest.TestCase):
    """compile_vision_qfn's CUDA line on Windows takes clang-cl when it is there, and is the old line without
    it (the reader then falls back to cl as before)."""

    def line(self, *, win, clang_cl):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            vbuild = root / "build-vision-qfn"
            vbuild.mkdir()
            got = []

            def fake_steps(conf, build_cmd, env, bat, vcvars=None, nvcc=None, **kw):
                got.append(conf)
                return None

            quiet = [patch.object(maya, n, lambda *x, **k: None) for n in ("say", "ok")]
            for q_ in quiet:
                q_.start()
            try:
                with patch.object(maya, "WIN", win), \
                        patch.object(maya, "QFN_VBUILD", vbuild), \
                        patch.object(maya, "QFN_VSTAMP", vbuild / "QFN-BUILD.json"), \
                        patch.object(maya, "pick_cmake", return_value="cmake"), \
                        patch.object(maya, "venv_tool", return_value=None), \
                        patch.object(maya, "toolkit_root_defs", return_value=[]), \
                        patch.object(maya, "mem_gb", return_value=(31.0, 24.0)), \
                        patch.object(maya.shutil, "which", return_value=None), \
                        patch.object(maya, "find_clang_cl", return_value=clang_cl), \
                        patch.object(maya, "cmake_steps", side_effect=fake_steps):
                    maya.compile_vision_qfn({"backend": "cuda", "nvcc": "C:\\CUDA\\bin\\nvcc.exe", "archs": [75]},
                                            {"archs": [75], "nvcc": "C:\\CUDA\\bin\\nvcc.exe", "host_compiler": None},
                                            root / "llama", "src-sha")
            finally:
                for q_ in quiet:
                    q_.stop()
        return got[0]

    def test_the_reader_takes_clang_cl_on_windows(self):
        conf = self.line(win=True, clang_cl="C:\\LLVM\\bin\\clang-cl.exe")
        self.assertIn("-DCMAKE_C_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)
        self.assertIn("-DCMAKE_CXX_COMPILER=C:\\LLVM\\bin\\clang-cl.exe", conf)

    def test_without_clang_cl_the_reader_line_is_as_before(self):
        conf = self.line(win=True, clang_cl=None)
        self.assertFalse([c for c in conf if "clang-cl" in c], conf)

    def test_linux_lines_are_unchanged(self):
        conf = self.line(win=False, clang_cl="C:\\LLVM\\bin\\clang-cl.exe")
        self.assertFalse([c for c in conf if "clang-cl" in c], conf)


class CudaPathToolkit(unittest.TestCase):
    """A toolkit CUDA_PATH points at - one unpacked outside Program Files - is a candidate as given: found, and
    the setup's pick takes it when it is the toolkit for these GPUs."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.toolkit = self.root / "cuda-13.5"
        (self.toolkit / "bin").mkdir(parents=True)
        (self.toolkit / "bin" / "nvcc.exe").touch()
        self.program_files = self.root / "Program Files"
        self.program_files.mkdir()

    def test_cuda_path_is_a_candidate_and_the_pick(self):
        with patch.object(maya, "WIN", True), \
                patch.dict(os.environ, {"CUDA_PATH": str(self.toolkit), "ProgramFiles": str(self.program_files)}), \
                patch.object(maya.shutil, "which", return_value=None), \
                patch.object(maya.S, "nvcc_version", lambda c: (13, 5)):
            cands = maya.nvcc_candidates()
            self.assertIn(str(self.toolkit / "bin" / "nvcc.exe"), cands)
            self.assertEqual(maya.find_nvcc([75]), (str(self.toolkit / "bin" / "nvcc.exe"), (13, 5)))

    def test_the_given_toolkit_is_used_whatever_its_folder(self):
        """toolkit_root_defs names CUDAToolkit_ROOT for it, so CMake cannot take cudart from another toolkit."""
        nvcc = str(self.toolkit / "bin" / "nvcc.exe")
        defs = maya.toolkit_root_defs(nvcc)
        self.assertEqual(defs, [f"-DCUDAToolkit_ROOT={self.toolkit}"])


class BuildPyCheckTools(unittest.TestCase):
    """tools/build.py's check_tools on Windows: a CUDA build stops without clang-cl saying the winget line, before
    anything downloads; with clang-cl (or off Windows) it passes."""

    def check(self, *, win, clang_cl, backend="cuda"):
        a = B.parse([str(self._dir), "--backend", backend])
        out = io.StringIO()
        with patch.object(B.SG, "WIN", win), patch.object(B.SG, "find_clang_cl", return_value=clang_cl), \
                patch.object(B, "tool", return_value="cmake"), patch.object(B.SG.S, "UI", None), \
                patch("sys.stdout", new=out):
            B.check_tools(a)
        return out.getvalue()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self._dir = str(Path(temp.name) / "build-t4")

    def test_a_windows_cuda_build_without_clang_cl_says_winget(self):
        with self.assertRaises(SystemExit):
            self.check(win=True, clang_cl=None)

    def test_with_clang_cl_the_tools_check_passes(self):
        self.assertEqual(self.check(win=True, clang_cl="C:\\LLVM\\bin\\clang-cl.exe"), "")

    def test_off_windows_no_clang_cl_is_asked_for(self):
        self.assertEqual(self.check(win=False, clang_cl=None), "")

    def test_a_hip_build_needs_no_clang_cl(self):
        self.assertEqual(self.check(win=True, clang_cl=None, backend="hip"), "")


if __name__ == "__main__":
    unittest.main()