"""sm61_hc_fp32_rows in an AMD build: the source compiles to stubs that refuse every window, as dp4a_mmq.cu does.

No ROCm needed: the host compiler takes the file with __HIPCC__ defined. What is left must be plain C++ (no kernel, no CUDA
or HIP header or call), or it does not compile or leaves an undefined symbol. Then the file with a kernel put outside the
guard goes through the same check, which must refuse it.
"""
import pathlib
import shutil
import subprocess
import tempfile
import unittest

QFN = pathlib.Path(__file__).resolve().parents[1] / "engines" / "qfn"
SOURCE = QFN / "src/prefill/sm61_hc_fp32_rows.cu"
CALLS = (QFN / "tests/prefill/sm61_hc_fp32_rows_amd.cpp").read_text(encoding="utf-8")


def amd_stub(text: str, tmp_path: pathlib.Path) -> str:
    """'' when `text` is an AMD stub; else what is wrong."""
    (tmp_path / "unit.cpp").write_text(text)
    (tmp_path / "main.cpp").write_text(CALLS)
    r = subprocess.run(["g++", "-std=c++20", "-D__HIPCC__", "-DSAGUARO_USE_HIP", f"-I{QFN / 'include'}", "unit.cpp", "main.cpp", "-o", "t"],
                       cwd=tmp_path, capture_output=True, text=True)
    if r.returncode:
        return r.stderr or "does not compile"
    r = subprocess.run([str(tmp_path / "t")])
    return "" if r.returncode == 0 else f"call {r.returncode} was taken"


class Tests(unittest.TestCase):
    @unittest.skipIf(shutil.which("g++") is None, "needs g++")
    def test_the_amd_build_gets_stubs(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp_path = pathlib.Path(folder)
            assert amd_stub(SOURCE.read_text(), tmp_path) == ""

    @unittest.skipIf(shutil.which("g++") is None, "needs g++")
    def test_code_outside_the_guard_is_caught(self):
        for mistake in [
            "__global__ void left_outside_the_guard(float* x) { *x = 0; }",       # a kernel outside the guard
            "#include <cuda_runtime.h>\nstatic cudaError_t e = cudaGetLastError();",  # a CUDA call outside it
        ]:
            with self.subTest(mistake=mistake), tempfile.TemporaryDirectory() as folder:
                tmp_path = pathlib.Path(folder)
                assert amd_stub(SOURCE.read_text() + "\n" + mistake + "\n", tmp_path) != ""

    @unittest.skipIf(shutil.which("g++") is None, "needs g++")
    def test_a_stub_that_takes_a_window_is_caught(self):
        with tempfile.TemporaryDirectory() as folder:
            tmp_path = pathlib.Path(folder)
            text = SOURCE.read_text()
            assert "return false" in text
            assert amd_stub(text.replace("return false", "return true"), tmp_path) != ""


if __name__ == "__main__":
    unittest.main()
