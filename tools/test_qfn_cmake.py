"""The QFN sub-build (engines/qfn, an ExternalProject) is always made with ninja: it must get a ninja, never this build's
make program - a build folder made with make (an install from before 1.2.1) failed its update ("Ninja 1.3 or newer")."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class QfnSubBuild(unittest.TestCase):
    def test_the_sub_build_gets_a_ninja(self):
        text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertNotIn("-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}", text)       # (make's path when this build is make's)
        self.assertIn("find_program(SAGUARO_QFN_NINJA NAMES ninja ninja-build", text)
        self.assertIn('if(CMAKE_GENERATOR MATCHES "Ninja")', text)                 # (its own ninja: the setup's, off the PATH)
        self.assertEqual(text.count("${_qfn_make_arg}"), 2)                        # (CUDA: saguaro-qfn and, since
                                                                                   #  1.3.0, saguaro-qfn-qwen4) ...
        self.assertEqual(text.count("CMAKE_ARGS -DCMAKE_BUILD_TYPE=Release ${_qfn_make} -DCMAKE_HIP_COMPILER"), 2)   # (HIP:
                                                                                                                                 # saguaro-qfn and its qwen4 one)

    def test_the_host_compiler_goes_to_the_sub_build_on_every_arch_list(self):
        """U4: the outer build's pinned host compiler (--host-compiler, or the setup's pick) reaches engines/qfn's
        nvcc on every arch list - before, only the all-pre-Turing branch passed it, so an explicit host compiler
        on a T4 build left the sub-build's nvcc on the default g++ ('unsupported GNU version' mid-compile).  The
        C/C++ compilers stay the Pascal branch's own (it pins them even with no host compiler given)."""
        text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertEqual(text.count("list(APPEND _qfn_extra -DCMAKE_CUDA_HOST_COMPILER=${CMAKE_CUDA_HOST_COMPILER})"), 1)
        self.assertNotIn("set(_qfn_extra -DCMAKE_C_COMPILER", text)                # (the old Pascal-only form)
        self.assertEqual(text.count("list(APPEND _qfn_extra -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"), 1)
        # (the forwarding stands before the Pascal / Volta branch, so both arch lists get it)
        self.assertLess(text.index("list(APPEND _qfn_extra -DCMAKE_CUDA_HOST_COMPILER"),
                        text.index('message(STATUS "Saguaro: saguaro-qfn for sm_${_qfn_old}'))


if __name__ == "__main__":
    unittest.main()
