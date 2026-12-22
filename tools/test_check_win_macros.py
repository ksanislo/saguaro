"""tools/test_check_win_macros.py - the Windows-macro guard (tools/check_win_macros.py, GitHub #31) must fail on a
reintroduced SDK macro word used as an identifier, leave prose and longer names alone, and hold the NOMINMAX rule;
and the tree itself must be clean.  Mini repos in a temporary folder; no compiler, no GPU.

    python -m unittest tools.test_check_win_macros
"""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_win_macros as C  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GLOBAL = "if(WIN32)\n  add_compile_definitions(NOMINMAX)\nendif()\n"


class WinMacros(unittest.TestCase):
    def repo(self, files, top_cmake=GLOBAL, qfn_cmake=GLOBAL):
        d = Path(tempfile.mkdtemp(prefix="win-macros-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        (d / "engines/qfn").mkdir(parents=True)
        (d / "CMakeLists.txt").write_text(top_cmake)
        (d / "engines/qfn/CMakeLists.txt").write_text(qfn_cmake)
        for rel, text in files.items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return d

    def offenders(self, root):
        found, _ = C.scan(root)
        return [(p.relative_to(root).as_posix(), line, what) for p, line, what in found]

    def test_the_tree_is_clean(self):
        found, n = C.scan(REPO)
        self.assertGreater(n, 100)
        self.assertEqual(found, [], "\n".join(f"{p}:{line}: {w}" for p, line, w in found))

    def test_the_issue_31_names_fail(self):
        root = self.repo({
            "engines/qfn/include/strata/core/read_backing.hpp": "inline int f() {\n    size_t far = 0;\n    return far;\n}\n",
            "engines/qfn/include/strata/program/admit_first.hpp": "inline bool g(bool head, bool small) { return small; }\n",
            "src/ik2/k.cuh": "namespace ik2::k::pascal { void on(); }\n",
            "src/x.cpp": "enum class Kind { OK, ERROR };\nint IGNORE = 0;\n",
        })
        got = self.offenders(root)
        words = sorted({w.split("`")[1] for _, _, w in got})
        self.assertEqual(words, ["ERROR", "IGNORE", "far", "pascal", "small"])
        self.assertIn(("engines/qfn/include/strata/core/read_backing.hpp", 2, "`far` as an identifier"), got)
        self.assertEqual(sum(1 for p, _, _ in got if p.endswith("read_backing.hpp")), 2)   # (each use)

    def test_prose_literals_and_longer_names_are_not_code(self):
        root = self.repo({"src/y.cpp": (
            "// a far read, a small one: the near pages\n"
            "/* ERROR and interface in a comment */\n"
            "const char* s = \"far small near\";\n"
            "const char c = 'x';\n"
            "const char* r = R\"x(small far)x\";\n"
            "bool small_read(int far_pos) { return far_pos > INFINITY_ROWS; }\n")})
        self.assertEqual(self.offenders(root), [])

    def test_outside_the_windows_set_is_not_scanned(self):
        root = self.repo({"tests/t.cpp": "int far = 0;\n", "bench/b.cpp": "int small = 0;\n"})
        self.assertEqual(self.offenders(root), [])

    def test_windows_h_without_a_global_nominmax(self):
        files = {"src/core/p.cu": "#ifdef _WIN32\n#include <windows.h>\n#endif\nint a = std::min(1, 2);\n",
                 "src/core/q.cu": "#ifndef NOMINMAX\n#define NOMINMAX\n#endif\n#include <windows.h>\n"
                                  "int a = std::min(1, 2);\n"}
        # the top project sets it: both files are fine
        self.assertEqual(self.offenders(self.repo(files)), [])
        # it does not (or only in a comment): p.cu must define it, and its bare std::min breaks
        for top in ("", "# if(WIN32) add_compile_definitions(NOMINMAX) endif()\n"):
            got = self.offenders(self.repo(files, top_cmake=top))
            self.assertEqual([(p, line) for p, line, _ in got], [("src/core/p.cu", 2), ("src/core/p.cu", 4)], got)
            self.assertIn("without NOMINMAX", got[0][2])
            self.assertIn("std::min(", got[1][2])

    def test_an_unguarded_nominmax_define_fails(self):
        files = {"src/a.cpp": "#define WIN32_LEAN_AND_MEAN\n#define NOMINMAX\n#include <windows.h>\n",
                 "src/b.cpp": "#ifndef NOMINMAX\n#define NOMINMAX   // why\n#endif\n#include <windows.h>\n"}
        got = self.offenders(self.repo(files))
        self.assertEqual([(p, line) for p, line, _ in got], [("src/a.cpp", 2)], got)
        self.assertIn("#ifndef NOMINMAX", got[0][2])

    def test_the_forms_that_survive_min_max(self):
        root = self.repo({"src/z.cpp": "#include <windows.h>\nint a = (std::min)(1, 2);\nint b = std::max<int>(1, 2);\n"},
                         top_cmake="")
        self.assertEqual([w for _, _, w in self.offenders(root)],
                         ["<windows.h> without NOMINMAX: its CMake project does not set it for every target, so this "
                          "file must define it before the include"])

    def test_main_exit_code(self):
        bad = self.repo({"src/a.hpp": "struct S { int near; };\n"})
        good = self.repo({"src/a.hpp": "struct S { int nearby; };\n"})
        for root, rc in ((bad, 1), (good, 0)):
            argv, sys.argv = sys.argv, ["check_win_macros.py", str(root)]
            try:
                with redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(C.main(), rc, out.getvalue())
            finally:
                sys.argv = argv


if __name__ == "__main__":
    unittest.main()
