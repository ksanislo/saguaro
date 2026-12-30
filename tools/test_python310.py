"""Setup takes Python 3.10 (Ubuntu 22.04's own), so nothing shipped may need a newer one just to be read or imported."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "saguaro.py"] + [f for d in ("serve", "tools") for f in (ROOT / d).rglob("*.py")
                                 if not f.name.startswith("test_") and "scratch" not in f.relative_to(ROOT).parts]


class Python310(unittest.TestCase):
    def test_tomllib_has_its_fallback(self):
        # tomllib came with 3.11; pip, which every venv of ours has, carries the same reader
        bad = []
        for f in FILES:
            s = f.read_text(encoding="utf-8-sig")
            bare = len(re.findall(r"^\s*import tomllib", s, re.M)) - len(re.findall(r"^\s*try:\n\s+import tomllib", s, re.M))
            if bare:
                bad.append(str(f.relative_to(ROOT)))
        self.assertEqual(bad, [], "import tomllib without the fallback (see tools/tuning_schema.py)")

    def test_no_backslash_in_an_fstring_expression(self):
        # a SyntaxError before 3.12
        import ast
        import sys
        if sys.version_info < (3, 12):
            for f in FILES:
                compile(f.read_text(encoding="utf-8-sig"), str(f), "exec")
            return
        bad = []
        for f in FILES:
            s = f.read_text(encoding="utf-8-sig")
            lines = [ln.encode() for ln in s.split("\n")]
            for n in ast.walk(ast.parse(s)):
                if isinstance(n, ast.FormattedValue):
                    v = n.value
                    part = lines[v.lineno - 1:v.end_lineno]
                    part[-1] = part[-1][:v.end_col_offset]
                    part[0] = part[0][v.col_offset:]
                    if b"\\" in b"".join(part):
                        bad.append(f"{f.relative_to(ROOT)}:{n.lineno}")
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
