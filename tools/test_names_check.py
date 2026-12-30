"""tools/test_names_check.py - config/names.csv stays complete (PLAN-names-list-145 step 3).

The check lives where the other tree checks run: the tools suite, pinned the way tools/
test_check_env_ban.py pins the env ban - the tree passes today, and a drift fails here instead of
being seen (or not seen) once in a while.  names_check.py --check fails the build's lint when:

  * an occurrence matches no read shape (a new read shape cannot slip in unreviewed - the scanner's
    own rule, tools/names_scan.py),
  * the tree reads a name config/names.csv lacks (the CSV stays complete - the plan's rule),
  * the CSV carries a row the tree reads nowhere (stale - the name went away or its reads died),
  * a DEAD / BEHAVIOUR-CHANGING-DELETE ledger contradicts the scan (both ledgers are reviewed by hand).

TreeToday pins the tree as it is; FailureTests feed the check fixture trees under scratch/ (the
house rule: every folder the tests make is removed, also when they fail) - a new read shape, a name
the CSV lacks, a stale row, a bad header and a bad class each fail with their own message.  No GPU,
no engine; the check is pure source reading, like tools/check_env_ban.py:

    python -m unittest tools.test_names_check -v
"""
from __future__ import annotations

import csv
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import names_check as NC  # noqa: E402
import names_scan as NS  # noqa: E402

HEADER = ["name", "where_read", "default", "does", "class"]


def _scratch_root():
    """Temp trees stay under the worktree's git-ignored scratch/ (the house rule), never the system temp."""
    scratch = ROOT / "scratch"
    scratch.mkdir(exist_ok=True)
    return str(scratch)


class TreeToday(unittest.TestCase):
    def test_the_tree_passes_today(self):
        problems, stats = NC.check()
        self.assertEqual(problems, [])
        n_names, n_sites, n_rows = stats
        self.assertGreater(n_names, 0)
        self.assertGreaterEqual(n_rows, n_names)

    def test_the_cli_passes_today(self):
        # (the plan's interface: python3 tools/names_check.py --check, rc 0 while the CSV carries
        # every read name)
        self.assertEqual(NC.main(["--check"]), 0)

    def test_the_cli_without_the_flag_prints_help(self):
        self.assertEqual(NC.main([]), 2)


class FailureTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="nameschk-", dir=_scratch_root()))
        self.addCleanup(shutil.rmtree, self.root, True)
        self.csv_path = self.root / "names.csv"

    def _write(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def _write_csv(self, rows):
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows([HEADER] + rows)

    def test_an_unclassified_occurrence_fails(self):
        # (a new read shape: a call no shape knows, in a production file - the scanner's own rule)
        self._write("src/x.cpp", 'int probe() { return unknown(cfg, "SAGUARO_BRAND_NEW"); }\n')
        self._write_csv([["SAGUARO_OTHER", "src/x.cpp:1", "unset", "d", "TUNING"]])
        problems, _ = NC.check(self.root, self.csv_path)
        self.assertTrue(any("unclassified occurrence" in p and "SAGUARO_BRAND_NEW" in p
                            for p in problems), problems)

    def test_a_name_the_csv_lacks_fails(self):
        # (the tree reads a real getenv name the CSV does not carry: re-run names_scan --csv is the fix)
        self._write("src/x.cpp", 'int probe() { return std::getenv("SAGUARO_TREE_READ"); }\n')
        self._write_csv([])
        problems, _ = NC.check(self.root, self.csv_path)
        self.assertTrue(any("the tree reads SAGUARO_TREE_READ and the CSV lacks it" in p
                            for p in problems), problems)

    def test_a_stale_row_fails(self):
        # (a CSV row for a name the tree reads nowhere - the name went away)
        self._write_csv([["SAGUARO_GONE", "read nowhere", "-", "d", "TUNING"]])
        problems, _ = NC.check(self.root, self.csv_path)
        self.assertTrue(any("the CSV carries SAGUARO_GONE" in p and "reads it nowhere" in p
                            for p in problems), problems)

    def test_a_dead_ledger_row_is_not_stale(self):
        # (the DEAD ledger's rows carry no read site by rule - they are exempt from the stale check)
        self._write_csv([[n, "read nowhere", "-", "d", "DEAD"] for n in sorted(NS.DEAD_NAMES)])
        problems, _ = NC.check(self.root, self.csv_path)
        self.assertEqual(problems, [])

    def test_a_bad_header_or_class_fails(self):
        self._write("src/x.cpp", "int probe() { return 0; }\n")
        self.csv_path.write_text("name,other\n", encoding="utf-8")
        problems, _ = NC.check(self.root, self.csv_path)
        self.assertTrue(any("the header is not" in p for p in problems), problems)
        self._write_csv([["SAGUARO_WAT", "src/x.cpp:1", "unset", "d", "WAT"]])
        problems, _ = NC.check(self.root, self.csv_path)
        self.assertTrue(any("has class 'WAT'" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()