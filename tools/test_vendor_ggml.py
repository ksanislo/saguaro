"""tools/test_vendor_ggml.py - third_party/ggml is exactly what VERSION.txt's file list says, at the pin setup.py
downloads (1.2.9 vendored ggml: the engines build from this folder, so the folder and the two lists - VERSION.txt's
and setup.py's commit - must not drift, and tools/vendor_ggml.py must be able to re-make it from a checkout).

    python -m unittest tools.test_vendor_ggml
"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vendor_ggml as V  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "third_party" / "ggml"
TOOL = REPO / "tools" / "vendor_ggml.py"


class Folder(unittest.TestCase):
    def test_folder_matches_its_list(self):
        pats = V.rules(DEST / "VERSION.txt")
        files = V.tree(DEST)
        self.assertTrue(pats and files)
        for f in files:
            self.assertTrue(any(V.matches(p, f) for p in pats), f"{f} is not on VERSION.txt's list")
        for p in pats:
            self.assertTrue(any(V.matches(p, f) for f in files), f"{p}: on the list, no file in the folder")

    def test_check_passes_on_the_repo(self):
        r = subprocess.run([sys.executable, str(TOOL), "--check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_pin_is_the_pin_of_the_tools(self):
        sys.path.insert(0, str(REPO))
        try:
            import setup as S
        finally:
            sys.path.pop(0)
        head = (DEST / "VERSION.txt").read_text(encoding="utf-8").splitlines()[1]
        self.assertEqual(head.split()[0], S.LLAMA_CPP_COMMIT)

    def test_the_fork_file_is_on_the_list(self):
        # ggml/src/ggml-common-tq.h is NOT from the pinned upstream (the agentionai fork's trellis formats): the list
        # must still cover it, and VERSION.txt must still say it is the exception.
        self.assertTrue(any(V.matches(p, "ggml/src/ggml-common-tq.h") for p in V.rules(DEST / "VERSION.txt")))
        self.assertIn("073bc9e68", (DEST / "VERSION.txt").read_text(encoding="utf-8"))


class Matcher(unittest.TestCase):
    def test_segments_and_globs(self):
        self.assertTrue(V.matches("ggml/src/*.c", "ggml/src/ggml.c"))
        self.assertFalse(V.matches("ggml/src/*.c", "ggml/src/ggml-cpu/x.c"))   # * stays inside its segment
        self.assertTrue(V.matches("ggml/src/ggml-cpu/**", "ggml/src/ggml-cpu/a/b.c"))
        self.assertTrue(V.matches("ggml/src/ggml-cpu/**", "ggml/src/ggml-cpu/x.h"))
        self.assertFalse(V.matches("ggml/src/ggml-cpu/**", "ggml/src/ggml-cuda/x.h"))
        self.assertTrue(V.matches("*.patch", "mmq-fused-swiglu.patch"))
        self.assertFalse(V.matches("*.patch", "ggml/a.patch"))


class CommitInfo(unittest.TestCase):
    """the tool trusts a git tree to its HEAD, refuses a git tree on another commit, and takes the commit from the
    command line for setup.py's zip unpack (a tree with no .git to ask)."""

    def git_tree(self, root: Path) -> str:
        src = root / "llama.cpp"
        (src / "ggml").mkdir(parents=True)
        (src / "ggml/include").mkdir()
        (src / "ggml/include/ggml.h").write_text("x", encoding="utf-8")
        for c in (["init", "-q"], ["add", "-A"],
                  ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"]):
            subprocess.run(["git", "-C", str(src)] + c, check=True)
        return subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()

    def test_git_tree_matches_and_refuses(self):
        with tempfile.TemporaryDirectory() as t:
            head = self.git_tree(Path(t))
            self.assertEqual(V.commit_info(Path(t) / "llama.cpp", head)[0], head)
            self.assertRegex(V.commit_info(Path(t) / "llama.cpp", head)[1], r"^(Mon|Tue|Wed|Thu|Fri|Sat|Sun) ")
            with self.assertRaises(SystemExit) as e:
                V.commit_info(Path(t) / "llama.cpp", "0123456789abcdef" * 2 + "0123456789ab")
            self.assertIn("not 0123456789", str(e.exception))

    def test_no_git_needs_the_commit_named(self):
        with tempfile.TemporaryDirectory() as t:
            plain = Path(t) / "llama.cpp"
            (plain / "ggml/include").mkdir(parents=True)
            self.assertEqual(V.commit_info(plain, "0123456789abcdef" * 2 + "0123456789ab")[0],
                             "0123456789abcdef" * 2 + "0123456789ab")
            with self.assertRaises(SystemExit):
                V.commit_info(plain, "")


class ReVendor(unittest.TestCase):
    """a mini checkout through the tool: the list is copied, VERSION.txt's pin line rewritten, our .patch files and
    the fork header left alone, and nothing else of llama.cpp moves in."""

    def fixture(self, root: Path):
        src, dest = root / "llama.cpp", root / "ggml"
        for rel in ("LICENSE", "ggml/CMakeLists.txt", "ggml/include/ggml.h", "ggml/include/gguf.h",
                    "ggml/src/ggml.c", "ggml/src/ggml-impl.h", "ggml/src/ggml-cpu/repack.cpp",
                    "ggml/src/ggml-cuda/mmq.cuh", "ggml/src/ggml-cuda/template-instances/mmq-instance-q2_0.cu",
                    "ggml/src/ggml-metal/ggml-metal.m"):
            f = src / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(rel.upper(), encoding="utf-8")
        (src / "llama.cpp").write_text("not vendored", encoding="utf-8")       # llama.cpp proper: never copied
        (dest / "ggml" / "src").mkdir(parents=True)
        for rel, text in (("VERSION.txt",
                           "ggml vendored from ggml-org/llama.cpp at commit\noldcommit (a date).\n\nProse.\n\n"
                           "Files:\nLICENSE\nVERSION.txt\n*.patch\nggml/CMakeLists.txt\nggml/include/ggml.h\n"
                           "ggml/include/gguf.h\nggml/src/*.c\nggml/src/*.h\nggml/src/ggml-cpu/**\n"
                           "ggml/src/ggml-cuda/**\n"),
                          ("mine.patch", "a patch of ours\n"),
                          ("ggml/src/ggml-common-tq.h", "the fork's file\n")):
            f = dest / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(text, encoding="utf-8")
        subprocess.run(["git", "-C", str(src), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(src), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(src), "-c", "user.email=t@t", "-c", "user.name=t",
                        "commit", "-qm", "x"], check=True)
        head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        return src, dest, head

    def run_tool(self, src: Path, dest: Path, expect=0):
        r = subprocess.run([sys.executable, str(TOOL), str(src), "--dest", str(dest)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, expect, r.stdout + r.stderr)
        return r

    def test_copy_list_rewrite_keep(self):
        with tempfile.TemporaryDirectory() as t:
            src, dest, head = self.fixture(Path(t))
            self.run_tool(src, dest)
            self.assertEqual((dest / "LICENSE").read_text(), "LICENSE")
            self.assertEqual((dest / "ggml/src/ggml.c").read_text(), "GGML/SRC/GGML.C")
            self.assertEqual((dest / "ggml/src/ggml-cuda/template-instances/mmq-instance-q2_0.cu").read_text(),
                             "GGML/SRC/GGML-CUDA/TEMPLATE-INSTANCES/MMQ-INSTANCE-Q2_0.CU")
            self.assertEqual((dest / "mine.patch").read_text(), "a patch of ours\n")           # *.patch: ours
            self.assertEqual((dest / "ggml/src/ggml-common-tq.h").read_text(), "the fork's file\n")
            self.assertFalse((dest / "llama.cpp").exists())                                    # never copied
            self.assertFalse((dest / "ggml/src/ggml-metal").exists())                          # off the list

    def test_pin_line_rewritten_prose_and_list_kept(self):
        with tempfile.TemporaryDirectory() as t:
            src, dest, head = self.fixture(Path(t))
            self.run_tool(src, dest)
            text = (dest / "VERSION.txt").read_text(encoding="utf-8")
            lines = text.splitlines()
            self.assertEqual(lines[1].split()[0], head)                                        # the git HEAD's pin
            self.assertRegex(lines[1], r"\((Mon|Tue|Wed|Thu|Fri|Sat|Sun) ")                    # its date
            self.assertIn("Prose.", text)                                                      # the rule text kept
            self.assertIn("ggml/src/ggml-cuda/**", text)                                       # the file list kept

    def test_check_finds_drift(self):
        with tempfile.TemporaryDirectory() as t:
            src, dest, _ = self.fixture(Path(t))
            self.run_tool(src, dest)
            self.assertEqual(subprocess.run([sys.executable, str(TOOL), "--check", "--dest", str(dest)],
                                            capture_output=True, text=True).returncode, 0)
            (dest / "surprise.c").write_text("x", encoding="utf-8")                            # off the list
            r = subprocess.run([sys.executable, str(TOOL), "--check", "--dest", str(dest)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 1)
            self.assertIn("surprise.c", r.stdout)


if __name__ == "__main__":
    unittest.main()
