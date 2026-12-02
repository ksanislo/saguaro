"""serve/test_update.py - About > Updates: the version compare, the release summary, which folders may update themselves,
and the update itself (a fast-forward to the release's tag, then the server's exit for saguaro.py) - against a throwaway
git "origin" with two releases, nothing from the network.  The mocked answers: a newer tag offers the update, a 404 says
no releases yet, and offline / 403 / 5xx say GitHub could not be reached.

    python -m unittest serve.test_update -v
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import update as U  # noqa: E402

HAVE_GIT = shutil.which("git") is not None


def sh(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
                   cwd=cwd, check=True, capture_output=True)


class Pieces(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(U.vtuple("v1.0.18"), (1, 0, 18))
        self.assertEqual(U.vtuple("1.0.9"), (1, 0, 9))
        self.assertGreater(U.vtuple("v1.0.10"), U.vtuple("1.0.9"))     # numbers, not text
        self.assertIsNone(U.vtuple("--upload-pack=x"))                  # never handed to git
        self.assertIsNone(U.vtuple(None))

    def test_summary_is_the_first_sentence(self):
        notes = "**Maya-L is out: the closest to FP8.**\nUpdate: `git pull`\n\n## What's new\n- a"
        self.assertEqual(U.summary(notes), "Maya-L is out: the closest to FP8.")
        self.assertEqual(U.summary("## What's new\n- only a list"), "- only a list")

    def test_newer(self):
        u = U.Updater("1.0.17", root=Path(tempfile.gettempdir()) / "saguaro-no-such-checkout")   # (no git: VERSION decides)
        u.latest = {"version": "1.0.18", "tag": "v1.0.18"}
        self.assertTrue(u.newer())
        u.latest = {"version": "1.0.17", "tag": "v1.0.17"}
        self.assertFalse(u.newer())

    def test_github_unreachable_is_said_and_retried_later(self):
        u = U.Updater("1.0.17")
        with mock.patch.object(U.urllib.request, "urlopen", side_effect=OSError("offline")):
            info = u.check()
        self.assertIn("GitHub could not be reached", info["error"])
        self.assertFalse(info["newer"])
        self.assertFalse(info["no_releases"])
        with mock.patch.object(U.urllib.request, "urlopen") as again:
            u.check()                                   # within the retry pause: not asked again
            again.assert_not_called()

    def test_404_means_no_releases_yet_not_an_error(self):
        u = U.Updater("1.0.17")
        gone = urllib.error.HTTPError("https://api.github.com/repos/ksanislo/saguaro/releases/latest",
                                      404, "Not Found", None, None)
        with mock.patch.object(U.urllib.request, "urlopen", side_effect=gone):
            info = u.check()                            # GitHub WAS reached: the repo has no releases
        self.assertIsNone(info["error"])
        self.assertTrue(info["no_releases"])
        self.assertIsNone(info["latest"])
        self.assertFalse(info["newer"])
        with mock.patch.object(U.urllib.request, "urlopen") as again:
            u.check()                                   # the usual six hours, not a retry every ten minutes
            again.assert_not_called()

    def test_rate_limit_and_server_errors_keep_the_error_wording(self):
        for code, why in ((403, "rate limit exceeded"), (500, "Internal Server Error")):
            u = U.Updater("1.0.17")
            err = urllib.error.HTTPError("https://api.github.com/repos/ksanislo/saguaro/releases/latest",
                                         code, why, None, None)
            with mock.patch.object(U.urllib.request, "urlopen", side_effect=err):
                info = u.check()
            self.assertIn("GitHub could not be reached", info["error"])
            self.assertFalse(info["no_releases"])
            self.assertIsNone(info["latest"])

    def test_a_newer_tag_offers_the_update(self):
        rel = json.dumps({"tag_name": "v1.0.18", "html_url": "https://github.com/ksanislo/saguaro/releases/tag/v1.0.18",
                          "body": "**Saguaro 1.0.18: the small fixes.**\nUpdate: `git pull`",
                          "published_at": "2026-11-20T10:00:00Z"}).encode()
        r = mock.MagicMock()
        r.__enter__.return_value.read.return_value = rel
        u = U.Updater("1.0.17", root=Path(tempfile.gettempdir()) / "saguaro-no-such-checkout")   # (no git here: this
        # checkout really does hold v1.0.18 in its history, and holds() would say the release is already installed)
        with mock.patch.object(U.urllib.request, "urlopen", return_value=r):
            info = u.check()
        self.assertTrue(info["newer"])
        self.assertIsNone(info["error"])
        self.assertFalse(info["no_releases"])
        self.assertEqual(info["latest"]["version"], "1.0.18")
        self.assertEqual(info["latest"]["tag"], "v1.0.18")
        self.assertEqual(info["latest"]["summary"], "Saguaro 1.0.18: the small fixes.")

    def test_the_version_named_without_git_is_the_version_line(self):
        u = U.Updater("1.0.17", root=Path(tempfile.mkdtemp()) / "not-checked-out")
        self.assertEqual(u.label, "v1.0.17")
        self.assertEqual(u.info()["current_label"], "v1.0.17")

    def test_version_file_is_the_changelog_s_release(self):
        """The server's version is the VERSION file: a release whose file stayed at the one before (upstream's v1.1.86
        was offered as an update for ever after each update).  Here the newest line of our own history is the draft
        section's heading, and VERSION names the same release - its -dev suffix says the release is not out yet."""
        root = Path(U.__file__).resolve().parents[1]
        top = re.search(r"^### Saguaro (\d+\.\d+\.\d+)\b", (root / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
        self.assertIsNotNone(top)
        self.assertEqual((root / "VERSION").read_text(encoding="utf-8").strip().split("-")[0], top.group(1))

    def test_check_off(self):
        with mock.patch.dict(os.environ, {"SAGUARO_UPDATE_CHECK": "0"}), \
                mock.patch.object(U.urllib.request, "urlopen") as net:
            self.assertFalse(U.Updater("1.0.17").check(force=True)["enabled"])
            net.assert_not_called()


@unittest.skipUnless(HAVE_GIT, "git is not installed")
class Updating(unittest.TestCase):
    """An origin with v1.0.0 and v1.0.1, a clone at v1.0.0, and the server's side of the update."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        src = self.tmp / "src"
        src.mkdir()
        sh(src, "init")
        (src / "VERSION").write_text("1.0.0\n")
        sh(src, "add", "VERSION")
        sh(src, "commit", "-m", "1.0.0")
        sh(src, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
        sh(self.tmp, "clone", "-q", str(src), "clone")
        (src / "VERSION").write_text("1.0.1\n")
        sh(src, "commit", "-am", "1.0.1")
        sh(src, "tag", "-a", "v1.0.1", "-m", "v1.0.1")
        self.clone = self.tmp / "clone"
        self.u = U.Updater("1.0.0", root=self.clone)
        self.u.latest = {"version": "1.0.1", "tag": "v1.0.1", "url": None, "summary": ""}
        self.env = mock.patch.dict(os.environ, {U.SUPERVISED: "1"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def svc(self):
        s = mock.Mock()
        s.fifo = threading.Lock()
        return s

    def run_update(self):
        svc = self.svc()
        with mock.patch.object(U.os, "_exit") as ex:
            self.u.start(svc)
            self.u.thread.join(60)
        return svc, ex

    def test_update_moves_to_the_tag_and_ends_for_maya_py(self):
        info = self.u.info()
        self.assertTrue(info["can_update"], info["blocker"])
        svc, ex = self.run_update()
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.1")
        svc.close_for_restart.assert_called_once()
        ex.assert_called_once_with(U.UPDATE_EXIT)

    def test_the_page_names_the_clone_by_its_commit(self):
        label = self.u.info()["current_label"]           # the banner's text, not the VERSION line (U1 step 2)
        self.assertRegex(label, r"^[0-9a-f]{4,} \(\d{4}-\d{2}-\d{2}\)$")
        self.assertNotIn("1.0.0", label)

    def test_a_release_this_folder_already_holds_is_not_offered(self):
        """v1.1.86: the tag's VERSION file still said 1.1.85, so after the update the page offered v1.1.86 again, and
        every click was a model reload.  A folder at the release's tag (or past it) has nothing to update to."""
        sh(self.clone, "fetch", "-q", "--tags", "origin")
        self.assertTrue(self.u.info()["newer"])                 # the tag is known, HEAD is before it: offered
        sh(self.clone, "merge", "-q", "--ff-only", "refs/tags/v1.0.1")
        u = U.Updater("1.0.0", root=self.clone)                 # (started again; the version file left behind)
        u.latest = dict(self.u.latest)
        info = u.info()
        self.assertFalse(info["newer"])
        self.assertFalse(info["can_update"])
        with self.assertRaisesRegex(ValueError, "latest version"):
            u.start(self.svc())
        sh(self.clone, "commit", "-q", "--allow-empty", "-m", "past the release")
        u = U.Updater("1.0.0", root=self.clone)
        u.latest = dict(self.u.latest)
        self.assertFalse(u.info()["newer"])

    def test_local_changes_block_it(self):
        (self.clone / "VERSION").write_text("mine\n")
        info = self.u.info()
        self.assertFalse(info["can_update"])
        self.assertIn("changed by hand", info["blocker"])
        with self.assertRaises(ValueError):
            self.u.start(self.svc())

    def test_not_started_by_maya_sh(self):
        del os.environ[U.SUPERVISED]
        self.assertIn("setup.sh", self.u.info()["blocker"])

    def test_not_a_checkout(self):
        shutil.rmtree(self.clone / ".git", onerror=lambda f, p, e: (os.chmod(p, 0o700), f(p)))
        self.assertIn("not a git checkout", self.u.info()["blocker"])
        self.assertIn("download", self.u.info()["by_hand"])

    def test_a_diverged_folder_fails_and_keeps_serving(self):
        sh(self.clone, "commit", "--allow-empty", "-m", "a commit of my own")
        svc, ex = self.run_update()
        ex.assert_not_called()
        svc.close_for_restart.assert_not_called()
        self.assertEqual(self.u.state["state"], "failed")
        self.assertIn("git pull", self.u.state["error"])
        self.assertEqual((self.clone / "VERSION").read_text().strip(), "1.0.0")


if __name__ == "__main__":
    unittest.main()
