"""tools/test_maya_bench_compare.py - the --bench --compare harness defects the 1.2.5 release sweep found (12-01,
PLAN-h1-compare-harness.md): conversations kept between rounds (the fixed bench prompts read back as a kept
conversation, ~7 tok/s prompt lines from round 2 on), the other checkout built from only part of this build's
CMake cache (a HIP configure without its CMAKE_PREFIX_PATH, a renamed option the old tree never sees, a standalone
engines/qfn build folder that cannot build at all), and the INFO start check refusing a pair whose expert arena
differs by a few slots.  No GPU, no network, no engine process; git and subprocess are mocked where a real one
would run.

    python -m unittest tools.test_maya_bench_compare -v
"""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import saguaro as maya  # noqa: E402
import maya_bench as MB  # noqa: E402


class KeptConversations(unittest.TestCase):
    """Defect 1: a slot/session folder the engine keeps conversations in is shared between the rounds and between
    the two sides of an A/B (both run on the same pack).  Every --compare session must start with empty ones, in a
    throwaway folder, without touching the user's own conversations."""

    def test_named_slot_dirs_redirect(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r1-this"
            c = MB.throwaway_conversations({"env": {"SAGUARO_DS4_SLOT_DIR": "/models/x/var/slots",
                                                    "SAGUARO_DS4_SLOT_KEEP": "1"}, "args": []}, f)
            self.assertEqual(c["env"]["SAGUARO_DS4_SLOT_DIR"], str(f))
            self.assertEqual(c["env"]["SAGUARO_DS4_SLOT_KEEP"], "1")      # (only the folder moves; keeping stays set)
            self.assertTrue(f.is_dir())                                   # (fresh: the engine finds it empty)

    def test_default_folders_redirect_when_unnamed(self):
        # GLM and DeepSeek keep conversations without the config naming a folder (their default is the SHARED
        # pack's); the round-2 read-back happened on exactly such configs, so the redirect cannot wait for one
        for fam, key in (("glm", "SAGUARO_GLM_SLOT_DIR"), ("deepseek", "SAGUARO_DS4_SLOT_DIR")):
            with tempfile.TemporaryDirectory() as d:
                c = MB.throwaway_conversations({"args": []}, Path(d) / "r", fam)
                self.assertEqual(c["env"][key], str(Path(d) / "r"))

    def test_engines_that_save_only_when_named_get_nothing_unnamed(self):
        with tempfile.TemporaryDirectory() as d:
            c = MB.throwaway_conversations({"env": {"SAGUARO_MM3_SLOT_DIR": "/x/slots"}, "args": []},
                                           Path(d) / "r", "minimax")
            self.assertEqual(c["env"]["SAGUARO_MM3_SLOT_DIR"], str(Path(d) / "r"))
            c2 = MB.throwaway_conversations({"args": []}, Path(d) / "r2", "minimax")
            self.assertFalse(any(str(k).endswith("_SLOT_DIR") for k in c2.get("env") or {}))

    def test_qfn_session_dir_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "r"
            c = MB.throwaway_conversations({"args": ["--pack", "/m/p", "--session-dir", "/m/p/var/sessions",
                                                     "--batch", "2", "--session-dir", "/m/p/var/sessions-2"],
                                            "user_args": ["--session-dir", "/other/sessions"]}, f, "qfn")
            a = c["args"]
            self.assertEqual(a[a.index("--session-dir") + 1], str(f))     # (the config's own folder, replaced)
            self.assertEqual(a[a.index("--batch") + 1], "2")              # (... the rest of it, left alone)
            self.assertEqual(c["user_args"], ["--session-dir", str(f)])   # (user_args win at the real start)
            # and every occurrence, not only the first: the engine keeps the LAST --session-dir it parses
            self.assertEqual([a[i + 1] for i, x in enumerate(a) if x == "--session-dir"], [str(f), str(f)])

    def test_original_config_untouched(self):
        cfg = {"args": ["--session-dir", "/m/s"], "env": {"SAGUARO_DS4_SLOT_DIR": "/m/slots"}}
        with tempfile.TemporaryDirectory() as d:
            MB.throwaway_conversations(cfg, Path(d) / "r", "qfn")
        self.assertEqual(cfg["args"], ["--session-dir", "/m/s"])          # (a deep copy: the bench's own cfg stays)
        self.assertEqual(cfg["env"]["SAGUARO_DS4_SLOT_DIR"], "/m/slots")

    def test_compare_gives_every_session_a_fresh_folder(self):
        import inspect
        src = inspect.getsource(maya.bench_compare)
        self.assertIn("MB.throwaway_conversations", src)
        self.assertIn("shutil.rmtree(conv", src)                          # (the folders go with the run)
        self.assertNotIn("runs[side].append(MB.run_session(here", src)    # (no fixed per-side start any more)


class OtherBuildCmake(unittest.TestCase):
    """Defect 2: --compare <ref> configured the other checkout from only part of this build's cache (the 12-01
    mortar HIP configure lost CMAKE_PREFIX_PATH / MAYA_PREFILL_MMQ's build), the renamed engines/qfn options of a
    pre-S11 ref never arrived (v1.2.4 knows those only as STRATA_), and a standalone engines/qfn build folder
    (the P40's build-p40) could not build the other commit at all."""

    SHA = "0123456789abcdef0123456789abcdef01234567"

    CACHE = ("# This is the CMakeCache file.\n"
             "CMAKE_BUILD_TYPE:STRING=Release\n"
             "CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/c++\n"
             "CMAKE_CXX_COMPILER_ID:STRING=GNU\n"
             "CMAKE_CXX_COMPILER_VERSION:STRING=14.2.0\n"
             "CMAKE_CXX_COMPILER_AR:FILEPATH=/usr/bin/gcc-ar-14\n"
             "CMAKE_AR:FILEPATH=/usr/bin/ar\n"
             "CMAKE_MAKE_PROGRAM:FILEPATH=/usr/bin/ninja\n"
             "CMAKE_PREFIX_PATH:UNINITIALIZED=/opt/rocm/lib/cmake\n"
             "CMAKE_MODULE_PATH:UNINITIALIZED=/m/cmake\n"
             "CMAKE_HIP_COMPILER:FILEPATH=/opt/rocm/lib/llvm/bin/clang++\n"
             "CMAKE_HIP_ARCHITECTURES:STRING=gfx1100\n"
             "MAYA_ENABLE_HIP:BOOL=ON\nMAYA_PREFILL_MMQ:BOOL=ON\nDS4_CUDA_PEER_AR:BOOL=ON\n"
             "SAGUARO_ENABLE_CUDA:BOOL=ON\nSAGUARO_GGML_DIR:PATH=/m/third_party/llama.cpp\n"
             "SAGUARO_QFN:BOOL=ON\nSTRATA_VERSION:STRING=0.1.49.2\n"
             "CMAKE_DLLTOOL:FILEPATH=CMAKE_DLLTOOL-NOTFOUND\n"
             "CMAKE_CACHEFILE_DIR:INTERNAL=/m/build-hip\nCMAKE_GENERATOR:INTERNAL=Ninja\n"
             "CMAKE_HOME_DIRECTORY:INTERNAL=/m/saguaro\nprobe_BINARY_DIR:STATIC=/m/build-hip\n")

    def test_every_own_setting_is_carried(self):
        opts = MB.cmake_options(self.CACHE)
        for want in ("-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_COMPILER=/usr/bin/c++",
                     "-DCMAKE_PREFIX_PATH=/opt/rocm/lib/cmake",          # (the mortar loss: UNINITIALIZED, was never
                     "-DCMAKE_MODULE_PATH=/m/cmake",                      #  in the old keep-list at all)
                     "-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++",
                     "-DCMAKE_HIP_ARCHITECTURES=gfx1100", "-DMAYA_PREFILL_MMQ=ON", "-DDS4_CUDA_PEER_AR=ON",
                     "-DSAGUARO_ENABLE_CUDA=ON", "-DSTRATA_VERSION=0.1.49.2"):
            self.assertIn(want, opts, want)

    def test_cmakes_own_entries_stay_out(self):
        opts = MB.cmake_options(self.CACHE)
        for off in ("-DCMAKE_CXX_COMPILER_ID=GNU", "-DCMAKE_CXX_COMPILER_VERSION=14.2.0",
                    "-DCMAKE_CXX_COMPILER_AR=/usr/bin/gcc-ar-14", "-DCMAKE_AR=/usr/bin/ar",
                    "-DCMAKE_MAKE_PROGRAM=/usr/bin/ninja", "-DCMAKE_DLLTOOL=CMAKE_DLLTOOL-NOTFOUND",
                    "-DCMAKE_CACHEFILE_DIR=/m/build-hip", "-DCMAKE_GENERATOR=Ninja",
                    "-DCMAKE_HOME_DIRECTORY=/m/saguaro", "-Dprobe_BINARY_DIR=/m/build-hip"):
            self.assertNotIn(off, opts, off)

    def test_bare_notfound_and_advanced_values_stay_out(self):
        # the keep-everything parse carries nothing it cannot read: a bare NOTFOUND (a probe that failed without
        # its own X-NOTFOUND prefix) and a value with an inline ADVANCED: marker - neither spelling is in these
        # boxes' caches today (advancedness rides a skipped <KEY>-ADVANCED:INTERNAL line), so this guards tomorrow's
        opts = MB.cmake_options("KEEP_ME:BOOL=ON\nNOPE:FILEPATH=NOTFOUND\nWEIRD:STRING=ADVANCED:ON\nTWIN:BOOL=ON\n")
        self.assertIn("-DKEEP_ME=ON", opts)
        self.assertIn("-DTWIN=ON", opts)
        self.assertNotIn("-DNOPE=NOTFOUND", opts)
        self.assertNotIn("-DWEIRD=ADVANCED:ON", opts)

    def test_renamed_options_get_their_old_spelling_for_a_pre_s11_ref(self):
        opts = MB.cmake_options(self.CACHE, old_engine_names=True)
        self.assertIn("-DSTRATA_PREFILL_MMQ=ON", opts)            # (MAYA_: the top project's older spelling, as ever)
        self.assertIn("-DSTRATA_ENABLE_CUDA=ON", opts)            # (S11 table: engines/qfn's SAGUARO_ as STRATA_)
        self.assertIn("-DSTRATA_GGML_DIR=/m/third_party/llama.cpp", opts)
        self.assertNotIn("-DSTRATA_QFN=ON", opts)                 # (the top's SAGUARO_QFN switch: never renamed)
        self.assertEqual(opts.count("-DSTRATA_VERSION=0.1.49.2"), 1)   # (a kept name: carried once, as itself)
        modern = MB.cmake_options(self.CACHE)                     # (a post-S11 checkout FATALs on a STRATA_ name:
        self.assertIn("-DSAGUARO_ENABLE_CUDA=ON", modern)         #  saguaro_old_names.cmake - so no old twins)
        self.assertNotIn("-DSTRATA_ENABLE_CUDA=ON", modern)

    # ---- the checkout's build: same project, same target, from the cache's own CMAKE_HOME_DIRECTORY

    def _cmakes(self, here, exe, target, build_dir=None, home=None, pre_s11=False, extra_cache=""):
        seen = []

        def fake_run(cmd, **kw):
            seen.append([str(x) for x in cmd])
            if "worktree" in cmd:                 # (a real worktree add leaves the checkout folder behind)
                wt = Path(cmd[cmd.index("--detach") + 1])
                (wt / "engines" / "qfn").mkdir(parents=True, exist_ok=True)
                if not pre_s11:                   # (a checkout of 1.2.5 or newer refuses STRATA_ names there)
                    old = wt / "engines" / "qfn" / "cmake"
                    old.mkdir(parents=True, exist_ok=True)
                    (old / "saguaro_old_names.cmake").write_text("")
            r = MagicMock()
            r.returncode, r.stderr, r.stdout = 0, "", ""
            return r

        src = build_dir if build_dir is not None else exe.parent
        src.mkdir(parents=True, exist_ok=True)
        cache = extra_cache or "MAYA_ENABLE_HIP:BOOL=ON\n"
        if home:
            cache += f"CMAKE_HOME_DIRECTORY:INTERNAL={home}\n"
        (src / "CMakeCache.txt").write_text(cache)
        with patch.object(MB, "_out", lambda a: self.SHA + "\n"), \
                patch.object(MB.subprocess, "run", fake_run), \
                patch.object(MB.shutil, "which", lambda n: "/usr/bin/ninja" if n == "ninja" else None):
            MB.other_root("50582ac95", here, exe, lambda *a: None, target, build_dir=build_dir)
        return [c for c in seen if c[0] == "cmake"]

    @staticmethod
    def _flag(cmd, flag):
        return cmd[cmd.index(flag) + 1] if flag in cmd else None

    def test_standalone_qfn_build_configures_the_engine_project(self):
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-p40" / "saguaro-qfn"
            cfg, build = self._cmakes(here, exe, "saguaro-qfn", home=here / "engines" / "qfn")
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-S"), str(wt / "engines" / "qfn"))    # (not the top project, which
            self.assertEqual(self._flag(cfg, "-B"), str(wt / "build-p40"))          #  has no target for this folder)
            self.assertEqual(self._flag(build, "--target"), "strata")               # (its engine target, as build.sh)

    def test_standalone_qfn_names_follow_the_checked_out_tree(self):
        cache = "SAGUARO_ENABLE_CUDA:BOOL=ON\n"
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-p40" / "saguaro-qfn"
            cfg, _ = self._cmakes(here, exe, "saguaro-qfn", home=here / "engines" / "qfn",
                                  pre_s11=True, extra_cache=cache)
            self.assertIn("-DSTRATA_ENABLE_CUDA=ON", cfg)     # (a pre-S11 checkout: only the old names mean
            self.assertIn("-DSAGUARO_ENABLE_CUDA=ON", cfg)    #  anything there, the new ones are warnings at most)
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-p40" / "saguaro-qfn"
            cfg, _ = self._cmakes(here, exe, "saguaro-qfn", home=here / "engines" / "qfn", extra_cache=cache)
            self.assertIn("-DSAGUARO_ENABLE_CUDA=ON", cfg)
            self.assertNotIn("-DSTRATA_ENABLE_CUDA=ON", cfg)  # (1.2.5+ refuses STRATA_ names: none are passed)

    def test_top_layout_build_still_configures_the_top_project(self):
        with tempfile.TemporaryDirectory() as d:
            here = Path(d) / "here"
            exe = here / "build-hip" / "qfn" / "saguaro-qfn"
            cfg, build = self._cmakes(here, exe, "saguaro-qfn", build_dir=here / "build-hip",
                                      home=here)             # (the top cache's home is the checkout itself)
            wt = here / ".bench-builds" / self.SHA[:12]
            self.assertEqual(self._flag(cfg, "-S"), str(wt))
            self.assertEqual(self._flag(build, "--target"), "saguaro-qfn")   # (the top's custom target, unchanged)


class InfoStartTolerance(unittest.TestCase):
    """Defect 3: the INFO start check refused a pair whose expert arena differed by a few slots (12-01: 4417 vs
    4420, 4651 vs 4654, 1949 vs 1931) - the builds size their caches slightly differently.  A small expert_slots
    difference now passes and is said; everything that changes the command stays strict."""

    def test_small_expert_slot_differences_pass_and_are_said(self):
        for x, y in ((4417, 4420), (4654, 4651), (1949, 1931), (4000, 4040)):     # (4040: right on 1 %)
            bad, note = MB.fingerprint_pair({"expert_slots": x, "batch_slots": 2},
                                            {"expert_slots": y, "batch_slots": 2})
            self.assertEqual(bad, [], (x, y))
            self.assertIn(f"expert_slots {x} vs {y}", note)

    def test_big_differences_stay_refused(self):
        bad, note = MB.fingerprint_pair({"expert_slots": 1000}, {"expert_slots": 1200})   # 200 > 1 % / 32 slots
        self.assertEqual(bad, ["expert_slots=1000 vs 1200"])
        self.assertEqual(note, "")
        bad, _ = MB.fingerprint_pair({"expert_slots": 4000}, {"expert_slots": 4041})      # just over the 1 %
        self.assertTrue(bad)

    def test_the_batch_window_and_one_sided_numbers_stay_strict(self):
        bad, _ = MB.fingerprint_pair({"expert_slots": 4000, "batch_slots": 2},
                                     {"expert_slots": 4000, "batch_slots": 1})
        self.assertEqual(bad, ["batch_slots=2 vs 1"])
        bad, _ = MB.fingerprint_pair({"expert_slots": 2443, "batch_slots": 2},
                                     {"expert_slots": 2886})          # (the 11-30 pair, refused as ever)
        self.assertEqual(bad, ["expert_slots=2443 vs 2886", "batch_slots=2 vs not said"])
        bad, _ = MB.fingerprint_pair({"expert_slots": 4417}, {})      # (one side silent: another engine, not a
        self.assertEqual(bad, ["expert_slots=4417 vs not said"])      #  rounding of the same arena)

    def test_silent_engines_still_agree(self):
        self.assertEqual(MB.fingerprint_pair({}, {}), ([], ""))       # (the line engines: no INFO numbers at all)


if __name__ == "__main__":
    unittest.main()
