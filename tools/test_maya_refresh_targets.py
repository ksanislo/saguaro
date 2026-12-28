"""#664: a GLM setup and a DeepSeek setup share one build folder and one build stamp.  After a git pull the first start
compiles only its own engine; the other model's next start must compile its own engine too (CUDA path; the HIP path
is covered in test_maya_hip.py).  The real compile_engine writes the stamp here, cmake is replaced.  No GPU needed."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import saguaro as maya


class RefreshTargetsTests(unittest.TestCase):
    def test_second_model_compiles_its_own_engine_after_an_update(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            build = root / "build"
            build.mkdir()
            nvcc = root / "nvcc"
            nvcc.touch()
            (root / "llama/ggml").mkdir(parents=True)
            (root / "llama/ggml/CMakeLists.txt").touch()
            stamp = build / "MAYA-BUILD.json"
            stamp.write_text(json.dumps({"src": "old", "archs": ["70"], "nvcc": str(nvcc), "gpu_ids": [0],
                                         "llama": str(root / "llama"), "targets": ["maya", "maya-ds4"]}))
            built = []
            confs = []                                 # (conf, targets) per cmake_steps call, for the flag check)

            program = {"maya": "saguaro-glm", "maya-ds4": "saguaro-ds4", "saguaro-ling": "saguaro-ling",
                       "saguaro-model": "saguaro-model"}

            def fake_steps(conf, build_cmd, env, bat, nvcc=None, **kw):
                # one cmake --build call names every target compile_engine's engine_targets chose; the real build
                # makes each one's binary, so the per-target stamp verdict sees it (Ling's build pairs in the host)
                i = build_cmd.index("--target")
                targets = []
                for x in build_cmd[i + 1:]:
                    if x.startswith("-"):
                        break
                    targets.append(x)
                for target in targets:
                    built.append(target)
                    (build / program[target]).write_text("engine")
                confs.append((conf, targets))
                return None

            glm = {"exe": str(build / "saguaro-glm"), "gpu": [0]}
            ds4 = {"exe": str(build / "saguaro-ds4"), "gpu": [0]}
            source = ["new"]
            with patch.object(maya, "EXE", build / "saguaro-glm"), patch.object(maya, "DS4_EXE", build / "saguaro-ds4"), \
                    patch.object(maya, "MM3_EXE", build / "maya-mm3"), patch.object(maya, "MODEL_HOST_EXE", build / "saguaro-model"), \
                    patch.object(maya, "BUILD", build), \
                    patch.object(maya, "STAMP", stamp), patch.object(maya, "say"), patch.object(maya, "ok"), \
                    patch.object(maya.S, "source_hash", side_effect=lambda *_: source[0]), \
                    patch.object(maya, "pick_cmake", return_value="cmake"), \
                    patch.object(maya, "cached_generator", return_value=None), \
                    patch.object(maya, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None), \
                    patch.object(maya, "toolkit_root_defs", return_value=[]), \
                    patch.object(maya, "cuda_lib_dirs", return_value=[]), \
                    patch.object(maya, "cmake_steps", side_effect=fake_steps):
                maya.refresh_engine(glm)              # the first model starts after the pull
                # (PLAN-ports-server-144: GLM's target is a host family now - its build pairs in the model host)
                self.assertEqual(built, ["maya", "saguaro-model"])
                self.assertEqual(json.loads(stamp.read_text())["targets"], ["maya", "saguaro-model"])
                maya.refresh_engine(glm)              # starting it again: nothing more to build
                self.assertEqual(built, ["maya", "saguaro-model"])
                maya.refresh_engine(ds4)              # the other model: its own engine is still the old build
                self.assertEqual(built, ["maya", "saguaro-model", "maya-ds4", "saguaro-model"])
                self.assertEqual(json.loads(stamp.read_text())["targets"], ["maya", "maya-ds4", "saguaro-model"])
                maya.refresh_engine(ds4)
                maya.refresh_engine(glm)
                self.assertEqual(built, ["maya", "saguaro-model", "maya-ds4", "saguaro-model"])
                ling = {"exe": str(build / "saguaro-ling"), "gpu": [0]}
                with patch.object(maya, "LING_EXE", build / "saguaro-ling"):
                    maya.refresh_engine(ling)         # Ling's engine too: the model host that carries the family
                    self.assertEqual(built, ["maya", "saguaro-model", "maya-ds4", "saguaro-model",
                                             "saguaro-ling", "saguaro-model"])
                    self.assertIn("saguaro-ling", json.loads(stamp.read_text())["targets"])
                    self.assertIn("saguaro-model", json.loads(stamp.read_text())["targets"])
                    ling_conf = [c for c, ts in confs if "saguaro-ling" in ts]
                    self.assertEqual(len(ling_conf), 1)            # (one Ling build, and it is the one with the flag)
                    self.assertIn("-DSAGUARO_HOST_LING=ON", ling_conf[0])
                    maya.refresh_engine(ling)         # starting it again: nothing more to build
                    self.assertEqual(built, ["maya", "saguaro-model", "maya-ds4", "saguaro-model",
                                             "saguaro-ling", "saguaro-model"])


class TwoEngineCarryTests(unittest.TestCase):
    """(PLAN-ports-server-144, the 12-28 addition) A machine with two of these engines installed must get a
    saguaro-model that carries BOTH families: the second engine's build must not drop the first one's option.  The
    configure line of the second build names the installed engine's family beside its own - and a build of the first
    engine, once the second is installed, names the second's too.  cmake is replaced; no GPU needed."""
    def carry(self, first: str, second: str) -> list:
        """The -D flags of `second`'s configure line, with both engines installed (built in `first`'s order)."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            build = root / "build"
            build.mkdir()
            nvcc = root / "nvcc"
            nvcc.touch()
            (root / "llama/ggml").mkdir(parents=True)
            (root / "llama/ggml/CMakeLists.txt").touch()
            stamp = build / "MAYA-BUILD.json"
            stamp.write_text(json.dumps({"src": "old", "archs": ["75"], "nvcc": str(nvcc), "gpu_ids": [0],
                                         "llama": str(root / "llama"), "targets": []}))
            program = {"maya": "saguaro-glm", "saguaro-ling": "saguaro-ling", "saguaro-model": "saguaro-model"}
            confs = []

            def fake_steps(conf, build_cmd, env, bat, nvcc=None, **kw):
                i = build_cmd.index("--target")
                targets = []
                for x in build_cmd[i + 1:]:
                    if x.startswith("-"):
                        break
                    targets.append(x)
                for target in targets:
                    (build / program[target]).write_text("engine")
                confs.append(conf)
                return None

            cfgs = {"maya": {"exe": str(build / "saguaro-glm"), "gpu": [0]},
                    "saguaro-ling": {"exe": str(build / "saguaro-ling"), "gpu": [0]}}
            with patch.object(maya, "EXE", build / "saguaro-glm"), \
                    patch.object(maya, "LING_EXE", build / "saguaro-ling"), \
                    patch.object(maya, "MODEL_HOST_EXE", build / "saguaro-model"), \
                    patch.object(maya, "BUILD", build), patch.object(maya, "STAMP", stamp), \
                    patch.object(maya, "say"), patch.object(maya, "ok"), \
                    patch.object(maya.S, "source_hash", return_value="new"), \
                    patch.object(maya, "pick_cmake", return_value="cmake"), \
                    patch.object(maya, "cached_generator", return_value=None), \
                    patch.object(maya, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None), \
                    patch.object(maya, "toolkit_root_defs", return_value=[]), \
                    patch.object(maya, "cuda_lib_dirs", return_value=[]), \
                    patch.object(maya, "cmake_steps", side_effect=fake_steps):
                maya.refresh_engine(cfgs[first])      # the first engine: installed, the host built with its family
                maya.refresh_engine(cfgs[second])     # the second: the host must keep the first one's family
                conf = next(c for c in confs if any(t in c for t in
                             [f"-DSAGUARO_HOST_{maya.HOST_FAMILY_TARGETS[second]}=ON"]))
                return [x for x in conf if x.startswith("-DSAGUARO_HOST_")]

    def test_the_second_build_keeps_the_first_family(self):
        flags = self.carry("maya", "saguaro-ling")
        self.assertIn("-DSAGUARO_HOST_LING=ON", flags)     # (the second engine's own family)
        self.assertIn("-DSAGUARO_HOST_GLM=ON", flags)      # (and the installed first engine's: not dropped)

    def test_the_first_build_keeps_the_second_family_once_installed(self):
        """The other order: Ling first, then GLM - GLM's configure names Ling's family too, once saguaro-ling is
        installed in the folder."""
        flags = self.carry("saguaro-ling", "maya")
        self.assertIn("-DSAGUARO_HOST_GLM=ON", flags)
        self.assertIn("-DSAGUARO_HOST_LING=ON", flags)


class FailedUpdateBuildTests(unittest.TestCase):
    """#805 on NVIDIA: an update whose engine rebuild fails stops with the reason and the fix - the engine compiled
    before is from the older source and never starts under this version's server and config."""
    def test_failed_update_build_never_starts_the_engine_from_before(self):
        with tempfile.TemporaryDirectory() as d:
            build = Path(d) / "build"
            build.mkdir()
            with patch.object(maya, "BUILD", build), patch.object(maya, "STAMP", build / "MAYA-BUILD.json"), \
                    patch.object(maya, "say"), patch.object(maya, "pick_cmake", return_value="cmake"), \
                    patch.object(maya, "cached_generator", return_value=None), \
                    patch.object(maya, "venv_tool", side_effect=lambda n: "/venv/ninja" if n == "ninja" else None), \
                    patch.object(maya, "toolkit_root_defs", return_value=[]), \
                    patch.object(maya, "cmake_steps", return_value="compiling"), \
                    patch.object(maya, "warn", side_effect=AssertionError("no warning-and-go-on")), \
                    patch.object(maya, "fail", side_effect=SystemExit(1)) as stop:
                with self.assertRaises(SystemExit):
                    maya.compile_engine(["70"], [0], "nvcc", None, Path(d) / "llama", "source-sha", soft=True)
            self.assertIn("not started", stop.call_args.args[0])
            self.assertIn("start Saguaro again", stop.call_args.args[1])

    def test_refresh_without_the_cuda_compiler_stops(self):
        with tempfile.TemporaryDirectory() as d:
            build = Path(d) / "build"
            build.mkdir()
            stamp = build / "MAYA-BUILD.json"
            stamp.write_text(json.dumps({"src": "old", "archs": ["70"], "nvcc": str(Path(d) / "gone" / "nvcc"),
                                         "gpu_ids": [0], "llama": str(Path(d) / "llama"), "targets": ["maya"]}))
            with patch.object(maya, "EXE", build / "saguaro-glm"), patch.object(maya, "DS4_EXE", build / "saguaro-ds4"), \
                    patch.object(maya, "MM3_EXE", build / "maya-mm3"), patch.object(maya, "STAMP", stamp), \
                    patch.object(maya, "BUILD", build), patch.object(maya, "say"), \
                    patch.object(maya.S, "source_hash", return_value="new"), \
                    patch.object(maya, "compile_engine", side_effect=AssertionError("nothing to compile with")), \
                    patch.object(maya, "fail", side_effect=SystemExit(1)) as stop:
                with self.assertRaises(SystemExit):
                    maya.refresh_engine({"exe": str(build / "saguaro-glm"), "gpu": [0]})
            self.assertIn("not started", stop.call_args.args[0])
            self.assertIn("--setup --rebuild", stop.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
