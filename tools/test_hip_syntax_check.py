"""tools/hip_syntax_check.py's discovery and command shapes, without a compiler: the file list covers engines/qfn
(the Qwen4 engine's HIP build) beside the src/ + models/ trees, every engines/qfn .cu on disk is either checked or
listed in QFN_CUDA_ONLY with a reason, the CUDA-only list never goes stale, the models/ walk reaches every family .cu
on disk with each family's CMake flags (nemochonk's three GPU libraries: the backend define, the MoE define, both),
and the two trees' flag shapes - the strata_hip_runtime interface's and strata_mmq's (GGML_USE_HIP) - come out of
command() with the engine's defines, includes and force-includes.

    python -m unittest tools.test_hip_syntax_check -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hip_syntax_check as H  # noqa: E402

REPO = H.REPO
CLANG = Path("/opt/rocm/llvm/bin/clang++")
ROCm = Path("/opt/rocm")
GGML = Path("/opt/llama.cpp")


def on_disk(tree: str) -> list:
    return sorted(str(p.relative_to(REPO)) for p in (REPO / tree).rglob("*.cu"))


class DiscoveryTests(unittest.TestCase):
    def test_file_list_covers_engines_qfn(self):
        srcs = H.sources([])
        self.assertIn("engines/qfn/src/core/device.cu", srcs)          # (strata_core)
        self.assertIn("engines/qfn/src/kernels/cuda/iq_kernels.cu", srcs)   # (strata_kernels)
        self.assertIn("engines/qfn/src/prefill/kernels.cu", srcs)      # (strata_prefill)
        self.assertIn("engines/qfn/src/prefill/moe_fused_iq.cu", srcs)  # (strata_mmq)
        self.assertIn("engines/qfn/src/basinkv/basinkv_test.cu", srcs)  # (the test target)
        self.assertTrue(any(r.startswith("engines/qfn/") for r in srcs))

    def test_every_engines_qfn_cu_is_checked_or_skipped_with_a_reason(self):
        srcs = set(H.sources([]))
        for rel in on_disk("engines/qfn"):
            if rel in srcs:
                self.assertNotIn(rel, H.QFN_CUDA_ONLY, f"{rel} is both checked and skipped")
                continue
            self.assertIn(rel, H.QFN_CUDA_ONLY, f"{rel} is in neither the file list nor the skip list")
            self.assertTrue(H.QFN_CUDA_ONLY[rel].strip(), f"{rel}'s skip reason is empty")

    def test_skip_list_has_no_stale_entries(self):
        for rel in H.QFN_CUDA_ONLY:
            self.assertTrue((REPO / rel).exists(), f"QFN_CUDA_ONLY names {rel}, which is not on disk")

    def test_skipped_files_name_their_guard(self):
        # (every reason says why no HIP target compiles the file - the guard or the backend that leaves it out)
        for rel, reason in H.QFN_CUDA_ONLY.items():
            self.assertIn("CUDA", reason, f"{rel}: the reason does not name the CUDA-only guard")

    def test_src_and_models_trees_unchanged(self):
        srcs = H.sources([])
        self.assertNotIn("src/kernels/peer_probe.cu", srcs)            # (still the src tree's one skip)
        self.assertIn("src/prefill/ggml_cuda_host.cu", srcs)
        self.assertIn("src/hy4/hy4_kernels.cu", srcs)
        self.assertTrue(any(r.startswith("models/") for r in srcs))
        self.assertFalse(any(r.startswith("engines/") and not r.startswith("engines/qfn/") for r in srcs))

    def test_file_list_covers_every_models_cu(self):
        # (the models/ walk reaches every family .cu on disk - no skip list for the tree: a new family file
        # is swept the moment it lands, the way the engines/qfn test pins that tree)
        srcs = set(H.sources([]))
        cu_on_disk = on_disk("models")
        self.assertTrue(cu_on_disk, "no models/ .cu on disk - the walk has nothing to cover")
        for rel in cu_on_disk:
            self.assertIn(rel, srcs, f"{rel}: the models/ walk misses a .cu on disk")
        self.assertFalse([r for r in srcs if r.startswith("models/") and r not in cu_on_disk])

    def test_explicit_names_bypass_the_skip_list(self):
        # (the brief's FILE arguments compile what they name, as before: a named skipped file is not filtered)
        named = str(REPO / "engines/qfn/src/kernels/cuda/dp4a_mmq.cu")
        self.assertIn("engines/qfn/src/kernels/cuda/dp4a_mmq.cu", H.sources([named]))

    def test_qfn_version_is_parsed_from_the_engine_cmake(self):
        self.assertRegex(H.qfn_version(), r"^\d+\.\d+\.\d+")


class VariantTests(unittest.TestCase):
    def test_one_compile_per_file_except_the_kgeo_variants(self):
        for rel in H.sources([]):
            if not rel.startswith("engines/qfn/"):
                continue
            vs = H.variants(rel)
            if rel in H.QFN_KGEO:
                self.assertEqual(len(vs), 2, f"{rel}: the BLD-4 variant compiles it twice")
                self.assertEqual(vs[1], vs[0] + ["-DSAGUARO_KGEO_QWEN4=1"], f"{rel}: the variant's extra flag")
            else:
                self.assertEqual(len(vs), 1, f"{rel}: expected one compile")
        # (the variant set is exactly the engine's saguaro_kernel_variants() calls on HIP-compiled sources)
        self.assertEqual(len(H.QFN_KGEO), 10)

    def test_per_file_flags(self):
        for rel in ("engines/qfn/src/kernels/cuda/elementwise.cu", "engines/qfn/src/kernels/cuda/quantize_act.cu"):
            self.assertIn("-ffp-contract=off", H.variants(rel)[0], rel)
        self.assertEqual(H.variants("engines/qfn/src/core/device.cu"), [[]])

    def test_models_walk_takes_each_family_cmake_flags(self):
        # (models/nemochonk/CMakeLists.txt's three GPU libraries: nemochonk_kernels' GPU sources take the
        # backend define PUBLIC on the HIP build, nemochonk_moe's moe_gpu.cu the MoE define, nemochonk_mtp
        # links both - and every family file takes models/ on the include path, its CMakeLists' own)
        for rel in on_disk("models/nemochonk/kernels"):
            vs = H.variants(rel)
            self.assertEqual(len(vs), 1, f"{rel}: expected one compile")
            self.assertIn("-DNEMOCHONK_BACKEND_HIP=1", vs[0], rel)
            self.assertIn(f"-I{REPO / 'models'}", vs[0], rel)
        moe = H.variants("models/nemochonk/moe/moe_gpu.cu")
        self.assertEqual(len(moe), 1)
        self.assertIn("-DNEMOCHONK_MOE_GPU=1", moe[0])
        self.assertNotIn("-DNEMOCHONK_BACKEND_HIP=1", moe[0])   # (the MoE library carries no backend define)
        mtp = H.variants("models/nemochonk/mtp/mtp.cu")
        self.assertEqual(len(mtp), 1)
        self.assertIn("-DNEMOCHONK_BACKEND_HIP=1", mtp[0])
        self.assertIn("-DNEMOCHONK_MOE_GPU=1", mtp[0])


class CommandTests(unittest.TestCase):
    def cmd(self, rel, arch="gfx1201", extra=None):
        return H.command(CLANG, ROCm, arch, GGML, Path("."), rel, extra or [])

    def test_strata_shape(self):
        c = self.cmd("engines/qfn/src/core/device.cu")
        for want in ["-DSAGUARO_USE_HIP=1", '-DSAGUARO_HIP_ARCHS="gfx1201"', "-DSAGUARO_WMMA_GFX12=1",
                     "-DSAGUARO_HAVE_DFLASH2=1", "-DSAGUARO_Q6K_EXPERTS=1", "-munsafe-fp-atomics",
                     f"-DSTRATA_VERSION=\"{H.qfn_version()}\"",
                     f"-I{REPO / 'include' / 'maya' / 'hip_compat'}", f"-I{REPO / 'engines' / 'qfn' / 'include'}",
                     f"-I{REPO / 'runtime' / 'mem' / 'include'}", f"-I{REPO / 'include'}",
                     "-include", "-x", "hip", "--offload-arch=gfx1201", "-fsyntax-only"]:
            self.assertIn(want, c, f"device.cu's command lacks {want}")
        # (the three force-includes, in hip_backend.cmake's order: the engine's pre, the compat shim, the engine's post)
        inc = [c[i + 1] for i, x in enumerate(c) if x == "-include"]
        self.assertEqual(inc, [str(REPO / "engines/qfn/include/strata/hip_qfn_pre.h"),
                               str(REPO / "include/maya/hip_compat/cuda_runtime.h"),
                               str(REPO / "engines/qfn/include/strata/hip_qfn_post.h")])
        self.assertEqual(c[-1], str(REPO / "engines/qfn/src/core/device.cu"))

    def test_strata_shape_gfx11_takes_the_wmma_gfx11_define(self):
        c = self.cmd("engines/qfn/src/core/device.cu", arch="gfx1100")
        self.assertIn("-DSAGUARO_WMMA_GFX11=1", c)
        self.assertNotIn("-DSAGUARO_WMMA_GFX12=1", c)

    def test_prefill_files_take_the_mmq_and_blas_defines(self):
        for rel in sorted(H.QFN_PREFILL):
            c = self.cmd(rel)
            for want in ["-DSAGUARO_PREFILL_MMQ=1", "-DSAGUARO_PREFILL_FUSED=1",
                         "-DSAGUARO_HIPBLASLT_AVAILABLE=1", "-DSAGUARO_ROCBLAS_AVAILABLE=1"]:
                self.assertIn(want, c, f"{rel} lacks {want}")
        self.assertNotIn("-DSAGUARO_PREFILL_MMQ=1", self.cmd("engines/qfn/src/core/pinned.cu"))

    def test_mmq_shape(self):
        c = self.cmd("engines/qfn/src/prefill/moe_mmq.cu")
        for want in ["-DGGML_USE_HIP=1", "-DSAGUARO_MMQ_KQUANTS=1", f"-I{GGML / 'ggml' / 'include'}",
                     f"-I{GGML / 'ggml' / 'src'}", f"-I{GGML / 'ggml' / 'src' / 'ggml-cuda'}"]:
            self.assertIn(want, c, f"moe_mmq.cu's command lacks {want}")
        for notwant in ["-DSAGUARO_USE_HIP=1", "-munsafe-fp-atomics", "-include",
                        f"-I{REPO / 'include' / 'maya' / 'hip_compat'}"]:
            self.assertNotIn(notwant, c, f"moe_mmq.cu's command must not carry {notwant} (no strata_hip_runtime)")

    def test_mmq_compat_sources_take_the_shim_dir_only(self):
        for rel in sorted(H.QFN_MMQ_COMPAT):
            self.assertIn(f"-I{REPO / 'include' / 'maya' / 'hip_compat'}", self.cmd(rel), rel)
            self.assertNotIn("-include", self.cmd(rel), rel)   # (the source-file include dir, not force-includes)
        self.assertNotIn(f"-I{REPO / 'include' / 'maya' / 'hip_compat'}",
                         self.cmd("engines/qfn/src/prefill/ggml_cuda_host.cu"))

    def test_src_tree_commands_unchanged(self):
        c = self.cmd("src/prefill/ggml_cuda_host.cu")
        self.assertIn("-DGGML_USE_HIP=1", c)
        c = self.cmd("src/kernels/cuda/exl3.cu")
        self.assertIn("-DMAYA_USE_HIP=1", c)
        self.assertIn("-include", c)

    def test_models_commands_carry_the_hip_runtime_interface(self):
        # (maya_hip_runtime's INTERFACE the family's libraries link: the compat shim's include dir and the
        # cuda_runtime.h force-include, MAYA_USE_HIP; third_party/ggml for the MoE's block layouts rides
        # the base command too)
        for rel in ("models/nemochonk/kernels/gdp_chunk.cu", "models/nemochonk/moe/moe_gpu.cu",
                    "models/nemochonk/mtp/mtp.cu"):
            c = self.cmd(rel, extra=H.variants(rel)[0])
            self.assertIn("-DMAYA_USE_HIP=1", c, rel)
            self.assertIn(f"-I{REPO / 'include' / 'maya' / 'hip_compat'}", c, rel)
            self.assertIn(f"-I{REPO / 'third_party' / 'ggml'}", c, rel)
            self.assertIn(f"-I{REPO / 'models'}", c, rel)
            inc = [c[i + 1] for i, x in enumerate(c) if x == "-include"]
            self.assertEqual(inc, [str(REPO / "include/maya/hip_compat/cuda_runtime.h")], rel)
            self.assertEqual(c[-1], str(REPO / rel), rel)


if __name__ == "__main__":
    unittest.main()