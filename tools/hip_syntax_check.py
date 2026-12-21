#!/usr/bin/env python3
"""tools/hip_syntax_check.py - every HIP source of the AMD build through ROCm's clang with -fsyntax-only (host and device
passes, no GPU, no link): a HIP build break shows on a PC without an AMD GPU too, if it has ROCm's compiler and headers.
check_hip_compat.py's scans miss what only a compiler sees (a member a HIP stub lacks, an asm constraint, a missing
overload); this sees those.  The flags mirror CMakeLists.txt's HIP targets (saguaro-glm / -ds4 / -mm3 / -hy4 / -ik2),
models/nemochonk's HIP libraries (nemochonk_kernels / -moe / -mtp, models/nemochonk/CMakeLists.txt) and engines/qfn's
HIP targets (strata_core / -kernels / -engine / -prefill / -mmq, SAGUARO_ENABLE_HIP through
engines/qfn/cmake/hip_backend.cmake); the file list covers the src/ + models/ trees and engines/qfn's, the two
counts printed separately, and the CUDA-only engines/qfn files are listed in QFN_CUDA_ONLY with the guard that
excludes them.

    python tools/hip_syntax_check.py --rocm /opt/rocm [--arch gfx1201] [--ggml third_party/llama.cpp] [-j 8] [FILE ...]

--rocm: a ROCm install, or a copy of its llvm/bin/clang-20 (+ the clang / clang++ links and *.cfg), llvm/lib/clang/20/include,
include/ and share/hip/version (without it clang takes an old HIP and leaves its math wrapper out) - 46 MB as tar.xz;
--ggml: the llama.cpp at setup.py's LLAMA_CPP_COMMIT (src/prefill's ggml kernels compile against its ggml-cuda);
SAGUARO_HIP_SYNTAX_ROCM names it for tools/test_hip_compat.py, which skips the check when it is not set.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CUDA_ONLY = {"src/kernels/peer_probe.cu"}   # (not in any HIP target)
GGML_FILES = {"src/prefill/ggml_cuda_host.cu", "src/prefill/moe_fused_rdna4.cu", "src/prefill/moe_mmq.cu"}
IQ_ONLY = ["-DMAYA_DS4_IQ_ONLY"]
MIN_FORMS = ["-DDS4_IQ_MIN_FORMS", "-DMAYA_DS4_IQ_ONLY"]

# ---- engines/qfn (the Qwen4 engine, strata's targets under SAGUARO_ENABLE_HIP) -------------------------------
# The engine's HIP build (tools/qfn/build_hip.sh: -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSAGUARO_ENABLE_HIP=ON
# -DSAGUARO_PREFILL_MMQ=ON -DSAGUARO_BUILD_TESTS=ON) compiles every .cu under src/, bench/ and tests/ as HIP
# (hip_backend.cmake's LANGUAGE HIP glob), but only the ones a target names: the skips below are the files no HIP
# target compiles, each with the guard that leaves it out.
QFN = "engines/qfn"
QFN_CUDA_ONLY = {
    "engines/qfn/bench/micro/fusions_parity.cu": "fusions_parity: SAGUARO_ENABLE_CUDA only",
    "engines/qfn/src/kernels/cuda/dp4a_mmq.cu": "strata_mmq's dp4a tiles: the CUDA branch only (the HIP branch leaves them out)",
    "engines/qfn/src/kernels/cuda/hc_q8_load_bench.cu": "hc_q8_load_bench: SAGUARO_ENABLE_CUDA only",
    "engines/qfn/src/prefill/gdn_chunk.cu": "strata_prefill: SAGUARO_ENABLE_CUDA only (the Volta dispatch)",
    "engines/qfn/src/prefill/gdn_rec_parity.cu": "the parity block: SAGUARO_ENABLE_CUDA only (cp.async)",
    "engines/qfn/src/prefill/gemm_bf16_parity.cu": "the parity block: SAGUARO_ENABLE_CUDA only",
    "engines/qfn/src/prefill/gemm_f32_parity.cu": "the parity block: SAGUARO_ENABLE_CUDA only",
    "engines/qfn/src/prefill/gemm_grow_beside_spin_test.cu": "the parity block: SAGUARO_ENABLE_CUDA only",
    "engines/qfn/src/prefill/gemm_h16_parity.cu": "the parity block: SAGUARO_ENABLE_CUDA only",
    "engines/qfn/src/prefill/gr_upmix_parity.cu": "the parity block: SAGUARO_ENABLE_CUDA only",
    "engines/qfn/src/prefill/mmq_kq_lib.cu": "saguaro_kq: CUDA only (no kq libraries on HIP)",
    "engines/qfn/src/prefill/mmq_kq_tab_lib.cu": "saguaro_kq_tab: CUDA only (no kq libraries on HIP)",
    "engines/qfn/src/prefill/mmq_nvfp4_w4a4.cu": "strata_mmq_w4a4: CUDA only (RTX 50's FP4 MMA)",
    "engines/qfn/src/prefill/mmq_nvfp4_w4a8.cu": "strata_mmq's NVFP4 W4A8: the CUDA branch only",
    "engines/qfn/tests/core/dma_batch_parity.cu": "dma_batch_parity: SAGUARO_ENABLE_CUDA only",
    "engines/qfn/tests/core/host_graph_launch_test.cu": "host_graph_launch_test: SAGUARO_ENABLE_CUDA only",
    "engines/qfn/tests/cuda/prefill_mmq_tab_test.cu": "SAGUARO_MMQ_TAB: CUDA only, off by default",
}
# strata_mmq (SAGUARO_PREFILL_MMQ's HIP branch): the ggml MMQ library's shape - GGML_USE_HIP, the pinned llama.cpp's
# ggml-cuda headers, no strata_hip_runtime interface (no SAGUARO_USE_HIP, no force-includes).  Its trellis overlay
# (SAGUARO_MMQ_TQ / SAGUARO_MMQ_IQ1M and the overlay's include dirs) is written into the BUILD tree at configure
# time (cmake/strata_ggml_tq_overlay.cmake) and so has no place here; these compiles are the overlay's base path.
QFN_MMQ = {"engines/qfn/src/prefill/moe_mmq.cu", "engines/qfn/src/prefill/moe_fused.cu",
           "engines/qfn/src/prefill/moe_fused_iq.cu", "engines/qfn/src/prefill/moe_f16_kq.cu",
           "engines/qfn/src/prefill/ggml_cuda_host.cu"}
# (the source-file INCLUDE_DIRECTORIES: these three take the hip_compat shim, ggml's MMQ sources do not)
QFN_MMQ_COMPAT = {"engines/qfn/src/prefill/moe_fused.cu", "engines/qfn/src/prefill/moe_fused_iq.cu",
                  "engines/qfn/src/prefill/moe_f16_kq.cu"}
QFN_PREFILL = {"engines/qfn/src/prefill/gemm.cu", "engines/qfn/src/prefill/kernels.cu",
               "engines/qfn/src/prefill/wmma_gemm.cu"}   # (strata_prefill: SAGUARO_PREFILL_MMQ / _FUSED, PUBLIC)
# (the HIP branch's COMPILE_OPTIONS: Q8_K's multiply stays two roundings, the embedding gather too)
QFN_FFP_OFF = {"engines/qfn/src/kernels/cuda/elementwise.cu", "engines/qfn/src/kernels/cuda/quantize_act.cu"}
# BLD-4's saguaro_kernel_variants(): the same source compiled a second time under SAGUARO_KGEO_QWEN4=1 (the qwen4
# variant's object library) - the seven strata_kernels sources, strata_prefill's kernels.cu and strata_mmq's
# moe_fused_iq.cu / moe_f16_kq.cu (gdn_chunk.cu's variant is CUDA-only).
QFN_KGEO = {"engines/qfn/src/kernels/cuda/s2_expert_grouped.cu", "engines/qfn/src/kernels/cuda/native_ple_postops.cu",
            "engines/qfn/src/kernels/cuda/fused_gr.cu", "engines/qfn/src/kernels/cuda/qsa_decode_attn.cu",
            "engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu", "engines/qfn/src/kernels/cuda/qsa_pattn.cu",
            "engines/qfn/src/kernels/cuda/iq_kernels.cu", "engines/qfn/src/prefill/kernels.cu",
            "engines/qfn/src/prefill/moe_fused_iq.cu", "engines/qfn/src/prefill/moe_f16_kq.cu"}


def qfn_version() -> str:
    """project(strata VERSION ...) from engines/qfn/CMakeLists.txt: the STRATA_VERSION define's value."""
    m = re.search(r"project\(strata VERSION ([0-9][0-9.]*)",
                  (REPO / QFN / "CMakeLists.txt").read_text(encoding="utf-8"))
    return m.group(1) if m else "0"


def inc(*dirs) -> list:
    return [f"-I{REPO / d}" for d in dirs]


HY4_INC = ("src/hy4", "src/hy4/ds4", "src/ds4", "src/mm3")   # (saguaro-hy4's order: its own ds4 copy first)


def variants(rel: str) -> list:
    """The extra flags of each target that compiles the file (one entry a distinct compile)."""
    # saguaro-ling's build (CMakeLists.txt's ling target): the IQ lane at its minimal forms, the post-SiLU clamp,
    # its own headers first, then hy4's, ds4's, mm3's and the GLM kernel dir (ling compiles hy4's and the glmd
    # kernels too, so those shared files are checked with this config as well as their home target's)
    LING = MIN_FORMS + ["-DMAYA_LING_SWIGLU"] + inc("src/ling", "src/hy4", "src/ds4", "src/mm3", "src/kernels/cuda")
    # models/nemochonk's three GPU libraries (models/nemochonk/CMakeLists.txt): nemochonk_kernels'
    # NEMOCHONK_KERNELS_GPU_SRC take the models/ include + NEMOCHONK_BACKEND_HIP (PUBLIC on the HIP build);
    # nemochonk_moe's moe_gpu.cu takes models/ + third_party/ggml (the ggml block layouts; third_party/ggml
    # rides the base command's -I already) and NEMOCHONK_MOE_GPU (PUBLIC); nemochonk_mtp links both, so its
    # mtp.cu carries both defines over both include dirs.  maya_hip_runtime's interface (MAYA_USE_HIP,
    # MAYA_HAS_WMMA, MAYA_HIP_ARCHS, the hip_compat include dir, the cuda_runtime.h force-include,
    # -munsafe-fp-atomics) the base command already carries.
    if rel == "models/nemochonk/moe/moe_gpu.cu":
        return [["-DNEMOCHONK_MOE_GPU=1"] + inc("models")]
    if rel == "models/nemochonk/mtp/mtp.cu":
        return [["-DNEMOCHONK_BACKEND_HIP=1", "-DNEMOCHONK_MOE_GPU=1"] + inc("models")]
    if rel.startswith("models/nemochonk/kernels/"):   # (the family's kernels library: the backend define is PUBLIC)
        return [["-DNEMOCHONK_BACKEND_HIP=1"] + inc("models")]
    if rel.startswith("models/"):   # (the model families' kernels, e.g. glimmer's: -I models per its CMakeLists)
        return [inc("models")]
    if rel.startswith("engines/qfn/"):
        # the engine's per-file flags (the target's own live in qfn_command()); the KGEO files compile twice, as
        # saguaro_kernel_variants() compiles them: the base and the SAGUARO_KGEO_QWEN4=1 variant
        extra = ["-ffp-contract=off"] if rel in QFN_FFP_OFF else []
        if rel in QFN_KGEO:
            return [extra, extra + ["-DSAGUARO_KGEO_QWEN4=1"]]
        return [extra]
    if rel.startswith("src/ik2/"):
        return [["-ffp-contract=on"] + (MIN_FORMS if rel.endswith(("ik2_draft.cu", "ik2_main.cu")) else []) +
                inc(*HY4_INC, "src/ik2", "src/strata_fmt")]
    if rel.startswith("src/ling/"):
        return [LING]
    if rel == "src/hy4/hy4_kernels.cu":   # (ling's order puts src/ling first: hy4_kernels.cu reaches ling's
        return [MIN_FORMS + inc(*HY4_INC), LING]   #  ds4_iq.cuh routing header there, hy4's own build its copy)
    if rel.startswith("src/hy4/"):
        return [MIN_FORMS + inc(*HY4_INC)]
    if rel.startswith("src/mm3/"):
        return [IQ_ONLY + inc("src/mm3")]
    if rel in ("src/ds4/ds4_iq.cu", "src/ds4/ds4_lt.cu"):   # saguaro-ds4's, saguaro-mm3's and saguaro-ling's builds
        return [[], IQ_ONLY, LING]
    if rel in ("src/kernels/cuda/glmd_dec.cu", "src/kernels/cuda/glmd_batch.cu"):   # saguaro-ling's only (never HIP-
        return [LING]   #  built anywhere else; the first HIP compile of them is this check / that build)
    if rel in ("src/kernels/cuda/elementwise.cu", "src/kernels/cuda/quantize_act.cu"):
        return [["-ffp-contract=off"]]
    if rel == "src/kernels/cuda/exl3.cu":
        return [["-ffp-contract=on"]]
    return [[]]


def sources(names) -> list:
    if names:
        return [str(Path(n).resolve().relative_to(REPO)) for n in names]
    return sorted(str(p.relative_to(REPO)) for d in ("src", "models", "engines/qfn") for p in (REPO / d).rglob("*.cu")
                  if str(p.relative_to(REPO)) not in CUDA_ONLY
                  and str(p.relative_to(REPO)) not in QFN_CUDA_ONLY)


def qfn_command(clang: Path, rocm: Path, arch: str, ggml: Path, rel: str, extra: list) -> list:
    # engines/qfn's HIP build (SAGUARO_ENABLE_HIP, cmake/hip_backend.cmake), two flag shapes: strata_mmq's (the
    # ggml MMQ library: GGML_USE_HIP and the pinned llama.cpp's ggml-cuda headers, no strata_hip_runtime interface)
    # and everything else's (the strata_hip_runtime interface: SAGUARO_USE_HIP, the hip_compat shim force-included
    # between the engine's two headers, -munsafe-fp-atomics).  Both carry the directory-scope defines
    # (STRATA_VERSION, SAGUARO_Q6K_EXPERTS) and include dirs (the engine's include/, the runtime's, the top's).
    # SAGUARO_BUILD_STAMP rides the same way but no .cu reads it, so it stays out; the trellis overlay's defines
    # (SAGUARO_MMQ_TQ / SAGUARO_MMQ_IQ1M) name build-tree files and stay out with it (see QFN_MMQ's comment).
    base = [str(clang), "-x", "hip", f"--offload-arch={arch}", f"--rocm-path={rocm}", "-nogpulib", "-std=c++20",
            "-fsyntax-only", "-w", "-Wpointer-arith", "-Werror=pointer-arith",
            "-D__HIP_PLATFORM_AMD__=1", "-D__HIP_ROCclr__=1", "-DNDEBUG", f"-I{rocm / 'include'}"]
    dirs = [f"-I{REPO / 'runtime' / 'mem' / 'include'}", f"-I{REPO / 'runtime' / 'platform' / 'include'}",
            f"-I{REPO / 'include'}", f"-I{REPO / 'runtime' / 'sample' / 'include'}"]
    ver = f'-DSTRATA_VERSION="{qfn_version()}"'
    if rel in QFN_MMQ:
        inc = [f"-I{ggml / 'ggml' / 'include'}", f"-I{ggml / 'ggml' / 'src'}",
               f"-I{ggml / 'ggml' / 'src' / 'ggml-cuda'}", f"-I{REPO / QFN / 'include'}", *dirs]
        if rel in QFN_MMQ_COMPAT:
            inc.append(f"-I{REPO / 'include' / 'maya' / 'hip_compat'}")
        return base + ["-DGGML_USE_HIP=1", "-DSAGUARO_MMQ_KQUANTS=1", "-DSAGUARO_Q6K_EXPERTS=1", ver,
                       *inc, *extra, str(REPO / rel)]
    wmma = ("" if not arch.startswith(("gfx11", "gfx12")) else
            "-DSAGUARO_WMMA_GFX11=1" if arch.startswith("gfx11") else "-DSAGUARO_WMMA_GFX12=1")
    # strata_prefill's PRIVATE defines: a full ROCm install (mortar's build) finds hipBLASLt and rocBLAS, and the
    # solution-table paths they open compile here too (the syntax toolchain carries their headers)
    blas = ["-DSAGUARO_HIPBLASLT_AVAILABLE=1", "-DSAGUARO_ROCBLAS_AVAILABLE=1"] if rel in QFN_PREFILL else []
    return base + ["-DSAGUARO_USE_HIP=1", f'-DSAGUARO_HIP_ARCHS="{arch}"', wmma, "-DSAGUARO_HAVE_DFLASH2=1",
                   "-DSAGUARO_Q6K_EXPERTS=1", ver,
                   f"-I{REPO / 'include' / 'maya' / 'hip_compat'}", f"-I{REPO / QFN / 'include'}", *dirs,
                   f"-I{REPO / QFN / 'third_party' / 'ggml'}", "-munsafe-fp-atomics",
                   "-include", str(REPO / QFN / "include" / "strata" / "hip_qfn_pre.h"),
                   "-include", str(REPO / "include" / "maya" / "hip_compat" / "cuda_runtime.h"),
                   "-include", str(REPO / QFN / "include" / "strata" / "hip_qfn_post.h"),
                   *(["-DSAGUARO_PREFILL_MMQ=1", "-DSAGUARO_PREFILL_FUSED=1"] if rel in QFN_PREFILL else []),
                   *blas, *extra, str(REPO / rel)]


def command(clang: Path, rocm: Path, arch: str, ggml: Path, gen: Path, rel: str, extra: list) -> list:
    if rel.startswith("engines/qfn/"):
        return qfn_command(clang, rocm, arch, ggml, rel, extra)
    # (the two -Wpointer-arith flags ride after -w on purpose: ROCm's clang treats arithmetic on a void* as a hard
    #  error in C++ - mortar's batch 18 - and where a build has it as a warning instead, these keep it an error)
    base = [str(clang), "-x", "hip", f"--offload-arch={arch}", f"--rocm-path={rocm}", "-nogpulib", "-std=c++20",
            "-fsyntax-only", "-w", "-Wpointer-arith", "-Werror=pointer-arith",
            "-D__HIP_PLATFORM_AMD__=1", "-D__HIP_ROCclr__=1", "-DNDEBUG",
            f"-I{REPO / 'include'}", f"-I{ggml / 'ggml/include'}", f"-I{rocm / 'include'}"]
    if rel in GGML_FILES:   # (llama.cpp's own HIP kernels: ggml-cuda's headers, no hip_compat)
        return base + ["-DGGML_USE_HIP=1", f"-I{ggml / 'ggml/src'}", f"-I{ggml / 'ggml/src/ggml-cuda'}",
                       str(REPO / rel)]
    return base + ["-DMAYA_USE_HIP=1", "-DMAYA_HAS_WMMA=1", f'-DMAYA_HIP_ARCHS="{arch}"',
                   "-DMAYA_NATIVE_EXPERTS=1", "-DMAYA_HIPBLASLT_AVAILABLE=1", "-DMAYA_PREFILL_MMQ=1",
                   "-DMAYA_HIP_PREFILL_FUSED=1", "-DDS4_CUDA_PEER_AR=1", "-DHIPBLASLT_USE_ROCROLLER",
                   '-DMAYA_VERSION="0"', f"-I{REPO / 'include/maya/hip_compat'}",
                   f"-I{REPO / 'third_party/ggml'}", f"-I{gen}",
                   "-include", str(REPO / "include/maya/hip_compat/cuda_runtime.h")] + extra + [str(REPO / rel)]


def check(rocm: Path, arch: str = "gfx1201", ggml: Path | None = None, jobs: int = os.cpu_count() or 4,
          names=()) -> list:
    """[(file, flags, first error lines)] for every compile that fails."""
    clang = rocm / "llvm" / "bin" / "clang++"
    ggml = ggml or REPO / "third_party" / "llama.cpp"
    if not clang.exists():
        raise FileNotFoundError(f"{clang} not found")
    if not (ggml / "ggml" / "include").exists():
        raise FileNotFoundError(f"{ggml}/ggml/include not found (--ggml: the llama.cpp checkout the setup fetches)")
    with tempfile.TemporaryDirectory() as gen:
        Path(gen, "maya_build_id.h").write_text('#define MAYA_BUILD_ID "syntax"\n#define MAYA_RELEASE "0"\n')
        jobs_ = [(rel, ex) for rel in sources(names) for ex in variants(rel)]

        def one(job):
            rel, ex = job
            r = subprocess.run(command(clang, rocm, arch, ggml, Path(gen), rel, ex), capture_output=True, text=True)
            if r.returncode == 0:
                return None
            errs = [ln for ln in r.stderr.splitlines() if "error:" in ln]
            return rel, " ".join(ex), "\n".join(errs[:8] or r.stderr.splitlines()[-8:])

        with cf.ThreadPoolExecutor(max(1, jobs)) as pool:
            return [x for x in pool.map(one, jobs_) if x is not None]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rocm", default=os.environ.get("SAGUARO_HIP_SYNTAX_ROCM") or os.environ.get("ROCM_PATH") or "/opt/rocm")
    ap.add_argument("--arch", default="gfx1201")
    ap.add_argument("--ggml", help="llama.cpp checkout (default third_party/llama.cpp)")
    ap.add_argument("-j", type=int, default=os.cpu_count() or 4)
    ap.add_argument("files", nargs="*")
    a = ap.parse_args()
    bad = check(Path(a.rocm), a.arch, Path(a.ggml) if a.ggml else None, a.j, a.files)
    for rel, ex, msg in bad:
        print(f"FAIL {rel} {ex}\n{msg}\n")
    rels = sources(a.files)
    qfn = [r for r in rels if r.startswith("engines/qfn/")]
    src = [r for r in rels if not r.startswith("engines/qfn/")]
    n_q = sum(len(variants(r)) for r in qfn)
    n_s = sum(len(variants(r)) for r in src)
    q_bad = sum(1 for rel, _, _ in bad if rel.startswith("engines/qfn/"))
    line = ""
    if n_s:
        line += f"src/ {n_s - (len(bad) - q_bad)} of {n_s}"
    if n_q:
        line += ("" if not line else ", ") + f"engines/qfn {n_q - q_bad} of {n_q}"
    print(line + f" HIP compiles clean for {a.arch}" + ("" if not bad else f", {len(bad)} FAIL"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
