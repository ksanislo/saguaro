#!/usr/bin/env python3
"""tools/win_syntax_check.py - a project's sources through clang for x86_64-pc-windows-msvc with -fsyntax-only, from
Linux: the Windows build's compile errors show without a Windows PC (macros windows.h defines, an MSVC STL gap, a
POSIX header or call without its Windows branch).  Each file takes its own -I/-D flags from a Linux configure's
compile_commands.json - any project's (engines/qfn, the top project, another CMake build) -, against the MSVC CRT +
Windows SDK headers `xwin splat` writes.

    cmake -S engines/qfn -B <cfg> -G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DSAGUARO_ENABLE_CUDA=ON \\
          -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_GGML_DIR=$PWD/third_party/llama.cpp     (configure only: saguaro-qfn)
    cmake -S . -B <cfg> -G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DMAYA_ENABLE_CUDA=ON \\
          -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_GGML_DIR=$PWD/third_party/llama.cpp        (the top project's engines)
    python tools/win_syntax_check.py --compdb <cfg> --xwin <xwin splat dir> --clang <clang 18+> \\
          [--cuda <toolkit root>] [--cu | --hip <ROCm tree>] [--targets T ...] [--all] [-j 16] [FILE ...]

Modes: host C++ of the CUDA build (default); --cu adds the .cu files' host side (clang's CUDA mode, --cuda-host-only;
clang-CUDA rejects a few device constructs nvcc takes - the same files fail with a Linux target too, so read a failure
against that); --hip: the AMD build's host side, every file as HIP with the shims each project forces in
(engines/qfn: cmake/hip_backend.cmake's three -includes; the top project: include/maya/hip_compat/cuda_runtime.h,
tools/hip_syntax_check.py's defines - MAYA_NATIVE_EXPERTS among them - and its third_party/ggml include).  Files: the
sources of --targets (ninja -t inputs; the default is the database's project's engine targets - saguaro-qfn + its kq
libraries for engines/qfn's build, the top project's maya / maya-ds4 / maya-mm3 / maya-hy4 / saguaro-ling /
saguaro-ik2; a database with neither falls back to its whole content), --all (the whole database, tests too), or the
FILEs named (a FILE that is a directory: every database source under it).  Exit 1 and the errors when a file fails.

xwin: its release binary, `xwin --accept-license --arch x86_64 --sdk-version 10.0.22621 splat --output <dir>` (the
default SDK 10.0.26100 has no x86_64 headers in xwin 0.6.5).  clang: any clang 18+, e.g. ROCm's llvm/bin/clang.
SAGUARO_WIN_SYNTAX="<xwin dir>:<clang>" names them for tools/test_win_syntax_check.py's live check (skipped without).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QFN = REPO / "engines" / "qfn"
COMPAT = REPO / "include" / "maya" / "hip_compat"
QFN_TARGETS = ("saguaro-qfn", "strata_kq", "strata_kq_tab")
# the top project's engine targets (CMakeLists.txt: maya's program is named saguaro-glm, the target keeps its old
# one - ninja -t inputs takes both a target's name and its output).  saguaro-ik2 is among them since win2-ik2: its
# build no longer refuses Windows (the NOT WIN32 gate is gone), so there is a Windows side to check
TOP_TARGETS = ("maya", "maya-ds4", "maya-mm3", "maya-hy4", "saguaro-ling", "saguaro-ik2")
QFN_MARK = "/engines/qfn/"   # (a database whose sources sit under engines/qfn is that project's configure)
# engines/qfn's HIP prompt-MMQ library (its CMakeLists.txt, SAGUARO_PREFILL_MMQ on HIP: ggml's HIP vendor header, no shims;
# moe_fused*/moe_f16_kq* also see the compat dir) and the files only its CUDA targets compile
QFN_HIP_GGML = {"moe_mmq.cu", "ggml_cuda_host.cu", "moe_fused.cu", "moe_fused_iq.cu", "moe_fused_iq_qwen4.cu",
                "moe_f16_kq.cu", "moe_f16_kq_qwen4.cu"}
QFN_HIP_SKIP = {"mmq_kq_lib.cu", "mmq_kq_tab_lib.cu", "mmq_nvfp4_w4a4.cu", "mmq_nvfp4_w4a8.cu"}
# the top project's ggml-cuda sources on HIP (tools/hip_syntax_check.py GGML_FILES) and its CUDA-only file
MAYA_HIP_GGML = {"src/prefill/ggml_cuda_host.cu", "src/prefill/moe_fused_rdna4.cu", "src/prefill/moe_mmq.cu"}
MAYA_HIP_SKIP = {"src/kernels/peer_probe.cu"}
MAYA_HIP_DEFS = ["-DMAYA_USE_HIP=1", "-DMAYA_HAS_WMMA=1", "-DMAYA_NATIVE_EXPERTS=1", "-DMAYA_HIPBLASLT_AVAILABLE=1",
                 "-DMAYA_PREFILL_MMQ=1", "-DMAYA_HIP_PREFILL_FUSED=1", "-DDS4_CUDA_PEER_AR=1",
                 "-DHIPBLASLT_USE_ROCROLLER"]
KEEP_PREFIX = ("-I", "-D", "-U", "-std=", "-include", "-m")
KEEP_SPLIT = {"-I", "-D", "-U", "-isystem", "-include"}
WIN_BASE = ["--target=x86_64-pc-windows-msvc", "-fms-compatibility", "-fms-extensions",
            "-fms-compatibility-version=19.40", "-fsyntax-only", "-nostdinc", "-Wno-unknown-cuda-version",
            "-Wno-ignored-attributes", "-Wno-pragma-pack", "-Wno-microsoft-template", "-D_CRT_SECURE_NO_WARNINGS",
            "-DNOMINMAX", "-ferror-limit=0"]


def target_sources(cfg: Path, targets) -> set:
    """The .cpp/.c/.cu files ninja builds for `targets` in the configured `cfg` (recursively); a target the build does
    not know is said on stderr, not passed over in silence (an empty set then means nothing was checked)."""
    out, unknown = set(), []
    for t in targets:
        r = subprocess.run(["ninja", "-C", str(cfg), "-t", "inputs", t], capture_output=True, text=True)
        if r.returncode:
            unknown.append(t)
            continue
        out |= {l if l.startswith("/") else str((cfg / l).resolve()) for l in r.stdout.split()
                if l.endswith((".cpp", ".c", ".cu"))}
    if unknown:
        print("note: this build has no such target: " + ", ".join(unknown), file=sys.stderr)
    return out


def default_targets(by_file: dict) -> tuple:
    """What a bare run checks: engines/qfn's database its engine + kq libraries, the top project's its engine targets;
    any other database the top project's - whose target sources come back empty, and main() then checks the whole
    database instead (an unknown project's targets are not this tool's to guess)."""
    return QFN_TARGETS if any(QFN_MARK in f for f in by_file) else TOP_TARGETS


def chosen(by_file: dict, files, targets, cfg: Path) -> set:
    """The database files the FILE arguments name (a FILE that is a directory: every database source under it) or,
    with no FILEs, the sources of `targets`."""
    if files:
        out = set()
        for f in files:
            p = Path(f).resolve()
            if p.is_dir():
                out |= {k for k in by_file if Path(k).is_relative_to(p)}
            else:
                out.add(str(p))
        return out
    return target_sources(cfg, targets)


def flags_of(entry: dict) -> list:
    """The -I/-D/-U/-std/-include/ISA -m flags of a compile_commands entry (nvcc's or the C++ compiler's); the Linux
    toolkit's -isystem and -march/-mtune go (the Windows headers and --cuda replace them)."""
    args = entry.get("arguments") or shlex.split(entry["command"])
    out, i = [], 1
    while i < len(args):
        a = args[i]
        if a in KEEP_SPLIT and i + 1 < len(args):
            if not (a == "-isystem" and "/cuda" in args[i + 1]):
                out += [a, args[i + 1]]
            i += 2
            continue
        if a.startswith(KEEP_PREFIX) and not a.startswith(("-march", "-mtune", "-mno-")):
            out.append(a)
        i += 1
    return out


def rel(f: str) -> str:
    try:
        return str(Path(f).resolve().relative_to(REPO))
    except ValueError:
        return f


def hip_skipped(f: str) -> bool:
    """A file the AMD build does not compile (its CUDA-only targets' sources)."""
    r = rel(f)
    if r.startswith("engines/qfn/") or "/mmq_tab_kq/" in f:
        return Path(f).name in QFN_HIP_SKIP or "/mmq_tab_kq/" in f
    return r in MAYA_HIP_SKIP


def hip_flags(f: str, arch: str, rocm: Path) -> list:
    """The HIP-mode flags for `f` (before the database's own): its project's defines and forced shims."""
    r, name = rel(f), Path(f).name
    out = ["-x", "hip" if f.endswith(".cu") else "c++", "-D__HIP_PLATFORM_AMD__=1", "-D__HIP_ROCclr__=1"]
    if f.endswith(".cu"):
        out += ["--offload-host-only", f"--offload-arch={arch}", f"--rocm-path={rocm}", "-nogpulib", "-nogpuinc",
                "-include", "__clang_hip_runtime_wrapper.h"]
    qfn_side = r.startswith("engines/qfn/") or "ggml-tq-overlay" in f
    if qfn_side:
        out += [f'-DSAGUARO_HIP_ARCHS="{arch}"', "-DSAGUARO_PREFILL_MMQ=1"]
        if name in QFN_HIP_GGML or "/template-instances/" in f or name == "quantize.cu":
            out += ["-DGGML_USE_HIP=1", "-DSAGUARO_MMQ_KQUANTS=1"]
            if name.startswith(("moe_fused", "moe_f16_kq")):
                out += [f"-I{COMPAT}"]
            return out
        out += ["-DSAGUARO_USE_HIP=1", f"-I{COMPAT}", f"-I{QFN / 'include'}"]
        for h in (REPO / "engines/qfn/include/strata/hip_qfn_pre.h", COMPAT / "cuda_runtime.h",
                  REPO / "engines/qfn/include/strata/hip_qfn_post.h"):
            out += ["-include", str(h)]
        return out
    if r in MAYA_HIP_GGML or "/strata-ggml-cuda/" in f:   # (ggml-cuda's own sources, copied into the build dir)
        return out + ["-DGGML_USE_HIP=1"]
    # (the top project's HIP flags are tools/hip_syntax_check.py's command()'s: its defines - MAYA_VERSION and the
    #  generated maya_build_id.h's -I come from the database's own flags there - plus the compat dir and its shim)
    return out + MAYA_HIP_DEFS + [f'-DMAYA_HIP_ARCHS="{arch}"', f"-I{COMPAT}", f"-I{REPO / 'third_party' / 'ggml'}",
                                  "-include", str(COMPAT / "cuda_runtime.h")]


def command(f: str, entry: dict, clang: str, sysinc: list, cuda: Path | None = None, hip: Path | None = None,
            arch: str = "gfx1201") -> list:
    """The clang command line that checks `f` for Windows."""
    flags = flags_of(entry)
    cmd = [clang] + WIN_BASE
    inc = [x for d in sysinc for x in ("-isystem", str(d))]
    if hip is not None:
        return cmd + hip_flags(f, arch, hip) + inc + ["-isystem", str(hip / "include")] + flags + [f]
    if f.endswith(".cu"):
        cmd += ["-x", "cuda", "--cuda-host-only", "-nocudainc", "-nocudalib", "--cuda-gpu-arch=sm_75",
                "-include", "__clang_cuda_runtime_wrapper.h"] + ([f"--cuda-path={cuda}"] if cuda else [])
    elif f.endswith(".c"):
        cmd += ["-x", "c", "-std=c11"]
        flags = [x for x in flags if not x.startswith("-std=c++")]
    return cmd + inc + flags + [f]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compdb", required=True, type=Path, help="build dir holding compile_commands.json")
    ap.add_argument("--xwin", required=True, type=Path, help="the `xwin splat --output` dir (crt/ and sdk/)")
    ap.add_argument("--clang", default="clang")
    ap.add_argument("--cuda", type=Path, help="a CUDA toolkit root (include/cuda_runtime.h)")
    ap.add_argument("--cu", action="store_true", help="also .cu files (clang CUDA mode, host side only)")
    ap.add_argument("--hip", type=Path, help="a ROCm tree (include/, share/hip/version): the AMD build's host side")
    ap.add_argument("--hip-arch", default="gfx1201")
    ap.add_argument("--targets", nargs="+", default=None,
                    help="ninja targets whose sources to check (default: the database's project's engine targets - "
                         "saguaro-qfn + its kq libraries for engines/qfn's build, maya / maya-ds4 / maya-mm3 / "
                         "maya-hy4 / saguaro-ling for the top project's; a build with neither: every source in it)")
    ap.add_argument("--all", action="store_true", help="every file in the compile database, tests included")
    ap.add_argument("-j", type=int, default=16)
    ap.add_argument("--show", action="store_true", help="print each clang command")
    ap.add_argument("files", nargs="*")
    a = ap.parse_args(argv)
    db = json.loads((a.compdb / "compile_commands.json").read_text())
    by_file = {}
    for e in db:
        by_file.setdefault(str(Path(e["directory"], e["file"]).resolve()), e)
    if a.files:
        want = chosen(by_file, a.files, None, a.compdb)
    elif a.all:
        want = set(by_file)
    else:
        targets = a.targets if a.targets is not None else default_targets(by_file)
        want = chosen(by_file, (), targets, a.compdb)
        if not want:
            if a.targets is not None:
                ap.error("none of the --targets are sources of this build")
            print("note: this build has none of the project's known targets - every source in the database instead",
                  file=sys.stderr)
            want = set(by_file)
    want = sorted(f for f in want if f in by_file and "/third_party/" not in f
                  and (a.cu or a.hip or not f.endswith(".cu")) and not (a.hip and hip_skipped(f)))
    sdk = a.xwin / "sdk" / "include"
    res = subprocess.run([a.clang, "-print-resource-dir"], capture_output=True, text=True).stdout.strip()
    sysinc = [Path(res) / "include", a.xwin / "crt" / "include", sdk / "ucrt", sdk / "um", sdk / "shared"]
    stub_td = None
    if a.cuda and not a.hip:
        sysinc.append(a.cuda / "include")
        # headers a trimmed toolkit (the pip redistributables: no cuRAND, no profiler API) lacks: clang's CUDA wrapper
        # includes cuRAND's, and nothing here uses it; the engines call only cudaProfilerStart / Stop
        stubs = {"curand_mtgp32_kernel.h": "",
                 "cuda_profiler_api.h": "#pragma once\n#include <cuda_runtime_api.h>\n"
                                        "extern \"C\" cudaError_t cudaProfilerStart(void);\n"
                                        "extern \"C\" cudaError_t cudaProfilerStop(void);\n"}
        missing = {k: v for k, v in stubs.items() if not (a.cuda / "include" / k).exists()}
        if missing:
            stub_td = tempfile.TemporaryDirectory(prefix="winsyn-")
            stub = Path(stub_td.name)
            for k, v in missing.items():
                (stub / k).write_text(v)
            sysinc.append(stub)

    def one(f: str):
        cmd = command(f, by_file[f], a.clang, sysinc, a.cuda, a.hip, a.hip_arch)
        if a.show:
            print(shlex.join(cmd))
        r = subprocess.run(cmd, capture_output=True, text=True)
        return f, r.returncode, r.stderr

    bad = 0
    try:
        with cf.ThreadPoolExecutor(a.j) as ex:
            for f, rc, err in ex.map(one, want):
                if rc:
                    bad += 1
                    print(f"FAIL {f}\n{err}")
    finally:
        if stub_td:
            stub_td.cleanup()   # (the stub headers' dir: every check has run with it by now)
    print(f"{len(want) - bad}/{len(want)} files compile for x86_64-pc-windows-msvc")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
