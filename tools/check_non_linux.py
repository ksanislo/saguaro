"""tools/check_non_linux.py - the non-Linux stubs of the Mac build's host sources must match the Linux definitions.
On 12-05 a numa_bind signature change (engines/qfn/src/platform/numa.cpp, a Linux-only edit) was found only on the
Mac: the header's declaration and the Linux definition took the new parameter, the `#else` stub kept the old one, and
the macOS link failed there and nowhere else - a stub that drifts is legal C++ (the old-signature stub is an overload
of the declaration, not a conflict), so nothing on a Linux box said a word.  .github/workflows/macos.yml builds the
Metal engine on GitHub's runners; this is the cheap local half of the same catch, usable on mangonel before a merge.

    python tools/check_non_linux.py [repo] [--ggml-dir DIR]   # exit 1 on a mismatch or a stub that no longer compiles

The set is the Mac build's own: the ${S}/platform/ and ${S}/core/ entries of SAGUARO_METAL_HOST_SOURCES in
engines/qfn/metal/CMakeLists.txt (parsed, so a source added to the Metal build is checked without touching this
file).  Each is compiled twice with the Metal build's host flags - the metal_compat stub headers first on the include
path (as engines/qfn/metal/CMakeLists.txt puts them), SAGUARO_NATIVE_EXPERTS=1, SAGUARO_GPU_METAL=1, the same
STRATA_VERSION define - once as it lands (the Linux world: `#if defined(__linux__)` definitions) and once with
-U__linux__ (the non-Linux world: the `#else` stubs, the world a Mac compiles).  The defined external symbols of the
two objects are compared, filtered to the strata:: namespaces (mangled-name prefix): a symbol whose signature differs
between the two worlds - a Linux definition whose stub was not updated, a stub with no Linux counterpart - is the
12-05 break and a FAIL.  A source that no longer compiles in the non-Linux world is a FAIL too (the Mac build breaks
at the compile instead of the link); one that fails only in the Linux world is named (the real Linux build takes the
real CUDA headers, this one the stubs, so that world is the control, not the verdict).  A source that includes
ggml.h (core/mtp.cpp) needs a llama.cpp checkout for its headers: --ggml-dir, $SAGUARO_GGML_DIR or
third_party/llama.cpp, and a source skipped for want of one is named, not hidden - the qfn-metal CI job compiles it
with the real ggml.  No compiler on the box: SKIP and exit 0 (the gate runs this as a pre-check and must not refuse
a host over a missing toolchain).  CPU only: nothing is run, nothing touches a GPU.

Objects land under scratch/check-non-linux/.  Exit code 0 clean (or SKIP), 1 a mismatch or a stub that broke.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

# the mangled-name prefix of everything in the strata:: namespaces (a nested name's first component, 6strata);
# std's and __gnu_cxx's weak symbols - which may mention a strata type as a template argument - start _ZNSt /
# _ZN9__gnu_cxx / _ZSt... and never match, which is the point: their instantiations differ between the two worlds
# with the code, and they are not the engine's interface.
STRATA_SYM = re.compile(r"^_Z[A-Za-z]*6strata")
HOST_SOURCES = re.compile(r"set\(SAGUARO_METAL_HOST_SOURCES\b")
SOURCE_TOKEN = re.compile(r"\$\{S\}/(platform|core)/[A-Za-z0-9_./-]+\.(?:cpp|cu)\b")
GGML_INCLUDE = re.compile(rb"#\s*include\s*[<\"]ggml[\./]")


def find_repo(argv_repo: str | None) -> Path:
    return Path(argv_repo).resolve() if argv_repo else Path(__file__).resolve().parents[1]


def host_sources(repo: Path) -> list:
    """The Mac build's platform/ and core/ sources: the ${S}/platform/ and ${S}/core/ tokens of the
    SAGUARO_METAL_HOST_SOURCES set in engines/qfn/metal/CMakeLists.txt.  Comments are stripped before the set's
    closing parenthesis is looked for (the set's own comments carry parentheses), and a source listed twice is
    checked once."""
    cmake = repo / "engines/qfn/metal/CMakeLists.txt"
    text = cmake.read_text(encoding="utf-8")
    text = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    m = HOST_SOURCES.search(text)
    if not m:
        raise SystemExit(f"check_non_linux: {cmake} has no SAGUARO_METAL_HOST_SOURCES set - the Mac build's "
                         "source list moved; update this check to follow it")
    end = text.find(")", m.end())
    body = text[m.end():end] if end != -1 else text[m.end():]
    srcs, seen = [], set()
    for match in SOURCE_TOKEN.finditer(body):
        rel = match.group(0)[len("${S}/"):]
        path = repo / "engines/qfn/src" / rel
        if not path.exists():
            raise SystemExit(f"check_non_linux: {cmake} lists {rel}, which is not in the tree")
        if path not in seen:
            seen.add(path)
            srcs.append(path)
    return srcs


def ggml_dir(repo: Path, arg: str | None) -> Path | None:
    """A llama.cpp checkout for the ggml headers (core/mtp.cpp's `#include "ggml.h"`): --ggml-dir, then
    $SAGUARO_GGML_DIR, then third_party/llama.cpp where the CI workflows check it out."""
    for cand in (arg, os.environ.get("SAGUARO_GGML_DIR"), str(repo / "third_party/llama.cpp")):
        if cand and (Path(cand) / "ggml/include/ggml.h").exists():
            return Path(cand)
    return None


def defined_strata_symbols(obj: Path) -> set:
    """The STRONG external symbols the object defines, in the strata:: namespaces (nm's T/D/B/R).  Weak symbols
    (W/V: the header's inline functions, guard variables) are not compared: a header-only function that exists in
    one world and not the other is a `#if defined(__linux__)` inside a header - legitimate, and the Mac never calls
    it - while the 12-05 break was a strong definition in a .cpp whose stub drifted."""
    p = subprocess.run(["nm", "--defined-only", "--extern-only", str(obj)], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"check_non_linux: nm failed on {obj}:\n{p.stderr}")
    out = set()
    for line in p.stdout.splitlines():
        fields = line.split()
        if len(fields) < 2 or fields[-2] not in ("T", "D", "B", "R"):
            continue
        name = fields[-1]
        if STRATA_SYM.match(name):
            out.add(name)
    return out


def demangle(names: set) -> list:
    if not names:
        return []
    p = subprocess.run(["c++filt"], input="\n".join(sorted(names)), capture_output=True, text=True)
    if p.returncode != 0:
        return sorted(names)
    return p.stdout.splitlines()


def compiler() -> str | None:
    for c in ("c++", "g++", "clang++"):
        path = shutil.which(c)
        if path:
            return path
    return None


def stub_include_dir(repo: Path) -> Path:
    """metal_compat's stub headers, copied under scratch/check-non-linux (the check writes nothing into the
    tree's own folders).  On x86 the two intrinsics stubs are left out of the copy: metal_compat/immintrin.h and
    cpuid.h hold the arm64 spellings (a Mac is arm64, where the real immintrin.h does not exist), and this box's
    assembler refuses them - the compiler's real x86 headers are the ones both worlds want here.  On arm64 Linux
    they are the only ones that exist and their asm assembles, so the copy is whole."""
    src = repo / "engines/qfn/metal/include/metal_compat"
    dst = repo / "scratch/check-non-linux/stubs"
    if dst.exists():
        shutil.rmtree(dst)
    machine = platform.machine().lower()
    x86 = machine.startswith(("x86", "i386", "i486", "i586", "i686"))
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("immintrin.h", "cpuid.h") if x86 else None)
    return dst


def check_one(args) -> tuple:
    """(path, status, detail): status ok / fail / skip.  Both worlds compiled and their strata:: symbols
    equal: ok.  Anything else: fail, with the differing symbols or the compiler's first lines.  A ggml source
    with no checkout: skip.  A failure of the check's own machinery is this source's fail, never the run's."""
    try:
        return _check_one(args)
    except SystemExit as e:
        return args[0], "fail", str(e)
    except Exception as e:  # noqa: BLE001 - a broken nm or a vanished object is that source's verdict
        return args[0], "fail", f"the check itself failed: {e}"


def _check_one(args) -> tuple:
    path, out_dir, base, ggml = args
    if GGML_INCLUDE.search(path.read_bytes()) and ggml is None:
        return path, "skip", "includes ggml.h and no llama.cpp checkout was found (--ggml-dir, " \
                             "$SAGUARO_GGML_DIR, third_party/llama.cpp)"
    qfn = path.parent.parent.parent
    inc = [f"-I{d}" for d in (base["stubs"], qfn / "metal/include", qfn / "include",
                              qfn / "src", qfn / "src" / "core", qfn / "third_party/ggml")]
    if ggml is not None:
        inc += [f"-I{ggml / 'ggml/include'}", f"-I{ggml / 'ggml/src'}", f"-I{ggml / 'ggml/src/ggml-cpu'}"]
    objs = {}
    for world, extra in (("linux", []), ("non-linux", ["-U__linux__"])):
        obj = Path(out_dir) / f"{path.stem}-{world}.o"
        cmd = [base["cc"], "-std=c++20", "-O0", "-x", "c++", "-c",   # (-x c++: device.cu / pinned.cu compile as
               # C++ on the Metal build too - its CMakeLists sets LANGUAGE CXX for them - and g++ otherwise
               # ignores a file by its extension)
               "-DSAGUARO_NATIVE_EXPERTS=1", "-DSAGUARO_GPU_METAL=1", "-DSTRATA_VERSION=\"0-check\"",
               *inc, *extra, str(path), "-o", str(obj)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            first = "\n  ".join([ln for ln in (p.stdout + p.stderr).splitlines() if ln.strip()][:6])
            if world == "non-linux":
                return path, "fail", f"the non-Linux world - the one a Mac compiles - does not compile:\n  {first}"
            # the Linux world under the check's stub headers: the real Linux build takes the real CUDA headers,
            # so this world's compile is the control's, not the verdict's - named, and the comparison is skipped
            return path, "skip", (f"the Linux world does not compile under the check's stub headers (the real "
                                  f"Linux build takes the real CUDA headers); its stubs were not compared:\n  {first}")
        objs[world] = obj
    linux, non_linux = defined_strata_symbols(objs["linux"]), defined_strata_symbols(objs["non-linux"])
    if linux == non_linux:
        return path, "ok", ""
    only_linux, only_non = linux - non_linux, non_linux - linux
    lines = []
    for world, names in (("the Linux world defines", only_linux), ("the non-Linux world defines", only_non)):
        for name in demangle(names):
            lines.append(f"  {world} but it does not: {name}")
    return path, "fail", "the two worlds do not define the same strata:: symbols:\n" + "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo", nargs="?", help="the repository (default: this script's parent tree)")
    ap.add_argument("--ggml-dir", default=None, help="a llama.cpp checkout for the ggml headers "
                                                     "(default: $SAGUARO_GGML_DIR, then third_party/llama.cpp)")
    a = ap.parse_args(argv)
    repo = find_repo(a.repo)
    cc = compiler()
    if cc is None:
        print("check_non_linux: SKIP - no C++ compiler (c++ / g++ / clang++) on this box")
        return 0
    ggml = ggml_dir(repo, a.ggml_dir)
    srcs = host_sources(repo)
    out_dir = repo / "scratch" / "check-non-linux"
    out_dir.mkdir(parents=True, exist_ok=True)
    stubs = stub_include_dir(repo)
    jobs = [(p, str(out_dir), {"cc": cc, "stubs": stubs}, ggml) for p in srcs]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) // 2)) as ex:
        for r in ex.map(check_one, jobs):
            results.append(r)
            path, status, detail = r
            if status != "ok":
                print(f"{status.upper()} {path.relative_to(repo)}" + (f": {detail}" if detail else ""))
    failed = [r for r in results if r[1] == "fail"]
    skipped = [r for r in results if r[1] == "skip"]
    print(f"check_non_linux: {len(results) - len(skipped) - len(failed)} of {len(results)} source(s) checked "
          f"(the Linux and non-Linux worlds compile and define the same strata:: symbols)"
          + (f", {len(skipped)} skipped" if skipped else "")
          + (f", {len(failed)} FAILED" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())