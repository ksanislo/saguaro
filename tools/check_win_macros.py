"""tools/check_win_macros.py - the Windows build must compile: no identifier may be a Windows SDK macro word.

GitHub #31 (v1.3.13): the Windows CUDA 12.8 / sm_61 / clang-cl build stopped on six errors - `far`
(engines/qfn/include/strata/core/read_backing.hpp) and `small`
(engines/qfn/include/strata/program/admit_first.hpp): windef.h defines `far` / `near`, rpcndr.h defines
`#define small char`, and a Windows TU that has seen windows.h before those headers replaces every use of the
macro word with the macro's body - `size_t far = 0` becomes `size_t = 0`.  The identifiers are renamed
(1.3.14 / 1.4); this check is the guard so the collision cannot come back.

    python tools/check_win_macros.py [repo]      # exit 1 and the file:line of each offender

The set is the source the Windows build compiles (.github/workflows/windows.yml: the top project's saguaro-qfn -
engines/qfn as its external project, no test programs - and maya / maya-ds4 / maya-mm3, plus vision-qfn from
engines/qfn/tools/vision): engines/qfn/src, engines/qfn/include, engines/qfn/tools/vision, src and include.  The
test-only trees (tests/, engines/qfn/tests/, bench/) are not in it: no Windows build compiles them.

Two rules, both reading code only - comments and string / character / raw-string literals are stripped first, so
prose may still say "far" or "small" (the preprocessor does not replace a macro name inside one):

1. A whole-word use of a macro word as an identifier is an offender: far, near, small, hyper, interface, IN, OUT,
   OPTIONAL, ERROR, DELETE (the SDK's words, as #31's report and the plan that fixed it name them).  A longer
   identifier that merely contains one (`small_read`, `far_pos`, `INFINITY`) is not: the preprocessor replaces
   whole tokens only.

2. min / max: minwindef.h defines the function-like `min` / `max` macros unless NOMINMAX is set, and a qualified
   `std::min(a, b)` / `std::max(a, b)` written bare then expands into the macro's ternary and stops being a call
   to the standard library's function (the classic Windows break; engines/qfn's CMakeLists.txt sets NOMINMAX for
   every target on WIN32, and the tree's own files that include windows.h set it per file).  A file that includes
   <windows.h> and does not define NOMINMAX is an offender for every bare `std::min(` / `std::max(` it holds.
   The forms that survive the macros are not flagged: the parenthesised `(std::min)(a, b)` (the token before `(`
   is not `min`, so no expansion) and the explicit-template form `std::min<T>(a, b)` (the macro's `(` never
   follows the token `min`).  Bare unqualified `min(a, b)` / `max(a, b)` in the device code is the CUDA builtin's
   own name and is not this check's affair.

No compiler, no GPU, no card time: it reads the sources.  Exit code 0 clean, 1 an offender.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# the SDK's macro words as identifiers (rule 1): whole-word, case-sensitive - the macros themselves are
WORDS = ("far", "near", "small", "hyper", "interface", "IN", "OUT", "OPTIONAL", "ERROR", "DELETE")

# the source sets the Windows build compiles (windows.yml: saguaro-qfn + maya / maya-ds4 / maya-mm3 + vision-qfn)
ROOTS = ("engines/qfn/src", "engines/qfn/include", "engines/qfn/tools/vision", "src", "include")
EXTS = {".h", ".hpp", ".cpp", ".cu", ".cuh", ".inc"}

WORD_RE = {w: re.compile(r"(?<![A-Za-z0-9_])" + re.escape(w) + r"(?![A-Za-z0-9_])") for w in WORDS}
# rule 2: `std::min(` / `std::max(` with the `(` right after the name, and no `(` before `std` (the
# parenthesised (std::min)(...) form); `std::min<T>(` never matches - the name is not followed by `(`
STD_MINMAX_RE = re.compile(r"(?<!\()std::(min|max)\s*\(")
RAW_STRING_RE = re.compile(r'R"([^\\ ()\t]*)\(')


def code_spans(text: str):
    """The code spans of a whole file: comments and string / character / raw-string literals removed."""
    spans = []
    i, n = 0, len(text)
    start = 0
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            spans.append((start, i))
            j = text.find("\n", i)
            if j < 0:
                return spans, n
            i = j
            start = i
        elif c == "/" and i + 1 < n and text[i + 1] == "*":
            spans.append((start, i))
            j = text.find("*/", i + 2)
            if j < 0:
                return spans, n
            i = j + 2
            start = i
        elif c == "R" and i + 1 < n and text[i + 1] == '"':
            m = RAW_STRING_RE.match(text, i)
            if m:
                spans.append((start, i))
                j = text.find(")" + m.group(1) + '"', m.end())
                if j < 0:
                    return spans, n
                i = j + len(m.group(1)) + 2
                start = i
            else:
                i += 1
        elif c == '"' or c == "'":
            spans.append((start, i))
            q = c
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == q:
                    j += 1
                    break
                if text[j] == "\n" and q == "'":   # an unterminated char literal: the line ends it
                    j += 1
                    break
                j += 1
            i = j
            start = i
        else:
            i += 1
    spans.append((start, n))
    return spans, n


def line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def scan_file(path: Path, text: str):
    """The offenders of one source file: (line, what) list."""
    offenders = []
    spans, _ = code_spans(text)
    for (s, e) in spans:
        chunk = text[s:e]
        for w, rx in WORD_RE.items():
            for m in rx.finditer(chunk):
                offenders.append((line_of(text, s + m.start()), f"`{w}` as an identifier"))
        # rule 2 only where windows.h is in reach and NOMINMAX is not set in this file
        if "#include <windows.h>" in text and "NOMINMAX" not in text:
            for m in STD_MINMAX_RE.finditer(chunk):
                offenders.append((line_of(text, s + m.start()),
                                  f"bare `std::{m.group(1)}(` with <windows.h> and no NOMINMAX"))
    offenders.sort()
    return offenders


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("repo", nargs="?", default=".", help="the repository root (default: cwd)")
    args = ap.parse_args()
    root = Path(args.repo)

    files = []
    for rel in ROOTS:
        d = root / rel
        if d.is_dir():
            files.extend(sorted(p for p in d.rglob("*") if p.suffix in EXTS and p.is_file()))

    bad = 0
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            print(f"FAIL: cannot read {p}: {e}")
            bad += 1
            continue
        for line, what in scan_file(p, text):
            print(f"FAIL: {p}:{line}: {what}")
            bad += 1

    if bad:
        print(f"\n{bad} offender(s) in {len(files)} file(s) scanned - the Windows build stops on them "
              f"(GitHub #31): rename the identifier (the macros replace whole tokens: a longer name is safe).")
        return 1
    print(f"clean: no Windows SDK macro word used as an identifier in the {len(files)} file(s) of the "
          f"Windows-compiled source set ({', '.join(ROOTS)}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())