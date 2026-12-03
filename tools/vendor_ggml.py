#!/usr/bin/env python3
"""tools/vendor_ggml.py - (re-)vendor third_party/ggml at a llama.cpp commit.

The engines build ggml from third_party/ggml: the files that commit's build
actually compiles (core + CPU backend + the CUDA MMQ sources), listed in
third_party/ggml/VERSION.txt (the pin, its date and the file-list rule).
Bump the llama.cpp pin? Check it out somewhere and run this over it:

    python tools/vendor_ggml.py <llama.cpp checkout>     # re-copy third_party/ggml
    python tools/vendor_ggml.py <commit>                 # from third_party/llama.cpp
    python tools/vendor_ggml.py --check                  # drift check, writes nothing

The source defaults to third_party/llama.cpp, and a commit names itself in
VERSION.txt - the checkout is trusted to hold it (a zip unpack of it has no
.git to ask, so say nothing a git tree would contradict).  Every file of the
list is copied over the vendored copy, VERSION.txt's pin line and date line are
rewritten, and the list itself keeps the rule text (add a pattern to
VERSION.txt FIRST when a future build proves it needs another file - this tool
copies what the list says, nothing else).  The three things it never touches:
LICENSE is taken from the checkout, the *.patch files are ours (the Metal
build and the MMQ prompt path apply them to a full checkout), and
ggml/src/ggml-common-tq.h is NOT from this upstream at all - it is the trellis
formats of agentionai/llama.cpp 073bc9e68 and moves by hand.

Then read `git diff third_party/ggml`, rebuild both engines, and run
`python -m unittest tools.test_vendor_ggml` - it checks the folder against the
list and the list against setup.py's pin.

No network and no git of its own: nothing is cloned or fetched.
"""
from __future__ import annotations

import argparse
import fnmatch
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "third_party/ggml"
NOT_UPSTREAM = ("VERSION.txt", "*.patch")        # ours, never copied from the checkout


def rules(version_txt: Path) -> list[str]:
    """The "Files:" list of a VERSION.txt, one pattern per line (the tool and the test share this reading)."""
    lines = version_txt.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines[lines.index("Files:") + 1:] if ln.strip()]


def matches(pattern: str, rel: str) -> bool:
    """fnmatch per path segment, with ** for any number of segments ("ggml/src/*.h" is the top level only)."""
    def go(p: list, r: list) -> bool:
        if not p:
            return not r
        if p[0] == "**":
            return go(p[1:], r) or (bool(r) and go(p, r[1:]))
        return bool(r) and fnmatch.fnmatchcase(r[0], p[0]) and go(p[1:], r[1:])
    return go(pattern.split("/"), rel.split("/"))


def tree(base: Path) -> list[str]:
    return sorted(f.relative_to(base).as_posix() for f in base.rglob("*") if f.is_file())


def commit_info(src: Path, want: str) -> tuple[str, str]:
    """(commit, date) of the checkout: from its git when it has one, else the commit named on the command line
    with "unknown" as the date (setup.py's zip unpack carries no .git to ask)."""
    git = src / ".git"
    if git.exists():
        head = subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        if want and head and head != want and not head.startswith(want):
            sys.exit(f"{src} is at {head[:10]}, not {want[:10]}: check the commit out there first "
                     "(git fetch origin <commit> && git checkout <commit>) and run this again")
        date = subprocess.run(["git", "-C", str(src), "log", "-1", "--format=%cd", head or "HEAD"],
                              capture_output=True, text=True).stdout.strip()
        return (head or want), date
    if not want:
        sys.exit(f"{src} has no .git to read the commit from: pass the commit too "
                 "(python tools/vendor_ggml.py <commit> with third_party/llama.cpp, or a checkout path)")
    return want, "unknown (no git in the source tree)"


def relist(text: str, commit: str, date: str) -> str:
    """The VERSION.txt with its pin line and date line rewritten and the rest - the rule text and the Files:
    list - kept as it is."""
    if "\n\n" not in text:   # (a VERSION.txt whose first paragraph was edited away: say it before any copy runs,
                             #  so the folder is never left half re-vendored with an IndexError)
        sys.exit(f"VERSION.txt's first paragraph (the pin line, its date and the blank line after them) is gone: "
                 "put it back and run this again")
    head = (f"ggml vendored from ggml-org/llama.cpp at commit\n{commit} ({date}).\n\n"
            + text.split("\n\n", 1)[1])
    return head if head.endswith("\n") else head + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0].split(" - ")[1])
    ap.add_argument("source", nargs="?", default=str(ROOT / "third_party" / "llama.cpp"),
                    help="llama.cpp checkout to copy from, or the commit third_party/llama.cpp holds")
    ap.add_argument("commit", nargs="?", default="",
                    help="the commit the path argument holds, when that tree has no .git to ask (a zip unpack)")
    ap.add_argument("--dest", default=str(DEST), help=argparse.SUPPRESS)     # (the test vendors into a temp folder)
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 when the folder drifts from VERSION.txt")
    a = ap.parse_args()
    dest = Path(a.dest)
    version = dest / "VERSION.txt"
    if not version.is_file():
        sys.exit(f"{version} is missing: nothing to re-vendor against")
    pats = rules(version)

    if a.check:                                    # (no source needed: the folder against its own list)
        bad = [f for f in tree(dest) if not any(matches(p, f) for p in pats)]
        dead = [p for p in pats if not any(matches(p, f) for f in tree(dest))]
        for f in bad:
            print(f"{dest / f}: not on VERSION.txt's list")
        for p in dead:
            print(f"{p}: VERSION.txt names it, the folder holds no such file")
        if bad or dead:
            return 1
        print(f"vendor_ggml: {len(tree(dest))} files, all on VERSION.txt's list "
              f"(pin {version.read_text(encoding='utf-8').splitlines()[1].split()[0][:10]})")
        return 0

    src_is_dir = Path(a.source).is_dir()
    src = Path(a.source).resolve() if src_is_dir else None
    want = a.commit or ("" if src_is_dir else a.source)
    if src is None:
        src = ROOT / "third_party" / "llama.cpp"
        if not src.is_dir():
            sys.exit(f"neither {a.source} nor {src} is a checkout: pass a llama.cpp checkout (or fetch "
                     "third_party/llama.cpp with saguaro.py's setup first)")

    commit, date = commit_info(src, want)
    new_version = relist(version.read_text(encoding="utf-8"), commit, date)   # (its shape checked before the first
                                                                              #  file is copied - see relist)
    n, missing = 0, []
    for p in pats:
        if p == "VERSION.txt" or p.endswith(".patch"):
            continue                               # ours: this file and the three patches stay as they are
        sub = p.startswith("ggml/")
        base, pat = (src / "ggml", p[len("ggml/"):]) if sub else (src, p)
        hits = [f for f in tree(base) if matches(pat, f)]
        if not hits:
            missing.append(p)
        for h in hits:
            d = dest / (("ggml/" + h) if sub else h)
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / h, d)
            n += 1
    version.write_text(new_version, encoding="utf-8")
    print(f"vendor_ggml: {n} files copied from {src} at {commit[:10]} ({date}) into {dest}")
    for p in missing:
        print(f"  {p}: the checkout holds none - dropped from the list? (the test will say if it is still on it)")
    print("now: read git diff third_party/ggml, rebuild both engines, and run tools/test_vendor_ggml.py;")
    print("ggml/src/ggml-common-tq.h is the agentionai fork's file - it does NOT move with this tool.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
