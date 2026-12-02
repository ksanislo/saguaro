"""scratch: the step 1 audit - run tools/check_pre75.py's machinery over the maya-ds4 target's
sources as an sm_61 CUDA pass sees them, and also grep the compiled lines for the bf16 math the
checker's INTRINSICS table does not hold."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_pre75 as cp

WORLD_DS4 = {"__CUDA_ARCH__": "610"}
DS4_TARGETS = ("maya-ds4",)

root = Path(__file__).resolve().parents[1]
cm = (root / "CMakeLists.txt").read_text(encoding="utf-8", errors="replace")
got = {rel for rel in cp.cmake_target_sources(cm, DS4_TARGETS) if rel.endswith((".cu", ".cuh"))}
subdirs = sorted(p.as_posix() for p in (root / "src").glob("*") if p.is_dir())


def bases(rel):
    return [str(Path(rel).parent), (root / "include").as_posix(), (root / "src").as_posix(), *subdirs]


files = {Path(rel).resolve().relative_to(root.resolve()).as_posix()
         for rel in cp.include_closure({(root / rel).as_posix() for rel in got}, bases)}
print(f"# {len(files)} CUDA source(s) in the maya-ds4 sm_61 closure\n")

BF16 = re.compile(r"\b__nv_bfloat16|__nv_bfloat162|\bmake_bfloat16|\b__float2bfloat16|\b__float22bfloat162_rn|"
                  r"\b__bfloat162float|\b__hmul\b|\b__hadd\b|\b__hfma\b.*bf16|bfloat16|\bBF16\b")

bad = []
for rel in sorted(files):
    text = (root / rel).read_text(encoding="utf-8", errors="replace")
    stripped = cp.strip_comments_and_strings(text)
    lines = text.split("\n")
    for no, line in cp.compiled_lines(stripped, WORLD_DS4):
        for name, pat, why in cp.INTRINSICS:
            if re.search(pat, line):
                bad.append((rel, no, name, why))
                break
        else:
            if cp.ASM.search(line) and cp.PRE75_PTX.search(cp.raw_asm_text(lines, no)):
                bad.append((rel, no, "inline PTX", "mma.sync / wgmma / ldmatrix / cp.async"))

bf = []
inc_files = sorted(f for f in files if Path(f).suffix == ".inc")
for rel in sorted(files):
    text = (root / rel).read_text(encoding="utf-8", errors="replace")
    stripped = cp.strip_comments_and_strings(text)
    for no, line in cp.compiled_lines(stripped, WORLD_DS4):
        if BF16.search(line):
            bf.append((rel, no, line.strip()[:110]))

for rel, no, name, why in bad:
    print(f"INTRINSIC {rel}:{no}: {name} ({why})")
print(f"\n# {len(bad)} intrinsic offender(s)")
print(f"\n# .inc files in the closure (not scanned file-by-file): {inc_files}")
for rel, no, txt in bf:
    print(f"BF16      {rel}:{no}: {txt}")
print(f"\n# {len(bf)} bf16-touched compiled line(s)")
