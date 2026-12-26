#!/usr/bin/env python3
"""The registers and stack of sm61_prompt_mmq's kernels, read from the built code (cuobjdump; no card needed).

    sm61_prompt_mmq_registers.py NVCC LIBRARY...

Two blocks an SM, which the kernels' speed rests on, leave a thread 128 registers.  Past that the compiler does not
fail, it spills to the stack, which lies in the card's memory: right results, slowly.  The kernels have no stack at
all: one that reads its experts in place would have its table of addresses there, and read the weights slowly too.
Exit 1: over a limit, or a kernel is missing.  Exit 77: a build without sm_61 code.
"""
import os
import re
import subprocess
import sys

REGISTERS = 128
STACKS = {"sm61_prompt_mmq_q8_0": [0, 0],                      # 96 and 64 tokens wide
          "sm61_prompt_mmq_k": [0, 0, 0, 0, 0, 0]}             # Q6_K, Q5_K, Q4_K: gathered, in place


def main(nvcc: str, libraries: list[str]) -> int:
    cuobjdump = os.path.join(os.path.dirname(nvcc), "cuobjdump")
    text = "".join(subprocess.run([cuobjdump, "--dump-resource-usage", lib], check=True, text=True,
                                  stdout=subprocess.PIPE).stdout for lib in libraries)
    parts = [p for p in text.split("Fatbin elf code:") if re.search(r"arch = sm_61\b", p)]
    if not parts:
        print("no sm_61 code in this build: skipped")
        return 77
    kernels = re.findall(r"Function (\S+):\s+REG:(\d+) STACK:(\d+)", "".join(parts))
    failed = False
    for name, stacks in STACKS.items():
        found = sorted((int(stack), int(regs)) for symbol, regs, stack in kernels if name in symbol)
        ok = [s for s, _ in found] == stacks and all(r <= REGISTERS for _, r in found)
        print(f"{'ok  ' if ok else 'FAIL'} {name}: registers {[r for _, r in found]} (at most {REGISTERS}), "
              f"stack bytes {[s for s, _ in found]} (expected {stacks})")
        failed |= not ok
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
