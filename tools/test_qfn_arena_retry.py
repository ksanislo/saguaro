"""tools/test_qfn_arena_retry.py - issue #1 item 5, the engine's own start: a launch right after another CUDA
process exited can find the driver not done handing the card back - cudaMalloc answers out of memory with the
room arriving a moment later (the reporter's "layer split, CUDA1 weights: the weight arena does not fit (721
MiB needed, 551 MiB of 22905 MiB free on that card)").  generate.cpp now waits that out: a bounded retry
(500 ms apart, ~20 s, only while free VRAM keeps rising), logged, at BOTH arena sites - the main weight
arena and each layer-split stage's.  The behavior itself needs a real card (a manager test, listed in the
issue report); these checks hold the shape of the code on a CPU-only checkout, the way the Pascal build
checks read the CMakeLists: the wait function, its bound and its conditions, and both call sites wired to
it only on an out-of-memory first answer.

    python -m unittest tools.test_qfn_arena_retry -v
"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "engines" / "qfn" / "src" / "program" / "generate.cpp").read_text(encoding="utf-8")


class ArenaWait(unittest.TestCase):
    def test_the_wait_function_exists_with_a_bound(self):
        m = re.search(r"static cudaError_t arena_malloc_wait\(void\*& ptr, uint64_t bytes, const char\* who\)"
                      r"\s*\{(.*?)\n\}", SRC, re.S)
        self.assertIsNotNone(m, "arena_malloc_wait is not in generate.cpp")
        body = m.group(1)
        self.assertIn("waited > 20.0", body)                         # (~20 s bound)
        self.assertIn("milliseconds(500)", body)                     # (500 ms apart)
        self.assertIn("free_b <= last_free", body)                   # (retry only while the free room rises)
        self.assertIn("cudaMalloc(&ptr, (size_t) bytes)", body)      # (it is the allocation retrying)
        self.assertIn("cudaErrorMemoryAllocation", body)             # (still OOM after the wait: the caller's line)
        self.assertIn("just-exited process", body)                   # (the wait says so out loud, the #1 story)
        self.assertIn("free VRAM rising", body)                      # (the rising trend is logged too)

    def test_the_told_flag_is_set_after_the_first_line(self):
        """(the review's second blocker) the loop's `told` flag must actually be SET after the first line: it is
        what makes that line print once instead of every 500 ms, makes the rising line reachable, and - the part
        a GPU test sees - arms the `free room stopped rising` break, so a live holder (an idle ComfyUI) ends the
        wait in a second instead of after the full 20 s.  And the arrival line's seconds are timed at the print,
        after the sleep and the successful malloc, not from the stale top-of-loop reading."""
        m = re.search(r"static cudaError_t arena_malloc_wait\(void\*& ptr, uint64_t bytes, const char\* who\)"
                      r"\s*\{(.*?)\n\}", SRC, re.S)
        body = m.group(1)
        self.assertRegex(body, r"if \(!told\) \{")                       # (the first print is a block...)
        self.assertIn("told = true;", body)                              # (...and it raises the flag)
        self.assertLess(body.index("out of memory at the start"),       # (the flag goes up right after the
                        body.index("told = true;"))                      #  first line, in that print's block)
        self.assertRegex(body, r"if \(waited > 20\.0 \|\| \(told && free_b <= last_free\)\) break")
        arrival = body[body.index("the memory arrived"):]
        self.assertIn("steady_clock::now() - t0", arrival[:400])         # (timed at the line, not the stale `waited`)
        self.assertNotIn(", waited)", arrival[:400])

    def test_the_weight_arena_site_waits(self):
        """the one-card layout's arena: a first cudaMalloc, and only an out-of-memory answer goes through the
        wait before the failure line and its HIP /dev/kfd special case."""
        m = re.search(r"void\* arena = nullptr;\s*cudaError_t ce = cudaMalloc\(&arena, pool_bytes\);\s*"
                      r"if \(ce == cudaErrorMemoryAllocation\).*?arena_malloc_wait\(arena, pool_bytes, "
                      r"\"the weight arena\"\);\s*if \(ce != cudaSuccess\) \{", SRC, re.S)
        self.assertIsNotNone(m, "the main weight arena does not wait-and-retry on OOM")

    def test_the_layer_split_stage_site_waits(self):
        """the reporter's exact line - a split's stage arena (layer split, CUDA1 weights): same rule, and the
        'does not fit' failure keeps its fresh free/total figures after the wait."""
        m = re.search(r"cudaError_t ce_s = cudaMalloc\(&arena_s, pool_s\);\s*"
                      r"if \(ce_s == cudaErrorMemoryAllocation\).*?"
                      r"ce_s = arena_malloc_wait\(arena_s, pool_s,", SRC, re.S)
        self.assertIsNotNone(m, "the layer-split stage arena does not wait-and-retry on OOM")
        self.assertIn('"CUDA" + std::to_string(st.dev) + " weights"', SRC)   # (the name in its line stays)
        tail = SRC[SRC.index("arena_malloc_wait(arena_s, pool_s,"):]
        self.assertIn("layer split, CUDA%d weights:", tail[:4000])           # (its failure line follows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
