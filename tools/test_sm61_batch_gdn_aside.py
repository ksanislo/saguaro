"""sm61_batch_gdn steps aside while SAGUARO_GDN_SPLIT=1, SAGUARO_GDN_COMMIT_SPLIT=0 or SAGUARO_DBG_GDN=1 is in use.

The host code of sm61_batch_gdn.cu and verify_kernels.cu is compiled as it stands, with the host compiler: the kernels are
taken out, a launch only counts, and the card answers "Pascal".  Then one process per question
(engines/qfn/tests/kernels/sm61_batch_gdn_aside.cpp), as every switch is read once.  The questions differ in WHEN the switch
gets its value, so that a value read too early, or kept by other code, is seen.  Last, versions with one mistake each go
through the same questions, and each must be caught.
"""
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

QFN = pathlib.Path(__file__).resolve().parents[1] / "engines" / "qfn"
CUDA = QFN / "src/kernels/cuda"
MAIN = QFN / "tests/kernels/sm61_batch_gdn_aside.cpp"
ASIDE = [("SAGUARO_GDN_SPLIT", "1"), ("SAGUARO_GDN_COMMIT_SPLIT", "0"), ("SAGUARO_DBG_GDN", "1")]
NOT_IN_USE = [("SAGUARO_GDN_SPLIT", "0"), ("SAGUARO_GDN_COMMIT_SPLIT", "1"), ("SAGUARO_DBG_GDN", "0")]

# (when, what must happen, the switch): "start" gets the switch in the process's environment
QUESTIONS = [("start", "taken", None)]
QUESTIONS += [(when, "aside", s) for when in ("start", "main", "after-stock") for s in ASIDE]
QUESTIONS += [("main", "taken", s) for s in NOT_IN_USE]
QUESTIONS += [("after-first", "taken", s) for s in ASIDE] + [("stock", "aside", s) for s in ASIDE]

# what the two files use of CUDA outside their kernels; the card is a P40
FAKE_CUDA = r"""
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
#define __align__(n) alignas(n)
struct dim3 { unsigned x, y, z; constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
struct half2 { unsigned short x, y; };
struct uint4 { unsigned x, y, z, w; };
struct float4 { float x, y, z, w; };
inline float __fdiv_rn(float a, float b) { return a / b; }
inline unsigned short __float2half(float) { return 0; }
inline half2 make_half2(unsigned short x, unsigned short y) { return {x, y}; }
enum cudaError_t { cudaSuccess = 0, cudaErrorUnknown = 999 };
enum cudaDeviceAttr { cudaDevAttrComputeCapabilityMajor, cudaDevAttrComputeCapabilityMinor };
typedef struct cudaStream_st* cudaStream_t;
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t) { return ""; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) { *v = a == cudaDevAttrComputeCapabilityMajor ? 6 : 1; return cudaSuccess; }
extern int g_launches;
template <class... A> void launch(A&&...) { ++g_launches; }
"""


def block_end(text: str, at: int, pair: str = "{}") -> int:
    """The index after the bracket that closes the first `pair[0]` at or after `at`."""
    depth = 0
    for i in range(text.index(pair[0], at), len(text)):
        depth += (text[i] == pair[0]) - (text[i] == pair[1])
        if depth == 0:
            return i + 1
    raise ValueError("a bracket is not closed")


def without_comments(text: str) -> str:
    return re.sub(r'"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/', lambda m: m[0] if m[0][0] == '"' else " ", text, flags=re.S)


def host_code(path: pathlib.Path) -> str:
    """`path` with its .cuh files in place, its device functions gone and every kernel launch a call of launch()."""
    text = without_comments(path.read_text(encoding="utf-8"))
    text = re.sub(r'#include "([\w/]+\.cuh)"', lambda m: host_code(path.parent / m[1]).replace("#pragma once", ""), text)
    text = re.sub(r"__launch_bounds__\([^()]*\)", "", text)
    text = re.sub(r"\b[\w:]+(?:<[^<>;{}]*>)?\s*<<<.*?>>>\s*\(", "launch(", text, flags=re.S)
    text = re.sub(r"\blaunch_pdl\(\s*\w+(?:<[^<>;{}]*>)?\s*,", "launch(", text)   # pdl.hpp's launch, by the kernel's address
    while m := re.search(r"(?:template\s*<[^{};]*>\s*)?(?:static\s+|inline\s+)*\b(?:__global__|__device__)\b", text):
        rest = block_end(text, m.end(), "()")   # after the parameters: a default argument may hold a { }
        semi, brace = text.find(";", rest), text.find("{", rest)
        text = text[: m.start()] + text[semi + 1 if 0 <= semi < brace else block_end(text, rest):]
    return text


def function(text: str, head: str) -> tuple[int, int]:
    """Where the body of the first function defined as `head`... { } starts (after its brace) and ends (before it).
    The CUDA one: a file's AMD stubs come after it."""
    m = re.search(re.escape(head) + r"[^;{]*\{", text)
    assert m, f"{head}: no definition"
    return m.end(), block_end(text, m.start()) - 1


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if shutil.which("g++") is None:
            raise unittest.SkipTest("needs g++")
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.tmp = pathlib.Path(cls.folder.name)
        (cls.tmp / "cuda_runtime.h").write_text(FAKE_CUDA)
        (cls.tmp / "cuda_fp16.h").write_text("#pragma once\n")
        cls.recurrence, cls.stock = host_code(CUDA / "sm61_batch_gdn.cu"), host_code(CUDA / "verify_kernels.cu")
        cls.main_o = cls.compile("main", MAIN.read_text(encoding="utf-8"))
        cls.stock_o = cls.compile("stock", cls.stock)

    @classmethod
    def compile(cls, name: str, text: str) -> str:
        (cls.tmp / f"{name}.cpp").write_text(text)
        r = subprocess.run(["g++", "-std=c++20", "-w", "-c", f"-I{cls.tmp}", f"-I{QFN / 'include'}", f"-I{QFN.parents[1] / 'include'}", f"{name}.cpp"],
                           cwd=cls.tmp, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-3000:]
        return f"{name}.o"

    def wrong(self, name: str, *objects: str) -> list[str]:
        """The questions the program built from `objects` answers wrongly."""
        subprocess.run(["g++", *objects, "-o", name], cwd=self.tmp, check=True, capture_output=True)
        clean = {k: v for k, v in os.environ.items() if k not in dict(ASIDE)}
        bad = []
        for when, want, switch in QUESTIONS:
            given = switch if switch and when != "start" else ()
            r = subprocess.run([str(self.tmp / name), when, want, *given], env=clean | (dict([switch]) if switch and when == "start" else {}),
                               capture_output=True, text=True)
            self.assertIn(r.returncode, (0, 1), f"{when} {want} {switch}: the test itself failed ({r.returncode}) {r.stderr}")
            if r.returncode:
                bad.append(f"{when}, {'='.join(switch) if switch else 'no switch'}: want {want}, got {r.stdout.strip()}")
        return bad

    def test_the_recurrence_steps_aside(self):
        self.assertEqual(self.wrong("engine", self.main_o, self.stock_o, self.compile("recurrence", self.recurrence)), [])

    def test_versions_with_a_mistake_are_caught(self):
        card = " const auto& s = core::kernel_switches(); return takes_card(s.sm61_batch_gdn, s.gdn_p40, 6) && !other; "
        read = ("static bool is(const char* n, char c) { const char* e = std::getenv(n); return e && e[0] == c; }\n"
                "static bool any() { return " + " || ".join(f"is(\"{n}\", '{v}')" for n, v in ASIDE) + "; }\n")
        # what: (before on(), its first line, a line at the start of today's commit, the WHEN that must see it)
        versions = {f"does not ask for {n}": (read, "static const bool other = " + " || ".join(f"is(\"{m}\", '{v}')" for m, v in ASIDE if m != n) + ";", "", "start")
                    for n, _ in ASIDE}
        versions |= {
            "is right": (read, "static const bool other = any();", "", None),   # or the others are caught for being built this way
            "never steps aside": ("", "const bool other = false;", "", "start"),
            "always steps aside": ("", "const bool other = true;", "", "start"),
            "reads the switches before main": (read + "static const bool early = any();\n", "const bool other = early;", "", "main"),
            "takes the value today's commit kept": (read + "bool kept() { static const bool v = any(); return v; }\n", "const bool other = kept();", "batch_gdn::kept();", "after-stock"),
            "reads the switches at every window": (read, "const bool other = any();", "", "after-first"),
        }
        for what, (before, body, in_stock, seen_by) in versions.items():
            with self.subTest(what):
                a, b = function(self.recurrence, "bool on()")
                head = self.recurrence.rindex("bool on()", 0, a)
                rec = self.compile("mistaken", self.recurrence[:head] + before + "bool on() { " + body + card + self.recurrence[b:])
                stock = self.stock_o
                if in_stock:
                    a, _ = function(self.stock, "bool gdn_commit_layers(")
                    ns = re.search(r"namespace \w+::kernels", self.stock)
                    at = ns.start()
                    stock = self.compile("stock_version", self.stock[:at] + ns[0] + "::batch_gdn { bool kept(); }\n" + self.stock[at:a] + in_stock + self.stock[a:])
                found = self.wrong("mistaken", self.main_o, stock, rec)
                if seen_by is None:
                    self.assertEqual(found, [])
                    continue
                self.assertTrue([f for f in found if f.startswith(seen_by + ",")], f"missed by '{seen_by}': {found}")
                print(f"a version that {what}: caught by {len(found)}, e.g. {found[0]}")


if __name__ == "__main__":
    unittest.main()
