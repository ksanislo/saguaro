# FIX-REPORT.md - X11 review fixes, branch saguaro/q1-x11-ds4-q6k (review of 63c8b66cc..95a8882d6 at bf6eb1132)

Every FIX-FIRST finding (H1, H2, M1, M2) is fixed, one commit per finding; the cheap nits (L1, L2, L3, L5) are fixed
and committed the same way; the two informational ones (L4, L6) carry a reason below. All work CPU-only, inside the
worktree: no CUDA/HIP compilation, no engine, no GPU touched - the cards kept serving. The plan's named CPU modules
were re-run after the fixes (results below); the GPU list for the manager gained one prerequisite and one caution.

## Finding -> what changed

H1 (CMakeLists.txt:976 - the ctest target gets no include/) - FIXED, fd1f2110e.
    `target_include_directories(ds4_q6k_mmv_test PRIVATE include)` added under the add_executable with a why-comment
    (the test reaches maya/kernels/f16_bits.hpp through ds4_q6k_mmv.hpp's angle-include and links no target whose
    PUBLIC include supplies it). Chose the include dir over linking maya_kernels_cpu: the test needs no library, and
    the review's one-line option 2 is the smaller dependency. Checked by the review's exact mechanism: with -Iinclude
    the compile succeeds, and the binary runs the full pin (below).

H2 (CMakeLists.txt:997 - the bench cannot compile on CUDA or HIP) - FIXED, 7951c3398. Both halves, as the review
    prescribed: (a) tests/ds4_q6k_mmv_bench.cu's bare `#include "ds4_iq.cuh"` is now the tests' relative
    `../src/ds4/ds4_iq.cuh`, the form every sibling test uses (ds4_gguf_test.cu:13-19); (b) the target's include dirs
    gained `include src/ds4` - include/ for ds4_iq.cu's maya/kernels/lane_xor.hpp, ds4_q6k_mmv.hpp's
    maya/kernels/f16_bits.hpp and the HIP arm's maya/prefill/moe_mmq.hpp (nothing linked supplied them: maya_mmq's
    dirs are PRIVATE), src/ds4 the house belt of the index-TC foreach at :1013. Not compile-tested here - no
    nvcc/hipcc, and the block only exists in a GPU configure; the manager's builds are the proof (they are now
    listed, first-class, below).

M1 (bench.cu:143/:161 - us printed 1000x big) - FIXED, 5016b8765. The second x1000 went: :143 already accumulates
    us a launch (m0 / reps * 1000), so :161 is `us0 = g0 / ncol` (comment says so). The GiB/s line divides gb by
    us / 1e6 - now coherent.

M2 (bench.cu:142 vs :147 - 4 kept rounds divided by 3) - FIXED, 5016b8765. The gate is `r >= rounds / 2`: rounds 0
    and 1 warm up (the comment's "a couple"), 3 of 5 are kept, and the divisor `rounds - rounds / 2` = 3 matches
    exactly. Checked off-card by replaying the maths: a 20 us launch at the printed shape now yields 10.00 us a
    column where the old code printed 13333.33 (1000x times 4/3); the relative % and the bit compare were always
    right and still are.

L1 (requant_q6k.py:262 - metadata copied by the dict's count; KeyError after dst is open) - FIXED, e1e260fde.
    metadata_bytes now walks the header's n_kv (read from byte 16), raises when that does not match the parsed dict
    ("the header counts 2 metadata KVs, the reader kept 1 - duplicate keys? refusing to rewrite"), and _skip_value
    names an array of arrays or an unknown type instead of KeyErrors. requant resolves the slice once, before
    dst.open, so any of these raises with no partial .gguf left. Checked: SELF-TEST PASS unchanged, py_compile clean,
    and a hand-built duplicate-key GGUF now raises with the output file never created.

L2 (requant_q6k.py:326 - a wrong-length imatrix entry silently skipped) - FIXED, 7dec9c8a0. Every imatrix entry of a
    selected tensor is validated before any write against exactly what quantize_q6_k accepts (one importance per
    value, or one per input value where n_in is a whole number of 256-value blocks); a 384-long entry for a 512x16
    matrix now raises "the imatrix entry has 384 values" with no output created. The write loop passes an entry
    exactly when usable - which also fixes the mirror case the old `== t.shape[0]` guard hid: a per-value-length
    entry was silently dropped before, and is used now. Checked: SELF-TEST PASS, py_compile clean, both behaviours
    run against hand-built .imatrix files.

L3 (ds4_iq.cu:1455 - past-the-row lane addresses formed for dead lanes) - FIXED, d415262ae. The prologue clamps the
    lane's first block to the row's last (`blk = (lane >> 3) < (nsb >> 3) ? (lane >> 3) : (nsb >> 3) - 1`): dead lanes (their
    kb loop never runs, ln[r] never read) no longer form pointers up to 3 superblocks past the allocation, so the
    kernel forms no address mv_kernel would not form and the header's envelope claim reads honest for the pointer
    formation too. Values cannot change: mv() rejects k % 256 != 0 (ds4_iq.cu:2707), so a live lane's block was
    always in-row and only the never-read dead-lane state moved. Checked: the stub harness compiles the re-extracted
    kernel verbatim on the host (g++ -Wall -Wextra).

L4 (ds4_q6k_mmv.hpp:41 - f32_from_f16 vs __half2float on an sNaN scale word) - NOT CHANGED, on purpose. The review
    itself rates it informational: the two agree on every finite, subnormal, inf and quiet-NaN pattern, and a
    signaling-NaN d word cannot come from the writer's d = F16(amax/63). The only real fix - a device branch
    calling __half2float - would pull <cuda_fp16.h> into a header deliberately built to compile with no CUDA header
    at that point of the include order (the CPU test and the host passes rely on it), untestable here across
    nvcc/hipcc, which is exactly the class of blind device-header change that produced H2. A card-observable
    difference needs a corrupt GGUF whose generic arm produces NaN rows anyway. Left as the documented corner.

L5 (ds4_iq.cu:1517 - counted before pdl_launch) - FIXED, f80877033. q6k_mmv_take split into q6k_mmv_on() (the
    choice: still one relaxed load + static bool on the off path) and q6k_mmv_note(nj), which MVL_ calls after
    pdl_launch - a launch that failed to start no longer counts into the INFO lines or the taken() proof. The
    async device-side failure remains invisible house-wide (pdl_launch checks no error anywhere; no per-launch
    cudaGetLastError added, that would change error-string semantics for every caller). Public API, INFO cadence
    and fetch_add-unique n unchanged. The stub harness now proves on() leaves the counter at 0 and note() takes it
    to 1.

L6 (the kernel frame shares no code with the pinned header) - NO CHANGE, agreed with the review's own reading: it
    is the documented design, the frame is line-for-line mv_kernel's, and the bench is its pin - which is why H2
    mattered and why the manager's bench build (step 3 below) gates everything else.

## Run here after the fixes (CPU only, nothing under CUDA/HIP)

- tests/ds4_q6k_mmv_test.cpp: g++ -std=c++17 and -std=c++20, -O2 -ffp-contract=off -Wall -Wextra -Iinclude: clean;
  OK - 1024 sub-blocks bit-identical (shifts 0/8/16/24), 2304 ggml-order values, 48 rows (tuned vs generic
  bit-exact, in tolerance of the double reference), lane invariants.
- The L3/L5 kernel block re-extracted verbatim (scratch/fix/kern_extract.inc) through scratch/iq_stub_harness.cpp
  (updated for the take -> on/note split): host compile clean, counter order proven.
- tools/ds4/requant_q6k.py: py_compile clean; --self-test scratch/requant_q6k_self: SELF-TEST PASS (rms 2.838%
  plain, 2.479% imatrix, max 2.39% of absmax); the L1 duplicate-KV and L2 bad-entry-length cases raise before any
  output file exists, the per-value-length imatrix arm runs.
- tools/check_hip_compat.py .: exit 0, same verdict line and the same single pre-existing <string> SyntaxWarning
  the review proved at base 63c8b66cc (the L3/L5 additions use no new CUDA name, no PTX, no void* arithmetic).
- tools/check_pre75.py .: exit 0, 167 Pascal-tier sources (the kernel's only new instruction-free lines are a
  ternary and a comment; __dp4a / __funnelshift_r / __fmul_rn as before, all sm_61's own).
- cmake -S . -B scratch/cmbuild (CPU reconfigure of the existing scratch tree): exit 0 - the whole CMakeLists
  parses with both new target_include_directories lines; their effect needs a GPU configure to exist at all, which
  is the manager's build below.
- The bench's timing maths replayed host-side (scratch python): old printed 13333.33 us a column for a true
  10.00; new prints 10.00.

## For the manager (GPU - unchanged list, plus the review's two prerequisites)

0. Prerequisites now met: H1/H2 (the ctest and the bench could not build at all before) and M1/M2 (no us/GiB/s row
   may be recorded from a bench built before 5016b8765 - rebuild first; the relative per-cent between the arms was
   always safe, the absolute columns were 1000x * 4/3 big).
1. sm_75 and sm_61 CUDA builds of the engine + ctest target set; the HIP build, hip_syntax_check and
   tools/test_hip_compat.py (ROCm, outside this worktree).
2. ctest -R ds4_q6k_mmv_test (the block only exists in a GPU configure; the binary is host code).
3. ninja -C build ds4_q6k_mmv_bench (built by name) at k n = 7168 2048, 2048 7168, 7168 7168, 1536 7168 on the T4
   and the P40: expect "0 of ... outputs differ" and "mmv launches taken: > 0"; record the SETTINGS.md row's us /
   GiB/s only from this rebuilt binary.
4. The ON/OFF identical-answer smoke on a Q6_K-dense pack (SAGUARO_DS4_Q6K_MMV=0/1; the first-run INFO line and
   q6k_mmv_taken() prove the arm ran).
5. The 280 GB copy + requant (start --dry-run) + pack + KL/needle + tok/s.
6. The exact-but-no-win rule: flip, or the line goes to logs/strata/FUTURE-IMPROVEMENTS.md "may win on other
   cards".

## Commits (oldest first; one per finding, no trailers)

fd1f2110e H1 - CMakeLists.txt; 7951c3398 H2 - CMakeLists.txt, tests/ds4_q6k_mmv_bench.cu;
5016b8765 M1+M2 - tests/ds4_q6k_mmv_bench.cu; e1e260fde L1 - tools/ds4/requant_q6k.py;
7dec9c8a0 L2 - tools/ds4/requant_q6k.py; d415262ae L3 - src/ds4/ds4_iq.cu; f80877033 L5 - src/ds4/ds4_iq.cu.
serve/qfn_engine.py and engines/qfn untouched (nothing owed: ds4-only change, no extract run).
