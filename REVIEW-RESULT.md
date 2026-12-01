**Verdict: MERGE-WITH-NITS**

# REVIEW-RESULT - G14 SAGUARO_GDN_CHUNK arch gate + sm_61 kkt tile (role: review; diff f5a1fee43..HEAD = 776675dfd + 95afbc75a + 93b79e3f3)

Reviewed against PLAN-g14-gdn-chunk-sm61.md / REPORT-g14-gdn-chunk-sm61.md on this tree at HEAD
93b79e3f3. No GPU used or loaded: every run here was g++/nvcc compiling or a host-only test
(the plan's `gdn_chunk_arch_gate_test`, run twice, green both ways). The GPU half stays the
manager's - it is listed at the end. No correctness bug found: the findings are four low-severity
and a few informational notes, none blocking.

## What this review ran (all CPU)

- The plan's test module, fresh: `g++ -std=c++20 -Wall -Wextra -I engines/qfn/include
  engines/qfn/tests/prefill/gdn_chunk_arch_gate_test.cpp` -> "gdn_chunk_arch_gate_test: ok", rc 0;
  and via a clean CMake configure (build.sh's flags, arch 75, tests ON; rc 0) + `ninja
  gdn_chunk_arch_gate_test` + `ctest --test-dir scratch/r-qfn -R gdn_chunk_arch_gate_test` ->
  1/1 Passed, `ctest -N` #33 of 208 - exactly the REPORT:66-71 claim, reproduced.
- nvcc single-TU compiles (compile-only, objects in scratch/): `gdn_chunk.cu` at sm_75 with
  `-DSAGUARO_PRE75_BUILD=1` and without it, and `kernels.cu` both ways - all rc 0; `nm` on the
  pre75 object shows BOTH `gdn_chunk_kkt_kernel<128>` and `<129>` device stubs, so the template
  pair the launch site branches between really is instantiated.
- sm_61 remains this box's hard limit, as the report says honestly: CUDA 13.1 only
  (`nvcc fatal : Unsupported gpu architecture 'sm_61'`, scratch/sm61-nvcc-attempt.log; the
  requirement is documented - engines/qfn/CMakeLists.txt:244-245, the report cites :246-247, see
  L1). scratch/b-qfn holds the coder's full build (log ends "[180/180] Linking CXX executable
  saguaro-qfn", libstrata_kq.so present), third_party/llama.cpp ignored per .gitignore:33.

## The brief's checklist, each verified in the source (not in the report's numbers)

- Correctness of the fix. `gdn_chunk_kkt_kernel` is templated on SP (gdn_chunk.cu:80) and every
  tile access goes through it - staging writes gdn_chunk.cu:95-96, the dot loops read :108-109
  and :116-117; max index `63*SP + 127 < 64*SP`, so both instantiations stay inside
  `2*CH*SP` floats, and the accumulation split (pq/pq1 over i += 2) is untouched, so the two
  instantiations produce bit-identical A and P - "the pad only bought banks" holds. The opt-in
  bytes (:592-598) and the launch bytes (:634, :638) agree with the `sp`/`kkt_sp[dev]` pick
  (:590-591, :633), and cc 64 KB = 65536 B is exactly the sm_60/61/62 opt-in ceiling, so the
  66048 B pad - the night's refusal - becomes the launchable 65536 B pack.
- The gate. The pure rule `gdn_chunk_path_of_cc` (gdn_chunk.hpp:72-76) is what BOTH locks consult:
  the dispatch refuses the force at kernels.cu:2713-2721 (one `exchange`-guarded line,
  :2715-2718, then the default recurrence runs bit-for-bit: `chunked` is false exactly when it
  was false before plus exactly the devices the rule refuses, :2721), and `gdn_chunk_recurrence`
  returns before any launch or workspace alloc on path 0 (gdn_chunk.cu:571). The `dev` clamp
  (:567) additionally fixes a latent pre-fix OOB: the per-device tables are 64 wide and
  pre-fix `dev >= 64` reached them unguarded.
- OFF-path byte-identity. In a normal (sm_75+) build the whole dispatch block is inside
  `#if defined(SAGUARO_PRE75_BUILD)` (kernels.cu:2700) - unchanged code, confirmed by compiling
  `kernels.cu` without the define. In a PRE75 build: env unset or =0 -> `chunked` false and no
  message, same as pre-fix; cc 70 with =1/=2 -> path 1, `kkt_sp = S + 1` -> the same
  instantiation, the same 66048 B opt-in and the same launch the night binary used. No Python or
  engine-visible default changed.
- Locks, threads, stdout. `attr_mu` (gdn_chunk.cu:581) is a plain non-reentrant mutex acquired
  exactly once (:588); nothing in the critical section takes another std::mutex
  (`gdn_chunk_cc_of` takes none - :503-517; cudaFuncSetAttribute/cudaGetLastError are CUDA-internal).
  `kkt_sp[dev]`/`wmma_attr[dev]` are written under the lock before `attr_done[dev]` (:591-604) and
  every reader passes through its own attr_mu acquisition before reading (:588 precedes :607 and
  :633), so the mutex orders every read after every write - the same idiom the pre-existing
  `wmma_attr` already used. The refusal line is a single newline-terminated `fprintf(stderr, ...)`
  (:2718) printed once per process via `std::atomic` - no interleaved-line risk, and stderr
  matches the sibling log line `check()` writes (gdn_chunk.cu:42-43).
- Generated file. serve/qfn_engine.py is not in the diff (six files: the two .cu, the .hpp,
  CMakeLists, the new test, the REPORT), `SAGUARO_GDN_CHUNK` appears nowhere in serve/ or
  tools/saguaro/, so nothing needed the generator - the report's "no re-extract" claim holds.
- Tests exercise the change. The new test pins the exact predicate both locks share and the two
  byte counts (66048 vs the 65536 B ceiling) the opt-in/launch now branch between
  (gdn_chunk_arch_gate_test.cpp:22-54). What it cannot reach from a host binary is called out in L4.
- Paths and secrets. Scan of the diff's added lines: no absolute repo-external path in code, no
  key/token material; the report's /usr/local/cuda-13.1 mention is prose about the pinned toolkit
  (tools/qfn/build.sh:14 names the same path). Commit messages carry no Co-Authored-By /
  Claude-Session / Assisted-by lines; the REPORT was force-added past the ignore (house way).

## Findings by severity

- Critical / blocking: none.
- Medium: none.
- L1 (report accuracy, not code): three citation slips, all substance verified true against the
  source itself - the pre-fix launch expression is gdn_chunk.cu:605 (REPORT:17-18 says :606);
  the second lock's `return` is gdn_chunk.cu:571 (REPORT:55 cites :570, the comment's last line);
  the "CUDA 12.x toolkit" comment is CMakeLists.txt:244-245 (REPORT:83 says :246-247). Fix the
  next report's line pulls, or let them stand.
- L2 (cosmetic, kernels.cu:2716-2718): when the capability query itself fails
  (`gdn_chunk_cc() == 0`, gdn_chunk.hpp:82-83), the refusal line prints "sm_00". The gate still
  refuses (path_of_cc(0) == 0) so the never-a-dead-request property is intact; an "unknown"
  wording for cc 0 would read better.
- L3 (accepted design, kernels.cu:2715): the refusal line is once per PROCESS. A layer split
  across two unsupported archs prints the first one's cc only; a supported card in the same
  process prints nothing. That matches the plan's ONE line, noted so the P40 sweep's expected
  "no message on the P40" reading (REPORT:98-99) is not confused by another card's line.
- L4 (test strength, gdn_chunk_arch_gate_test.cpp:18,22-23): the test re-declares S/CH and the
  two sizes rather than deriving them from gdn_chunk.cu's constants (they are not in a
  header-visible place), so a future tile-geometry change would keep this test green with stale
  numbers; the cc-70 night checks (parity, bench) remain the real guard on the kernel side.
- Informational: (a) the pre-fix force would have died identically on any cc whose opt-in ceiling
  is below 66048 B - cc 75's is also 64 KB, cc 72's 32 KB - so the gate protects more cards than
  the P40 framing suggests; the rule maps all of those to path 0 (and the test pins cc 72/75/80/86/89/90/120
  -> 0). (b) Pre-existing, untouched: `gdn_chunk_cc_of`'s lazy `cc[64]` cache (gdn_chunk.cu:503-517)
  is unsynchronized (concurrent first calls duplicate a property query and store equal values),
  and kernels.cu:2707's `volta` static caches the first device's cc for the WARP-recurrence gate -
  the report's own open question. (c) On an sm_61 card the parity test's `run("1")` and `run("2")`
  both become the FMA variant (path 2 never takes wmma, gdn_chunk.cu:572,607) - a manager reading
  a P40-side parity/KL log should not read the "wmma variant" label as wmma having run there.

## Left for the manager (GPU - none of it runnable or safe here)

As REPORT section 4 lists, and this review confirms those are the right items: (1) the P40-tier
build on a CUDA 12.x toolkit with `-DCMAKE_CUDA_ARCHITECTURES=61` - the kkt<S> instantiation
itself compiles here at sm_75 with both pre75 settings, but the sm_61 codegen (and the fwd
kernel's ~42.5 KB static smem at gdn_chunk.cu:140) is only checkable on a 12.x nvcc; (2) the P40
night rows SAGUARO_GDN_CHUNK=1 and =2 with the KL-vs-default check (tools/card_tests/
p40_sweep.sh:145-146, gate at :835 - both rows and the gate verified present); (3) V100
`ctest -R gdn_chunk_parity` (CMakeLists.txt:1360-1364, skips without a card) plus
gdn_chunk_bench - the only runtime proof the cc-70 binaries are untouched; (4) an sm_72-or-similar
smoke of the one refusal line if such a card ever appears; (5) the full p40_sweep rerun.

Reviewer wrote REVIEW-RESULT.md only; no code touched (git add -f of this file alone, the house
way for REPORT/REVIEW).
