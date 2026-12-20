# REVIEW-RESULT-p3-exit-l1-tests - review of PLAN-p3-exit-l1-tests.md's change (28355857e..HEAD)

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 28355857e62976f730b1fbaf7f67e1ee9ae9b886..HEAD` (commits d3acc52fa, 2a77b2f25) against
PLAN-p3-exit-l1-tests.md and REPORT-p3-exit-l1-tests.md. The change is test-only: two new L1 cases for
DESIGN-metal-unify 4's cases 1 and 2 in runtime/mem/tests/unified_drain_test.cpp (the suite the other
Mac/unified arena cases live in), the test target gaining runtime/mem/src/backend_cuda.cpp (the real
Ledger's backend over gpu::fake's compat shim - the same seat tests/gpu_fake_unified_test.cpp already
uses, CMakeLists.txt:2661-2662 vs CMakeLists.txt:2786-2787), and one spec.lock line for MEM-14.

Every claim below was re-run here, CPU-only, no GPU: unified_drain_test 93 checks OK (the base binary
over the same fake answers 63, so the 30 new checks are real and additive); all 18 runtime/mem + fake
suite tests exit 0; serve.test_p3_scenarios 5 OK; serve.test_vision_scale_server.OverrunLogic 6 OK;
tools/spec/trace.py --check now covers MEM-14 with one failure left (PERF-7a, pre-existing - scratch/
trace_before.txt records 2 failures before the change); the HIP syntax check at HEAD is 97/97 clean for
gfx1201 (run by this review, not by the coder - see nits).

## Plan conformance

| # | PLAN item | Status | Evidence |
|---|-----------|--------|----------|
| 1 | Inventory: every P3-exit L1 item (12 scenarios + DESIGN-metal-unify 4's 4 Mac cases) marked covered or unpinned, table in the report | done (2a77b2f25) | REPORT-p3-exit-l1-tests.md:59-76. Re-checked: all 16 named files exist; the 10 scenario functions exist in runtime/tests/p3_scenarios_test.cpp:223-744; the cited python test names exist (serve/test_unloaded_wait.py:136, serve/test_vision_scale_server.py:321,332, tools/test_update_check.py:203,230,260, serve/test_line_pause.py:306). M1/M2 were the two with no existing pin, and they are the two written |
| 2 | Write the unpinned ones as L1 tests on gpu::fake (fake unified device for the Mac cases), in the suites the existing ones live in, each naming the SPEC rule it pins | done (d3acc52fa) | runtime/mem/tests/unified_drain_test.cpp:502-585 (case 1) and :586-649 (case 2), on gpu::fake's unified pool with the real Ledger over it; @rule tags MEM-7/MEM-9/MEM-14 at :43-45 plus per-check rule labels; ranks read from the compiled table, never retyped (D-002: :151-156, :604-605, :618) |
| 3 | Run the new tests + the suites they live in; do NOT run the full serve/tools suites | done (2a77b2f25) | REPORT-p3-exit-l1-tests.md:93-124; re-run by this review: unified_drain_test 93 OK + the 18-test suite all exit 0 + the two targeted serve modules (5 OK, 6 OK). No full serve/tools suite run; no GPU binary run |
| 4 | Report contents: inventory table, test results, L3 (card) items owed per host; named paths, plain messages, no attribution lines, no push | done (2a77b2f25) | REPORT-p3-exit-l1-tests.md:52-170 (L3 section :131-170 lists the card gates per host for the manager); both commits carry no Co-Authored-By/Assisted-by/Claude-Session lines (checked in the commit messages); the branch has no upstream (nothing pushed) |

Rules checked: MEM-5, MEM-6, MEM-7, MEM-9, MEM-14, CTX-3 (the rules the new tests pin and cite; their
wordings - incl. MEM-7's unified clause and D-045, D-002, D-046 - read in ref/SPEC-saguaro.md:55-63 and
ref/DESIGN-metal-unify.md section 4).

## Findings by severity

### Blockers

None. No required plan item is skipped; no existing assertion was weakened or flipped (the test-file and
spec.lock diffs are purely additive - zero deleted lines; the one deleted CMakeLists line is the replaced
`add_executable`, CMakeLists.txt:2786); no production path changed, so behaviour with the feature OFF is
byte-identical (the CMake edit sits inside `if(MAYA_BUILD_TESTS)` and touches only the unified_drain_test
target).

### Nits

1. REPORT-p3-exit-l1-tests.md:126-129 says the HIP syntax check is "not triggered". The reasoning is sound
   (the diff touches no .cu/.cuh; backend_cuda.cpp is unmodified), but the check is cheap, CPU-only and
   not diff-scoped, so "not triggered" is weaker than running it. This review ran it at HEAD: 97/97 clean
   for gfx1201 - no regression either way. The CUDA build was likewise not run and is not owed: the plan
   names no CUDA build, the report's build is CUDA/HIP/Metal-OFF (confirmed in scratch/build/CMakeCache.txt)
   and the diff touches no CUDA source.
2. spec.lock:54,56 - the MEM-7 and MEM-9 lines do not name runtime/mem/tests/unified_drain_test.cpp even
   though the file now carries @rule MEM-7 / @rule MEM-9 tags (unified_drain_test.cpp:43-44). trace.py
   passes and this matches existing practice (runtime/mem/tests/giveway_order_test.cpp:1 also carries
   @rule MEM-7 without being on the line), so it is cosmetic; the file's primary pin, MEM-14, IS on its
   line (spec.lock:61).
3. Pre-existing, correctly left to the manager: PERF-7a (D-049) is DECIDED with no spec.lock line, so
   `tools/spec/trace.py --check` still reports 1 failure (REPORT-p3-exit-l1-tests.md:174-182). It failed
   before this change too (scratch/trace_before.txt) and is not one of the plan's items; the report's
   suggested state (`PERF-7a: pending: P3`) is a manager decision, as it says.

### Verified clean (brief's checklist)

- Correctness of the new tests: the Ledger/Broker/Evictable usage matches the library APIs
  (runtime/mem/include/saguaro/mem/ledger.hpp:241, broker.hpp:95,179,188, unified_drain.hpp:67-100,
  evictable.hpp:48-58); ranks 3/7 are the compiled table's own (include/saguaro/config/
  tuning_table_generated.hpp:99,103), and table_rank()'s 0-for-unknown fallback makes a mistyped id fail
  the checks rather than pass silently (unified_drain_test.cpp:151-156,604-605). Case 1's accounting was
  re-derived by hand and matches the run: 8 (conv 2) + 8 (arena) + 4 (grower) = 20 MiB cap, give at rank
  7, one regrow back to 8 MiB, Ledger rows unchanged by the regrow; case 2's order (rank 3 park before
  rank 7 give, whole 10 MiB ask answered) matches MEM-7's unified wording and the broker's table walk
  (broker.hpp:226-252).
- Tests really exercise the change: the REAL Ledger runs over the fake's one pool through
  runtime/mem/src/backend_cuda.cpp (unmodified, MEM-1's one raw-alloc source), the real Broker walks the
  real compiled table, and the give-order is checked both via the holder log and the broker's log lines
  (unified_drain_test.cpp:559-568,632-647).
- Locks/threads/stdout: single-threaded test; no new locks; the Ledger's mutex usage is library code,
  unchanged; no nested acquire introduced.
- Generated files: serve/qfn_engine.py untouched; the generated tuning table is only read.
- No paths outside the repo and no secrets in the diff.
- GPU discipline: nothing in this review or the change used a GPU; the L3 card gates the exit still owes
  are listed for the manager in REPORT-p3-exit-l1-tests.md:131-170 (GM/G1/G3/G4 + GS on mangonel, mortar,
  paulish, the Mac; the Mac's MU-1 reconcile, arena-regrow scenario and MU-3 pressure test; the macOS CI
  run of DESIGN-metal-unify 4's L1 cases). None were run here.