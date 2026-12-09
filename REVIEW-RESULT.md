# REVIEW-RESULT - ik3-inkling-64k-oom-hip (local agent, read-only)

MERGE-WITH-NITS

`git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` is the report file alone -
REPORT-ik3-inkling-64k-oom-hip.md, 85 lines, no code (`git diff --stat`). The coder changed nothing: the
fix it describes (0ff044f33 + 1bef252e2, merged into dev at 970e24439) is already in the history before
ec20e9978. I verified the report's claims line by line, re-opened every citation it makes, re-ran the
plan's one named CPU test, and reviewed the fix code itself against the plan. Two LOW findings, both
report wording; no code findings.

## What the diff is

- 1d61c766b adds REPORT-ik3-inkling-64k-oom-hip.md (force-added past the shared info/exclude line that
  names REPORT-*.md - the house way; the PLAN stays untracked, also house pattern; both verified:
  `git ls-files` shows the REPORT and not the PLAN, .git/info/exclude carries PLAN-*.md / REPORT-*.md /
  scratch/ / REVIEW-RESULT.md).
- The fix under review sits at HEAD via its ancestors: `git merge-base --is-ancestor` holds for 0ff044f33,
  1bef252e2, 970e24439 and the plan's base 787351163. The remote-tracking ref
  saguaro/saguaro/ik3-inkling-64k points at exactly 1bef252e2371ffa097d4cd7c59625f4739d6ba35, as the
  report claims.

## Checklist (brief's items, with where each was checked)

- **Correctness bugs - none found in the fix.** Point by point:
  - `rdna_moe_bytes` (src/ik2/ik2_plan.hpp:90-94) matches the engine's real VRAM allocations in
    `rdna_moe` (src/ik2/ik2_main.cu:3251-3258): FP16 inputs rows*C*2, FP16 hidden rows*F*2, FP32 outputs
    rows*C*4, tiles nt*16 with nt = rows/32 + E + 1, E expert pointers; the host-side tiles_h/eptr_h
    (cudaHostAlloc, :3256-3259) are correctly left out of a VRAM floor.
  - `g_work_rows = W.Tm * M.c.K` (src/ik2/ik2_main.cu:13412) is a valid upper bound on the rows
    `rdna_moe` ever takes: every prompt path chunks at <= W.Tm tokens (CLI :16876-16883,
    forward_prefill_sup's sub-chunk loop :10658-10659 with sub_chunk = min(W.Tm, 512) :16858, serve
    :15102-15107 and :15896-15908), and S = T*K there (:3293 area, the run_prefill_moe callers :9801,
    :10485, :10738).
  - The `d == 0` gate on g_work_rows is consistent with where the rows are used: the elastic start is
    refused on two GPUs / --tp / --parallel / EP (src/ik2/ik2_main.cu:12389-12391), and the rdna prompt
    path runs only through `exec(-1, ...)` (single GPU, :3768) behind the `d < 0` gates (:3527, :3612),
    so whenever kv_grow is live the engine is one GPU and d == 0 held.
  - Ordering: g_work_rows is set in main's setup (:13412, main starts :11713) before any kv_grow caller
    (:10840, :14845, :15095, :16119, :16819, :16938 - all request-time or later main steps); kv_grow's
    early returns (:664-668) run before the new block (:684-693), so a no-op grow never calls prepare().
  - `lt::prepare()` is idempotent (the `d.tried` flag, src/hy4/ds4/ds4_lt.cu:125-142) and ik2 builds that
    exact copy: CMakeLists.txt:1539 adds src/hy4/ds4/ds4_lt.cu to saguaro-ik2 and :1486 puts src/hy4/ds4
    ahead of src/ds4 on the include path, so `maya::ds4::lt::prepare()` at src/ik2/ik2_main.cu:685
    resolves to it (the src/ds4 twin has no prepare()). kWorkspace is 64 MiB
    (src/hy4/ds4/ds4_lt.cu:34), matching the report's "handle + 64 MiB workspace".
  - `kv_lazy_work_have` (src/ik2/ik2_main.cu:3263 HIP / :3265 else) reports the rows actually grown
    (g_rdna.rows / g_rdna.E, which rdna_moe only ever grows - :3251), so the floor's row term is 0 once
    the buffers exist; the formula's rows/32 + E + 1 matches the allocation's nt exactly.
- **Behaviour with the feature OFF - unchanged where it matters.** kv_grow's early return
  (src/ik2/ik2_main.cu:664, elastic off) is untouched, so every non-elastic path is byte-identical. With
  SAGUARO_IK2_RDNA_MOE=0, experts_rdna_available is false for every layer (src/ik2/ik2_rdna.inc:430-435),
  work_need = 0. The rdna_moe static -> global change (src/ik2/ik2_main.cu:3235-3237) keeps the same
  lifetime and constant-initialisation, no behaviour change. One cross-backend note, L1 below: the floor
  itself is not HIP-only.
- **Locks - no nested acquire of a non-reentrant lock.** The fix adds no locks. The prepare() it now
  calls takes d.mu then g_mu (src/hy4/ds4/ds4_lt.cu:157-162), the same order as run() (:182-187); no
  path takes g_mu before d.mu, and g_mu is documented "never held while waiting on a GPU" (:62).
- **Threads and stdout interleaving - clean.** g_work_rows is written once at load before any worker
  starts; g_rdna's linkage change adds no race; the fix prints nothing itself - prepare()'s one refusal
  line is pre-existing stderr, once per device (src/hy4/ds4/ds4_lt.cu:129). No new stdout lines, so no
  new interleaving.
- **Generated file - untouched.** serve/qfn_engine.py is not in the diff (the diff is the report alone)
  and not in the fix's two commits either (0ff044f33 and 1bef252e2 touch exactly src/ik2/ik2_plan.hpp,
  src/ik2/ik2_main.cu, tests/ik2_plan_test.cpp).
- **Tests that really exercise the change - yes, within the plan's scope.** The plan names one CPU test
  of the planning; the ik3 section (tests/ik2_plan_test.cpp:260-275) pins the floor's terms (192 MiB
  nothing pending, pending workspace kept, rows not yet grown kept, grown/larger rows free) and
  rdna_moe_bytes' arithmetic at the mortar's shape. I rebuilt and ran it with the report's exact command
  (`g++ -std=c++17 -Wall -Wextra -O1 tests/ik2_plan_test.cpp -o scratch/ik2_plan_test`): "ik2_plan_test:
  ok", exit 0, no warnings. The test's formula was checked against the engine's allocations independently
  (above), so it is not a tautology. The kv_grow integration itself is GPU-only code - untestable on CPU,
  covered by the plan's recorded card proof, not by this test; that scope is the plan's own ("CPU unit
  test of the planning").
- **Paths outside the repo / secrets - none.** The diff adds only the report; the report's mentions of
  mortar's ~/scratch/ik3/build and mangonel's /data/llm/saguaro-ik3/build-ik3 are records of where the
  plan's builds ran (the same paths the plan's RESULT itself carries), not code paths. No secrets in the
  diff or the report.
- **Report citations - all re-opened, all match.** src/ik2/ik2_plan.hpp:76-94 (the constants and the two
  functions, verbatim), src/ik2/ik2_main.cu:680-693 (the ik3 block; the any-layer check at :686-687),
  :705-709 (short_of), :739-752 (the failure sentence), :3263-3265 (kv_lazy_work_have),
  tests/ik2_plan_test.cpp:260-275, CHANGELOG.md:77 (the IK3 line), ref/ holds no ik2 / kv_grow / BLAS
  material (grep over ref/ returns nothing), the host has no nvcc or hipcc (`which` empty), the tree was
  clean at review start (git status empty before this file).

## Findings by severity

### MEDIUM

None.

### LOW

- **L1 - the report does not state that the grow's floor rises on CUDA too**
  (REPORT-ik3-inkling-64k-oom-hip.md:35: "On CUDA the whole block compiles out (`work_need = 0`)").
  Literally true of the #ifdef block, but the floor is computed unconditionally
  (src/ik2/ik2_main.cu:693): on CUDA kv_grow_floor(0, 0, 0) = kKvGrowRoom + kBlasFallbackSlack =
  192 MiB (src/ik2/ik2_plan.hpp:82-87), where the pre-fix floor was a flat 64 MiB (the line 0ff044f33
  replaced: `const size_t floor_b = (size_t) 64 << 20`). So a CUDA grow now keeps 128 MiB more free than
  before - tighter reach on a card that was already at the edge, where a grow that used to land can now
  fail the request with the message. That is within the plan's fix statement (it names cuBLAS beside
  hipBLAS/hipBLASLt, and kBlasFallbackSlack's comment names cuBLAS at ik2_plan.hpp:83-84) and is
  conservative, not a bug - but a reader of the report could take "the whole block compiles out" as
  "CUDA behaviour unchanged". The plan's owner rule ("the pool must give back enough for the BLAS
  workspace too, or the grow must stop short with a clear message") covers it either way.
- **L2 - "a tier that cannot give that much fails the request with the existing message instead of
  crashing" is true only when the driver also refuses the commit**
  (REPORT-ik3-inkling-64k-oom-hip.md:33-34). The mechanism: short_of() (src/ik2/ik2_main.cu:705-709)
  asks the tier for need_b + floor_b - fr; kv_take may give partially (its walk "ends at the floor",
  the report's own neighbour at :741 says so); if the commit then lands anyway (free still >= need_b),
  kv_grow returns true with free < floor_b and the request proceeds. That corner predates the fix - the
  old 64 MiB floor fed short_of the same way - and the fix widens the margin rather than changing the
  shape; the plan's card proof (0.33 GiB free after the grow, tier gave 0.75 GiB) covers the target
  configuration. Wording only; no code action.

## Tests run / GPU tests left to the manager

- Run, CPU-only, the plan's single named module: ik2_plan_test (built and executed above) - ok, exit 0.
- No GPU binary, no engine, no nvidia-smi / rocm-smi was run; nothing on a card was touched. This host
  has no nvcc or hipcc, so no GPU build was attempted (the report says the same, verified).
- Left to the manager: none outstanding. The plan's card proof (mortar, --ctx 66560,
  SAGUARO_IK2_RESERVE_MB=1024, chunk 1024: p64k rc 0, 65024-token read 634 tok/s; needle n64k rc 0 with
  the passphrase quoted) is recorded done in the plan's RESULT at the same commits this worktree carries;
  the report lists the same batch as an optional re-run witness. The engine binary is unchanged since
  that proof, so a re-run would be a witness, not new coverage.

## Verdict

MERGE-WITH-NITS. The diff is the report file alone; the fix it describes is already merged, its
arithmetic checks out against the engine's own allocations, its device/thread/lock gating is consistent,
the named CPU test is green, and every citation in the report re-opens verbatim. The two LOW items are
report wording (the CUDA floor rise, the partial-give corner) - neither blocks the merge, neither needs
a code change.