BLOCKED: both gl0-1-fixtures FIX-FIRST grounds are manager actions the coder cannot perform inside this worktree - (1) the real-weight slice fetch and (2) the CUDA sm_75 / gfx1201 HIP toolchain checks - because their destinations and toolchains live outside the worktree.

# BLOCKED.md — gl0-1-fixtures (job GL0.1): items the manager must action

The review (REVIEW-RESULT.md) is FIX-FIRST on the brief's binding rule: two PLAN-required items are deferred by the
coder. Neither is a defect in the delivered code, and neither can be fixed by the coder here - both need access or a
decision outside this worktree. One sentence each:

1. **Real-weight slice (PLAN-gl0-1-fixtures.md:12-15; REPORT:70-75).** The plan requires fetching only the needed
   tensors' byte ranges of Meta's Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf + drafter and writing a truncated 5-layer GGUF
   under `/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/slices/` (NVMe). The destination is outside this worktree and
   the fetch needs HTTP-Range access to Meta's repo, which this job may not touch. **The slice tool is built and
   exercised on the tiny model** (`tools/glimmer/goldens.py:212-237 slice_model`; sha256-per-tensor in
   `tools/glimmer/test_fixtures.py:142-144`, memcmp in `models/glimmer/tests/ref_fixture_test.cpp:136-143`).
   Manager: sanction the out-of-worktree fetch or run it. Before the real run, note N2 in REVIEW-RESULT.md (the
   per-layer-array subsetting in `slice_model` is a length-equals-block_count heuristic - confirm the real 52-layer
   header has no non-per-layer metadata array of length 52). The G2 KL check that follows also needs a Q4_K dequantizer
   in gguf.py (a real Q4_K slice is llama-only until then; REPORT:74-75, 90-94).

2. **CUDA sm_75 build + gfx1201 HIP syntax check (PLAN-gl0-1-fixtures.md:38-40; REPORT:76-78).** The plan lists both
   under "Rules that bind this job" ("must pass"). The toolchain paths (`/usr/local/cuda-13.1/bin/nvcc`,
   `/data/llm/toolchains/rocm-7.1-syntax`, `/data/llm/toolchains/llama.cpp-3cf03257`) are outside this worktree, and
   GL0.1 ships no GPU sources (the 17 changed files are Python/C++ host code, CMake, fixtures and two markdown notes -
   verified), so there is nothing for either check to compile in this job; they bind the GL0.3+ kernel jobs. Per the
   brief a deferred required item is FIX-FIRST whatever the reason (p4-unit-13 precedent, same ground). Manager:
   confirm both are N/A for GL0.1, or run them for a baseline.

Everything else in the job is done and verified: the tools/glimmer fixtures + 68-seam CPU goldens (3bcad4756), the
models/glimmer reader + ctest (637fb7113, 246 checks 0 failed), the Q15 design note (f51dc266c), and the report
(f4656fae8). All plan-named tests re-run green CPU-only by the reviewer. The remaining card-check obligations
(kernel parity on the card, the mangonel CPU reference logits for the real slice) are the manager's per the plan's own
rule ("card checks are the manager's", PLAN:37) and are listed in REVIEW-RESULT.md.