BLOCKED: the merge carries two FIX-FIRST jobs; each has a manager-only item - gl0-3a: the real 5-layer Q4_K slice parity (slice + goldens + a Q4_K dequantizer all outside this worktree); gl0-4: two scope rulings (the "MMQ for reads" deferral and the shared-kernel placement).


# BLOCKED.md — gl0-3a-attn-decode (job GL0.3a): the item the manager must action

The review (REVIEW-RESULT.md) is FIX-FIRST on the brief's binding rule: one PLAN-required item is deferred by the
coder. It is not a defect in the delivered code, and it cannot be fixed by the coder here — it needs a tool and
access outside this worktree. One sentence each, then why / what was established / what would unblock it.

1. **The real 5-layer Q4_K slice parity (PLAN-gl0-3a-attn-decode.md:22; REPORT deviation 1, REPORT:76-78).** The
   plan's Tests require "CPU reference vs gl0-1's goldens on the tiny model and the slice (layers 0-4: 3 local +
   the first global)". The tiny-model half is delivered and green (glm_attn_ref_test, the fused step at the manifest's
   1e-5 bar over the tiny trunk's 3 local + 1 global layer, worst rel 4.41e-07). The slice half is blocked three
   ways, all outside this worktree:
   - **The slice is outside the worktree.** The real 5-layer slice
     (slices/Muse-Glimmer-1.5-30B-INT4-Q4_K-5layers.gguf, created by the manager per MANAGER-NOTE.md:6-7) lives
     under /opt/llm/models, which a job here may not read.
   - **The Q4_K dequantizer has not landed.** Reading a Q4_K slice needs a Q4_K dequantizer in gguf.py; a real Q4_K
     slice is llama-only until then (MANAGER-NOTE.md:12-13: "G2 needs a Q4_K dequantizer in gguf.py first"). Building
     one is not part of GL0.3a's scope.
   - **The slice's goldens do not exist.** The parity needs gl0-1's goldens on the real slice, which need the
     llama.cpp CPU reference logits on it — recorded as "still owed (the manager's)" (MANAGER-NOTE.md:12-13).
   **What would unblock it:** the manager lands the Q4_K dequantizer, produces the slice's goldens (the llama.cpp CPU
   reference logits on the real slice), and makes the slice readable from the worktree; the slice-parity test can
   then run the gl0-3a CPU reference against them. Until then the plan's "and the slice" half of the golden-parity
   test is open. This is the gl0-1 F1 ground continued (gl0-1 fetched the slice; the dequantizer + goldens are the
   remaining open pieces).

Everything else in the job is done and verified first-hand: the shared + family attention-decode kernels, the six
CPU tests green (parity 19716, kv_fmt 7717, ring 1049114, rows 2137, fake_host 226, ref 23), the plan's two required
build checks passing (the CUDA sm_75 build of maya_kernels + glimmer_kernels, and the gfx1201 HIP syntax check 92/92
over the default src glob + 1/1 for the family kernel), and the generated registry generator-consistent. The
remaining card obligations (on-card kernel parity, the TC paths, the real-slice G2 KL) are the manager's per the
plan's own rule and are listed in REVIEW-RESULT.md.

Note: REVIEW-RESULT.md's one correctness finding, F2 (the INT4/INT8 quantise scale floor constant, 2.72x Meta's
2^-24), is coder-fixable and is NOT a BLOCKED item — it is reported there for the coder to fix (the three code sites
+ the test transcription).
---

# BLOCKED.md — gl0-4-linear: the manager must settle GL0.4's scope on "MMQ for reads" and the shared-kernel placement

GL0.4's FIX-FIRST rests on two scope decisions only the manager can make: whether the plan-named "MMQ for
reads" (PLAN-gl0-4-linear.md:9) is owed by this job or deferred, and whether DESIGN-glimmer-shared.md's five
shared GL0.4 entries belong in src/kernels/ + the registry or family-local under models/glimmer/ (PLAN:12;
ref/PLAN-glimmer.md:371 "shared entries per the note"; Q15 binding: "what both need goes in the shared
registry, not the family").

## Why blocked

1. **MMQ for reads (F1).** The plan lists it in the job and names QFN's mmq_kq_lib.cu / dp4a_mmq.cu /
   q8_sm60.cuh as its inputs (PLAN:15-16; ref/PLAN-glimmer.md:221), with "take QFN's registry kernels as
   they are where the shape fits" (PLAN:12). The coder delivered the <=8-row chunked GEMV read path instead
   (models/glimmer/kernels/linear.cu:211-213) and deferred MMQ to "a later job" (REPORT:104-110), citing
   DESIGN-glimmer-shared's shared/registry lane - but the note binds GL0.3-GL0.10 (DESIGN-glimmer-shared.md:5)
   and marks the GL0.4 GEMV/GEMM row (MMQ included) shared (:28), i.e. in scope here. Whether GL0.4 owes MMQ
   now (family-local, in src/kernels/, or ported from QFN under D-043) or the deferral is ratified is a scope
   call, and the "where the shape fits" assessment was never made either way.
2. **Shared placement (F2).** The note marks five GL0.4 rows shared - embedding+weightless norm (:27), fused
   [q, gate, k, v] GEMV/GEMM (:28), fused norm+residual+quantise (:34), SwiGLU (:35), activation quantise
   (:36) - and its registry mechanics place shared kernels in src/kernels/{cpu,cuda}/ with parity tests and a
   tools/gen_kernel_registry.py variant entry. GL0.4 delivered all five family-local (models/glimmer/kernels/);
   nothing in src/kernels/, no registry entries; the report flags only MMQ, not the placement. Counter-considerations
   are real (the plan says "Code under models/glimmer/" and names N0's shape, whose kernel library is family-local;
   GL0 is "no runtime dependency" while the registry serves the engine's pick), so this needs a ruling, not a guess.

## What the reviewer tried / verified

- Re-ran everything the plan names, CPU-only + compile-only: ctest glimmer 4/4 (glimmer_linear_test 1247/0,
  glimmer_fixtures, glimmer_ref_test 246/0, glimmer_linear_fixture_test 94/0 - worst rel 4.55e-07 / 3.29e-07 at
  the 1e-5 bar, q8_1 2.96e-02 at the 0.1 bar); the CUDA sm_75 build with nvcc 13.1 (fresh recompile of
  linear.cu, sm_75 SASS + PTX, links clean); the HIP syntax check (91/91 as the plan names it, 1/1 with
  linear.cu named). All green - the delivered code itself is not the blocker.
- Confirmed the gap is scope, not code: the five shared rows' APIs match the note's entry parameters
  (linear.hpp:127-130 vs DESIGN-glimmer-shared.md:28), the fused entries are bitwise against their compositions,
  and the chunked read path is correct and exercised - moving or adding pieces is placement/scope work, not a fix
  to what is there.
- Also found one coder-fixable bug that must land before any card run (C1 in REVIEW-RESULT.md): the GPU
  sandwich_kernel dereferences a null post_w/pre_w (linear.cu:185,195) while the CPU backend tolerates null
  (linear_cpu.cpp:36) and the golden-parity test passes pre_w=nullptr (linear_fixture_test.cpp:138) - the
  manager's card check #1 would crash on it.

## What would unblock it

A manager ruling on the two scope questions above (ratify the coder's family-local + transcription resolution
and the MMQ deferral, or direct MMQ / the shared entries into this job), plus the C1 fix. Everything else in
the job is done and verified; nothing else is owed by the coder before that ruling.