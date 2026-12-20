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