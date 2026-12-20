BLOCKED: the gl0-1b review's two FIX-FIRST grounds are manager actions - (1) the goldens must be moved to the plan-named destination under /opt/llm/models (the coder's and my harness both refuse the write) and (2) the real-slice check bar (~1.5e-2 vs the reference's measured ~2.9e-2/3.5e-2 floor) is a scope decision only the manager can make.

# BLOCKED.md — gl0-1b-real-goldens: items the manager must action

The review (REVIEW-RESULT.md) is FIX-FIRST on the brief's binding plan-conformance rule: two plan-required
outcomes are deferred by the coder, and neither is a code defect nor fixable by the coder (or the reviewer) inside
this worktree. One sentence each, then why / what was tried / what would unblock.

1. **The goldens are not at the plan-named destination (PLAN-gl0-1b-real-goldens.md:6).** The plan requires the
   real-slice goldens at `/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens/` (created; not in git). They
   were built, sha256-verified and recorded, but live in the gitignored `scratch/glimmer-goldens/` because the
   job's harness refused every write under /opt/llm while reads succeeded (REPORT Deviations item 1); the review
   harness forbids /opt/llm access outright, so neither role can place them. The goldens themselves are complete
   and verified (reviewer recomputed both sha256s, structure, tokens, window crossing). **Unblock:** the manager
   runs the command the REPORT already gives -
   `cp -a scratch/glimmer-goldens /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens` - and verifies with
   `sha256sum -c` against the REPORT table (or re-runs `goldens.py check-real`, which verifies the golden sha256s
   against the manifest first). Until then, later GL0 jobs looking at the plan-named path will not find the
   goldens.

2. **The real-slice check bar is unresolved and the decision is the manager's (PLAN:18-19; REPORT Deviations
   item 3).** The plan's step 3 is a check runner comparing ref.py against the real goldens "with the NC-style
   bar (rel <= ~1.5e-2 per seam), so later GL0 jobs can call it". The runner is delivered and correct, and the
   coder rightly did NOT weaken REAL_BARS (a weakened bar would itself be FIX-FIRST), but the reference's measured
   floor is 2.94e-2 (512) / 3.49e-2 (3072) - about 2x the bar, 14/16 of 84 seams over - so `check-real` honestly
   reports FAIL, and a gate that always fails cannot be called by later GL0 jobs until the bar question is
   settled. The coder's evidence that the floor is inherent to a float64 reference against llama.cpp's Q8_K
   activation-quantised backend (isolation ~1e-7 per op, self-consistency, smooth ~10x/layer growth) is
   consistent with everything the reviewer could re-verify, but reaching 1.5e-2 would need a bit-exact
   integer-GEMM emulation of llama.cpp's accumulation - a scope decision beyond GL0.1b. **Unblock:** the manager
   decides - accept ~0.03 as ref.py's reference floor for the real Q4_K slice, recalibrate the later kernels' bar
   against the goldens directly (the goldens are the ground truth), or commission the bit-exact emulation.

Everything else in the job is done and verified by the reviewer: the Q4_K dequantizer (bit-equal to llama.cpp's
on synthetic edge-case blocks first-hand + the coder's 42-real-tensor run), the Q8_K activation path (bit-equal
to a C-faithful transcription of repack.cpp first-hand), both goldens (sha256 recomputed, 85 records each,
two-run equality enforced in code), the check runner (logs match the REPORT exactly), and the REPORT (every
sha256/size re-verified). The HIP/CUDA syntax check is N/A for this job (no GPU sources; ref/gl0-1-MANAGER-NOTE.md:11
rules the same ground N/A for GL0.1; binds GL0.3+), recorded in REVIEW-RESULT.md so it is not silently dropped.