VERDICT: FIX-FIRST

# REVIEW-RESULT.md — gl0-1b-real-goldens (job GL0.1b: the CPU reference on the REAL 5-layer slice + a Q4_K dequantizer)

Read-only review of `git diff 232accb0677c25c1f024d6b3835beeb087bab3bb..HEAD` (four commits: 48373fcae the Q4_K
dequantizer + its C ground truth, b25cc9c89 the real-slice goldens, 741e6212c the check-real runner + the Q8_K
activation path, 766dc7f74 the REPORT) against PLAN-gl0-1b-real-goldens.md and REPORT-gl0-1b-real-goldens.md.
6 files, +495/-8, all additive to tools/glimmer plus the REPORT.

The delivered code is correct as far as I could verify: no correctness bug found, no test changed from answered to
refused, no assertion weakened (the test files are pure additions; test_fixtures.py untouched), serve/qfn_engine.py
and engines/ untouched (nothing generated owed), no locks/threads added (llama_ref runs are sequential subprocesses,
no stdout interleaving), no secrets, D-043 clean (the dequant port is llama.cpp 3cf03257's ggml-quants.c, MIT,
cited at tools/glimmer/gguf.py:247-250 and q4k_dequant_ref.c:1-3; no Maya/peasantsmith code; no Saguaro-made
quants). The verdict is FIX-FIRST on the brief's binding plan-conformance rule alone: two plan-required outcomes
are deferred by the coder to the manager, and neither is a defect the coder (or I) can fix inside this worktree.
Both are recorded in ./BLOCKED.md so the manager is told at once.

## What I verified first-hand (CPU-only, in-worktree; scratch files under scratch/q4k-review/)

- **The dequantizer is bit-equal to llama.cpp's.** I built tools/glimmer/q4k_dequant_ref.c against the CPU-only
  build's libggml-base (scratch/llama-build/bin, gcc -ffp-contract=off, the test's own recipe) and ran
  gguf.q4_k_decode (tools/glimmer/gguf.py:247) against it on 4096 synthetic Q4_K blocks - random bytes plus
  structured edge cases (zero and max scale/min bytes, all-zero and all-ones nibbles, fp16 d/dmin extremes incl.
  inf/NaN/subnormal/negative) - plus a truncated n, an all-zero block and an all-ones block: **all bit-equal**
  (uint32 views, scratch/q4k-review/check.py). I also checked the port structurally against the C source
  (scratch/llama-src/ggml/src/ggml-quants.c:880-887 get_scale_min_k4, :1529-1551 dequantize_row_q4_K): the
  scale/min unpack indices, the output order (per 64 elements the low nibbles of a 32-byte chunk, then the high
  nibbles), and the f32 multiply/subtract order all match. The coder's real-tensor run (42 Q4_K tensors, all
  bit-equal) is recorded in scratch/test-q4k-dequant.log; I could not re-run tools/glimmer/test_q4k_dequant.py
  myself because it reads the real slice under /opt/llm, outside this worktree (forbidden to me) - the synthetic
  check above plus the structural comparison plus that log cover the same claim.
- **The Q8_K activation path models the backend's real convention.** I compared ref.q8k_quant (tools/glimmer/ref.py:41)
  term by term against scratch/llama-src/ggml/src/ggml-cpu/repack.cpp:103-131 (first strict maximum via
  `amax < fabsf`, iscale = -127/max, d = 1/iscale, qs = nearest_int(x*iscale) with no clamp on the GEMM path,
  zero block -> 0) and ggml-quants.c:2768-2798 (the GEMV path, same iscale convention; nearest_int at
  ggml-quants.c:625-630 is the magic-number round-half-even). A scalar C-faithful transcription of the repack loop
  is **bit-equal** to ref.q8k_quant on 200 random rows (incl. zero super-blocks and tied maxima), and np.rint ==
  nearest_int on a dense sample incl. exact .5 boundaries (scratch/q4k-review/check-q8k.py).
- **The goldens are what the REPORT says.** I recomputed the sha256 of scratch/glimmer-goldens/real-512.gld
  (097817ce...e870bde) and real-3072.gld (58eb5e4d...e97d52): both match the REPORT table and the manifest. Each
  golden carries 85 records - tokens + 84 llama seams - with logits (T, 202048); the tokens files hold 512/3072 ids,
  all < 202048, and 3072 > 2048 crosses the sliding window on the local layers, as the plan requires. Every other
  sha256/size in the REPORT's tables re-verified (tokens, manifest, the inkling2 patch, the three exp scripts, and
  all five tracked files). The two-run equality is enforced in code (goldens.py:277 raises unless the two GLD dumps
  are sha256-identical) and recorded per run in the manifest; the raw dumps are unlinked after, so that claim rests
  on the code path + the manifest record.
- **The check-runner numbers in the REPORT match the logs.** scratch/check-real-both.log: real-512 worst rel 0.0294
  with exactly the 14 seams the REPORT names, real-3072 worst 0.0349 with 16 over; the pre-Q8_K run
  (scratch/check-real-512.log) worst 0.0433 - the "4.3e-2 -> 2.9e-2" improvement claim holds. check-real verifies
  the slice and golden sha256s against the manifest and cross-checks the tokens file before comparing
  (goldens.py:313-323), and the golden's own token ids drive ref.py, so the comparison is on exactly the prompt
  llama.cpp saw. I could not run check-real myself (it hashes/reads the real slice under /opt/llm - forbidden to
  me); its logic, its logs and the goldens it would compare are all verified above.
- **The F32 path is unchanged by inspection.** mm() routes only type_name == "Q4_K" weights through q8k_quant
  (ref.py:98-99); the tiny fixtures are all F32, so GL0.1's 9.26e-07 agreement is untouched.
- **The inkling2 allowance is real, pinned and harmless to the goldens.** scratch/llama-src is at 3cf03257 with a
  6-line working-tree diff in src/llama-vocab.cpp that is exactly the patch quoted in the REPORT; libllama.so
  carries the branch; CMakeCache shows the build from scratch/llama-src with GGML_CUDA:BOOL=OFF (CPU-only). The
  pre-tokenizer cannot move a golden value: llama_ref feeds explicit token ids (llama_ref.cpp:147
  llama_batch_get_one).
- **House rules.** No attribution trailers in the four commits, single author, not pushed (no upstream on the
  branch). Threads: real runs at --threads 16, the plan's ceiling. The only out-of-worktree path in the diff is the
  plan-named read-only slice default in test_q4k_dequant.py:26-28 (env-overridable). No GPU/engine/nvidia-smi run;
  the only binary built here is the CPU dequant helper.

## Findings by severity

### FIX-FIRST (both are manager actions - see ./BLOCKED.md; neither is a code defect)

1. **The goldens are not at the plan-named destination** (PLAN-gl0-1b-real-goldens.md:6: write them to
   /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens/). They are complete and verified in the gitignored
   scratch/glimmer-goldens/ because the harness refused every write under /opt/llm while the job ran (REPORT
   Deviations item 1, with the exact move + verify command). My harness forbids /opt/llm access outright, so
   neither the coder nor I can place them: the move is a manager action. Until it is done, the plan-named
   destination does not exist and later GL0 jobs looking there will not find the goldens.
2. **The plan's step-3 bar is unmet and its resolution is deferred to the manager** (PLAN:18-19: a check runner
   comparing ref.py against the real goldens "with the NC-style bar (rel <= ~1.5e-2 per seam), so later GL0 jobs
   can call it"). The runner is delivered and correct, and the coder rightly did NOT weaken REAL_BARS
   (goldens.py:54) - a weakened bar would itself be FIX-FIRST - but the reference's measured floor (2.94e-2 at
   512 / 3.49e-2 at 3072, ~2x the bar, 14/16 of 84 seams over) means check-real honestly reports FAIL, and the
   coder flags the decision as the manager's (REPORT Deviations item 3: accept ~0.03 as ref.py's floor,
   recalibrate the later kernels' bar against the goldens, or commission a bit-exact integer-GEMM emulation).
   A gate that always fails at its own bar cannot be "called by later GL0 jobs" until that decision is made,
   and the decision is a scope call only the manager can make. The coder's evidence that the floor is inherent
   to an f64 reference against this Q8_K backend (isolation ~1e-7 per op, self-consistency, smooth ~10x/layer
   growth) is consistent with everything I could re-verify, but per the brief a deferred required item is
   FIX-FIRST whatever the reason.

### Nits (non-blocking)

- N1. REPORT:105-106 describes the 3072 over-bar set as "the above plus attn_gate_proj-4, attn_norm-4,
  ffn_post_norm-3", but attn_gated-2 is under the bar at 3072, so the true set is 14 - 1 + 3 = 16, not a superset
  of the 512 list. The count (16) and the worst (3.49e-2) match scratch/check-real-both.log; only the prose is
  imprecise.
- N2. q8k_quant can return -0.0 where the backend's int8 qs carries 0 (np.rint keeps a signed zero; C stores
  int8_t, ref.py:61). Numerically identical for every metric in play (|−0.0 − 0.0| = 0, and rms_norm squares the
  sign away), but the docstring's "verified bit-equal" (ref.py:44) is against a numpy-loop transcription, not
  against the C integer path at the sign-of-zero level; a one-line comment would pin it.
- N3. q8k_quant has no committed unit test pinning the convention - the plan did not require one (the Q8_K path
  was a discovered addition), but a small test against quantize_row_q8_K_ref through a C helper, the way
  q4k_dequant_ref.c pins the dequantizer, would protect it as the later kernels start relying on it.
- N4. The manifest's "slice"/"slice_sha256" are directory-global (goldens.py:286-288): goldens from two different
  slices in one directory would leave check_real verifying against whichever slice was written last
  (goldens.py:313). Single-slice-per-directory is an undocumented assumption.
- N5. tools/glimmer/goldens.py ends without a trailing newline (the diff's "\ No newline at end of file").

## Plan conformance

| # | item (PLAN-gl0-1b-real-goldens.md) | status |
|---|---|---|
| 1 | Q4_K dequantizer in tools/glimmer/gguf.py, numpy-vectorised, tested bit-equal to llama.cpp's dequant on real Q4_K blocks from the slice (PLAN:10-13) | done (48373fcae) - reviewer re-verified bit-equality independently (synthetic blocks vs the C helper, all bit-equal) + structural comparison vs ggml-quants.c + the coder's 42-real-tensor run (scratch/test-q4k-dequant.log) |
| 2 | Real-slice goldens from the llama.cpp CPU backend: logits + per-layer intermediates, 512 and 3072 tokens, fixed token ids written beside them, run twice bit-equal, 3072 crossing the 2048 window; goldens written to /opt/llm/models/.../goldens/ (PLAN:14-17, 5-6) | substance done (b25cc9c89): both sizes present, sha256-verified by the reviewer, 84 seams + tokens each, two-run equality enforced in code, window crossed - but the goldens are NOT at the plan-named destination (gitignored scratch/glimmer-goldens/; the write there was refused): deferred to the manager -> FIX-FIRST ground 1, ./BLOCKED.md |
| 3 | A golden check runner comparing ref.py (with the new dequant) against the real-slice goldens with the NC-style bar (rel <= ~1.5e-2 per seam), so later GL0 jobs can call it (PLAN:18-19) | runner done (741e6212c): check-real at REAL_BARS 1.5e-2, rc 1 on breach, sha256-verified inputs, golden's tokens drive ref.py - but the bar outcome is deferred: the reference's measured floor is 2.94e-2/3.49e-2 (~2x the bar), the check honestly FAILs, and the bar decision is flagged for the manager (REPORT Deviations 3) -> FIX-FIRST ground 2, ./BLOCKED.md |
| 4 | REPORT-gl0-1b-real-goldens.md: files written (path, size, sha256), the dequant test, the two-run equality, the ref.py vs goldens numbers (PLAN:20-21) | done (766dc7f74) - every sha256/size re-verified by the reviewer; the test/two-run/check numbers corroborated by the scratch logs; the three deviations disclosed with evidence |
| 5 | Rules: D-043 (llama.cpp MIT only, never Maya code), no Saguaro-made quants, named paths, plain messages, no attribution lines, no push; CPU only, -j 16 at most (PLAN:20, 22-23) | done - verified directly: provenance cited (gguf.py:247-250, q4k_dequant_ref.c:1-3); no Maya code in the diff; commits carry no attribution trailers and are not pushed; the build is CPU-only (CMakeCache GGML_CUDA:BOOL=OFF); runs at 16 threads; the only out-of-worktree path is the plan-named read-only slice default |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are absent - no plans/ dir;
the job is additive glimmer tooling + goldens + a CPU-reference change, no runtime/engine/spec surface; the plan's
own rules - D-043, no Saguaro quants, named paths, plain messages, no attribution, no push, CPU-only at <= 16
threads - verified directly, row 5).

## GPU / out-of-worktree work left to the manager (listed, not run - the no-GPU rule and the plan's CPU-only scope)

- **HIP/CUDA syntax check: N/A for this job, and not deferred.** The plan names no GPU work ("CPU only, no cards",
  PLAN:20) and the diff adds no GPU sources (the only C file is the CPU dequant helper). ref/gl0-1-MANAGER-NOTE.md:11
  already rules "F2 (CUDA sm_75 / gfx1201 HIP): N/A for GL0.1 (no GPU sources); they bind GL0.3+", and the REPORT
  records the same for GL0.1b (REPORT:175-177) so it is not silently dropped. I did not run
  tools/hip_syntax_check.py: there is nothing in this diff for it to check, and the toolchain paths it needs are
  outside this worktree, which my rules forbid. It binds the GL0.3+ kernel jobs.
- **On-card kernel parity** against real-512/real-3072: GL0.3+, once the kernels exist; the goldens + check-real
  are the reusable harness (REPORT:178-180).
- **The bar decision** (FIX-FIRST ground 2): accept ~0.03 as ref.py's reference floor, recalibrate the kernels' bar
  against the goldens, or commission a bit-exact integer-GEMM emulation.
- **The golden move** (FIX-FIRST ground 1): `cp -a scratch/glimmer-goldens
  /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens`, then sha256-verify against the REPORT table (the REPORT
  gives the exact command).

Not run, and why: tools/glimmer/test_q4k_dequant.py and goldens.py check-real both read the real slice under
/opt/llm - outside this worktree, forbidden to me (their central claims are verified above by other means).
test_fixtures.py is not named by this plan, and the F32 path is unchanged by inspection (ref.py:98-99).