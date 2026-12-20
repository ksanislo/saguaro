# FIX-REPORT.md — REVIEW-RESULT.md (FIX-FIRST) fixes on saguaro/q1-gl0-3b-attn-prefill

Fix pass on the review at 036f847df. Four commits, one per fix, named-path, plain messages, no attribution,
not pushed:

- f65cbf065 — F1: the prefill TC kernel's CUDA wmma operands (FIX-FIRST, this job's code)
- 5666ff87d — F1's inherited decode sites: the same operand fix in glm_decode_tc_kernel
- ad7993fa7 — F2: the decode TC launches get dim3(units, splits) x 32
- b408ed3d2 — F3 nit: the CPU twin calls the shared glm_prefill_klo helper

No BLOCKED.md: every finding was actionable here; nothing was missing, inaccessible or a manager decision
except F4, which is the manager's ruling item by the review's own reading (below). No GPU run: the fixes
were verified with the plan's two build checks and the plan-named CPU tests, all re-run first-hand after
the last commit.

## F1 (HIGH, FIX-FIRST) — the prefill TC kernel's CUDA wmma operands — FIXED

include/maya/kernels/glimmer_prefill_body.cuh, glm_prefill_tc_kernel's CUDA (nvcuda::wmma) branch, exactly
the review's two patterns (the tree's tested CUDA convention, glmd_batch.cu:786-787/825-827):

- QK, both passes (was :164, :201): `load_matrix_sync(b, (const __half*) sKV + kk * 16, kTileStride)` —
  the `+ kk * 16` dim offset `a` carries, so b(e,n) = K[key n][dim kk*16+e] instead of K[key n][dim e];
  the operands no longer read different dim blocks for kk >= 1.
- P x V (was :229-231): `b`'s fragment is now `wmma::row_major` (pointer `sKV + tt * 16` and ldm
  kTileStride unchanged), so b(k,n) = V[key k][dim tt*16+n] — the key and dim indices are no longer
  swapped; acc / O no longer scrambled.

The QK fragments stay col_major (correct per glmd_batch's QK kf load); the file's HIP branch and the CPU
twin were already correct and are untouched. Commit f65cbf065.

**The inherited decode sites — folded into the same pass (my call, the review's sanctioned option).**
The review left it to the fixer whether the three verbatim-inherited decode sites ride this pass or a
manager-picked follow-up; its card list item 1 wants them fixed before any on-card TC run, and they are
the same mechanical change, so I folded them in as their own commit (5666ff87d, independently revertible
if the manager prefers gl0-3a to carry them): include/maya/kernels/glimmer_decode_body.cuh,
glm_decode_tc_kernel's CUDA branch — QK's b `+ kk * 16` in both passes (was :220, :256), PV's b
row_major (was :284-286). The decode body's HIP branch is untouched.

## F2 (MEDIUM, inherited, disclosed) — the decode TC launch dimensions — FIXED

Both TC decode launches now match the warp path right below them: `<<<dim3((unsigned) units,
(unsigned) splits), 32, 0, stream>>>` instead of `<<<(unsigned) units, (unsigned) splits, 0, stream>>>`,
so blockIdx.y carries the split and the block is the 32-lane warp the kernel's lane math assumes. Commit
ad7993fa7:

- src/kernels/cuda/glimmer_attn.cu:188 (glimmer_attn_decode_splitk, the shared StdLoader path)
- models/glimmer/kernels/glm_attn.cu:354 (glm_int4_decode_splitk, the family's Int4Loader path)

The existing guards already cap splits at 65535 (grid.y's limit) and units at INT32_MAX, so no guard
change was needed. The new prefill launches were verified correct by the review and are untouched.

## F3 (NIT) — the CPU twin duplicates the klo formula — FIXED

src/kernels/cpu/glimmer_prefill.cpp:73 now calls the shared helper:
`const int64_t k_lo = glm_prefill_klo(p, window);` — glimmer_prefill.hpp's MAYA_HD glm_prefill_klo,
the one definition the CPU twin, the family's INT4 twin and the device bodies compute the range through
(the family's twin and both device bodies already called it; the file is in the same namespace and the
header was already included, so the call is unqualified like the device bodies'). Identical formula, no
behaviour change — confirmed by the CPU tests below. Commit b408ed3d2.

## F4 (deviation, manager's ruling) — goldens at the plan's chunk numbers — NOT CHANGED, by design

Not a FIX-FIRST ground and not coder-actionable: the review rules the plan's test bullet done in substance
(the parity's independent naive reference runs chunks 64 / 512 / 2,048 / 4,096 + the window-edge lengths +
the real 2,048-window crossing; glm_prefill_ref_test pins the same CPU twin against llama.cpp's golden
attn_out), and goldens at those sizes are infeasible on the 40-token sha256-pinned tiny fixture. If the
manager reads the bullet as binding on goldens at those sizes, it is a fixture-extension task (new
goldens via tools/glimmer/goldens.py run --tokens N + a manifest change), which needs the manager's scope
ruling — recorded here so the ruling is explicit either way. No code or test touched for it.

## Verification (re-run first-hand after the last fix commit, all green)

The plan's two required build checks:

- CUDA sm_75 (the plan's nvcc, -DCMAKE_CUDA_ARCHITECTURES=75, the coder's configured scratch/ build dir):
  maya_kernels (glimmer_prefill.cu + glimmer_attn.cu recompiled — both bodies' CUDA branches) and
  glimmer_kernels (glm_attn.cu recompiled) build clean, no warning names any touched file.
- HIP syntax check, gfx1201: `python3 tools/hip_syntax_check.py --rocm ... --ggml ... --arch gfx1201 -j 16`
  — 93/93 over the default src glob (includes glimmer_prefill.cu) and 1/1 for models/glimmer/kernels/
  glm_attn.cu passed explicitly, all clean. (The HIP branches are untouched; the check covers the whole
  files.)

The plan-named CPU tests, one at a time (counts identical to the REPORT's — the F3 substitution changed
no behaviour):

- ctest -L glimmer: 9/9 passed.
- glm_prefill_ref_test: 15 checks, 0 failed, worst rel 2.23e-07 (bar 1e-05) — the goldens' side.
- glm_prefill_decode_test: 20992 checks, 0 failed (INT4-g32 + INT8-g32, prefill==decode).
- glimmer_prefill_parity: 86 checks, 0 failed, 24.7 s (chunks 64 / 512 / 2,048 / 4,096, window-edge
  lengths, the 2,048-window crossing, the refusals).

## GPU / out-of-worktree work owed to the manager (the review's card list, updated)

1. ~~Fix F1 + the inherited decode sites + F2 before any on-card TC run~~ — done here (f65cbf065,
   5666ff87d, ad7993fa7); the card batch can spend T4 time on the fixed paths.
2. On-card prefill parity on sm_75 and gfx1201 — the warp and the TC paths against the CPU twin / the
   goldens (REPORT card item 1). The TC fix is compile-only here; this is its first real exercise.
3. On-card decode TC parity — the decode body's operand fix + launch fix (5666ff87d, ad7993fa7) were
   never exercised on a card either (the TC paths are compile-only by the plan's design).
4. The gfx1201 chunk / ubatch > 64 confirmation (#35129's hazard class) at the real chunk sizes.
5. The real geometry (32 Q : 2 KV heads, head 128, chunk 2,048) and the real 2,048 window at production
   sizes.
6. The real slice's G2 KL (needs the Q4_K dequantizer + the slice goldens; MANAGER-NOTE.md's still-owed
   line) and the long-position RoPE cosf/sinf per-backend reduction.
7. The F4 ruling (above): accept the substance, or scope the fixture extension.