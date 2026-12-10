# REVIEW-RESULT-port-glm-pascal-prefill

**MERGE-WITH-NITS** — `git diff 39e2655b4f3203054c50a5efaefec470f6b6af8c..HEAD` (base dev 1.3.6-dev on v1.3.5; three
work commits ce8776ff4a / 981da82fd7 / f1573ff9e6 + the report 090aced9f0) reviewed against
PLAN-port-glm-pascal-prefill.md and REPORT-port-glm-pascal-prefill.md. No correctness bug found. Both switches default
OFF and the OFF paths are unchanged; the ported code is mechanically verified against the upstream PR diffs, which are
byte-identical to the in-repo refs; the report's compile / HIP-exclusion / register-count claims were independently
reproduced; the two doc checkers pass. One NIT (no in-tree test covers the new lat8_f8 decode) and three INFOs.

## What was checked, and how (read-only, CPU-only, relative paths, inside the worktree)

1. **The port is the PR's code plus exactly the disclosed deviations.** The added lines of scratch/pr1653.diff were
   diffed mechanically against the branch's added lines in src/kernels/cuda/glm_batch.cu: the only differences are the
   disclosed ones — MAYA_* -> SAGUARO_* renames in the new comments/strings, `kFaDefault` dropped with the default flip
   (`want_tiled` glm_batch.cu:3064-3067 reads `v != nullptr && atoi(v) != 0` vs the PR's `v == nullptr ? kFaDefault :
   ...`), the register-budget comment reworded to match, and the PR's own docs/SETTINGS.md row (the branch carries its
   own adapted row). The kernel body, lat8_f8, the fa:: geometry and the launches are byte-identical. Same for
   scratch/pr1650.diff vs src/core/glm_prefill.cu: `pascal_mmq_on()` drops the PR's `dev` parameter and its below-cc-7.0
   default arm (glm_prefill.cu:86-93), `w16_buf`/`w16_cap` become `S->w16`/`S->w16_elems` (:2314-2315), the two
   glm-dsa calls are dropped (see 2). Both scratch diffs are byte-identical to `git diff 07d488cd75..4097238729` and
   `git diff 07d488cd75..874f454365` — refs/pr/1653 and refs/pr/1650 are in this repo and their commits/titles match
   the report's and the commit bodies' citations (4097238729, 874f454365), so the intake is verifiable without the
   network.
2. **The dropped glm-dsa calls' premises hold.** `q8_mmq_clamp` has no caller (defined
   src/kernels/cuda/glmd_batch.cu:1966, declared include/maya/kernels/glmd_batch.hpp:261, no call site);
   `f16_guard_after` has no caller outside its declaration (include/maya/kernels/glmd_f16_guard.hpp:88); there is no
   src/core/glm_prefill_dsa.cu and no `GlmArch` type in src/ or include/ — the PR's guarded-X16 scenario has no
   counterpart in this tree, as REPORT:92-94 claims.
3. **Feature OFF changes nothing.** glm_batch.cu:3064-3084: `want_tiled` unset/0 falls through to the same
   `mla_attn_kernel` launch (:3086) the base reached; the tc branch's inline check block became `attn_check_f32`
   (:2934-2962), which is byte-equivalent to what it replaces (grid `dim3(T, n_head/MB_HG)` == the old `grid` at :2972,
   same launch, same prints, same `cudaGetLastError`), and runs only under SAGUARO_GLM_PREFILL_ATTN_CHECK=1.
   glm_prefill.cu:2311-2313: `pascal_mmq_on()` reads a function-local static getenv once, default 0 -> false, so the
   block is skipped and the cuBLAS path (:2361ff) is untouched; the helpers (:72-93) are defined but never launched when
   off. HIP: `nvcc -E -DMAYA_USE_HIP=1` on both final TUs drops every name the ports add (zero occurrences —
   reproduced); the CUDA-shape preprocessing keeps them.
4. **Compile claims reproduced** (nvcc 13.1, build only, no GPU, TMPDIR=scratch/tmp): both TUs
   `-std=c++20 -arch=sm_75 -c` rc 0, zero warnings; `--ptxas-options=-v`: `mla_attn_f32t_kernel<false>` 239 registers,
   `<true>` 240, both 0 bytes stack / 0 spills — exactly REPORT:154-155.
5. **Tiled kernel, static analysis** (no card): `sizeof(fa::Smem)` = 44032 B — the static_assert at glm_batch.cu:835
   holds and the launches (:3076, :3079) need no `cudaFuncSetAttribute` (44032 < 49152, the sm_61/sm_75 per-block
   default). Barrier/union ordering walked by hand: the qk-vs-pv union overlap is guarded by the QK loop's first
   barrier (:935) and the pre-S barrier (:979); the S write vs the softmax read by the barrier after `load_cells(0)`
   (:1014); each S element's softmax read/write is same-thread, and lane 0's `sm.m`/`sm.l` writes are ordered by the
   `__syncwarp` (:1037) and the PV barriers; Lp overwrites by `if (c0 > 0) __syncthreads()` (:1047) and the per-slice
   barrier (:1066); the final `sm.l` read by :1088. All float4/uint4/uint2 accesses are 16-/8-byte aligned given the
   strides (QLD/SLD = 68, KV = 512, record stride 544, fa_raw `__align__(16)`). The INT8 scale index matches
   `lat8_h8`'s (block `(k0+k8)>>5`, the 8 codes of a uint2 always inside one 32-code block). `lat8_f8`'s fast-path
   guard (normal scale, |d| <= 511) keeps |q*d| inside FP16's normal range (nonzero >= 2^-14; max 128*511 = 65408 <
   65504) and its RNE bit-trick rounds the exact F32 product once — the same bits as `lat8_q4`'s single-rounded FP16
   multiply, so the bit-for-bit claim holds analytically (subnormal/overflow scales take `__float2half_rn`, matching
   NVIDIA's FP16-multiply semantics including zero signs, per glm_lat8.cuh's own note). `said[16]` is in range: `dev`
   is clamped 0..15 (:2978-2980); the `n_head == fa::H` (64) guard matches the kernel's H, other head counts fall
   through to the 16-head kernel. The softmax arithmetic is the 16-head kernel's formula (m_new/l/sc/acc*sc, the
   -INFINITY mask, `inv = L > 0 ? 1/L : 0`) — only the QK/PV summation order differs, as disclosed.
6. **MMQ dense block, static analysis:** every `mmq::Product` field is set (the struct default-initialises the rest,
   include/maya/prefill/moe_mmq.hpp:40-52); `mmq::quantize(xf, nullptr, xq, w.type, Kd, Kd, tn, s)` matches the
   documented signature (:33-34, ids null = row i from x row i — the same shape as the experts' call at
   glm_prefill.cu:3675); `bounds` is the device [0, tn) pair written on the same stream before `run`; `ids = S->iota`
   is the identity table allocated with the IDS_PAD=512 slack (glm_prefill.cu:1770) and filled at :1838 / :5066 — the
   same lifetime and guarantees the expert path already relies on (`gu.ids = S->iota`, :3685); `S->w16` reuse is
   same-stream and the same scratch the cuBLAS path already overwrites (the EXL3 window path :430-555 shares it the
   same way), and the `has_dsa` w16 enlargement is HIP-only (:1122-1123), so no CUDA conflict. The tile arithmetic is
   right: `need(tb)` mirrors the actual layout (256 B bounds + `al(tb*Kd*4)` FP32 + `al(q8_bytes(tb+128, Kd))`), the
   +128 rows cover MMQ's whole-row-tile reads (tn <= tb), the halving floor is 64 and below it (or on beta != 0, BF16,
   EXL3, an unsupported type, `Kd % 256 != 0`, no `S->mq`/`S->iota`) cuBLAS reads it as before. `p.max_rows = tn` /
   `p.total_rows = tn` for the one expert; dst rows t0..t0+tn via the identity ids.
7. **Docs, hygiene, generated files:** the two docs/SETTINGS.md rows sit where the report says (after PREFILL_ATTN and
   after MMQ_GLU) and `tools/test_settings_doc.py` (5 OK) + `tools/test_docs_new_engines.py` (7 OK) pass on the final
   tree (re-run here). The CHANGELOG line is under the first 1.3.6 header and the duplicate 1.3.6 header is
   pre-existing at the base (verified with `git show 39e2655b4f:CHANGELOG.md`) — left as the report says. NOTICE.md's
   credit names both PRs, the author, MIT, and the deviations; the commit bodies carry the same credit (the plan's
   "credit the source in NOTICE.md + commit body; MIT/Apache only"). No Co-Authored-By / Claude / Assisted-by lines in
   any of the four commits; no secrets and no outside-repo paths in the code diff; `git diff 39e2655b..HEAD -- serve/
   engines/qfn/` is empty — the generated-file rule is not engaged, as REPORT:119-120 claims. Each commit is
   named-path (step 1: glm_batch.cu + its SETTINGS row; step 2: glm_prefill.cu + its SETTINGS row; step 3:
   CHANGELOG + NOTICE; then the report).
8. **The report's factual claims spot-verified:** every file:line citation checked (glm_batch.cu:707, :842, :867,
   :2934, :2965, :3060-3084; glm_prefill.cu:73, :79, :86, :2291, :2308-2359; the pre-port expert MMQ at
   39e2655b:glm_prefill.cu:3595ff); §1's account of today's Pascal paths is accurate (on major 6 no tensor-core arm
   qualifies — :3001-3007 all need major >= 7 or cc >= 75 — so `tc_ok` stays -1 and the 16-head kernel reads;
   kF32Smem = 34816 B ≈ 34 KB; `dequant_f16` + `cublasGemmEx` FP16-in-FP32 with `sgemm_bf16` the BF16 arm, :2267);
   the ggml provenance (316d55f5f6 vendored llama.cpp 3cf03257f2, the commit third_party/ggml/VERSION.txt names); the
   CUDA 13 Pascal drop (saguaro.py:2182ff `cuda_arch_refusal`); the sm_61 compile's absence on this host is honest
   (no CUDA 12.x here) and is the manager's first item.

## Findings by severity

**NIT-1 — no in-tree test exercises the new INT8 decode (`lat8_f8`).** tests/glm_lat8_test.cu:21-40 checks
`lat8_h8`/`lat8_h4` exhaustively (every code with every finite FP16 scale, bit for bit) but nothing in this tree checks
the port's new `lat8_f8` (src/kernels/cuda/glm_batch.cu:842); the "same floats ... bit for bit" claim (REPORT:51-54,
the step-1 commit body) rests on upstream's check plus the analysis in item 5 above, which holds it analytically. The
plan's CPU-only constraint means no test here can run the kernel either way, and REPORT §5 item 3 already has the
manager check the INT8 arm's answer identity on the card, so the risk is gated and the switch is off by default — but
extending glm_lat8_test.cu with a `lat8_f8` arm (a GPU test, for the manager's list) would put the claim under test in
this tree, the house pattern for exactly this kind of conversion check.

**INFO-1 — the "43.5 KB" comment is off by half a KB.** glm_batch.cu:819 (the PR's own words, kept verbatim) and
REPORT:49 say the union is 43.5 KB; `sizeof(fa::Smem)` is 44032 B = 43.0 KiB (44.0 KB decimal). The number that
matters — the <= 48 KB static_assert (glm_batch.cu:835) — holds with room to spare. Cosmetic; upstream's figure.

**INFO-2 — the one-shot log idioms differ between the two ports; both disclosed.** glm_batch.cu:3069 keeps the PR's
plain `static bool said[16]` (REPORT's open question 4 discloses it: worst case a duplicated or missing one-line log
under concurrency, and the file's own `tc_ok[16]` at :2977 is the same idiom; `dev` is clamped so in range).
glm_prefill.cu:2325 uses `static std::atomic<bool>` — the PR's shape there, and the qsa-tc-sm86 L-1 standard in
engines/qfn. No locks are acquired by either, both are thread-safe initialisations, and the prints are single
fprintf-to-stderr lines like the file's own. No action needed; noted for the next pass through glm_batch.cu, as the
report itself says.

**INFO-3 — the report's §4 occurrence counts read as distinct-name counts.** REPORT:156-161's "glm_batch 5,
glm_prefill 4 occurrences" matches the number of distinct names in its own parenthesised lists; a line-based
`grep -c` over the CUDA-shape preprocessing of the final tree gives 13 and 8. The substance — HIP drops every ported
name, the CUDA shape keeps them — was reproduced exactly (item 3). A reading note for the manager, not a defect.

## Verdict rationale

No correctness bug; the OFF paths are byte-unchanged (items 3, 5, 6); the new code's locks/threads/stdout surface is
clean (no new locks, magic statics, single-line stderr prints); the generated file is untouched; the tests the plan
allows were run and pass; the report is accurate up to the two cosmetic notes. NIT-1 is a test-coverage recommendation
gated by the off-by-default switches and the manager's card list, not a merge blocker. MERGE-WITH-NITS.

## Tests run here (CPU-only, one at a time; the plan names no test module — these are the report's own, re-run)

- `tools/test_settings_doc.py` — 5 tests OK (final tree).
- `tools/test_docs_new_engines.py` — 7 tests OK (final tree).
- Compile checks (builds only, no GPU run): both TUs `nvcc 13.1 -std=c++20 -arch=sm_75 -c` clean, zero warnings;
  ptxas -v register/spill counts as REPORT:154-155; `-DMAYA_USE_HIP=1` preprocessing exclusion and CUDA-shape
  retention as REPORT:156-161.

## GPU / build tests left to the manager (nothing was run here)

REPORT §5's list stands as written and was not reduced: the sm_61 CUDA 12.x builds on Paul's P40 (prefer nvcc 12.4+),
the HIP compile/syntax check, the per-switch and combined P40 A/B with the bind lines, the rel L2 check line, answer
identity/KL (including the `SAGUARO_GLM_KV_INT8=1` arm separately), the off-arms bit-identical to a pre-port build, the
T4 no-regression smoke, and ctest's GLM prompt modules (glm_layer_graph_test, glm_prefill_probe and friends) — plus,
if NIT-1 is taken up, a `lat8_f8` arm added to tests/glm_lat8_test.cu for the manager to run.