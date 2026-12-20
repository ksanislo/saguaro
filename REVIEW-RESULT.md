VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - nc-n0-10 (NemoChonk N0.10: the MTP head library), first review, at 10e6612fc

Read-only review of `git diff 16db01c3afc789de9333b71beee67760b140a1d2..HEAD` (89 commits, 58 files,
+10059/-206, Ken Sanislo author and committer throughout, 0 attribution trailers, no upstream, clean
tree) against PLAN-nc-n0-10.md, REPORT-nc-n0-10.md and the refs the plan names (ref/PLAN-nemochonk.md
section 7's N0.10 row :321 and the MTP row :198, sections 3-6's model facts, ref/DECISIONS-ken-
nemochonk.md, ref/DECISIONS.md D-043). The range is the job's dependency merges plus its own work: the
n0-1/n0-3/n0-5/n0-7 content - every file verified byte-identical to the reviewed branch tips (n0-3's
5aa72d324 at MERGE, n0-5's fc02c4ed8 at MERGE-WITH-NITS, n0-7's 81f7ea668 at MERGE-WITH-NITS) - through
the three merge commits' union resolutions, and the nc-n0-10 delta itself (3e6362c65..HEAD: 9 files,
+1088/-2 - models/nemochonk/mtp/ the library, the two tests plus their fixture helper, the CMake target
and test registrations, the hip_syntax_check sweep restore, the report). No FIX-FIRST ground: no
correctness bug found, every plan item done, no test weakened or inverted, nothing required left with
the coder. One comment nit (N1) and five INFOs (I1-I5): a stale check count in one commit message, the
HIP toolchain location carried from the n0-7 review, the family-regression figures carried, the depth
field being documentation-only, and the report's Q5 scoping flag that the manager should disposition.

## What this review re-verified first-hand (CPU only, no card)

- Build and tests, plan-named modules one at a time (CUDA_VISIBLE_DEVICES=, TMPDIR=scratch/tmp, logs
  scratch/n0-10-review/): the union CMake builds current (ninja rc 0; the family's seven other test
  targets build from the merged tree, "no work to do"); nemochonk_fixtures green (the fixture step
  regenerates the ref.mtp.* seams from ref.py and holds ref vs llama.cpp within the layout bars);
  nemochonk_mtp_parity_test 1374 checks 0 failed - ctest 2/2 with its fixtures dependency, direct runs
  byte-identical across two runs (the report's determinism claim holds), and under this review's own
  ASAN+UBSAN build (-fsanitize=address,undefined -fno-sanitize-recover=all, 0 warnings 0 reports);
  nemochonk_mtp_chain_test 30515 checks 0 failed - ctest, direct, and the same ASAN/UBSAN build. The
  parity test's reference values are the committed llama.cpp 3ea58b12 MTP seams (9 per layout in
  tests/fixtures/nemochonk/tiny-{f32,mx}.llama.ncg) plus ref.py's seams regenerated at fixture time, so
  the library is judged against both authorities: the whole block 7 runs from the goldens' emb /
  result_norm inputs (mtp_parity_test.cpp:72-83) and every seam is checked in both layouts - mtp_x,
  dsa_q/k/v, idx_q/k/w, score vs ref tight and vs llama, picks exact vs ref and by the near-tie rule vs
  llama (0 flips, 0 unexplained, :100-108), margin, kqv vs ref and vs llama, mixer, the MoE seams with
  ids exact against both ref's own picks and llama.cpp's topk (:120-121), h_nextn, result_norm, logits -
  worst rel under 1e-5 (f32) and 1e-2 (mx), inside the plan's NC BAR 1.5e-2.
- CUDA compile, build only, no card touched: /usr/local/cuda-13.1/bin/nvcc (the off-PATH toolkit the
  n0-5 review found) 13.1 -std=c++20 -arch=sm_75 -Xcompiler -Wall -Xcompiler -Wextra on mtp.cu: rc 0,
  zero output (0-byte log), 101,568 B object - the report's claim reproduced exactly.
- HIP leg, in-tree parts: the sweep reaches models/ (tools/hip_syntax_check.py:71-72 - the restore
  ecb6ce787 made after the n0-7 merge's --theirs had dropped it; the drop verified in 3e6362c65's diff,
  the report's narrative accurate), mtp.cu is in the sweep (not in CUDA_ONLY :25) under the family
  variant -DNEMOCHONK_MOE_GPU=1 -Imodels (:44-45), and the in-tree compile count is exactly the report's
  96 (91 files, 96 compiles, counted in-tree). The ROCm toolchain itself sits outside the worktree
  (/data/llm/toolchains/, I2) and was not re-run here.
- Merge fidelity, per file: gdp.cu / gdp.hpp / gdp_body.inc / gdp_cpu.cpp / gdp_test.cpp /
  gdp_fixture_test.cpp == the n0-3 tip (empty diff); dsa.cpp / dsa.cu / dsa.hpp / dsa_device.hpp /
  dsa_launch.cu / dsa_index_test.cpp / tests/device/ == the n0-5 tip (empty diff); moe/ + the three moe
  tests + tools/nemochonk/ + ref/fixture.hpp == the n0-7 tip (empty diff, fixture.hpp's +1 vs the n0-3
  tip being n0-7's Q2_K row_bytes case); models/nemochonk/CMakeLists.txt is the union the merge commits
  describe - the n0-3+n0-5 shared nemochonk_kernels target (:13-29), nemochonk_moe (:34-42), the new
  nemochonk_mtp (:48-58), all nine test registrations, and the python3 WARNING list complete including
  both mtp tests (:130, the n0-7 review's N8 nit answered); the first merge's tree is byte-identical to
  the n0-3 tip (empty diff 5aa72d324..6594869a4).
- The transcription, against ref.py's Model.mtp() + Model.dsa() (tools/nemochonk/ref.py:381-398,
  :237-286) - the repo's own N0.1 MIT transcription of llama.cpp 3ea58b12, added at 396c16040: the e + h
  norms and eh_proj over concat(e, h) (mtp.cpp:60-68 == ref.py:386-388, the concat order [e | hh]
  matching); attn_norm on x (mtp.cpp:71-72 == :389); the q/k/v projections off it (mtp.cpp:74-77 ==
  :243-245, k/v one head - MQA); the indexer's q-norm-then-project, k-project-then-norm and
  w-proj-over-sqrt(idim*ih) (mtp.cpp:79-91 == :246-251; the sqrt over idim*ih is PLAN-nemochonk:191's
  sqrt(512) at nano geometry); the state appended before the scores with the causal end n0 + t + 1
  (mtp.cpp:93-103 == :252-258, via N0.5's index_scores_f32 / index_picks - the -inf past the causal end
  and the near-tie margin rule the n0-5 reviews pinned at bit-exactness vs ref.py); the MQA attention
  over the picked rows in f64 (mtp.hpp:134-162 vs ref.py:276-280 - the same f64 dots, the /sqrt(hd), the
  max/exp/sum; ref.py normalises att before the V einsum where mtp_attn_head divides the accumulated
  sum by z: the same arithmetic in f64, the rounding-order difference ~1e-16 relative, inside every bar,
  and the all-picks-rejected case returning zeros as ref.py's empty allowed-row would); the o projection
  and first residual (mtp.cpp:117-118 == :281 + :391); ffn_norm (mtp.cpp:119-120 == :392); the
  ffn_pre_exp_norm shortcut with ref.py's fallback to the FFN input when absent (mtp.cpp:121-125 ==
  :393-394); the MoE through N0.7's moe_forward with x = the normed residual and routed = the shortcut
  read (mtp.cpp:128 == :395 and :296-327; moe.hpp:470's signature matches the call, the shared expert on
  x at moe.hpp:535 and the router/latent on routed at :501/:515); the second residual, the shared head
  norm and the head (mtp.cpp:129-138 == :396-397), h_nextn == result_norm == mh. mtp_rms_norm
  (mtp.hpp:166-171) is op-order-identical to moe::rms_norm (moe.hpp:194-199: f64 sum of f32 squares, f32
  mean and 1/sqrt, f32 x*inv*w). The device kernels: the attn kernel's gid -> (row, head) mapping
  (mtp.cu:44-51 - q/kqv at gid*head_dim, the row's picks at picks + (gid/heads)*topk) is the host
  layout's; the norm kernel is one warp per row with the shuffle tree under the launcher's 32-thread
  shape (mtp.cu:55-68, :87 - no early return before the shuffle, the full mask valid), its reduction
  order differing from the host's, which mtp.cu:4-6 documents and the family's bars absorb (gdp.cu's l2
  norm is the same pattern); the launchers check and sync (mtp.cu:24-40, :72-90). State's
  grow/append/rollback with the clamp (mtp.cpp:24-45) and the chain == batch bit-for-bit property the
  chain test proves (mtp_chain_test.cpp:74-100 - the per-row op order is T-independent, so the
  one-row-at-a-time chain over a carried state reproduces the batch row for row: x/kqv/mh/logits equal
  element-wise ==, picks and moe ids equal, margin equal, and the state's K/V/indexer rows byte-identical
  at :83-84; rollback keeps the prefix and re-append restores the rest byte for byte, :102-119). The
  draft head (mtp.cpp:184-196) gathers the subset's head rows through the full head's own row_bytes and
  dense_mm, so the subset's logits are the full head's on those ids bit for bit - the chain test checks
  ==, not ~ (mtp_chain_test.cpp:136-152) - and validate_draft_vocab (mtp.cpp:158-182) refuses
  null/negative-count/out-of-range/repeated ids exactly as the test checks (:121-134), the QFN
  MtpDrafter --mtp-draft-vocab precedent the plan's row names.

## Standing checks

- Feature OFF unchanged: 0-line diffs over the full range in serve/, engines/, include/ and src/;
  serve/qfn_engine.py untouched (no generator run owed); the only paths outside models/nemochonk in the
  job's delta are tools/hip_syntax_check.py (the sweep restore) and the report; the range's root
  CMakeLists.txt +5 / .gitignore +1 are n0-1's, reviewed at its tip (add_subdirectory at
  CMakeLists.txt:2910).
- No locks, no threads, no async on the host; the device kernels are stream-ordered on the caller's
  stream; the tests are single-threaded with a final printf - no stdout-interleaving surface.
- CFG-2: no SAGUARO_* env knobs in the new code (grep clean).
- D-043: the forbidden Maya paths are absent from the tree and from the range's added paths (src/
  nemochonk, tests/nemochonk, src/qwen4moe do not exist; git log --diff-filter=A over the range adds
  none); D-043's own list (ref/DECISIONS.md:57 - src/nemochonk, src/qwen4moe, tests/qwen4moe, tools/
  qwen4, docs/qwen4moe, tools/qwen4moe_*, cmake/qwen4moe.cmake) is untouched by the range;
  tools/nemochonk/ is the repo's own N0.1 addition (396c16040, all A entries - the n0-3 review's
  reading), an MIT transcription of llama.cpp 3ea58b12 which the library mirrors; the new code reads only
  the repo's own headers, the repo's fixtures and third_party/ggml (MIT). No requantizing anywhere -
  weights are read as the published GGUF types through dense_mm; the MANAGER NOTE's Q8_0-dense / BF16-
  dense file question is N0.2's and the card goldens' concern, and the library is type-agnostic.
- No absolute paths outside the repo and no secrets in the new code (grep clean; the report's /opt/llm
  golden citation is the plan's own, documentation only).
- Commit hygiene over the range: 89 commits, Ken Sanislo author and committer throughout, 0 attribution
  trailers (trailer-format grep over the full range), the five nc-n0-10 commits named-path (the merges'
  conflict resolutions are CMakeLists/hip_syntax_check per the merge messages; ecb6ce787's eight paths
  all family or the sweep tool; 10e6612fc's single path the report), no upstream (not pushed).
- No test weakened or inverted: both test files are pure additions over the base; the MoE-ids check is
  stricter than the near-tie rule (exact against ref's own picks and against llama.cpp's topk, both
  passing), and the indexer picks carry both the exact-vs-ref check and the NC BAR's near-tie rule with
  unexplained flips required 0.
- tools/review_lint.py on this review: OK (rc 0).

## Findings

N1 (nit, comment accuracy - mtp.hpp:13-15): the header claims "every matmul and rms norm is moe.hpp's
dense_mm / rms_norm - the same functions the parity tests and the device kernels run". The matmuls are
indeed moe.hpp's dense_mm; the rms norms are mtp.hpp's own NEMOCHONK_HD copy mtp_rms_norm (:166-171),
not moe::rms_norm (moe.hpp:194, not device-marked) - op-order-identical, so the claim's intent (one
arithmetic, no divergent copy) holds, but "moe.hpp's rms_norm" is literally wrong; and the device norm
kernel runs its own warp-shuffle reduction (mtp.cu:55-68), not mtp_rms_norm - mtp.cu:4-6 states that
correctly. One-line comment fix on the next touch; no behaviour impact (the parity tests judge the
goldens and pass).

INFO I1 (stale figure in a commit message - ecb6ce787): the message says the parity test is "1408
checks"; the actual figure is 1374 - verified four times at this HEAD (ctest, two byte-identical direct
runs, the ASAN/UBSAN build). REPORT-nc-n0-10.md:58 says 1374; the report is correct, the message stale.
History is immutable; no action.

INFO I2 (HIP toolchain location - carried from the n0-7 review's I2): the report's HIP leg
(REPORT:79-80, "96 of 96", "mtp.cu 1 of 1") ran with --rocm pointing at /data/llm/toolchains/rocm-7.1-
syntax - outside this worktree. The in-tree parts are verified (above: sweep wiring, mtp.cu's inclusion,
the variant flags, the count of 96); the ROCm toolchain itself is not re-runnable under this review's
path rule, so the leg stands on the report's record. The manager should confirm the toolchain location
is sanctioned, as the n0-7 review asked.

INFO I3 (family-regression figures carried): REPORT:70-73's family numbers (ref_test 122, gdp 28 + 212,
dsa 1289 + 31, moe_parity 11514 + fake 73) were verified at the branch tips in the prior reviews (n0-3
re-review 2, n0-5 review 11, n0-7 review 9); the merged content is byte-identical to those tips, the
union CMake builds them, and this review ran only the job's own plan-named modules (the two MTP tests
plus the fixtures dependency). Carried, not re-run.

INFO I4 (Shapes::depth is documentation-only - mtp.hpp:61): no library code reads depth; the depth-3
stopping policy is the runtime's spec/ (ref/PLAN-nemochonk.md:198 "drafting policy = runtime spec/",
the report's open item 5). The chain mechanism the library does own - mtp_step over a carried State with
rollback by row count - is provided and tested (chain == batch bit for bit over 39 rows; rollback /
re-append byte-exact). Not a defect; noting the field is documentation.

INFO I5 (Q5 scoping flag - the report's open item 4, for the manager): DECISIONS-ken-nemochonk.md:17's
Q5 ("int8 K/V and int8 indexer keys at every context, MTP K/V int8 too; no F16, no nvfp4") is the
runtime's memory-layout decision. The library's State (mtp.hpp:96-107, mtp.cpp:24-45) holds f32 rows -
the correctness path the tiny goldens judge, which is what the N0 rule asks of a library ("libraries
with CPU parity tests"; the goldens' arithmetic is f32). The int8 machinery exists and is tested (N0.5:
quant_kv / quant_key dsa.hpp:171-186, index_scores_i8 dsa.hpp:203, green at the n0-5 tip); the attention
kernel that gathers from int8 K/V is N0.6's (ref/PLAN-nemochonk.md:192, :225); the runtime wiring (host
tier, 1M context) is N1.4/N1.1. The plan's binding rules do not enumerate Q5 and the N0.10 row (:321)
says "its K/V and indexer state" without an int8 requirement, and the report flags the scoping for
confirmation rather than assuming it (REPORT:115-118). The manager should disposition the flag as the
report asks; if the ruling is that the N0 library itself must hold the int8 store, that is a scope
amendment, not a defect in what was built.

## Plan conformance

| Item (PLAN-nc-n0-10.md) | Status |
|---|---|
| Base int-p3d; read ref/PLAN-nemochonk.md's N0.10 row (:321) + sections 3-6 + DECISIONS | done (branch sits on 16db01c3a, the int-p3d tip; the library's scope mirrors the row: DSA + MoE layer, eh_proj, depth-3 chain mechanism, K/V + indexer state, draft head over a likely-vocabulary subset) |
| Merge saguaro/q1-nc-n0-3 and -5 first, checking their branches are done | done (6594869a4 + 3fa86480e; n0-3's tip 5aa72d324 stands at MERGE (re-review 2), n0-5's fc02c4ed8 at MERGE-WITH-NITS (review 11); content byte-identical, verified) |
| The row's dep column: N0.3, N0.5, N0.7 | done (n0-7 merged at 3e6362c65; its tip 81f7ea668 stands at MERGE-WITH-NITS (review 9)) |
| LICENCE D-043: MIT sources only; never read Project Maya's paths | done (verified above - forbidden paths absent from tree and range; provenance the repo's own MIT transcription + third_party/ggml) |
| No Saguaro-made quants; published GGUFs as offered; no requantizing | done (weights read as the published types via dense_mm; no requantize code in the range) |
| N0: libraries with CPU parity tests and the fake backend; no runtime dependency, no GPU, no card time | done (the library + two CPU parity tests green; nothing in serve/engines; no GPU run - the compiles are build-only; the family's fake-backend lane has no MTP surface - the library carries no buffer plan - and the device execution plus the optional device-body-on-CPU test sit on the manager's card-check list, REPORT open items 2-3) |
| CUDA/HIP sources must compile (nvcc sm_75; HIP -fsyntax-only gfx1201 where you can) | done (nvcc 13.1 -std=c++20 -arch=sm_75 -Wall -Wextra on mtp.cu re-verified first-hand: rc 0, zero output; HIP gfx1201 96/96 on the report's record, the sweep wiring and the count of 96 verified in-tree, the toolchain location flagged I2 for the manager) |
| Code under models/nemochonk; one CMake target; tests in ctest | done (models/nemochonk/mtp/; the one nemochonk_mtp target; both tests registered with FIXTURES_REQUIRED nemochonk_fixtures + LABELS nemochonk) |
| No SAGUARO_* env knobs (CFG-2); minimal comments | done (grep clean; the family's documented-header style; N1's one comment inaccuracy) |
| REPORT-nc-n0-10.md: what was built, tests run with results, what the card checks later must prove | done (10e6612fc; all three present; the five open items enumerate the card checks) |
| Commit named paths only, plain message, no attribution lines, no push | done (verified; I1's stale figure in one message noted) |
| MANAGER NOTE (12-18): Q8_0 dense the primary real-weight path, BF16 dense from unsloth UD-Q8_K_XL | done (N/A to the library - a real-weight file-selection note for N0.2 and the card goldens; the library reads whichever published types the file carries) |
| NC BAR (12-18): seams vs llama.cpp 3ea58b12 on its own picks, rel <= ~1.5e-2, near-tie rule, unexplained flips 0 | done at the tiny level, which is where the plan places N0 ("no card time in this job"; the goldens are "not in git", PLAN:27): the parity test applies the rule exactly - 0 flips, 0 unexplained, worst rel under 1e-5 / 1e-2, activations' Q8_0 rounding via N0.7's verified path; the real-weight run against /opt/llm's goldens is the manager's card check (REPORT open item 1) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent - plans/ does not exist in this
worktree, re-verified; the job adds no runtime/engine/spec surface; the plan's own D-043, CFG-2 and
no-requantize rules verified directly above).

## GPU / card work owed to the manager (none run by this review)

1. The real-weight NC BAR: run the MTP seams against the nano goldens
   (nano-b0-6-t{512,3072}-v2*.ncg, outside the worktree and unreadable under the path rule) - rel <=
   ~1.5e-2 per seam, pick seams by the near-tie rule, unexplained flips 0 (REPORT open item 1).
2. Device kernel execution: mtp_attn_launch / mtp_rms_norm_launch on a card against the host path -
   compiled clean under nvcc sm_75 (re-verified here) and hipcc gfx1201 (report's record, I2), never
   run (REPORT open item 2).
3. The optional device-body-on-CPU test (the n0-5 dsa_device_test pattern): the report flags it for a
   decision - it needs mtp.cu split kernels-only + launcher and the warp-reduction norm restructured
   blockDim-1-friendly (REPORT open item 3).
4. The Q5 scoping flag (I5 above): confirm the f32-correctness-path / int8-card-layout split (N0.5's
   store, N0.6's kernel, N1.4's tier) or amend the scope.
5. The HIP toolchain location confirmation (I2): /data/llm/toolchains/rocm-7.1-syntax outside the
   worktree, as the n0-7 review asked.

REVIEW-RESULT.md the only file written and committed (named-path replace per the house pattern; the
prior n0-7 review's copy stays in history at 81f7ea668 and 3e6362c65); no code edited; no GPU program
run, no engine, no nvidia-smi (the nvcc compile is build-only, and the nvcc binary is a compiler path,
not a data path); no path outside the worktree touched; relative paths only; no cd, no git stash, no
pkill -f / pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session /
Assisted-by lines.