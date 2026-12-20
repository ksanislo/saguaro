MERGE-WITH-NITS

# REVIEW-RESULT.md - gl0-q4k-dequant: the Q6_K dequantizer tools/glimmer/gguf.py's `run --ref` lacked

Read-only review of `git diff b8ef817d3e6511416a8c0dd64de1d6773b633be3..HEAD` (3 commits: 79114ee6c q6_k_decode +
decode wiring, c7909c973 the test module + the committed fixture blob, 0338a9c69 the report; 5 files, +461/-3)
against PLAN-gl0-q4k-dequant.md and REPORT-gl0-q4k-dequant.md. Verdict MERGE-WITH-NITS: no correctness bug, every
plan requirement clause done (table below), the nits are a report miscount and a pre-existing newline. The plan's
premise was stale in the coder's favour - Q4_K (gl0-1b, 48373fcae) and Q8_0 were already in and wired into
decode(); the one named K-quant sibling missing was Q6_K, and that is what this branch adds and proves.

## Checks re-run first-hand (this reviewer, this worktree, CPU only)

- **tools/glimmer/test_kquants_decode.py - 12/12 OK** (venv python 3.13.5 / numpy 2.5.3, TMPDIR=scratch so the
  round-trip's temp GGUF stays in-worktree): the report's 12/12 reproduced - HandMade 6 + Differential 3 +
  GgufRoundTrip 1 + FixtureBlob 2.
- **Independent cross-check probe (scratch/rv_q6k_crosscheck.py, this reviewer)** - gguf.q6_k_decode vs the ds4
  lineage's own requant_q6k.dequant_q6_k on the same bytes, bit for bit (uint32 views): (a) requant_q6k.
  quantize_q6_k output of a 2048-value row (random, an all-zero block, a x100-amax block, 1e-30 tinies) -
  round-trip max |x - dequant| 7.051, under the half-step (~7.1) of the x100 block's quantisation scale; (b) the
  committed fixture's t_Q6_K random bytes (fp16 d may be Inf/NaN); (c) a hand 0xF0/0xFF block. ALL BIT-EQUAL.
  The ds4 lineage is independent of the glimmer tools: its Q6_K bytes are "ggml's block_q6_K to the byte"
  (tools/ds4/requant_q6k.py:11), pinned by tests/ds4_q6k_mmv_test and decoded on-card by src/ds4/ds4_q6k.cuh.
- **Fixture determinism** - the test module's documented regeneration command reproduces
  tests/fixtures/glimmer/tiny-kquants.gguf byte-identically (cmp against a scratch/ copy).
- **The report's environment claims** - venv: python 3.13.5, numpy 2.5.3, `import gguf` -> ModuleNotFoundError:
  the gguf-py deviation is real, and the plan's "or a fixture blob in tests/" branch is the only runnable one.
- **HIP syntax check / CUDA build: N/A for this job, recorded so it is not silently dropped** - the plan names no
  GPU work ("CPU only, no /opt/llm access") and the diff adds no HIP/CUDA source (5 files: gguf.py, goldens.py
  docstring, one new test .py, one binary fixture, one .md); the job's worktree rule puts the toolchain paths
  outside reach. Same ground 0662fe03b recorded for the gl0-1b dequant job; the plans that did name the check
  (gl0-8, int-gl0a) had it run there.
- Not re-run (not plan-named; the base's int-gl0a review ran the tools/glimmer suite green on this branch's
  parent): test_fixtures (decodes F32/I32 only - test_fixtures.py:43-49), test_loader (Q6_K at the
  loader/type-map level only, never via gguf.decode - test_loader.py:333-342), test_q4k_dequant (skips by
  design; the real slice is the manager's). Grep confirms no other module decodes Q6_K, and nothing expects the
  pre-branch raise.

## Correctness - none found

- **Block geometry** (tools/glimmer/gguf.py:283-288): ql[0:128] + qh[128:192] + 16 SIGNED int8 scales[192:208] +
  fp16 d[208:210], 210 B/block - exactly third_party/ggml/ggml-common.h:362-368's block_q6_K (static_assert :368).
- **The permutation** - the four quads of a 64-byte ql run at strides of 32 (low nibbles of ql[0:32] and
  ql[32:64], then their high nibbles), one qh byte feeding bits 0-1/2-3/4-5/6-7 to the four quads, group p//16 on
  scale p//16 (gguf.py:290-301): corroborated by five independent in-tree lineages, all agreeing:
  1. tools/canonical_xcheck.py:422-467 to_s8_q6_K/from_s8_q6_K - the transcription quoting dequantize_row_q6_K
     (L1939) (docstring :425-446); its vector code is identical to the new decoder's (same quads list, shifts,
     landings, scales = d*sc leftmost, (code-32) as an integer). The tool's runtime reference for Q6_K is gguf-py
     (canonical_xcheck.py:580-604), so agreement is not self-consistency.
  2. tools/ds4/requant_q6k.py:133-150 _pack_q6_k - the quantizer side: element h*128+qt*32+l packs its low nibble
     at ql[h*64+(qt&1)*32+l] bit 4*(qt>>1) and its top 2 bits at qh[h*32+l] bits 2*qt - the exact inverse of the
     decoder's unpack (hand-verified; the probe's quantize->decode round-trip exercises it end to end).
  3. src/ds4/ds4_q6k.cuh:135-147 q6k_values - the host dequant "as ggml's dequantize_row_q6_K computes them ...
     d * scale first" (:133-134): same two 128-halves, same four quads landing at y[n+l]/[+32]/[+64]/[+96] on
     sc[is+0/2/4/6], same (code-32), same multiply order.
  4. engines/qfn/src/kernels/cpu/kq_avx2.cpp:84-95 + :180-194 - the ggml-cpu AVX2 port: k_shuffle_q6k repeats
     each of the 16 scales 8 times ("one scale per 16 of the 256 values" = group p//16 -> scales[p//16]); the
     q4h_0..3 masks are qh bits 0-1/2-3/4-5/6-7 OR-ed into the four 32-code quads of each 128-half.
  5. tools/glimmer/test_kquants_decode.py:92-118 ref_q6_k - the scalar transcription the differential tests hold
     the decoder against; bit-equal on 40 random + 20 structured blocks per type, tail truncation, and the
     fixture (the test run above).
- **Arithmetic** - v = fl32(code-32) is exact (codes 0..63 -> -32..31; gguf.py:300); scales = fl32(d)*fl32(sc) is
  the leftmost multiply (gguf.py:286) with one final f32 multiply (gguf.py:301) - the C's left-associated
  d * sc * (code-32) (canonical_xcheck.py:444-446; ds4_q6k.cuh:133-134); int8 scales read signed so a negative
  scale is a sign flip (gguf.py:285; the probe's -128 scale and the hand test's -1 case); fp16 d via the same
  native-LE view as the pre-existing q4_k_decode/q8_0_decode (gguf.py:256-257, 244).
- **Tail** - reshape(-1)[:n] (gguf.py:301); test_truncation covers n=200 (below one 256-element block) and the
  other types' sub-block tails.

## Brief checks

- **Feature OFF byte-identical:** the only behaviour change is the new decode() branch - `elif type_name ==
  "Q6_K"` (gguf.py:319-320) where Q6_K previously raised ValueError (gguf.py:324). Every other branch is
  untouched (the diff adds lines only); grep shows no other module decodes Q6_K and nothing expects the raise.
  goldens.py's change is docstring-only (:19-22). ref.py's mm() (ref.py:92-101) routes every tensor through
  gguf.decode, so a slice's Q6_K tensors now decode - the feature itself, and the plan's point.
- **Locks / threads / stdout:** none - single-threaded numpy, no locks, no stdout writing; the only I/O is the
  round-trip test's tempfile dir (kept under scratch/ here).
- **Generated files:** serve/qfn_engine.py and every generated file untouched (diff stat: 5 files).
- **Tests really exercise the change:** the hand-made blocks pin the layout independently of any reference - the
  -32 bias, the signed scale, the quad-to-stride-32 landing, and each qh byte's four bit pairs (this reviewer
  re-worked test_kquants_decode.py:225-237 by hand: 0b01_11_10_00 -> codes 0/32/48/16 -> -32/0/16/-16 at d=1,
  sc=1, matching the decoder's offsets); the differential comparisons are bit-for-bit through uint32 views
  (:144-150), never value-equal; the fixture test pins the committed blob's tensor bytes to make_blocks output
  (:306-312). The transcriptions share authorship with the decoder, so the independence rests on the five
  lineages above - which agree - and on this reviewer's ds4 probe, which shares no authorship at all.
- **No test changed answered->refused, no assertion weakened:** the diff adds one test file; no existing test
  touched (diff stat).
- **Out-of-repo paths / secrets:** none in code. /opt/llm appears only in prose (the report's manager-batch
  naming, the test module's "no /opt/llm" docstring) and in goldens.py's pre-existing REAL_GOLDENS (:62, not in
  the diff). No secrets.
- **Commit hygiene:** 3 commits, zero attribution trailers (grep over the range: 0), named-path adds (the report
  committed with add -f past the exclude that hides REPORT-*.md, as the harness names), branch local - pushing
  is the manager's (brief, 12-20), never a FIX-FIRST ground.

## Plan conformance

The plan is prose, not numbered rows; each requirement clause it names, with the commits that satisfy it:

| # | Plan requirement | Status | Where |
|---|------------------|--------|-------|
| 1 | Q4_K dequantizer in numpy, bit-equal to ggml's dequantize_row_q4_K (block layout, scales/mins packing, fp16 d/dmin) | done (pre-branch: gl0-1b 48373fcae) | gguf.py:249-271 + decode wiring :317-318; bit-equality to the C verified first-hand by that job's reviewer 0662fe03b (4096 synthetic blocks vs q4k_dequant_ref.c); the plan's "lacks" premise was stale - REPORT §The premise was half stale names it, and re-checking the base before coding was the right call |
| 2 | Q6_K dequantizer in numpy, bit-equal to dequantize_row_q6_K | done (79114ee6c) | gguf.py:274-301, wired :319-320; five-lineage corroboration + this review's independent ds4-lineage probe (above) |
| 3 | Q8_0 (the plan's other named sibling, "if the file uses them for some tensors") | done (pre-branch) | gguf.py:242-246, wired :315-316; ref_q8_0 differential in the 12/12 run |
| 4 | Tests: round-trip vs hand-made blocks | done (c7909c973) | test_kquants_decode.py:154-237 (6 tests, values worked out from the block layout by hand), re-run 12/12 green here |
| 5 | Byte-for-byte check against a tiny GGUF written by gguf-py or a fixture blob in tests/ | done via the plan's fixture-blob branch (c7909c973) | tests/fixtures/glimmer/tiny-kquants.gguf committed (1440 B, git-tracked, regeneration byte-identical); FixtureBlob pins tensor bytes + decodes (:302-321); GgufRoundTrip write/read byte-identity (:282-299); gguf-py confirmed absent from the venv, so the "or" branch was the only runnable one - REPORT §Plan deviation names it |
| 6 | CPU only, no /opt/llm access (the manager runs the real slice) | done | pure numpy; this review re-ran everything CPU-only with temp files under scratch/; no /opt/llm path in any code hunk |
| 7 | Report which tensor types Meta's file uses from a header-only read of a fixture, else list what the manager must check | done via the plan's "else" branch | REPORT §Which tensor types: a header read is impossible here (the GGUF is under /opt/llm - outside the worktree by the job's rules; no Meta header fixture in-tree), so it lists the tree's D-054 expectation (test_loader.py:25-38, verified present) + three enumerated manager checks |
| 8 | Commits on the local branch (the manager pushes) | done | 79114ee6c, c7909c973, 0338a9c69 on saguaro/q1-gl0-q4k-dequant; branch local; the push is the manager's per the brief (12-20) |

The plan names no PLAN-UPDATE or RCA as binding. The REPORT's three manager checks are the plan's own scoping
("the manager runs the real slice", "else list what the manager must check"), not work the coder left undone -
the same pattern gl0-1b's test_q4k_dequant.py established (skips by design without the slice).

Rules checked: none touched (no plans/ dir; plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md absent;
additive numpy tool + one test module + one fixture, no runtime/engine/spec surface; the plan's own binding
rules - CPU-only, no /opt/llm, local-branch commits, no attribution lines - verified directly).

## Nits / observations (do not turn the verdict)

1. REPORT §Tests and results labels HandMade "(5 tests)"; the class carries 6 (test_kquants_decode.py:157-237:
   q8_0, q4_k, q4_k_with_dmin, q6_k_hand, q6_k_hand_quads, q6_k_qh_bit_offsets). The 12/12 total is correct
   (6+3+1+2). Prose miscount only.
2. goldens.py still lacks a trailing newline (pre-existing, recorded at 0662fe03b; the diff edits :16-22, not
   EOF).
3. The report's open question is accurate and belongs to the manager, not the coder: ref.py:98-99 routes
   q8k_quant only for Q4_K weights; if 3cf03257's CPU repack also repacks Q6_K weights to Q8_K, a Q4_K_M slice's
   Q6_K tensors take a plain f32 matmul in ref.py while llama.cpp takes the Q8_K path - a reference-model numeric
   divergence, not a dequantizer one (the dequantizer is bit-equal). Confirm against the repack source before
   trusting --ref parity on Q4_K_M (listed below).

## Manager batch (plan-scoped; none of it a review item, none run here)

1. Header-only type read of Meta's real GGUF (glimmer_describe --describe or gguf.Reader) - confirm the D-054
   table (Meta Q4_K = matmuls Q4_K + norms F32; Q4_K_M adds Q6_K on attn_v/ffn_down; Q8_0/BF16 variants; UD
   mixes IQ2_XXS..Q6_K_XL) is the real file, not a substitute for it.
2. Real-slice Q6_K bit-equality: a q6k_dequant_ref.c beside gl0-1b's q4k_dequant_ref.c (libggml-base's
   GGML_API dequantize_row_q6_K, llama.cpp 3cf03257) + a test_q6k_dequant.py mirroring test_q4k_dequant.py, over
   the real slice's Q6_K tensors (the slice and the CPU llama.cpp build live outside this worktree).
3. goldens.py run --ref end-to-end on the real Q4_K / Q4_K_M slice - the original blocker of gl0-7-dflash2 and
   gl0-3a (ref/gl0-7-BLOCKED.md).
4. The ref.py:98-99 Q6_K repack-routing question (nit 3) before trusting --ref parity numbers on a Q4_K_M slice.
5. HIP/CUDA: N/A recorded above (no GPU source in the diff; the plan names no GPU work) - nothing owed here.

REVIEW-RESULT.md the only file written and committed (named-path add -f, the house pattern); no
code/plan/config/test/fixture/generated file edited; the probe and its output under the gitignored scratch/
(scratch/rv_q6k_crosscheck.py, scratch/tiny-kquants-regen.gguf); no GPU/engine/nvidia-smi run, no CUDA/HIP test
binary executed; relative paths only; no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no questions
asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A; tools/review_lint.py OK (rc 0).