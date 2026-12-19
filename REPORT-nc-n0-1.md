# REPORT nc-n0-1 - NemoChonk N0.1 reference + fixtures (written by the manager from the Opus agent's hand-back, 12-18)

Commit 396c16040b (base int-p3d 16db01c3af). Sources: llama.cpp 3ea58b12 (MIT) built CPU-only in scratch/, params.json,
our gguf_reader. No Maya NemoChonk/qwen4moe paths read. No GPU, nothing under /opt/llm.

Built: tools/nemochonk/{geometry,names,gguf,tiny,ref,goldens,ncg}.py + llama_ref.cpp + test_fixtures.py (16 tests);
models/nemochonk/ref/fixture.hpp (header-only C++ API, no ggml) + models/nemochonk/CMakeLists.txt (target
nemochonk_ref; ctest nemochonk_fixtures FIXTURES_SETUP + nemochonk_ref_test, label nemochonk); tests/fixtures/nemochonk/
(manifest.json + tiny-f32/tiny-mx llama goldens); root CMakeLists add_subdirectory + .gitignore.
Tiny model: dim 128, vocab 256, 8 blocks (GDP+dense, GDP, DSA+MoE, GDP+MoE, GDP, DSA+MoE, GDP+dense, MTP DSA+MoE),
seed 20261218, 40-token prompt chosen for the widest top-k margin (4.6e-3); layouts mx (ggml-org: MXFP4 experts, BF16
dense) and f32; name maps blk and orig (same bytes).

Results ref.py vs llama.cpp 3ea58b12 (rel = max|d|/max|llama|): f32 worst 6.6e-7 (bar 1e-5), all top-k/MoE sets equal;
mx worst 6.3e-3 (bar 1e-2) = llama.cpp's own batch-shape floor (ubatch 1 vs one ubatch 4.1e-3). llama.cpp bitwise
repeatable. nano() from params.json reproduces the plan's numbers (trunk 95.19 B, experts 90.19 B, MTP 3.30 B; 40 blocks
+ MTP; 32 GDP / 8 DSA / 28 MoE / 4 dense). Release-name map vs gguf-py: 981/1075 checked, 0 mismatches (94 = fused
conv1d/experts + mtp_* table, mirrored but uncheckable).

API (for N0.2-N0.10): link nemochonk_ref, #include "nemochonk/ref/fixture.hpp", FIXTURES_REQUIRED nemochonk_fixtures;
Golden g(fixture("tiny-f32.ncg")), Model m(fixture("tiny-mx.blk.gguf")), g.at("llama.logits") / "ref.<seam>-<il>",
m.f32()/raw()/type()/u()/f(), diff().rel(), round_bf16/round_q8_0/decode helpers. Records: llama.* seams (logits,
logits_ub1 = decode golden, logits_ub7, h_nextn, attn_norm, l_out, indexer_score/top_k, kqv_out, ffn_moe_topk/weights,
new_state, mtp.*) and ref.* per-block GDP/DSA/MoE intermediates incl. idx_margin. Python: tools/ on sys.path, from
nemochonk import ref, tiny, names, geometry, gguf, ncg; ref.Model(path) sub-ops take explicit state.
Bars: f32 layout for exact paths; mx layout ~4e-3 floor for quantised; index sets exact on tiny, near-ties on real
weights judged by idx_margin.

Tests: test_fixtures 16 OK (system python + venv); full tools 3204: 4F + 2E, within the base's known set; cmake + ninja
210/210, 0 warnings; ctest 101/101 (CUDA_VISIBLE_DEVICES=); check_env_ban OK.

Not run: real-weight slice goldens - no NemoChonk GGUF on the box. Commands (CPU, <= 16 threads): goldens.py build;
put the ggml-org MXFP4+BF16 GGUF (59.90 GB) on NVMe; goldens.py slice --blocks 7 --mtp (~11 GB); goldens.py run
--tokens 512 --ref and --tokens 3072 --ref (RAM 15-20 GB, minutes / 10-20 min). Open: community release-named GGUF
header (arch prefix, folded vs raw stream logits, fused conv1d/experts) unverified - read one header (~25 MB range read)
before N0.2 relies on the orig map; ref.py decodes F32/F16/BF16/MXFP4/Q8_0 only (no IQ2_M/IQ3_S); tiny GGUFs generated
at test time; models/nemochonk/ref/ needs git add -f in the shared clone (info/exclude has ref/).

## Real-weight goldens (12-18, F1)

Slice: ggml-org NemoChonk-Nano-95B-A7B-Preview-MXFP4 (MXFP4 experts, Q8_0 dense, F16 hc mixes, F32 norms), blocks 0-6
(0-1 GDP+dense, 2 GDP, 3 DSA+MoE, 4-5 GDP+MoE, 6 GDP), `goldens.py slice --blocks 7`; prompt = seed 1, 512 / 3072 ids.
llama.cpp 3ea58b12 CPU-only (AVX + F16C, no AVX2/FMA on this box), ref.py vs llama.cpp, rel = max|d| / max|llama|.

Causes found (all in ref.py's op order, none in the model math):
1. Q8_0 activation quantizer. ref.py used quantize_row_q8_0_ref (roundf, id = 1/d); ggml-cpu's real path
   (arch/x86/quants.c quantize_row_q8_0, the NEON one too) uses id = 127/amax and round-to-nearest-even. Real
   activations hit exact .5 ties often (0.08 % of attn_norm-0's elements), so qkv-0 from llama's own attn_norm was
   3.5e-4 off; with the SIMD rule 1.2e-7. New gguf.q8_0_act (and fixture.hpp round_q8_0 for the C++ side);
   gguf.q8_0_encode stays the _ref quantizer (it writes weights, tiny GGUF sha256s unchanged).
2. The inf/NaN in q8_0_encode: blocks whose amax is so small that 1/d overflows (relu^2 / tiny-head outputs, ~1e-38).
   Not a masked score and not a real overflow: the fp16 scale is 0, the block decodes to 0 in both. q8_0_act
   zeroes such blocks explicitly, no warning.
3. Last-bit order of the stream ops and norms. With ties this common, a 1-ulp change before a Q8_0 matmul flips
   ties and shows up as ~1e-3 downstream. Now ggml-cpu's order: stream read = vec_dot_f32 (f32 sum over 3 streams),
   mix = vec_dot_f16_f32 (this ggml's F16 vec_dot_type is F32: no fp16 rounding of the activations - round_act F16
   was wrong too), write = f32 add of f32 products, rms_norm = double sum of f32 squares + f32 mean/scale +
   (x*scale)*w, layer_norm = SSE 4-lane variance groups, relu^2-clamp in f32, router weights = double row sum + f32
   div. Result: attn_norm-N and result_norm bit-identical to llama.cpp given llama.cpp's l_out-(N-1); GDP core-0
   6.5e-7; l_out-0 2.4e-5 on a 32-token prefix.
4. Router: no math error. ref.py's router (score-space bias, top-10, normalised sigmoid, x routed scale) run on
   llama.cpp's dumped probs gives llama.cpp's experts on every token and its weights bit-exactly
   (ffn_moe_router-N = 0). All set differences are near-ties: the 10th/11th selection scores closer than the two
   runs' own score disagreement on that token (goldens.pick_flips; unexplained flips = 0 in every MoE block).
   Tie handling: the ref now follows llama.cpp's picks (ref.Model.forward(force=...), the same for the DSA indexer
   above 2048 keys), keeps its own as moe_ids_own-N / idx_topk_own-N, and records moe_sel / moe_margin; the pick seam
   reads 0 when every flip is a near-tie, <seam>.flips counts them. So weights / l_out past block 3 compare on the
   same experts instead of carrying a flipped expert forward.

What is left is llama.cpp's own floor: the same 512 prompt one token a ubatch (decode path) vs one 512 ubatch gives
logits 0.064 (rms 0.015), h_nextn 0.024, and on the last token l_out-1..3 9.5e-4, l_out-4..6 4.9e-3..7.1e-3,
attn_norm-6 0.012, new_state-5 0.032 (ubatch 64 is bit-identical to 512). The sensitivity is the model's: GDP heads
with mean square ~1e-12..1e-9 against rms eps 1e-5 amplify any tie flip through the gated norm.

512 tokens, before -> after (the bar the synthetic mx fixtures use is 1e-2; llama ub1-vs-ub512 floor in brackets):

| seam | before | after | | seam | before | after |
|---|---|---|---|---|---|---|
| attn_norm-0 | 1.3e-7 | 0 | | l_out-0 | 5.4e-3 | 2.4e-3 [5e-6, 1 tok] |
| attn_norm-1..3 | 2.8e-3..7.8e-3 | 1.3e-3..4.0e-3 | | l_out-1..3 | 4.4e-3 | 2.0e-3 [9.5e-4] |
| attn_norm-4..6 | 0.031..0.042 | 5.8e-3..9.0e-3 [0.012] | | l_out-4..6 | 0.032..0.058 | 5.1e-3..5.9e-3 [7.1e-3] |
| ffn_moe_topk-3/4/5 | inf | 0 (near-tie flips 31/27/41 of 512) | | ffn_moe_weights-3/4/5 | 0.47/0.74/0.90 | 3.7e-3/3.3e-3/6.3e-3 |
| ffn_moe_probs-3/4/5 | - | 4.2e-3/3.7e-3/0.010 | | ffn_moe_router-3/4/5 | - | 0 / 0 / 0 |
| kqv_out-3 | 7.2e-3 | 5.5e-3 | | new_state-0..6 | 2e-4..0.012 | 6.1e-7..5.4e-3 [0.032] |
| h_nextn | 0.044 | 5.3e-3 [0.024] | | logits | 0.070 | 0.012 [0.064] |

Synthetic fixtures (regenerated, tests/fixtures/nemochonk): f32 worst 6.6e-7 (unchanged); mx 6.3e-3 -> most seams
~1e-7, l_out-6 1.2e-3, logits 1.9e-3; worst = logits_ub1 4.1e-3 (llama.cpp's own batch-shape floor). The llama.ncg
files gain the ffn_moe_probs-N records (everything else byte-identical); a fresh make reproduces them byte-identically.

Other changes: ncg.read maps the file instead of reading it (the 3072-token golden is ~10 GB and was read twice),
ncg.write streams; GDP step vectorised over heads (same numbers, manifest byte-identical); run() also compares
the MTP head.

3072 tokens, after (the first DSA indexer is live here: 3072 keys > top-k 2048; the 12-18 "before" 3072 run was
terminated mid-ref, no numbers): attn_norm-0 0, -1..6 1.3e-3..9.3e-3; l_out-0..3 9.2e-4..1.0e-3, l_out-4..6
3.3e-3..5.3e-3; new_state 2.4e-6..4.3e-3; kqv_out-3 9.7e-3; indexer_score-3 8.6e-3; indexer_top_k-3 0 (942 near-tie
flips over the 1024 tokens that pick, none unexplained); ffn_moe_topk-3/4/5 0 (133/155/277 near-tie flips of 3072);
ffn_moe_router-3/4/5 0; ffn_moe_probs 4.8e-3/5.1e-3/0.011; ffn_moe_weights 3.9e-3/5.5e-3/7.5e-3; h_nextn 7.3e-3;
logits 0.012. Every seam is within the synthetic mx bar (1e-2) except logits (0.012) and ffn_moe_probs-5 (0.011),
both well under llama.cpp's own ub1-vs-ub512 floor (logits 0.064). Bar for N0 jobs on these slices: compare against
llama.cpp's seams on llama.cpp's picks (the ref.* records are already forced onto them), rel <= ~1.5e-2, with the
llama floor files below as the yardstick; pick seams by the near-tie rule, never by exact set equality.

Goldens: NOT committed (sizes 1.6-14 GB; the plan commits only the tiny fixtures). On mangonel NVMe,
/opt/llm/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4/goldens/ (sha256):
- nano-b0-6.gguf (the 7-block slice, no MTP) 61946a38e42547802a570936418c7c1ea29331b1fb2196e4027383b50de8eece
- nano-b0-6-t512-v2.llama.ncg 6dc58035f12ce6a5b4bdd1b89e10223820c06d6f43e783eca3860a216244a36c
- nano-b0-6-t512-v2.ncg (llama.* seams + ref.* intermediates) f8eb41f6df4878dad00b8036264712d88a3b3a58179dec57f1acc81c160ed91f
- nano-b0-6-t3072-v2.llama.ncg 7091794937bf672652d93a6256a1f90cb895457d1bb66b92533f649b257246ea
- nano-b0-6-t3072-v2.ncg bd8aafc86f5a0cbffb30c636dc71261948aecd813195714a7d8445739f3a707c
- floor-t512-ub1.llama.ncg 1cfcb2621d45cbf1be8607e40d60d485368a5dea6d286a68269e9d523261d837
- floor-t512-ub1-dump.llama.ncg fb6953f92758caf9bf2e8cc0f5b5c41118bda0790087c6a27a3902134c0f5fa6
- floor-t512-ub64.llama.ncg 210e7c80764c6580288c33ef7d3886b2def8051eadbec8c8f48a5bdf9d3ff58b
  (floor-*: llama.cpp alone, the 512 prompt at ubatch 1 / ubatch 1 with dumps (last token) / ubatch 64 (= ubatch 512
  bit for bit).) Logs run-v2-512.log, run-v2-3072.log. Re-make: goldens.py run --model .../nano-b0-6.gguf --out
  .../<name>.ncg --tokens 512|3072 --ref (CPU, 16 threads; 512 ~45 min, 3072 ~3 h 10 min, ~20 GB RAM).

Tests (CPU only, CUDA_VISIBLE_DEVICES=): test_fixtures.py 17/17 OK (system python + /opt/llm/saguaro/.venv; +1 test:
q8_0 ties to even, tiny-amax block zeroed); ninja rebuild clean, 0 warnings; ctest 101/101 (incl. nemochonk_fixtures
+ nemochonk_ref_test, the latter + a C++ ties-to-even check); goldens.py make reproduces the committed tiny fixtures
byte-identically.
