# nc-n0-7 - Mistral 5 Nano (NemoChonk) N0 job N0.7 (Ken 12-18: start N0 now)

Base: int-p3d (saguaro/q1-int-p3d). Read ref/PLAN-nemochonk.md section 7 row N0.7 (the job, its "Build from", unit, hours),
sections 3-6 for the model facts, ref/DECISIONS-ken-nemochonk.md for Ken's answers so far.

Rules that bind this job:
- LICENCE (DECISIONS.md D-043): build ONLY from MIT sources - llama.cpp (3ea58b12 + PRs #35025/#35052), jesdga95/basalt,
  Niko1221/Strata #10138, PolyStrata #872 - plus the model's own params.json/safetensors and our own DS4/QFN code. NEVER
  read, clone, copy or port Project Maya's src/nemochonk, tests/nemochonk, tools/nemochonk or src/qwen4moe, in any form.
- No Saguaro-made quants (Ken 12-18): support the published GGUFs (ggml-org MXFP4+BF16, IQ2_M; community Q8-dense
  quants) as offered; no requantizing.
- N0 = libraries with CPU parity tests and the fake backend; no runtime dependency, no GPU, no card time in this job.
  CUDA/HIP sources must compile (nvcc sm_75 for CUDA; HIP -fsyntax-only for gfx1201 where you can).
- Put the code under the family's library location the plan names (models/nemochonk or its kernels dir); one CMake
  target; tests in ctest. No SAGUARO_* env knobs (CFG-2). Minimal comments.
REPORT-nc-n0-7.md: what was built, tests run with results, what the card checks later must prove.
Commit named paths only, plain message, no attribution lines, no push.

MANAGER NOTE (12-18, from the published GGUF headers): ggml-org's "MXFP4" file is MXFP4 experts + Q8_0 dense (some F16,
F32 norms) - NOT BF16 dense as the plan assumed. unsloth publishes UD-Q4_K_XL (53.4 GB: MXFP4 experts + Q8_0 dense, the
same shape) and UD-Q8_K_XL (58.0 GB: MXFP4 experts + BF16 dense = the release's exact bytes). Q8_0 dense is therefore the
primary real-weight path; BF16 dense comes from unsloth UD-Q8_K_XL.

NC BAR (12-18, from nc-n0-1's real-weight goldens): compare against llama.cpp 3ea58b12's seams on llama's own expert /
indexer picks (ref.Model.forward(force=...)); pass = rel <= ~1.5e-2 per seam; pick seams use the near-tie rule
(goldens.pick_flips; unexplained flips must be 0), not exact set equality. llama.cpp's own ub1-vs-ub512 floor is
logits 0.064 / h_nextn 0.024. Activations round to Q8_0 the ggml-cpu SIMD way (gguf.q8_0_act: id=127/amax, ties to even).
Goldens (not in git): /opt/llm/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4/goldens/nano-b0-6-t{512,3072}-v2*.ncg.

MANAGER AMENDMENT (12-19, from the published repos - resolves review F1): there is NO published IQ2_M file. ggml-org's
NemoChonk-Nano GGUF repo now holds MXFP4 (53.38 GB), **Q2_K (44.22 GB)**, mmproj Q8_0 and an MTP MXFP4 - the "IQ2_M
37.04 GB" in the plan is gone. Q2_K's header (ref-q2k-header.txt, a 32 MiB range read): experts 28 tensors MXFP4 + 28
tensors Q2_K (mixed per layer), attention/mixer Q8_0 (272) + BF16 (48) + F32 norms, other Q8_0 / BF16 / F32. unsloth
publishes UD-IQ2_XXS (26.76 GB), UD-Q2_K_XL (38.33 GB), UD-IQ3_XXS (41.4 GB). So F1's "IQ2_M variant" becomes: the
**Q2_K expert variant** (ggml-org's small file) - implement it in this job (the Q2_K block layout is ggml's standard one;
reuse our QFN Q2_K dequant/dot where it exists). IQ2_XXS / IQ3_XXS (unsloth) are a follow-up job, not this one.
