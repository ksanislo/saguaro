# gl0-1-fixtures - manager's actions on REVIEW-RESULT F1/F2 (12-19)

F1 (real-weight slice): Meta's files fetched whole (NVMe had 243 GB free; these are the Q5-decided default files):
/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/ = Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf, dflash-...gguf, mmproj-...gguf,
LICENSE, USAGE_POLICY.md at rev 916bf4e6737f, sha256 VERIFIED against the repo's LFS ids (dl.log).
Slice: `tools/glimmer/goldens.py slice --blocks 5` -> slices/Muse-Glimmer-1.5-30B-INT4-Q4_K-5layers.gguf (2.89 GB):
73 tensors, every tensor's bytes sha256-equal to the original; layers 0-4; block_count 5; sliding_window_pattern
[T,T,T,F,T] (one global layer). N2: the real header's only array of length 52 is sliding_window_pattern (per-layer,
correctly subset). The drafter (5 blocks) is used whole; note its dflash.target_layers (length 5 = its block_count) is
NOT per-layer - slice_model must never subset it if a drafter is ever truncated.
F2 (CUDA sm_75 / gfx1201 HIP): N/A for GL0.1 (no GPU sources); they bind GL0.3+.
Still owed (card / CPU checks, the manager's): the llama.cpp CPU reference logits on the real slice; G2 needs a Q4_K
dequantizer in gguf.py first.
