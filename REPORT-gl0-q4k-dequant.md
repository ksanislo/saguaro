# REPORT-gl0-q4k-dequant

Base `saguaro/q1-int-gl0a`; branch `saguaro/q1-gl0-q4k-dequant`; two commits, the manager pushes.
Plan: `PLAN-gl0-q4k-dequant.md` (the Q4_K dequantizer `tools/glimmer/gguf.py` lacks, so `goldens.py run --ref`
works on a real Q4_K slice). CPU only, no `/opt/llm` access, no real slice.

## The premise was half stale

`ref/gl0-7-BLOCKED.md` says `gguf.py` has no Q4_K. By the time this job started it had two of the plan's three:
`q4_k_decode` (gl0-1b, commit `48373fcae`) and `q8_0_decode` were already in and wired into `decode()`. The one
named K-quant sibling missing was **Q6_K** - exactly the type a Q4_K_M-style slice keeps the sensitive tensors
(`attn_v.weight`, `ffn_down.weight`) at. So the work was: add `q6_k_decode`, then prove all three bit-equal.

## What changed

1. `79114ee6c` - `tools/glimmer/gguf.py`: `q6_k_decode`, a vectorised, bit-equal port of llama.cpp 3cf03257's
   `dequantize_row_q6_K` (`ggml/src/ggml-quants.c`, MIT), wired into `decode()`; `gguf.py` and `goldens.py`
   docstrings updated. The 210-byte block: `ql[128]` low nibbles + `qh[64]` top 2 bits + 16 **signed** int8
   scales + fp16 `d`; the code assembled from the four quads of a 64-byte `ql` run at strides of 32 (landing as
   consecutive 16-element groups, group `p//16` on scale `p//16`); `y = (d*sc) * (code-32)` with the `-32` an
   integer bias and the two float32 multiplies left-associated, as the C does. The algorithm matches
   `tools/canonical_xcheck.py`'s `to_s8_q6_K`/`from_s8_q6_K` - the in-tree ggml-faithful transcription that was
   cross-checked against gguf-py there - so agreement between the two forms is not self-consistency.
2. `c7909c973` - `tools/glimmer/test_kquants_decode.py` + the committed fixture blob
   `tests/fixtures/glimmer/tiny-kquants.gguf` (1440 B).

## Plan deviation: gguf-py is not in the venv

The plan offered "a tiny GGUF written by gguf-py (pip package in the venv) **or** a fixture blob in tests/".
The venv (`/opt/llm/saguaro/.venv/bin/python`, 3.13.5, numpy 2.5.3) has no `gguf` module and no pytest, and
there is no network - so the plan's second option is what shipped: a deterministic fixture blob written through
the repo's own `gguf.Writer` (`FIXTURE_SEED = 20241220`, 3/3/4 blocks of Q4_K/Q6_K/Q8_0) plus a GGUF
write/read/decode round-trip test. `tools/canonical_xcheck.py` is likewise not importable here (it imports
`load.py`, which is not in the tree), so it served as an algorithm reference only.

## Tests and results

`/opt/llm/saguaro/.venv/bin/python tools/glimmer/test_kquants_decode.py` - **12/12 OK**. Every comparison is bit
for bit (uint32 views, so a -0.0/0.0 sign or a 1-ulp difference fails), never value-equal:

- **HandMade** (5 tests): values worked out from the block layout by hand, independent of any reference - Q8_0
  with d=1 and d=0 plus the int8 extremes; Q4_K with and without dmin (the 6-bit scale/min unpack); Q6_K
  all-zero and all-0xFF codes, the quad-to-stride-32 landing, and each `qh` byte's four bit pairs feeding the
  four quads.
- **Differential** (3 tests): 40 random-block and 20 structured-block trials per type, bit-equal against scalar
  loop-for-loop transcriptions of `dequantize_row_q4_K` / `q6_K` / `q8_0` (the C expressions, one loop each,
  each docstring naming its source); plus tail truncation below one whole block.
- **GgufRoundTrip** (1 test): write through `gguf.Writer`, read back byte-identical, decode matches the
  transcription.
- **FixtureBlob** (2 tests): the committed blob's tensor bytes equal `make_blocks(FIXTURE_SEED, ...)` exactly,
  and it decodes to the transcription.

One test-side bug was found and fixed on the way: the qh bit-offset constant had bit pairs 2-3 and 4-5 swapped
(`0b01_10_11_00` vs `0b01_11_10_00`) - the decoder was right, the hand expectation wrong.

## Which tensor types Meta's file uses

A header-only read was **not possible here**: Meta's GGUF lives under `/opt/llm` (unreachable, and the plan
forbids touching it) and the tree holds no Meta header fixture. What the repo's own tools record
(`tools/glimmer/test_loader.py:29-38`, the D-054 published-type table) is the expectation to confirm:

- **Meta Q4_K**: all matmul weights Q4_K, norms F32.
- **ggml-org Q4_K_M**: Q4_K trunk **plus Q6_K** on `attn_v.weight` and `ffn_down.weight` (the sensitive tensors).
- **Q8_0** and **BF16** variants published for the family.
- **unsloth UD mixes** span IQ2_XXS .. Q6_K_XL (the loader maps them or refuses one line each, D-054).

All three types the plan names are therefore covered by decoders in-tree: Q4_K (gl0-1b), Q8_0 (pre-existing),
Q6_K (this job).

## What the manager must check (the plan's fallback, enumerated)

1. **Header-only type read of the real file**: run `glimmer_describe --describe` (or `tools/glimmer/gguf.py`'s
   `Reader`) on Meta's actual GGUF and list each tensor's `type_name` - confirming the table above is the real
   file, not a substitute for it.
2. **Real-slice bit-equality for Q6_K**: extend gl0-1b's pattern - a `q6k_dequant_ref.c` linking the CPU-only
   llama.cpp build's `libggml-base` (`GGML_API dequantize_row_q6_K`, llama.cpp 3cf03257) beside
   `tools/glimmer/q4k_dequant_ref.c`, and a `test_q6k_dequant.py` mirroring `test_q4k_dequant.py` (which skips
   by design without the slice) - run over the real slice's Q6_K tensors. This worktree has no llama.cpp build
   and no network, so it cannot be done here; it is the same batch gl0-1b left for Q4_K.
3. **Real-slice end-to-end**: `goldens.py run --ref` on the real Q4_K / Q4_K_M slice - the original blocker of
   gl0-7-dflash2 and gl0-3a (`ref/gl0-7-BLOCKED.md`).

## Open question (flagged, out of scope)

`tools/glimmer/ref.py:98`'s `mm()` routes activations through `q8k_quant` only when the tensor type is Q4_K
(llama.cpp's CPU repack quantises activations to Q8_K for Q4_K weights). If 3cf03257's repack path also
repacks Q6_K weights to Q8_K, a Q4_K_M slice's Q6_K tensors take a plain f32 matmul in `ref.py` while llama.cpp
takes the Q8_K path - a small numeric-path divergence in the *reference model*, not in the dequantizer (which is
bit-equal). The manager should confirm against 3cf03257's repack source before trusting `--ref` parity numbers
on a Q4_K_M slice; changing `ref.py`'s routing is a separate decision.

## Rules kept

CPU only (no GPU binary run; the HIP syntax check is not applicable - no HIP/CUDA source touched, pure numpy).
No `/opt/llm` access beyond reading the venv python. Relative paths only; no `cd`; no `git add -A`, `git stash`,
`pkill -f`/`pgrep -f`; prototypes under the gitignored `scratch/` only (`scratch/proto_q6k.py`, untracked); no
sub-agents; no questions asked; no attribution lines; commits on the local branch only.