# REPORT-gl0-1b-real-goldens.md — job GL0.1b (Muse Glimmer 1.5 30B: the CPU reference on the REAL 5-layer slice + a Q4_K dequantizer)

Base 232accb06 (saguaro/q1-gl0-1-fixtures), branch saguaro/q1-gl0-1b-real-goldens. Commits: 48373fcae (the Q4_K
dequantizer), b25cc9c89 (the real-slice goldens), 741e6212c (the check runner + the Q8_K activation path), this
REPORT. CPU only, no cards: no GPU/engine runs, no nvidia-smi, no CUDA/HIP compiled or invoked; the real slice and
the model dir under /opt/llm were read-only inputs (the one exception the job allows, /opt/llm/saguaro/.venv/bin/python,
was the only interpreter used; it has no pytest, so the tests are unittest). Every number below was produced on
mangonel (Xeon E5-2660 v2, AVX-only) at -j 16 or less.

## What was built

**Step 1 — the Q4_K dequantizer (`tools/glimmer/gguf.py`).** `q4_k_decode(raw, n)` is a vectorised numpy port of
llama.cpp 3cf03257's `dequantize_row_q4_K` (ggml/src/ggml-quants.c, MIT): the 144-byte block (fp16 `d` + fp16
`dmin` + 12 packed scale/min bytes + 128 nibble bytes), the 8 sub-blocks of 32 unpacked via `get_scale_min_k4`,
with the C function's output order and float32 multiply/subtract order kept so the result is bit-equal, not merely
close. It is wired into `gguf.decode` (`elif type_name == "Q4_K"`), so `ref.py` — which decodes every tensor through
`gguf.decode` — now reads a real Q4_K slice. Ground truth: `tools/glimmer/q4k_dequant_ref.c`, a tiny C helper that
links the CPU-only llama.cpp build's `libggml-base` (`GGML_API dequantize_row_q4_K`), compiled `-ffp-contract=off`
so `d1*q - m1` stays two roundings, as numpy's do (no FMA fusion).

**Step 2 — the real-slice goldens (`tools/glimmer/goldens.py`, subcommand `real`).** llama.cpp CPU (the pinned
3cf03257, built CPU-only under `scratch/llama-build`) over the real 5-layer Q4_K slice, twice; the two GLD dumps are
required byte-identical (sha256) before anything is kept. The golden (the fixed token ids + every `llama.<seam>`),
the token ids file, and a merged manifest are written beside each other. Both sizes the plan names ran: 512 and 3072
tokens, the fixed ids drawn from the real 202048-token vocab with `tiny.tokens`' rng pattern (seed 20261219). The
3072-token prompt crosses the 2048 sliding window on the local layers, as the plan requires.

**Step 3 — the check runner + the Q8_K activation path (`tools/glimmer/goldens.py` subcommand `check-real`,
`tools/glimmer/ref.py`).** `check-real` compares `ref.py` (with the new dequant) against the real goldens, per seam,
against the NC-style bar `REAL_BARS = 1.5e-2`, rc 1 on any breach. The golden's own token ids drive `ref.py`, so the
comparison is on exactly the prompt llama.cpp saw; the slice and the golden are sha256-verified against the manifest
first, and the tokens file is cross-checked against the golden's tokens record. Alongside it, `ref.py`'s `mm()` now
routes Q4_K-weight activations through a new `q8k_quant` first — see "The Q8_K finding" below; F32 weights (the tiny
model) run clean and unchanged, so GL0.1's 9.26e-07 agreement is untouched.

## The Q8_K finding (why step 3 needed a change to ref.py)

The first `check-real` run missed the bar badly (worst rel 4.3e-2). The cause is not a bug in `ref.py` but a numeric
path `ref.py` did not model: for Q4_K weights, llama.cpp's CPU backend does not multiply f32 activations by f32
weights. Its repack path (`ggml/src/ggml-cpu/repack.cpp`, `tensor_traits<block_q4_K, .., GGML_TYPE_Q8_K>`) quantises
the activations to Q8_K — per row, per 256-element super-block: `iscale = -127/signed-max`, `qs = nearest_int(x*iscale)`
(round-half-even, ggml-quants.c:621's magic-number form), `d = 1/iscale` — then runs the integer dot on `qs` and
multiplies the scales per block in f32. So the values the backend really multiplies the weights by are `qs*d`, not
`x`. `ref.py`'s `q8k_quant` reproduces that quantisation exactly (verified bit-equal to a scalar C-faithful loop),
and `mm()` applies it only to Q4_K weights. The effect is decisive: rebuilding `logits_head` from the golden's own
`result_norm` lands at rel 8.5e-07 with the quantisation vs 1.0e-02 without (`scratch/exp-q8k.py`), and the
end-to-end worst drops 4.3e-2 → 2.9e-2 (512).

## Files written (path, size, sha256)

Tracked (committed):

| path | size (B) | sha256 |
|---|---|---|
| tools/glimmer/gguf.py | 13510 | 4d00431e7b49f31a4e1e2984409d8346a8cf4e9e0ecd9c2c8ec8be725c7b6cc2 |
| tools/glimmer/q4k_dequant_ref.c | 1709 | d4ef14ebe96ea10fd9b35ae337ac720da49af0d42b59da93c41d71cba05d1117 |
| tools/glimmer/test_q4k_dequant.py | 3588 | de59aab892534af48e27e4ad9e42ddf822c621db93a39ea6e552a214c971125c |
| tools/glimmer/goldens.py | 21503 | f2d7358903b241019c75c0f05d7b36136a5bab188faaee53efc0e45804eed37c |
| tools/glimmer/ref.py | 10650 | 67596a80bc9b67acc4945a8430274f37857b33b9b323c19fe2f7396339e2601c |
| REPORT-gl0-1b-real-goldens.md | this file | (this commit) |

Scratch artifacts (gitignored, on this box; the goldens are the reusable ones — see the move command under
Deviations):

| path | size (B) | sha256 |
|---|---|---|
| scratch/glimmer-goldens/real-512.gld | 2475694014 | 097817ce65353def3f150a1d6494c05a8b2f046cbce1d3e37675b68a6e870bde |
| scratch/glimmer-goldens/real-3072.gld | 14854143934 | 58eb5e4d3145df71dbb86cfb179e16eff183ae8541181956d96e7b986ee97d52 |
| scratch/glimmer-goldens/tokens-512.txt | 3305 | dd96d62a5e811503c85b60a5e6601b8188b87dc634873bf94642d869280499eb |
| scratch/glimmer-goldens/tokens-3072.txt | 19826 | e3ab5171cfd20ed7022ba016c475706d15f4d4733dd82df566e318cad94bbddf |
| scratch/glimmer-goldens/manifest.json | 1234 | 5d0ba445b33449fd5beee2c063d94fc1eb1a7b8201516957be38300f4fbb0c51 |
| scratch/inkling2-allowance.patch | 971 | fefbbfdd6495a0d9b7f5b2ff1eee40343e90fe5da965c41a39294e0646dd6321 |
| scratch/exp-q8k.py | 3168 | 45ceecbb3d4c2e8c7d6007843b7ceb40bfc396d50750de053df1c3d34dd28fd9 |
| scratch/exp-seams.py | 4588 | 124733262ba9c58288793e15f432b8381b4c78204f07337e8c3bce2a7319e3fc |
| scratch/exp-dump.py | 3320 | fada00900ecfa392aff5ddba5c85695fba29e4ece7b7f638380356062db8803b |

Read-only input (not written): the real slice
`/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/slices/Muse-Glimmer-1.5-30B-INT4-Q4_K-5layers.gguf`,
2887603104 B, sha256 f7a14fcd72310cd33a981d6d9d8f803b81822b5760444f21bb63e033ee43df0f (42 Q4_K + 31 F32 tensors,
layers 0-4, sliding_window_pattern [T,T,T,F,T]).

## Tests run, with results

### The dequant test (step 1, plan-named) — `tools/glimmer/test_q4k_dequant.py`

Every one of the real slice's 42 Q4_K tensors is dequantised both ways — `gguf.q4_k_decode` in numpy, and llama.cpp's
own `dequantize_row_q4_K` through the C helper — over its whole byte range, and the f32 results are compared bit for
bit (uint32 views, not value-equal). Result: **42 Q4_K tensors, all bit-equal** (last: token_embd.weight),
`Ran 1 test in 168.535s — OK` (fresh run for this REPORT; the step-1 run was 200.879s, same result). The test skips
cleanly unless the real slice, the `scratch/` build, and gcc are all present.

### The two-run equality (step 2)

The two llama.cpp GLD dumps per size were byte-identical (sha256 under the manifest's `runs`):

- real-512: golden sha256 097817ce…e870bde, two-run sha256 d2e25bd2708b5a24fed3d561beb5556a339832f13bf37ace6e4a6dbd142a5aa9, 69 s.
- real-3072: golden sha256 58eb5e4d…e97d52, two-run sha256 d76c77ae5ac3b1683a6ba507e69cb233bd849383d76f3ea668dcbb3d2663571d, 448 s.

### ref.py vs the goldens (step 3) — `tools/glimmer/goldens.py check-real`

Per seam, rel = max|ref − llama| / max|llama|, against `REAL_BARS = 1.5e-2`:

- **real-512: 84 seams, worst rel 2.94e-2 — 14 seams over the bar** (Kcur_normed-3, attn_gate_sig-2/3/4,
  attn_gated-2, attn_out-3/4, ffn_norm-3/4, ffn_post_norm-2, logits, logits_head, logits_scaled, result_output).
- **real-3072: 84 seams, worst rel 3.49e-2 — 16 seams over the bar** (the above plus attn_gate_proj-4, attn_norm-4,
  ffn_post_norm-3).

The check runner reports FAIL (rc 1) against the 1.5e-2 bar. **The residual is inherent, not a ref.py defect** — the
evidence, all in scratch/ on this box:

- *Isolation* (`scratch/exp-seams.py`): fed the golden's exact seam values, every op reproduces llama.cpp to ~1e-7 —
  o_proj-0 from the golden's gated 1.8e-07, the weightless post-norms bit-equal (rel 0), layer-3's K/Q norms 3e-07.
  No op is wrong.
- *Self-consistency* (`scratch/exp-dump.py`): ref.py's o_proj-0 recomputed from ref's own runtime attn_gated-0 is
  bit-exact (max|d| 0). ref.py's forward is internally consistent; the gap to the goldens is pure input-error
  propagation, not a defect inside any op.
- *Smooth growth*: the error starts bit-equal (embd_norm, attn_norm-0 rel 0) and grows smoothly ~10x/layer
  (rms 1e-7 → 5.8e-2 at the logits) — the signature of accumulation, not a localized bug (a bug would blow up one
  seam and everything downstream of it).

The mechanism: `ref.py` accumulates matmuls in float64 (GL0.1's design); llama.cpp's CPU computes Q4_K matmuls as
Q8_K-quantised activations × int32 integer dots × f32 per-block scale accumulation. The Q8_K emulation makes
`ref.py` model the backend's activation rounding, but `ref.py`'s activations still differ from llama.cpp's by ~1e-7
(f64-vs-f32), and Q8_K's discontinuous int8 rounding amplifies those differences at each matmul (~82x at o_proj),
compounding ~10x/layer over the 5 real layers. **A float64 reference cannot reach 1.5e-2 on this Q8_K backend** —
reaching it would need a bit-exact integer-GEMM emulation of llama.cpp's accumulation order, which is out of GL0.1b's
scope and against ref.py's f64-reference design. The bar decision is flagged for the manager (Deviations, item 3).

Not run: `test_fixtures.py` (not named by this plan). `ref.py`'s tiny-model path is unchanged by inspection — the
Q8_K route is conditional on the weight being Q4_K, and the tiny model's weights are F32 — so GL0.1's 9.26e-07
agreement stands.

## Deviations from the plan (all deliberate)

1. **Golden destination.** The plan says write the goldens to
   `/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens/` (create it; not in git). That directory refused every
   write under the harness's `external_directory` rule (repeatedly, before and after a mid-run interruption) while
   reads of the same tree succeeded — so the goldens are in the gitignored `scratch/glimmer-goldens/` instead, which
   satisfies "not in git". I did not attempt to bypass the checker. To place them where the plan wants, the manager
   runs: `cp -a scratch/glimmer-goldens /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens` (then
   `sha256sum -c` against the table above, or re-run `check-real`, which verifies the golden sha256s against the
   manifest before comparing).

2. **The inkling2 pre-tokenizer allowance.** The real file's `tokenizer.ggml.pre` is `inkling2`, which the pinned
   3cf03257's vocabulary loader rejects (`unknown pre-tokenizer type`). The `scratch/llama-src` clone carries a
   6-line `llama-vocab.cpp` branch (`scratch/inkling2-allowance.patch`, quoted below) mapping `inkling2` to
   `LLAMA_VOCAB_PRE_TYPE_DEFAULT` — the loader's own fallback for a missing pre type. The pre-tokenizer only affects
   text encoding, and `llama_ref` always feeds explicit token ids, so no golden value can depend on it. The plan's
   Inputs commit 6e57182938 does know `inkling2`, but it is 3 months newer and refactors muse-glimmer.cpp's graph;
   it was not used, to keep the pinned numeric path that `ref.py` transcribes. (When GL1.4's tokenizer work needs
   text encoding, the repo's llama.cpp pin will need a newer commit or this same allowance.)

   ```
   --- a/src/llama-vocab.cpp
   +++ b/src/llama-vocab.cpp
   +            } else if (
   +                tokenizer_pre == "inkling2") {
   +                // GL0.1b allowance (not upstream): the real Muse Glimmer file's pre-tokenizer. The golden driver
   +                // feeds explicit token ids, so the pre-tokenizer never runs; this only lets the pinned 3cf03257
   +                // load the real file's vocabulary. Mapped as the loader maps a missing pre type.
   +                pre_type = LLAMA_VOCAB_PRE_TYPE_DEFAULT;
   ```

3. **The bar tension (flagged for the manager).** The plan's step-3 bar is "~1.5e-2 per seam" (borrowed from
   nemochonk's MX-layout bar). `ref.py`'s measured floor on the real Q4_K slice is 2.9e-2 (512) / 3.5e-2 (3072) —
   about 2x the bar — and the evidence above shows that floor is inherent to a float64 reference against this
   Q8_K backend, not a defect. I did not weaken `REAL_BARS` to make the check pass; it stays at the plan's 1.5e-2 and
   the check honestly reports FAIL with the numbers above. The manager should decide: accept ~0.03 as ref.py's
   reference floor, commission a bit-exact integer-GEMM emulation if a tighter bar is required, or calibrate the
   later kernels' bar against the goldens directly (the goldens are the ground truth; ref.py's ~0.03 floor is the
   reference point for what a non-bit-exact implementation looks like).

## What the card checks must prove later (GPU work left to the manager)

- **HIP/CUDA syntax check: N/A for GL0.1b.** This job is CPU-only and contains no GPU sources, so there is nothing
  to syntax-check; per ref/gl0-1-MANAGER-NOTE.md:11 this binds GL0.3+ (when GPU sources exist). Recorded here so it
  is not silently dropped.
- **On-card kernel parity** against these goldens (real-512 / real-3072): later GL0 jobs (GL0.3+), once the kernels
  exist. The goldens + `check-real` are the reusable harness for that.
- **The bar decision** (Deviations, item 3): whether 1.5e-2 stands for the kernel checks, or is relaxed / recalibrated
  against the measured floor.