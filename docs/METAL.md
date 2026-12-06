# Saguaro on Apple Silicon (Metal)

Back to the [README](../README.md).

GLM-5.3-Flash on a Mac with Apple Silicon, on its GPU through Metal, with the same dashboard and the same
OpenAI- and Anthropic-compatible API as on Linux and Windows (streamed answers, tool calls, thinking levels). It reads
pictures (`vision-glm`, the image encoder, runs on the GPU too), and it drafts
with the model's MTP block or the DFlash2 drafter (`--draft dflash2`) when that is faster on the Mac. One conversation at a time;
its context menu stops at 131072, the length this engine is measured to (the CUDA / HIP one goes to 1M). The setup
offers no model beyond the ones below: DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash and Hy4-Flash are NVIDIA / AMD only
for now, and picking one stops the setup with that reason.

Qwen3.8-Flash-Next runs on the Mac too, on `saguaro-qfn`'s Metal engine (`engines/qfn/metal`): the setup offers its
two streaming quants (`gsq-iq3_s`, `ud-q4_k_xl` - the other three of them are NVIDIA / AMD only), with no picture tower
and no draft layer there yet; its Mac figures are on [SPEEDS.md](SPEEDS.md). **Context:** the menu goes from 16384 up to
262144, the trained context.
The NVIDIA / AMD configs reach 1M past it with elastic YaRN (plain RoPE while a conversation stays under 262K, the
YaRN table above it), but the Metal decode window rotates with its own plain RoPE table and the per-conversation
YaRN switch is NVIDIA / AMD only, so the Mac menu stops at the trained context until the Metal engine has them. The
window's K/V is backed lazily as a conversation grows, so a longer context costs only what a conversation reads.

<a id="qwen4"></a>Qwen4-35B-A3B runs on the Mac on QFN's Metal engine (`engines/qfn/metal`), the same `saguaro-qfn`
(in `build-metal/qfn`) that runs Qwen3.8-Flash-Next: it reads the model's sizes from the GGUF at load. It runs over
QFN's pack of the first shard. The engine holds shard 1 and its
window's whole-context K/V from the start (about 20.6 GiB of the working set at 128K, 22.2 at 256K with UD-IQ3_XXS).
When every expert fits in Metal's share of the memory they stay resident (`SAGUARO_METAL_STREAM=0`); otherwise - or
when shard 1 is bigger than one Metal buffer, UD-Q4_K_XL on 32 GB - the experts are streamed from the SSD into an arena
of what Metal's share leaves (`SAGUARO_METAL_STREAM=1`, `SAGUARO_METAL_ARENA_GB`), which learns the Mac's routing into
the model's expert profile. The arena needs at least 4 GiB: where the quant and context leave less, the setup turns
the pictures off if that frees enough, else it stops and names a smaller context or quant.
`./saguaro.sh --setup --backend metal --model qwen4-35b-a3b` picks the quant and context: on a 32 GB Mac UD-IQ3_XXS at
256K with pictures, every expert resident; UD-Q4_K_XL streams, pictures on or off.

**Pictures (Qwen4):** with the mmproj (`mmproj-F16.gguf`, 0.9 GB, downloaded by the setup unless `--no-vision`) the setup
builds QFN's picture reader, `vision-qfn` (`engines/qfn/tools/vision` with ggml's Metal backend, in `build-vision-qfn`),
and runs it resident on the GPU beside the engine (about 1.2 GB, up to 1024 picture tokens); the engine gets `--vision`.

**Drafting (Qwen4):** with every expert on the GPU, or with the experts streamed, the setup adds `--mtp <shard 1>`: one
draft a step from the MTP block inside the model file (`blk.40`). On an M2 Max 32 GB, UD-IQ3_XXS: 54.5-62.4 tokens/s on
prose, code and thinking against 54.6 undrafted; streamed with a 4 GB arena, 31.7 against 16.9. `--drafting off` at
setup leaves it out.

**Answers at once (Qwen4):** the setup asks how many conversations decode together, 1 to 3 (default 2, or the value
a config from before has; `--parallel N` answers it), and writes it as the config's `"parallel"` (the engine's `--batch N`). Each conversation beyond the first
gets a batch slot with its own K/V and state (0.4 GB at the start, growing with the conversation); MTP drafts only
while one conversation runs. M2 Max 32 GB, UD-IQ3_XXS, two unrelated conversations at once: 64.5 tokens/s together
with every expert resident (56 for one alone, drafted), 46.7 streamed (about 35 alone); each answer is the same as
it is alone.

A config from before 1.3.0 that runs the earlier Mac engine (`saguaro-qwen4-metal`) is set up again on
`saguaro-qfn` at its next start, its context, port and model files kept. A 1.3.0 or 1.3.1 config that names
`build-metal/qfn-qwen4/saguaro-qfn-qwen4` (QFN's engine compiled for Qwen4's sizes alone) is pointed at `build-metal/qfn/saguaro-qfn` (on NVIDIA and AMD likewise:
`build/qfn-qwen4` and `build-hip/qfn-qwen4` become `build/qfn` and `build-hip/qfn`).

<a id="inkling"></a>Inkling 2 Mini runs on the Mac on its own engine, `saguaro-ik2-metal` (`src/ik2/metal`): Metal kernels
of its own (compiled when the engine starts) over unsloth's UD-Q4_K_XL GGUF, mapped whole into Metal's share of the
memory with every expert resident, beside the F16 cache of the eight visits without a window (1 GB per 32K of
context). `./saguaro.sh --setup --backend metal --model inkling-2-mini` builds it, checks the file and writes
`saguaro-inkling-2-mini-metal.json`; it needs a Mac with 32 GB or more (the menu: 32K, 64K recommended, 128K). Text only,
one conversation at a time; Strata's packs are not offered on the Mac. Its logits match the engine's own
CPU reference ops (top-1 the same on 32 teacher-forced tokens, KL 6e-6 one token at a time). Prompts are read in chunks
of 512 (`--chunk` up to 1024: about 8% faster, 0.5 GB more). On an M2 Max 32 GB at 64K, `--bench`: about 33 tokens/s
writing, 469 tokens/s reading a 2K prompt and 442 at 8K; the first start maps the 17.6 GB file (about 9 s).

**Drafting (Inkling 2 Mini):** the setup downloads unsloth's DSpark drafter (`dspark-Inkling-2-Mini-Q8_0.gguf`, 0.4 GB,
sha256 checked) and writes `--drafting on --draft <it>`: the drafter and the prompt lookup propose, and one window of up
to 8 tokens checks them through the one-token kernels' own bodies, so greedy answers are token for token the same as
without drafting, and sampled ones keep the model's distribution (each position drawn by Gumbel-max, as on CUDA). A
controller times each source and width and drafts only where that pays (where neither does, it decodes plainly and
looks again now and then, the drafter's context caught up in one batch). On an M2 Max 32 GB at 64K, greedy, 384
tokens: thinking +8-17%, an edit of a pasted file +18%, a summary of an 8K-token read +14-23%, code about even,
plain prose and chat -0.3 to -1%; `--bench` decode 33.0 -> 35.2-35.9 tokens/s, prompt reading unchanged. A resent
prompt that ends a few tokens inside what the engine holds (a thinking budget closed after a window ran on) goes
back to it instead of reading the conversation again. It takes 0.75 GB at 64K (1.0 GB at 128K) and about
9 s more at start. `--drafting off` turns it off; without the drafter file it drafts with the prompt lookup alone.

**Status:** Mac support is a community contribution. Every change is built and unit-tested on GitHub's
Apple Silicon runners (the `macos` workflow: the engine, its sampler and the small synthetic-model tests), and
Qwen3.8-Flash-Next runs on an Apple M2 Max with 32 GB (GSQ-RCO IQ3_S: [Speeds](SPEEDS.md)); GLM-5.3-Flash on Metal
runs with the real model too (Maya-S on the M2 Max 32 GB: answers, code and a tool call; about 2.6 tokens/s writing with
the experts streaming from the SSD). If you try it on a Mac, please tell us how it went in a
[GitHub issue](https://github.com/ksanislo/saguaro/issues): the chip and its unified memory, the model, the speed
`./saguaro.sh --bench` prints, and anything that went wrong (`./saguaro.sh --report` collects the details).

```sh
./saguaro.sh --backend metal --check            # this Mac: chip, unified memory, Xcode's compiler, CMake
./saguaro.sh --backend metal --setup            # build maya-metal, download the model, write the config
./saguaro.sh                                    # start it: dashboard at http://127.0.0.1:8080
```

You need macOS on Apple Silicon (M1 or newer), the Xcode Command Line Tools (`xcode-select --install`), CMake 3.24+
(`brew install cmake`) and Python 3.10+. On a Mac `./saguaro.sh` picks the Metal backend by itself when nothing is set
up yet.

## How it runs

`maya-metal` (src/metal) is its own engine. It runs the whole forward pass as ggml graphs on ggml's Metal backend,
from the pinned llama.cpp that Saguaro already builds against, with the GGUF read directly: no pack. Its graph follows
llama.cpp's `glm5-next` model op for op (the mHC streams, the KDA linear-attention layers, the k-pool sparse indexer
and the nope MLA, the MoE), and the numbers are ggml's, the same kernels Saguaro's CUDA engine was validated against.

What is Saguaro's own is the memory plan. A Mac has one pool of unified memory, usually smaller than the model:

- **Dense weights, the KV cache and the recurrent state stay resident** (about 14 GB for Maya-S, plus the context).
- **The routed experts (95 % of the model) live in a slot pool.** If every expert fits (128 GB Macs and up for the
  smaller quants), they are all loaded at start and a token runs as one graph. Otherwise the pool takes what the
  GPU's working set leaves: the graph is cut after each MoE router, the engine reads that layer's top 8, reads the
  experts that are not resident from the SSD with parallel reads, and runs them from their slots. The least
  recently used experts make room. At start the pool is filled from this Mac's own expert profile, which the engine
  learns from every request (`expert-profile.bin` beside the model), or from the shipped one
  (`data/expert-profile-glm.bin`) the first time.
- The GPU never pages model data in from the file: that is far slower than the engine's parallel reads into the
  pool.

On a Mac with less unified memory than the model, decode speed depends on how many experts a token needs that are
not resident, and so on the SSD.

## Speed

Qwen3.8-Flash-Next GSQ-RCO IQ3_S on an Apple M2 Max (32 GB): see [Speeds](SPEEDS.md). Your `./saguaro.sh --bench` numbers on
other Macs are welcome in an issue. What to expect:
with less unified memory than the model, part of the experts come from the SSD as a conversation needs them, and decode
is bound by those reads rather than by the GPU - so MTP drafting is off then (`SAGUARO_GLM_MTP_DECODE=1` turns it on). A
Mac that holds every expert (128 GB and more for the smaller quants) decodes from memory, where drafting pays.

The pool takes no more than the Mac has free when Saguaro starts, less `SAGUARO_GLM_RAM_HEADROOM_GB` (6 GB): unified memory
is shared with every other program, and a pool past it would be swapped (a slice that reads swapped experts stalls
for seconds). Close other large programs before starting Saguaro for the most experts in memory.

## Drafting

Decoding drafts a few tokens ahead and checks them in one pass of the model (a verify window), so each pass over the
weights can write several tokens. The drafts never change the answer: every row of the window is picked exactly as
plain decoding picks it (the same sampler, the same seed counter, the same penalties), and the tokens after the first
draft the model would not have written are dropped, the recurrent state rolled back to that row.
A window's rows are not the same bits as single tokens, though (within 4.9e-6 of them, below): ggml-metal picks its
matrix kernel by the column count, so where two tokens nearly tie, a window of another length can pick the other one.
The MTP draft length adapts to measured timing and is kept across requests, so the same greedy request can take
another path the second time (a prefix-cache hit after a cold prompt, say). `SAGUARO_GLM_MTP_FIXED=N` fixes the length;
`spec=1` (or `SAGUARO_GLM_MTP_DECODE=0`) decodes one token at a time.

- **MTP**: the model's own NextN block drafts with chained greedy steps; the draft length adapts to how many drafts are
  accepted and what a round costs on this Mac (as on CUDA: `SAGUARO_GLM_MTP_DRAFT`, `SAGUARO_GLM_MTP_FIXED`,
  `SAGUARO_GLM_MTP_ADAPT`). It is on when every expert fits in memory, where a token is GPU work and a window writes
  several for about the price of one. With experts streamed from the SSD a window needs more of them than one token
  does, so it is off there (`SAGUARO_GLM_MTP_DECODE=1` turns it on, `0` off).
- **DFlash2** (`--draft dflash2` at setup): a 0.7 GB block-diffusion drafter reads five of the model's layers and
  drafts up to 7 tokens in one pass, kept while the drafter is confident (`spec_min_p`, `spec_n_min`, `spec_cum`).
- A request's `spec=1` turns drafting off; `SAGUARO_GLM_NO_MTP=1` for the engine.

## Accuracy

The engine holds the CUDA engine's GLM parity gates (`src/core/glm_model_test.cpp`, `glm_model_big_test.cpp`) on the
Metal GPU (`ctest` in a Metal build; the figures below are from the contributor's Mac - GitHub's runners repeat the
small fixture's tests on every change):

| Test | Gate | maya-metal |
| --- | --- | --- |
| `metal_model_test` (6 layers, against `ref/glm.py`) | logits within 2e-3; streamed = batched within 1e-5; greedy chain equal | max 2.7e-6; 3.6e-7; equal |
| `metal_model_big_test` (45 layers, 512 tokens, f64 oracle) | KL p99 < 1e-4, max KL < 0.1, argmax >= 505/512, streamed vs batched < 5e-5 | KL p99 2.1e-8, max 2.3e-2, 511/512, 2.3e-6 |
| the same, the expert pool at its smallest and 64-token slices | the same gates | the same numbers |
| `metal_model_window` / `metal_model_big_window` (verify windows of 1-8 rows, every third draft wrong) | tokens = plain decoding's | equal; logits within 4.9e-6 |
| `metal_model_mtp` / `metal_model_big_mtp` (MTP drafting, fixed lengths 1 / 2 / 4 and adaptive) | tokens = plain decoding's | equal |

Two choices keep it at f32 accuracy where Metal would otherwise round:

- ggml-metal's matrix-matrix kernel rounds its tiles to half precision. Weights stored in float (the router, the mHC
  projections) therefore run as f32 matrix-vector products, one per token, so a prompt and a decode step give the
  same bits. Quantized weights use ggml-metal's matrix kernels as llama.cpp does.
- The MLA latent cache is F32 by default (about 22 KB per token; `--kv-f16` halves it, as the CUDA engine stores it).
  On the GPU the DSA layers' matrix products round it to half anyway, so it is F16 there; `--kv-f32`
  (`SAGUARO_METAL_KV_F32=1`) keeps it F32, and the fused sparse-attention kernel then reads F32 rows.

## Options

`maya-metal --help` lists them. The ones that matter:

| Option | What it does |
| --- | --- |
| `--max-context N` | context length (set by the setup) |
| `--expert-gb X` | unified memory for the expert pool, in GB (default: the GPU's working set less the dense weights, the cache and 6 GB) |
| `--expert-profile F` | the ranked expert profile that fills the pool at start (set by the setup) |
| `--io-threads N` | parallel SSD reads for expert misses (default 16) |
| `--kv-f16` | the MLA latent cache in F16 |
| `--kv-f32` | keep the MLA latent cache F32 on the GPU too (twice the cache memory; for accuracy A/B runs) |
| `--cpu` | run on the CPU through ggml-cpu (reference runs) |

`maya-metal --gguf MODEL.gguf --ids 1,2,3 --n 64` decodes 64 tokens greedily from those token ids and prints the
speed, the expert hit rate, the bytes read and where the time went.

## Building it by hand

```sh
cmake -S . -B build-metal -DMAYA_ENABLE_METAL=ON
cmake --build build-metal -j
ctest --test-dir build-metal          # the parity tests above (the 45-layer fixture needs Python with numpy)
```
