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

<a id="qwen4"></a>Qwen4-35B-A3B runs on the Mac on its own engine, `saguaro-qwen4-metal` (`src/metal/qwen4`): Qwen4's graph
(`qwen4exp`) through libllama, built from llama.cpp at a newer commit than the other engines' pin (the setup downloads
and builds it into `third_party/llama.cpp-59b716523`), behind the same engine protocol as `saguaro-qfn`'s runtime path.
The memory plan comes from the GGUF: the dense weights, the K/V (q8_0) and the compute buffer in Metal's share of the
unified memory, then the routed experts of as many layers as the rest holds; the other layers' experts are computed on
the CPU from the mapped file, and the 11 GB n-gram table is read on demand. **The K/V grows with a conversation**, by
steps: 32K, 64K, 128K, ... up to the context. A Metal buffer counts whole in the GPU's working set once it is resident
(a residency set wires its untouched pages too; without one a command buffer still charges the whole buffer: measured,
a lazily backed 256K K/V ran out of memory just as a filled one), so the step is the unit, not the page. The engine
starts at the largest step whose expert placement is the smallest step's; a conversation that needs more makes the
K/V again at the next step, every held conversation carried over (its state through the host, token-identical to an
engine that had the room from the start), and when that step's K/V needs the experts' room the model loads again from
the page cache with the last layers' experts on the CPU (2-6 s). A request that comes after a long conversation gave way
shrinks back once no parked conversation and nothing in the last three minutes needed the bigger step. A decode that still runs out of GPU memory makes the contexts again with one more layer's experts on the
CPU from that step up (a prompt read then goes on from its last restore point or the context it restored; a failed decode step carries the conversation over - its last restore point and the tokens after it - and runs again once). `--no-kv-grow` makes the whole context at load,
as before. `./saguaro.sh --setup --backend metal --model qwen4-35b-a3b` picks the quant and context from that fit: on a
32 GB Mac UD-IQ3_XXS at 256K (every expert on the GPU at every step), with UD-Q4_K_XL offered at 128K - every expert on
the GPU up to 32K, 38 of 40 layers at 64K, 36 at 128K. 256K is on the menu for it, but its 256K step (32 layers on the
GPU, 3.3 GB of K/V) outgrows 32 GB: a 200K-token read came out right but swapped hard. On an M2 Max 32 GB, UD-Q4_K_XL:

| UD-Q4_K_XL, M2 Max 32 GB | experts on the GPU | writing tok/s | reading tok/s | swapping |
|---|---|---|---|---|
| short chat, growing K/V (32K step) | 40 of 40 | 48.0 | - | none |
| short chat, the old 128K at load | 35 of 40 | 38.7 | - | some |
| short chat, the old 256K at load | 31 of 40 | 31.1 | - | yes |
| 30K read (32K step) | 40 of 40 | 42.5 | 639 | none |
| 60K read (64K step) | 38 of 40 | 36.3 | 536 | none |
| 110K read (128K step) | 37 of 40 | 32.0 | 475 | 0.9 GB |
| 200K read (256K step) | 33 of 40 | 20.0 | 202 | hard |

The 110K and 200K reads ran with one layer more on the GPU than the engine plans now (its margin went from 1.2 to
1.4 GiB after a 32K step with f16 K/V and 40 layers ran out of memory).

`--parallel N` gives N conversations at once, each with its own K/V (each step is N times the K/V). Conversations are kept as on the
other engines: every turn saved to the model's `var/sessions`, a displaced one parked in RAM, a restore point at each
turn boundary, read back on a worker thread while the others decode (a 29.5K-token conversation reads back from disk in about 0.6 s where reading it again takes about a
minute). A long prompt is read beside the conversations that decode: a chunk of it, then their windows for about as long (`SAGUARO_Q4M_BESIDE_SHARE`), and a shorter request's read goes first. On the M2 Max at `parallel` 2 the conversations kept about 87 % of their speed during a 63.6K read (the old way: 5 %), and the read took about twice as long. On an M2 Max 32 GB, UD-Q4_K_XL at 16K writes about 44 tokens/s alone and about 33 each
with two at once. No live Turbo on the Mac yet.

**Pictures (Qwen4):** with the mmproj (`mmproj-F16.gguf`, 0.9 GB, downloaded by the setup unless `--no-vision`) the setup
builds `vision-qfn` beside the engine against the same libllama / libmtmd and runs it resident on the GPU; the engine
gets `--vision` and its plan leaves the reader's ~1.2 GB out (`--beside-gib 1.2`). UD-IQ3_XXS at 256K still keeps every
expert on the GPU. On an M2 Max 32 GB an 800 x 600 picture (475 picture tokens) is read in about 0.75 s, the prompt at
about 500 tokens/s, and the answer comes at the same ~45-63 tokens/s as text. The engine's greedy tokens match llama.cpp's
own mtmd path. A conversation with pictures is parked in RAM and saved to `var/sessions` like any other.
Each picture is saved with its place, its grid and its key, so a later turn reuses the saved conversation only when
it has the same pictures in the same places. A different picture is read again from where it starts.

**Drafting (Qwen4):** with every expert on the GPU the setup adds `--mtp 1`: a conversation decoding alone drafts one
token a step with the MTP block inside the model file (`blk.40`, llama.cpp's MTP draft context) and checks it in a
two-row verify window; the recurrent state rolls back when the draft is wrong. Greedy answers keep the model's own
pick and sampled ones draw each row in order with the same random stream, so drafting changes speed, not answers
(Metal's two-row kernels round slightly differently from one-row ones, so an answer can part from the undrafted one at a
near-tie: a top-two gap of a few hundredths of a logit in the greedy runs below). On the M2 Max 32 GB, UD-IQ3_XXS at 256K (code, prose and chat, thinking off and
on, and a 2.6K-token read; 384 tokens each):

| drafts a step | writing tok/s | drafts accepted |
|---|---|---|
| off | 49.8 | - |
| 1 (the default) | 58.6 | 81% |
| 2 | 57.4 | 59% |
| 3 | 50.9 | 41% |
| 4 | 45.3 | 31% |

A draft costs about 3 ms but each extra verify row about 8 ms on Metal (the routed experts of another token), so one
draft wins everywhere but code, where two are a little faster. `--mtp N` sets the drafts, `--mtp <MTP GGUF>` drafts from
the drafter's own file; conversations decoding together in batch slots (`--parallel`) are not drafted, and a
conversation read back from disk or the RAM cache drafts from an empty draft history for a while. `--drafting off`
at setup leaves it out.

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
