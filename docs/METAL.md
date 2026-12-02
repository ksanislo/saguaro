# Saguaro on Apple Silicon (Metal)

Back to the [README](../README.md).

GLM-5.3-Flash on a Mac with Apple Silicon, on its GPU through Metal, with the same dashboard and the same
OpenAI- and Anthropic-compatible API as on Linux and Windows (streamed answers, tool calls, thinking levels). It reads
pictures (`vision-glm`, the image encoder, runs on the GPU too), and it drafts
with the model's MTP block or the DFlash2 drafter (`--draft dflash2`) when that is faster on the Mac. One conversation at a time;
its context menu stops at 131072, the length this engine is measured to (the CUDA / HIP one goes to 1M). The setup
offers no other model here: DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, Hy4-Flash and Inkling 2 Mini are NVIDIA / AMD only
for now, and picking one stops the setup with that reason.

Qwen3.8-Flash-Next runs on the Mac too, on `saguaro-qfn`'s Metal engine (`engines/qfn/metal`): the setup offers its
two streaming quants (`gsq-iq3_s`, `ud-q4_k_xl` - the other three of them are NVIDIA / AMD only), with no picture tower
and no draft layer there yet; its Mac figures are on [SPEEDS.md](SPEEDS.md). **Context:** the menu goes from 16384 to
the trained 262144 everywhere, and past it - with YaRN, and as far as this Mac's memory carries the session (512K on a
32 GB one, the 1M the CUDA / HIP configs reach on the big Macs): at or below 262144 the window rotates with the plain
table, past it the Mac config writes the YaRN triple and the window rotates with YaRN (static - the per-conversation
elastic switch stays NVIDIA / AMD). Since MP4 the engine answers two chats at once; the last two sections have both.
The window's K/V is backed lazily as a conversation grows, so a conversation pays only what it reads.

**Status:** Mac support is a community contribution. Every change is built and unit-tested on GitHub's
Apple Silicon runners (the `macos` workflow: the engine, its sampler and the small synthetic-model tests), and
Qwen3.8-Flash-Next runs on an Apple M2 Max with 32 GB (GSQ-RCO IQ3_S: [Speeds](SPEEDS.md)); GLM-5.3-Flash on Metal
has not been run with the real model here. If you try it on a Mac, please tell us how it went in a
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

## Qwen3.8-Flash-Next on Apple Silicon: two chats at once (MP4, 1.2.6)

`saguaro-qfn` on the Mac (its engine builds at `engines/qfn/metal`: the GGUF read where it lies, one Metal
command buffer per decode window) answers several conversations at once since MP4: the window keeps one state
set per conversation (its GDN recurrences and conv histories, its K/V, its PLE history), and every batch step
runs one token window per active slot, one after the other. The GPU still serializes the windows: each chat
answers at roughly half the solo rate, both finish about as fast as one after the other, and the expert arena
warms across both.

```sh
./saguaro.sh --setup              # rebuilds the Metal engine from this tree (build-metal/qfn)
./saguaro.sh --parallel 2         # two conversations at once (2..4; kept in the config)
```

Check it with two chats at the same time - two terminals:

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"qfn","stream":true,"max_tokens":300,
       "messages":[{"role":"user","content":"Count from 1 to 200, one number per line."}]}'
```

...and the same call again with another prompt ("List 40 cities by population"). Both streams should advance
together. What proves the batch path actually ran, in the engine log (`./saguaro.sh --report` collects it):

```
INFO ... batch_slots=2 ...                                   the engine took the slots (no refusal line above it)
strata metal: 2 batch slots answer from their own state sets  the window cut its per-slot state
saguaro batch: N windows, avg R rows, ...                     the batch windows stepped till both requests ended
```

The BADM / BT protocol lines run too (`BADM 0 1`, then `BT 0 <tok>` / `BT 1 <tok>` alternating to BDONE), but
they ride the engine-to-server control pipe: they are what the server reads, and they are in neither the engine
log nor `./saguaro.sh --report` (the Mac card). What you can see is the three lines above and the two streams
advancing.

`./saguaro.sh --bench` prints the 2-chat row (with no slots it prints
`(2, 4 not measured: this engine runs 1 answer at a time)`, `tools/maya_bench.py`). Fallback: drop `--parallel`
(or `--parallel 1`) and the engine answers one at a time exactly as before.

Still solo on the Mac in MP4 v1 - each said by the engine, never a crash: pictures (one shared M-RoPE table,
P5), YaRN-re-rotated conversations, MTP drafting beside the slots (the draft layer is window-global, B7 -
`--batch-mtp` on the Mac says it is off and runs the slots without drafting), and admission reads beside
decoding slots (a prompt reads into the main conversation and is copied into its slot between the chunks - P4
moves the read itself).  A refused conversation still answers IN FULL: it waits for the decoding slots to end
their turns, and its reply goes on in the solo session (the refusal rides to the server as `BADM <slot> 0 solo`).
The wait is patient by design - under continuous load a new request can be admitted the moment a slot frees, so
the drain re-arms and the refusal repeats, one token per cycle, until the chats quiet; a picture request that sits
a while beside two busy chats is that, not a hang (it returns what streamed if cancelled).

### Past 256K on the Mac: the window rotates with YaRN, as far as the memory carries (MP5, 1.2.6)

The setup's Mac context menu reaches past the trained 262144: 512K and 1M sit on the list beside it, and the setup
offers a past-262K size where its session carve fits the Mac's memory (below). Past 262144 the config writes the same
YaRN triple the CUDA setup writes - `--rope-scaling yarn`, `--rope-scale` (`context / 262144`: 512K writes 2, 1M
writes 4), `--yarn-orig-ctx 262144` - and the decode window builds its rotation table from that config (`window.cpp`
fills `cs_` through `rope_table_rows.hpp`, the same angles, correction window and mscale `build_rope_table_range`
computes on CUDA; the CPU test `qfn_metal_yarn_table_test` holds the Mac's values to CUDA's formula on any machine).
At or below 262144 the writer says nothing about scaling and the table stays the plain one, exactly as before MP5.
`--context N` past 262144 must be a whole 64K step up to 1M, refused plainly otherwise (the CUDA rule) - and a size
whose carve does not fit this Mac is refused too, with the measured line, before the build starts.

Two things to know, the first said by the engine at load (`strata metal: the rotation table follows the config's
rope scaling: ...`):

- **Static, not elastic.** CUDA's `SAGUARO_YARN_ELASTIC` moves a conversation from plain RoPE to YaRN the moment
  it passes 262K, re-rotating the keys it stored on the way (`generate.cpp`'s `yarn_move`). A Mac has no
  re-rotation (the `yarn_step` entry points are stubs that stop the engine), so it rotates ONE level for the
  whole process: a 1M Mac is YaRN from the first token, and a chat that stays under 262K reads slightly duller
  than the same chat on a CUDA box. Setting `SAGUARO_YARN_ELASTIC=1` by hand on a Mac changes nothing - the
  engine says so and the configured scaling stays in force.
- **The ceiling costs what the ceiling is.** The K/V, the rotation table and the M-RoPE table are all backed
  lazily (MP5 part 1: the tables fill in 32K-row steps as positions are reached), so a CONVERSATION pays only
  what it reads. The session's device carve (the load's "ring, state, tables" line) does scale with
  `--max-context` - its K/V arrays are sized at the ceiling: measured on the 32 GB M2 Max, 6.56 GiB at 262144,
  13.00 at 524288, about 26 at 1M, while Metal's share of 32 GB is about 26. So "the load's line at 1M is the
  line at 262144" is false on a small Mac (its 1M start stops with "session state allocation failed"), and the
  setup no longer offers what cannot load: a 32 GB Mac tops at 512K - the card measured 512K loads and answers
  there (YaRN factor 2, a short Q&A and an 11.4K-token recall right); 64 GB and up reach the 1M.

Ken's step, on the 32 GB M2 Max:

```sh
./saguaro.sh --setup --context 262144 && ./saguaro.sh --bench    # note the load's memory line
./saguaro.sh --setup --context 1048576                           # must be refused with the carve line
./saguaro.sh --setup --context 524288                            # --context 999999 must be refused too
./saguaro.sh                                                     # the yarn-table load line; the memory line
                                                                 # about 2x the 262144 one (the measured 13.00)
# then one long read inside the 512K: a document with a needle near its end - the bench sends its own
# (tools/needle_bench.py --lengths 300k --depths 90) - the needle must be found and the answer stay coherent
# past the 262144 line, and decoding must still stream (the batch lines at 300K).
```

On a Mac of 64 GB or more, run the same with `--context 1048576` instead of 524288: the menu offers the 1M row and
the carve (about 26 GiB) fits. If the answer degrades exactly past 262144 or the needle is lost there, the Mac is
rotating with a table the config did not set - report the engine log's rotation-table line with it.

