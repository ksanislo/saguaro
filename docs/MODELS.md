# The models

Saguaro runs four quant families, each on an engine built for it. Qwen3.8-Flash-Next (unsloth's UD-Q4_K_XL, Q8_0, and
Blackfrost-AI's CYBER-FROST fine-tune as a quant of its own) runs on its own engine, `saguaro-qfn` (`engines/qfn`, from
Strata): the setup offers it with `--model qwen3.8-flash-next` (`--model cyber-frost` for the fine-tune) on Linux,
on one AMD RDNA 3 / 4 GPU of 16 GB or more
(measured on an RX 9070 XT with 96 GB of RAM - [AMD_SAGUARO.md](AMD_SAGUARO.md#qwen38-flash-next-on-the-saguaro-qfn-engine))
and on NVIDIA on one card of 16 GB or more, or up to four equal ones taking the layers in turn.
Two more models have a page of their own: [Hy4-Flash](HY4-FLASH.md) (four cards) and
[Inkling 2 Mini](INKLING2-MINI.md) (one or two 16 GB cards).
This page has each one's files, what they need and what is special about it. Back to the [README](../README.md).

- [How the quants are named](#how-the-quants-are-named)
- [Quality](#quality)
- [GLM-5.3-Flash](#glm-53-flash)
- [DeepSeek-V4.1-Flash-1017](#deepseek-v41-flash-1017)
- [MiniMax-M3.1-Flash](#minimax-m31-flash)
- [Hy4-Flash](#hy4-flash)
- [Ling-3.2-air](#ling-32-air) (its engine builds for NVIDIA; its AMD build is still owed)
- [Inkling 2 Mini](#inkling-2-mini)
- [Qwen3.8-Flash-Next (saguaro-qfn)](#qwen38-flash-next-saguaro-qfn)
- [Community quants of GLM-5.3-Flash](#community-quants-of-glm-53-flash)

## How the quants are named

Every Saguaro quant is named after its model first, then its tier - XS, S, M or L, by how many bits its experts keep - so
"GLM-5.3 · Maya-S" and "MiniMax M3.1 · Maya-S" never get mixed up; community quants keep their own names. The setup asks which one to download; to pick one
yourself, give its setup id: `./setup.sh --model glm-maya-s24`. The names used before (`--model Maya-S24`,
`--ds4-quant maya-xs`, ...) keep working.

Picking a quant: more bits keep more of the original and need more VRAM + RAM; the setup names what fits your PC.
For Qwen3.8-Flash-Next, UD-Q4_K_XL is the default, Q8_0 is closest to the original, and the smaller GSQ-RCO and Coder
quants suit one 16-24 GB card. GLM, DeepSeek and MiniMax come in Maya tiers from XS to L.

## GLM-5.3-Flash

**[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** (zai-org, MIT license; 321 B parameters, about 18 B
active per token, a context of up to 1 M tokens), on Saguaro's first engine (`saguaro-glm`).

Project Maya's own quants of GLM-5.3-Flash, made from Z.ai's FP8 release with statistics from the FP8 model. Each keeps
the model's MTP block, which drafts tokens ahead.

| Model | Setup id | Size | Made for | Against the FP8 model |
| --- | --- | ---: | --- | --- |
| **GLM-5.3 · Maya-S** (default) | `glm-maya-s` | 96.5 GB | PCs with a smaller memory pool (RAM and VRAM together) | 97.9% of its zero-shot accuracy; the same next token 83% of the time |
| **GLM-5.3 · Maya-S24** | `glm-maya-s24` | 94.7 GB | cards of 24 GB or less: 4-bit attention leaves ~1.5 GB more of the card for experts, decode +14% | 97.7%; 83% |
| **GLM-5.3 · Maya-XS** | `glm-maya-xs` | 73.4 GB | PCs with 64 GB of RAM and a 24 GB card, at 128K context (int8 KV cache, thinking budget 8192) | - |
| **GLM-5.3 · Maya-M** | `glm-maya-m` | 116 GB | a bigger memory pool; more bits where they count, calibrated toward tool calls and front-end code | 97.9%; 86% |
| **GLM-5.3 · Maya-M-Derisked** | `glm-maya-m-derisked` | 116 GB | Maya-M with a weight edit by [Blackfrost_AI](https://x.com/Blackfrost_AI) that reduces blanket refusals ([its repo](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-GGUF)) | not measured yet |
| **GLM-5.3 · Maya-L** | `glm-maya-l` | 156.3 GB | the biggest memory pools | **99.2%**; 90% |

The setup recommends one for your PC. How they're made and measured: [MAYA-S](../bench/results/MAYA-S.md),
[MAYA-S24](../bench/results/MAYA-S24.md), [MAYA-M](../bench/results/MAYA-M.md), [MAYA-L](../bench/results/MAYA-L.md). On
[Hugging Face](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF).

On AMD, GLM-5.3-Flash reads pictures too: setup builds its image encoder for the GPU (no AMD run of one is measured
here yet - [docs/AMD_SAGUARO.md](AMD_SAGUARO.md)).

### GLM-5.3-Flash's options

- **Several requests at once:** `./saguaro.sh --parallel 4` (Windows: `START-SAGUARO.bat --parallel 4`; up to 8) keeps it in
  the config, and the dashboard shows how many answers are being written. Each extra request keeps its own context in
  VRAM, so a few fewer experts fit there ([how](SETTINGS.md#several-requests-at-once)). They add up: on one GPU a
  token of each goes through the model together, so the dense weights are read once for all of them. In tokens per
  second for all of them together, against the same questions one after another: x1.41 for two and x1.35 for four on a
  V100 that streams most of Maya-S's experts from RAM, x1.67 for two and x2.02 for four on a Gorgon Halo (Radeon
  8065S, 160 GB for the GPU) that holds every expert in GPU memory. The more of the model VRAM holds, the more it
  gains.
- **Long contexts:** new setups keep each attention layer's cache in RAM with a window of it in VRAM
  (`--kv-streaming on`; `./saguaro.sh --setup` adds it to an existing config), so the VRAM holds more experts - at 512K
  on an RTX 3090, prompts 4-9x faster and decode +5%; 1M context fits one 3090 ([how](SETTINGS.md)).
- **Faster answers with a DFlash2 drafter:** `./saguaro.sh --setup --draft dflash2` (NVIDIA RTX 30 / A100 and newer,
  and one AMD Ryzen AI Max APU) downloads a small drafter that drafts up to 7 tokens a round and gives the same answers
  - Maya-L +44% on nine GPUs and +12% on two (against the MTP block), +19% on one RTX 3090, +9% on a Radeon 8060S
  with unsloth's UD-IQ2_XXS ([how](SETTINGS.md#drafting-with-dflash2)). How much
  it gains depends on the PC: on one GPU that reads much of the model from RAM it is often slower. So a
  [speed calibration](SETTINGS.md#the-speed-calibration) measures it on your PC and keeps it only where it is faster.
  The drafter's license is non-commercial (CC BY-NC-ND 4.0).

## DeepSeek-V4.1-Flash-1017

The setup also offers **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**
(DeepSeek, MIT license; 748 B parameters) on an engine of its own (`saguaro-ds4`): `./setup.sh --setup` and pick it, or
`./setup.sh --model DeepSeek-V4.1-Flash-1017`.

The server uses the pinned official prompt encoder, with numeric reasoning budgets and ID-matched parallel tool
results. See [the prompt format notes](deepseek-prompt-format.md) for API details and the standalone Jinja limits.

| Files | Size | Runs on |
| --- | ---: | --- |
| **[DeepSeek V4.1 · Maya-S](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF)** (`deepseek-maya-s`), Project Maya's own quant (default): the experts in 2-3 bits, 92.6% the same next token as the original | 340 GB, with the Engram tables (Q6_K) | NVIDIA from Volta (V100) on, and AMD; Linux and Windows |
| **[DeepSeek V4.1 · Maya-XS](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF)** (`deepseek-maya-xs`): the experts in ~1.6 bits, with its own 2-bit drafter - the whole model in a 128 GB PC's memory (the Engram tables stay on the SSD) | 277 GB, with the Engram tables (Q6_K) | the same |
| unsloth's [UD-IQ1_M GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`--ds4-quant gguf-iq1_m`): for PCs with about 150 GB of VRAM + RAM | 301 GB, with Saguaro's n-gram tables | the same |
| unsloth's [UD-IQ3_S GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`--ds4-quant gguf-iq3_s`): close to Q8's quality, for PCs with about 270 GB of VRAM + RAM; shares its n-gram tables with Project Maya's quants | 424 GB, with the n-gram tables | the same |
| unsloth's [UD-Q8_K_XL GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) (`--ds4-quant gguf-q8`; DeepSeek's own formats): the closest to the original, for PCs with about 310 GB of VRAM + RAM | 467 GB, with Saguaro's n-gram tables | the same |
| LibertAIDAI's [EXL3 2.9 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) + DeepSeek's Engram tables | 414 GB | NVIDIA from Volta (V100) on; pictures from RTX 30 / A100 on; on AMD the kernels pass their tests and the whole model has had a smoke test only |
| LibertAIDAI's [EXL3 3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw) + the same Engram tables (`--ds4-quant exl3-3.5`: closer to the original, ~280 GB of VRAM + RAM) | 461 GB | the same |
| orcarouter's [Abliterated GGUFs](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF), the model with its refusals removed: Mix-128G (`--ds4-quant abliterated-128g`, ~114 GB of VRAM + RAM) or Mix-256G (`abliterated-256g`, ~236 GB); `abliterated` picks the one your PC holds. Their n-gram table is left out and Saguaro's Q6_K tables are read instead (once for both). A gated repo: accept its terms, then `HF_TOKEN` or `hf auth login` | 275 / 397 GB, with the 161 GB of n-gram tables shared with Saguaro's DeepSeek quants (downloaded once) | NVIDIA from Volta (V100) on (AMD not tried yet) |

- **Any amount of memory:** the most-used experts go to the GPUs, the others are read in place from the model's files -
  from RAM where they fit, from the SSD otherwise. More VRAM and RAM is faster; keep the files on an NVMe SSD. The
  setup recommends a 256K context where your VRAM and RAM hold the model, 64K otherwise.
- **The DSpark drafter:** with the GGUFs the setup also fetches the model's own drafter (8 GB from Saguaro's repo:
  DeepSeek's FP4 experts, its dense weights in 8-bit) and measures whether drafting makes your PC faster; it keeps it
  only where it does.
- **Pictures:** with the GGUFs the setup fetches DeepSeek's vision tower (1 GB of its checkpoint). It waits in RAM
  and takes no VRAM between pictures: while a picture is read it borrows about 320 MB of the first GPU's memory, then
  gives it back to the model. `--no-vision` leaves it out.
- **One GPU or several:** the layers are split across the GPUs (pairs of equal GPUs also split each layer where the
  files' formats allow), its thinking levels (Off, Low, High, Max) in the chat, and its own numbers in the monitor.
- **Strix Halo / Gorgon Halo on Windows:** Windows counts the GPU's share of the memory against its page file, so the
  setup asks for a page file big enough to keep every expert on the GPU and says the size
  ([AMD_SAGUARO.md](AMD_SAGUARO.md)).

### DeepSeek's options

All of these are optional; the details and every setting are in [SETTINGS.md](SETTINGS.md).

- **Several requests at once:** `./saguaro.sh --parallel 4` (Windows: `START-SAGUARO.bat --parallel 4`; up to 8), as for
  GLM-5.3-Flash: each conversation keeps its own state, and a token of each goes through the model together. In tokens
  per second for all of them together: x1.57 for two and x1.26 for four on a V100 with most of Maya-XS's experts in
  RAM, against the same questions one after another with the DSpark drafter
  ([how](SETTINGS.md#deepseek-v41-flash-several-requests-at-once)).
- **Conversations kept:** the DeepSeek-V4.1-Flash-1017 engine holds one conversation: a prompt that continues it
  reuses its state, anything else starts over. A conversation another request takes the
  model from - a chat, or an agent's parent and workers - is set aside, and a request that continues it reads only its
  new tokens: in RAM, or across a restart from the folder (on by default; `SAGUARO_DS4_SLOT_KEEP=0` turns it off).
  How many are kept in RAM, the folder, its
  size cap and how long a slot lives are settings too
  ([conversations kept](SETTINGS.md#deepseek-conversations-kept-an-agents-parent-and-workers-on-one-model)).
- **Loading the experts:** the engine reads the pack's expert regions into VRAM and RAM at start. Once a region's
  bytes are copied, the load drops its pages from the file cache (`posix_fadvise`), so the same bytes are not held
  twice and a pack whose copies would not fit beside their cache loads at the disk's speed
  (`SAGUARO_DS4_LOAD_DROP_CACHE`, on; `0` keeps them: a restart then starts warm, and a pack that fits loads a few
  seconds faster without the calls). `SAGUARO_DS4_LOAD_THREADS` (12) and `SAGUARO_DS4_LOAD_INTERLEAVE` (off) set the load's
  threads and file order; [loading the experts](SETTINGS.md#deepseek-loading-the-experts) has the numbers for a GGUF and an EXL3
  pack, and the huge-page note for a load that stalls part-way.
- **Engram prompt read-ahead:** on one GPU, an optional read-ahead fills the ordinary row cache before each consuming
  layer. It groups sorted rows into larger zone reads, removes duplicate reads, and sizes look-ahead from the cache
  budget instead of letting a large prompt overwrite rows before their use. The model's row bytes and decode path are
  unchanged; it is off by default ([settings and caveats](SETTINGS.md#deepseek-engram-prompt-read-ahead)).
- **Large-RAM Linux hosts:** optional
  [locked Engram tables and strict CPU-expert RAM placement](SETTINGS.md#deepseek-explicit-ram-residency). Both are
  off by default; they need enough physical RAM.
- **Expert-copy startup on Linux (GGUF):** optional [direct reads](SETTINGS.md#deepseek-expert-copy-io) for the
  experts copied into RAM (off by default).
- **Prompt experts on AMD:** `SAGUARO_DS4_EXPERT_MMQ=1` uses the existing int8 MMQ path for routed IQ experts. It is off
  by default and adds q8 activation rounding ([routed prompt experts on AMD](SETTINGS.md#deepseek-routed-prompt-experts-on-amd)).

## MiniMax-M3.1-Flash

The setup also offers **[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)** (MiniMax; 428 B
parameters, 23 B active per token, up to 1 M tokens; the [MiniMax Community License](../LICENSE.minimax-m31): free for
non-commercial use, commercial use has conditions) on an engine of its own (`saguaro-mm3`, contributed by
[@needmorevram](https://github.com/needmorevram), #477): `./setup.sh --model MiniMax-M3.1-Flash`.

| Files | Size | Runs on |
| --- | ---: | --- |
| **[MiniMax M3.1 · Maya-XS](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF)** (`minimax-maya-xs`), Project Maya's own quant: the experts in ~1.6 bits - the whole model in a 128 GB PC's memory | 93 GB | NVIDIA V100 / RTX 20 and newer, and AMD; Linux and Windows |
| **[MiniMax M3.1 · Maya-S](https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF)** (`minimax-maya-s`): the experts in ~2.1 bits, closer to the original; 87.6% the same next token as the original (the average over its categories) | 122 GB | the same |
| Mia-AiLab's [EXL3 3.5 bpw](https://huggingface.co/Mia-AiLab/MiniMax-M3.1-Flash-EXL3-EAQ-v1-3.5-bpw), with MiniMax's DSpark drafter and vision tower | 197 GB | NVIDIA V100 / RTX 20 and newer, Linux and Windows |

With the Maya quants the setup fetches the vision tower and the DSpark drafter from the EXL3 repo (about 4 GB) for
pictures and drafting, on NVIDIA and AMD alike.

- **Set up for your PC:** the experts that do not fit in VRAM are computed on the CPU from RAM; the context (up to the
  model's 1M) is recommended by your memory; tensor parallel where the GPUs form groups; and the DSpark drafter only
  where it measures faster on your PC.
- **MiniMax's own settings:** the model card's sampling (temperature 1.0, top-p 0.95) and its thinking levels - Auto
  (the default: it decides whether to think), the five efforts Low to Max, and Off - with MiniMax's own prompt format.
- **Pictures:** on from the start, the model's vision tower running in the engine; `--no-vision` leaves it out.
- **Several requests at once:** `./saguaro.sh --parallel 4` (up to 8) keeps it in the config. Each conversation has its
  own KV cache in VRAM, so KV streaming and the DSpark drafter are off while it is above 1, and the setup recommends a
  context that leaves the caches room ([how](SETTINGS.md#several-requests-at-once)).
- **Tool calls, the OpenAI- and Anthropic-compatible API and the dashboard** work as for the other models, with its
  own numbers in the monitor.

Its engine settings: [SETTINGS.md](SETTINGS.md#minimax-m31-flash).

## Hy4-Flash

**[Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)** (Tencent; 220 B parameters, 512 experts a layer of which 16
run a token, an n-gram table read from the SSD; the [Tencent Hy License](../LICENSE.hy4-flash)) on an engine of its own
(`saguaro-hy4`), in Project Maya's GGUF quants: `./setup.sh --model hy4-flash-maya-s`.

| Files | Size | Runs on |
| --- | ---: | --- |
| **[Hy4-Flash · Maya-S](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF)** (`hy4-flash-maya-s`): the experts in 2-3 bits | 53.0 GB + the 63.4 GB n-gram table | NVIDIA, Linux; measured on 4x Tesla T4: about 32 tokens/s writing, 590 reading (GPU clocks locked) |
| Maya-XS, Maya-M, Maya-L (`hy4-flash-maya-xs` / `-m` / `-l`) | 44.8 / 68.4 / 89.5 GB + the same table | the same engine; not measured here yet |

One conversation at a time, no saved conversations yet, no drafter set up, pictures not measured on Tesla T4s yet.
The Context menu offers the model's own **1M** (the pack's `context_length`): the K/V rows and the indexer's pooled
keys are elastic - a 1M context starts with the same memory as a 32K one and costs only what a conversation writes.
What it needs, the install on four cards, the clock lock for Tesla T4s and the measurements:
**[HY4-FLASH.md](HY4-FLASH.md)**.

## Ling-3.2-air

> **Installable on NVIDIA (Linux and Windows).** The setup, the Models page and the server read a `saguaro-ling`
> config and `saguaro-ling` builds with it: its seven CMake targets are in the default CUDA build since L0
> (`REPORT-l0-ling-build.md` says how, and what it checked). On AMD its engine's HIP compile has never been run, so
> `--setup --backend hip --model ling-3.2-air-maya-s` stops in step 1 and nothing is built or downloaded - the check
> owed there is `tools/hip_syntax_check.py` for `src/ling` (gfx1100 / gfx1201). The section below is what it runs.

**Ling-3.2-air** (inclusionAI; 512 experts a layer of which 8 run a token; MIT) on an engine of its own
(`saguaro-ling`, upstream Maya v1.1.84's), in Project Maya's GGUF quants
([peasantsmith/Ling-3.2-air-Maya-GGUF](https://huggingface.co/peasantsmith/Ling-3.2-air-Maya-GGUF),
the files pinned to a commit in `tools/ling/download.json`): `./setup.sh --model ling-3.2-air-maya-s`.
The GGUF is read in place (`--gguf`, the file or its first shard) - no pack.

| Files | Size | Runs on |
| --- | ---: | --- |
| **Ling-3.2-air · Maya-S** (`ling-3.2-air-maya-s`): the experts in ~2 bits (IQ2_XXS) | 36.9 GB | NVIDIA sm_61+ (Pascal second class - the Tesla P40 / GTX 10 take the engine's FP32 / DP4A kernels; V100 / RTX 20 and newer, the Tesla T4 among them, the tensor-core ones), Linux and Windows; one AMD RDNA 3 / 3.5 / 4 GPU (Radeon RX 7000 / 9000, a Ryzen AI Max APU) under Linux once its HIP build is checked (the note above); about 48 GB of VRAM + RAM at its full 262K context |
| Ling-3.2-air · Maya-M (`ling-3.2-air-maya-m`): IQ2_S | 46.0 GB | the same engine; ~56 GB of memory at 262K |
| Ling-3.2-air · Maya-L (`ling-3.2-air-maya-l`): IQ3_S, two shards | 59.2 GB | the same engine; ~68 GB of memory at 262K |

One GPU or several (the layers split across them); the experts a card does not hold are computed from RAM, the
rest read from the SSD - the split is the engine's own to measure at its first start and keep
(`--cal-file`). Tool calls, thinking on or off (its own template), up to a **256K** context; MTP drafting where the
file has the model's draft block, measured once on this PC (`--drafting auto`); pictures through its vision file
(the 0.9 GB mmproj, downloaded beside the model; the engine borrows VRAM only while a picture is read); one answer
at a time. Its own sampling: temperature 1.0, top-p 0.95, top-k 20 (inclusionAI's `generation_config.json`).
A GGUF of your own: `./setup.sh --model ling-3.2-air --model-dir <the folder with the .gguf>`; the config it writes
is `saguaro-ling-3.2-air-<size>.json` (one `saguaro-ling-3.2-air.json` for your own file). On AMD it is Linux only
(the setup refuses an AMD GPU on Windows in one line); on NVIDIA it needs compute capability 6.1 or newer (Pascal
6.1 - the Tesla P40 / GTX 10 - is second class: the engine's FP32 / DP4A kernels, no tensor cores); its CPU
expert lane runs AVX1 rows where the CPU has no AVX2 (a Xeon E5 v2 runs the Maya quants' IQ rows on them, the same
bits as ggml-cpu's dot).

## Inkling 2 Mini

**[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** (Thinking Machines; 26 B parameters, a
looped model with 8 of 128 experts a token; Apache 2.0) on an engine of its own (`saguaro-ik2`), from
[unsloth's UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (18.3 GB with its vision tower):
`./setup.sh --model inkling-2-mini`. **The model for one or two 16 GB cards** - the setup recommends it there.

| Cards | Context | Measured here (2026-11-22) |
| --- | ---: | --- |
| One Tesla T4: the offload path - the most-used experts in VRAM, the rest in RAM | 32K | about 40 tokens/s writing, 840 reading |
| Two Tesla T4s: every expert in VRAM across the two | 131K | about 51 tokens/s writing, 1100 reading |
| One RX 9070 XT (16 GB, RDNA 4): the offload path | 32K | about 71 tokens/s writing, 1670 reading |
| One RX 9070 XT, the one-T4 quant (every expert in VRAM; lower quality: KL 0.012 vs UD-Q4_K_XL) | 32K | about 80 tokens/s writing, 1150 reading |

It also sets up on NVIDIA cards from 8 GB (V100 and newer; the experts a card does not hold stay in RAM) and on AMD
RDNA 3 / 4 GPUs of 12 GB or more. Tool calls, five thinking levels, pictures; one conversation at a time on two cards
(several at once where one GPU holds every expert; four more kept aside in RAM). Drafting with the model's own drafter
(0.4 GB) is on by default with one Tesla T4 and with every expert on an AMD GPU: on a 15-request coding / agent /
chat mix about +9 % writing speed on one T4 (UD-Q4_K_XL; answers may differ at near-ties), +4..+5 % on one T4 with the
one-T4 quant and +11 % on an RX 9070 XT with it (the same answers); off on an AMD card that keeps experts in RAM
(measured slower there) and on two cards.
The install, the settings and the limits: **[INKLING2-MINI.md](INKLING2-MINI.md)**; the engine itself:
[INKLING2.md](INKLING2.md).

## Qwen3.8-Flash-Next (saguaro-qfn)

**[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** (Qwen; 125 B parameters, 10 of 512 experts a
token; the [Qwen Community License 1.0](../LICENSE.qwen-community-1.0)) on an engine of its own (`saguaro-qfn`,
`engines/qfn`, from Strata), from [unsloth's GGUFs](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF):
`./setup.sh --model qwen3.8-flash-next`. This is the model as Qwen released it; Blackfrost-AI's CYBER-FROST fine-tune
is offered as a quant of the same engine (`--model cyber-frost`, every old id still resolving to it).

| Files | Size | Runs on |
| --- | ---: | --- |
| unsloth's [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (`qwen3.8-flash-next`, the default): the routed experts in Q4_K / Q5_K / Q6_K | 111 GB | Linux: NVIDIA from the V100 on, one GPU of 16 GB or more or up to four equal ones; AMD on one RDNA 3 / 4 GPU of 16 GB or more |
| unsloth's [Q8_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) (`qwen3.8-flash-next-q8_0`): every weight in 8 bits, the most accurate quant | 177 GB | the same |
| Blackfrost-AI's CYBER-FROST-3.8 in [peasantsmith's GGUF](https://huggingface.co/peasantsmith/CYBER-FROST-3.8-PS-GUFF) (`cyber-frost`): the fine-tune's one file, its Q5_K experts; the drafter is built from the NextN block inside it | 112.5 GB | the same |

- **What it needs:** about 96 GB of RAM beside the 16 GB card - the experts a card does not hold are cached in a
  pinned RAM tier of the RAM less 20 GB (`--resident-budget-gib`) and the rest is read from the SSD as tokens route
  them, so more VRAM and RAM is faster and the files want an NVMe. Contexts 32K-256K (65536 on one card, 262144 on a
  split: the K/V sits in RAM and only a window of it in VRAM, so a long context costs the cards little). Windows is
  refused: `saguaro-qfn` is not built there yet.
- **Several cards (NVIDIA):** up to four equal cards take the 48 layers in turn, each caching its own layers' experts;
  four "16 GB" sm_75 cards get the live 4x Tesla T4 server's own split and its prompt pipeline. `./saguaro.sh --check`
  prints the layout it would write for your cards, or the reason it does not fit, and says when a layout is not
  measured on these cards yet.
- **Drafting, pictures, several answers at once:** the Lamina MTP draft layer (0.8 GB) is downloaded and drafted with
  where it measures faster on your PC (`--calibrate`, `--speed-calibration`, `--drafting off`); the model's vision
  tower (its mmproj, 0.9 GB) is fetched and its reader built for these cards (`--no-vision` leaves it out);
  `--parallel 4` writes several answers at once - off by default on one 16 GB card, where it measured slower, and 2
  across several GPUs.

Measured on one RX 9070 XT (16 GB, gfx1201, ROCm 7.1) with a Ryzen 7 9800X3D and 96 GB of DDR5, the config the setup
writes (64K context, drafting on, a 71 GB RAM tier): 256-token greedy answers at 27.5-40.9 tokens/s and 8K-16K prompts
read at 524-1,079 tokens/s, a 45 s load. The same PC on Q8_0: answers at 14-15 tokens/s and prompts at 73-315 tokens/s
(about 50 GB of its experts read from the SSD). The whole table, the load's numbers and the KL against the T4 build:
[AMD_SAGUARO.md](AMD_SAGUARO.md#qwen38-flash-next-on-the-saguaro-qfn-engine).

Its settings: [SETTINGS.md](SETTINGS.md#qwen38-flash-next-saguaro-qfn); the install:
[SETUP.md](SETUP.md#what-the-first-run-does).

## Community quants of GLM-5.3-Flash

These also run on Saguaro:

| Model | Size | How | Notes |
| --- | ---: | --- | --- |
| [EXL3 3.05 bpw](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/3.05bpw) by turboderp | 125.3 GB | in the setup: `--model EXL3-3.05bpw` | NVIDIA, and AMD; tested on Linux, not measured against the FP8 model |
| [EXL3 4.05 bpw](https://huggingface.co/turboderp/GLM-5.3-Flash-exl3/tree/4.05bpw) by turboderp | 165.2 GB | in the setup: `--model EXL3-4.05bpw` | NVIDIA, and AMD; not measured against the FP8 model |

## Quality

A quant trades size for how close it stays to the original model, and each one is measured by whoever made it:

- **Qwen3.8-Flash-Next:** unsloth's UD-Q4_K_XL and Q8_0, the GSQ-RCO and Coder quants and CYBER-FROST are the community's own; their
  model cards say how they were made. UD-Q4_K_XL is the default and Q8_0 the closest to the original. A ~250 GB
  full-precision reference cannot run on these boxes, so each quant's number here is a task score on a fixed question
  set: run [tools/quality_score.py](../tools/quality_score.py) against each quant's server with the same set (your own
  file - no copyrighted question text ships) and the scores come out with a 95 % confidence interval.
- **GLM, DeepSeek and MiniMax Maya quants** are Project Maya's: their numbers are on each model's
  [card](https://huggingface.co/peasantsmith), the GLM ones in [MAYA-S](../bench/results/MAYA-S.md),
  [MAYA-S24](../bench/results/MAYA-S24.md), [MAYA-M](../bench/results/MAYA-M.md) and [MAYA-L](../bench/results/MAYA-L.md).
- **The engines:** a change that cannot be exact is checked against the model's own spread, where the engine can report
  it ([docs/DIVERGENCE.md](DIVERGENCE.md) says which changes are exact and which are not).
