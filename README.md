<h1 align="center">Saguaro</h1>

<p align="center"><b>Run the big open MoE models on the GPUs you already have.</b><br>
GLM-5.3-Flash · DeepSeek-V4.1-Flash · MiniMax-M3.1-Flash · Qwen3.8-Flash-Next · Hy4-Flash · Inkling 2 Mini<br>
NVIDIA and AMD · one server, one web UI, one API · nothing leaves your machine</p>

<p align="center">
<a href="https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/glm.svg" alt="GLM-5.3-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/glm-m-derisked.svg" alt="GLM-5.3-Flash Maya-M-Derisked downloads"></a>
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/deepseek.svg" alt="DeepSeek-V4.1-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/minimax.svg" alt="MiniMax-M3.1-Flash Maya downloads"></a>
</p>

<p align="center">
<a href="#get-started"><b>Get started</b></a> · <a href="#what-it-runs">Models</a> ·
<a href="#how-fast-is-it">Speed</a> · <a href="#what-you-get">What you get</a> ·
<a href="#what-you-need">What you need</a> · <a href="#documentation">Docs</a> · <a href="#credits">Credits</a>
</p>

Models of 100-750 B parameters usually need a datacenter. Saguaro runs them on a workstation with a few 16-24 GB
cards, or a single card and plenty of RAM: each model has an engine built for it that keeps the experts your
conversation uses most on the GPU, the next ones in RAM and the rest on the NVMe SSD, and moves them as you chat.

- **Your hardware, measured.** The setup checks your GPUs, CPU, RAM and SSD and picks the model, quant and layout
  that fit. NVIDIA and AMD are equals: the same features, tuned kernels for each (Turing tensor cores, Pascal's own
  paths, RDNA 3 / 4, CPU lanes from AVX1 up).
- **Elastic memory.** Context you do not use costs nothing: the KV cache grows with the conversation, and the expert
  pool gives way and takes the room back. Up to 1M tokens of context with GLM, DeepSeek and Qwen3.8-Flash-Next.
- **Conversations are kept.** GLM, DeepSeek, MiniMax and Qwen3.8-Flash-Next save each conversation as it goes and
  pick it up again after another chat or a restart, without reading the whole prompt again (Hy4-Flash and Inkling 2
  Mini when you name a folder for it).
- **Several chats at once** - up to 8 with GLM, DeepSeek, MiniMax and Qwen3.8-Flash-Next - for coding agents that
  run several sessions, or several people on one PC.

Saguaro is an independent fork that brings together [Project Maya](https://github.com/mw00/project-maya)'s engines
and [Strata](https://github.com/Niko1221/Strata)'s Qwen3.8-Flash-Next engine; [Credits](#credits) and
[NOTICE.md](NOTICE.md) say what comes from where.

## Get started

```sh
git clone https://github.com/ksanislo/saguaro.git && cd saguaro
./saguaro.sh
```

The first run checks the PC, asks which model you want (Enter takes the recommended one), downloads it, builds
everything once and **starts the model**. Then open **http://127.0.0.1:8080**.

| | |
| --- | --- |
| Start it again later | `./saguaro.sh` (starts right away, nothing is downloaded twice) |
| Set it up again (another model, other GPUs) | `./saguaro.sh --setup` |
| Pick a model yourself | `./setup.sh --model inkling-2-mini` ([every id](docs/MODELS.md#all-models-at-a-glance)) |
| See what would fit, without installing | `./saguaro.sh --check` |
| Measure your machine | `./saguaro.sh --bench` |
| Windows | `START-SAGUARO.bat` instead of `./saguaro.sh` ([docs/WINDOWS.md](docs/WINDOWS.md)) |

> [!NOTE]
> The start takes a few minutes: the engine pins most of the free RAM (all but about 6 GB) for its expert tier, so
> other programs get little RAM while Saguaro runs. Every setup option: [docs/SETUP.md](docs/SETUP.md).

## What it runs

What we run ourselves, before every release, on our machines: 4x Tesla T4 (Turing) with two AVX1 Xeons, an
RX 9070 XT (RDNA 4) with 96 GB of RAM, and a Tesla P40 (Pascal).

| Model | Size | Context | Pictures | Runs here on |
| --- | --- | --- | :---: | --- |
| **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** · Qwen | 125 B | up to 1M | yes | 4x Tesla T4 · RX 9070 XT · Tesla P40 |
| **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)** · zai-org | 321 B (18 B active) | up to 1M | yes | 4x Tesla T4 · RX 9070 XT (GPU self-tests) |
| **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** · DeepSeek | 748 B | up to 1M | yes | 4x Tesla T4 · AMD: compiles for HIP, not run on a card yet |
| **[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)** · MiniMax | 428 B (23 B active) | up to 1M | yes | 4x Tesla T4 · AMD: compiles for HIP, not run on a card yet |
| **[Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)** · Tencent | 220 B | 131K measured (1M offered) | yes | 4x Tesla T4 (four equal 16 GB cards) |
| **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** · Thinking Machines | 26 B | 131K | yes | 1-2 Tesla T4 · RX 9070 XT · Tesla P40 |

The engines also build for newer NVIDIA cards (Volta, RTX 20-50, data-center cards, up to 16 GPUs), more AMD GPUs
(RDNA 3, Strix Halo / Gorgon Halo) and Windows; users' reports are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
Every quant, its size, setup id and what it needs: **[docs/MODELS.md](docs/MODELS.md#all-models-at-a-glance)**.
Quality: each quant is measured against its original model ([docs/MODELS.md#quality](docs/MODELS.md#quality)).

## How fast is it?

Measured by us with `./saguaro.sh --bench` (three greedy 256-token answers, the median) unless the source says
otherwise. *Writing* = decode, *reading* = prompt prefill.

| Machine | Model · quant | Context | Writing | Reading | Source |
| --- | --- | ---: | ---: | ---: | --- |
| 4x Tesla T4 16 GB, 2x Xeon E5-2660 v2, 251 GB RAM | Qwen3.8-Flash-Next · UD-Q4_K_XL, MTP | 1M | **45.4 tok/s** | 953 tok/s (8K prompt) | [bench](docs/BENCHMARKS.md#measured-on-saguaro) |
| same | Qwen3.8-Flash-Next · Q8_0, MTP | 1M | 26.4 tok/s | 632 tok/s (8K) | [bench](docs/BENCHMARKS.md#measured-on-saguaro) |
| same | GLM-5.3-Flash · Maya-L IQ3_S, MTP | 1M | 17.3 tok/s | 364 tok/s (8K) | [bench](docs/BENCHMARKS.md#measured-on-saguaro) |
| same, clocks locked | Hy4-Flash · Maya-S | 131K | ~32 tok/s | ~590 tok/s (10K) | [HY4-FLASH.md](docs/HY4-FLASH.md#speed) |
| 2x Tesla T4 (of the same machine) | Inkling 2 Mini · UD-Q4_K_XL, `--tp 2` | 128K | **72.3 tok/s** | 1456 tok/s (8K) | [bench](docs/BENCHMARKS.md#measured-on-saguaro) |
| 1x Tesla T4 (of the same machine) | Inkling 2 Mini · UD-Q4_K_XL | 32K | ~40 tok/s | ~840 tok/s (8K) | [INKLING2-MINI.md](docs/INKLING2-MINI.md#speed) |
| RX 9070 XT 16 GB, Ryzen 7 9800X3D, 96 GB RAM | Inkling 2 Mini · UD-Q4_K_XL | 32K | ~71 tok/s | ~1670 tok/s (8K) | [INKLING2-MINI.md](docs/INKLING2-MINI.md#speed) |
| same | Qwen3.8-Flash-Next · UD-Q4_K_XL, MTP | 64K | 27.5-40.9 tok/s | 524 tok/s (8K) | [AMD_SAGUARO.md](docs/AMD_SAGUARO.md#qwen38-flash-next-on-the-saguaro-qfn-engine) |
| same | Qwen3.8-Flash-Next · Q8_0, MTP | 256K | 15.0 tok/s | 418 tok/s (8K) | [bench](docs/BENCHMARKS.md#measured-on-saguaro) |
| Tesla P40 24 GB, 32 GB RAM | Qwen3.8-Flash-Next · GSQ-RCO IQ3_S, MTP | 256K | 17.8 tok/s | 411 tok/s (8K) | [bench](docs/BENCHMARKS.md#measured-on-saguaro) |

**Several chats at once** (4x Tesla T4, Qwen3.8-Flash-Next UD-Q4_K_XL; total while each chat writes about 400 tokens,
prompt reading included): 37.3 tok/s with one chat, 61.1 with two, **95.0 with four**
([docs/BENCHMARKS.md](docs/BENCHMARKS.md#measured-on-saguaro)).

A token is about ¾ of a word. Run `./saguaro.sh --bench` on your machine and share the result in an
[issue](https://github.com/ksanislo/saguaro/issues); every figure we and users have measured:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## What you get

| | |
| --- | --- |
| **Web chat** | Several chats answering at once, kept in your browser (search, pins, folders, per-chat instructions), thinking levels Off / Low / High / Max, pictures, edit and regenerate, HTML previews. The **Models** page lists every model set up on the machine, switches between them and edits each one's engine settings. |
| **Monitor** | A live page of the model and your hardware: speeds, where the experts live (VRAM / RAM / SSD), what fills each GPU's memory, the conversations, the requests. |
| **API** | OpenAI-compatible at `http://127.0.0.1:8080/v1` (plus the [Responses API](docs/RESPONSES.md)) and Anthropic's at `/v1/messages`, with tool calls streamed as the model writes them - ready for coding agents. |
| **`saguaro top`** | The Monitor in a terminal, btop-style, from truecolor down to a plain VT100. It reads the server's own figures, so it never wakes an unloaded model ([docs/MONITOR.md](docs/MONITOR.md)). |
| **Updates** | The dashboard says when a new version is out; its **Update** button pulls it, recompiles only what changed and starts the same model again. By hand: `git pull`, then `./saguaro.sh`. |

Point a client at it:

```sh
# OpenAI-style clients
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
# Claude Code and other Anthropic clients
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
# from another device: listen on the network, always with a key
./saguaro.sh --setup --host 0.0.0.0 --api-key <secret>
```

<details>
<summary><b><code>./saguaro.sh top</code> on our 4x Tesla T4 machine</b> (Qwen3.8-Flash-Next, two agent chats writing)</summary>

```text
saguaro-top Saguaro 1.2.4-pre                                                                          [ Writing · 2   ]
Qwen3.8 Flash Next · UD-Q4_K_XL · 4 × Tesla T4 · PCIe Gen3 x16

DECODE · TOK/S                                              PREFILL · TOK/S
 49.6                                                       0.0        
 2 chats · peak   107 · all chats   32.6                    last   70.8 · peak  134k

 GPU   LAYERS MEMORY             USED GB LOAD  POWER W   TEMP PCIe MB/s
 GPU 0  0-10   ████████████████ 15.7/16.0  40% 70.9/70    58°C         2
 GPU 1  11-23  ████████████████ 15.7/16.0  42% 50.4/70    63°C         2
 GPU 2  24-35  ████████████████ 15.7/16.0  36% 44.6/70    55°C         1
 GPU 3  36-47  ████████████████ 15.7/16.0  61% 66.9/70    61°C       288

 EXPERTS  67.9% VRAM ████████████████████████████████████████████████   61.2 tok/s ·  12.1 ms/tok RAM ·   0.0 tok/s SSD
 CONTEXT  19.3% 1.62M/8.39M █████████████████████░░░░░░░░░░░░░░░░░░░░░░  300k VRAM 1.32M RAM 2.22M parked ×9  4.56M free
```

The full frame and every key and option: [docs/MONITOR.md](docs/MONITOR.md#what-it-looks-like).
</details>

More on each of these: **[docs/USING.md](docs/USING.md)**.

## What you need

| | |
| --- | --- |
| **GPU** | NVIDIA (Volta and newer; Pascal with its own kernels) or AMD RDNA 3 / 4 with ROCm 7 - one card or several. More VRAM is faster. |
| **RAM** | More keeps more experts close. Qwen3.8-Flash-Next on one 16 GB card wants about 96 GB. |
| **Disk** | A fast **NVMe SSD** with room for the model: from 18 GB (Inkling 2 Mini) to ~350 GB (DeepSeek Maya-S) and more ([sizes](docs/MODELS.md#all-models-at-a-glance)). Not a hard disk. |
| **System** | Linux x86-64 or Windows 10 / 11 (GLM, DeepSeek and MiniMax); the GPU driver, CUDA 12.x or ROCm, g++, Python 3.10+. |

The setup checks all of this, prints the exact command for anything missing and installs nothing system-wide.
Details per platform: [what you need](docs/SETUP.md#what-you-need) · [AMD](docs/AMD_SAGUARO.md) ·
[Windows](docs/WINDOWS.md) · [Mac (GLM-5.3-Flash on Metal)](docs/METAL.md) · [Intel Arc](docs/INTEL_ARC.md).

## Something went wrong?

Run **`./saguaro.sh --report`** (Windows: `START-SAGUARO.bat --report`) right after a slow answer or an error and
attach the `saguaro-report.txt` it writes to a [GitHub issue](https://github.com/ksanislo/saguaro/issues). It holds
your hardware, your setup and the engine's speed lines; nothing is sent anywhere by itself. Common fixes:
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Documentation

| | |
| --- | --- |
| [USING.md](docs/USING.md) | the browser, the APIs, thinking, pictures, remote access |
| [MODELS.md](docs/MODELS.md) | every model's quants, files, options and quality |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | our measurements and users' reports |
| [SETUP.md](docs/SETUP.md) · [SETTINGS.md](docs/SETTINGS.md) | every setup option · every engine setting |
| [MONITOR.md](docs/MONITOR.md) | `saguaro top` |
| [AMD_SAGUARO.md](docs/AMD_SAGUARO.md) · [WINDOWS.md](docs/WINDOWS.md) · [METAL.md](docs/METAL.md) | platforms |
| [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | build failures, Windows memory fixes, interrupted downloads |
| [CONTRIBUTING.md](CONTRIBUTING.md) | speed reports, bug reports and pull requests are welcome |

## Credits

Saguaro is free and open source under the [MIT License](LICENSE). It is built on
[Project Maya](https://github.com/mw00/project-maya) (created and led by Peasant Smith) and
[Strata](https://github.com/Niko1221/Strata), with [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp),
[exllamav3](https://github.com/turboderp-org/exllamav3) and [beellama.cpp](https://github.com/Anbeeld/beellama.cpp);
each model keeps its own licence. [NOTICE.md](NOTICE.md) has the notices.

<details>
<summary><b>Full credits and licences</b></summary>

- **Saguaro is built on [Project Maya](https://github.com/mw00/project-maya)** (created and led by Peasant Smith,
  [@mw00](https://github.com/mw00)) **and [Strata](https://github.com/Niko1221/Strata)** (MIT) - see
  [NOTICE.md](NOTICE.md) for the notices and what is kept for compatibility. The engines for GLM-5.3-Flash,
  DeepSeek-V4.1-Flash and MiniMax-M3.1-Flash, the Maya quants and the server come from Project Maya; the
  Qwen3.8-Flash-Next engine (`engines/qfn`) from Strata. The upstream README credits its people: Project Maya is
  created and led by Peasant Smith ([@mw00](https://github.com/mw00), [X](https://x.com/PeasantSmith)), with
  [@needmorevram](https://github.com/needmorevram) ([X](https://x.com/needmorevram)) as co-maintainer (DFlash2
  drafting, EXL3 support, KV streaming, conversation checkpoints, the layer-split search, the expert profile and the
  CPU expert kernels, and for `saguaro-ds4` the 3.5-bit EXL3 option, tensor parallel over 4 / 8 GPUs and the threaded
  expert-cache swaps #276) - thanks also to upstream's contributors
  ([mw00/project-maya](https://github.com/mw00/project-maya/graphs/contributors)).
- **Engine lineage: [Strata](https://github.com/Niko1221/Strata)** (MIT License, Copyright (c) 2026 Niko1221 and the
  Strata contributors): the engine started from Strata's and was rewritten for GLM-5.3-Flash (the expert tiers across
  VRAM, RAM and SSD, the layer split, MTP decoding), and its server and dashboard grew from Strata's; `engines/qfn` is
  Strata's current Qwen engine. **And on
  [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT License, Copyright (c) 2023-2026 The ggml
  authors): the quantization formats, the CPU dot products and the prompt path's MMQ kernels, built from a pinned
  commit (`third_party/ggml/LICENSE`).
- **Started from [Strata](https://github.com/Niko1221/Strata)** (MIT License, Copyright (c) 2026 Niko1221 and the Strata
  contributors).
- **EXL3 support** follows [exllamav3](https://github.com/turboderp-org/exllamav3)'s format, codebooks, CPU expert
  kernel and tensor-core decoding of a tile (MIT License, Copyright (c) 2025 Turboderp;
  `third_party/exllamav3/LICENSE`).
  **The DFlash2 drafter's
  forward** follows [beellama.cpp](https://github.com/Anbeeld/beellama.cpp)'s (MIT License, Copyright (c) 2023-2026
  The ggml authors, Anbeeld; `third_party/beellama.cpp/LICENSE`).
- The models: [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) by zai-org (MIT); the Maya quants and the
  image encoder file are made from zai-org's released weights and keep its license.
  [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) by DeepSeek (MIT); the Maya
  quant, its Engram tables and the drafter are made from DeepSeek's released weights and keep its license; the vision
  tower comes from DeepSeek's checkpoint, the GGUF option from
  [unsloth's GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF), the EXL3 options are
  LibertAIDAI's ([2.9](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) and
  [3.5 bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw)). The optional DFlash2 drafter
  ([GLM-5.3-Flash-DFlash2-GGUF](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF) by Anbeeld) is CC BY-NC-ND
  4.0, non-commercial use only, and is downloaded only when you choose it.
  [Qwen3.8-Flash-Next](https://huggingface.co/Qwen) by the Qwen team (CYBER-FROST's GGUF by peasantsmith): Qwen
  Community License 1.0 ([LICENSE.qwen-community-1.0](LICENSE.qwen-community-1.0)); MiniMax M3.1 under its Community
  License ([LICENSE.minimax-m31](LICENSE.minimax-m31)).
  [Hy4-Flash](https://huggingface.co/tencent/Hy4-flash) by Tencent (its GGUF quants by peasantsmith): Tencent Hy
  License ([LICENSE.hy4-flash](LICENSE.hy4-flash));
  [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines
  ([unsloth's GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)): Apache 2.0. Their
  engines, `saguaro-hy4` and `saguaro-ik2`, are Project Maya's (v1.1.72), built here for Turing cards and AVX1 CPUs.
- The dashboard's font: Outfit (SIL Open Font License 1.1, `serve/web/fonts/OFL.txt`); its icons:
  [Lucide](https://lucide.dev) (ISC License, `serve/web/LICENSE.lucide.txt`); its UI library:
  [Preact](https://preactjs.com) (MIT License) with [htm](https://github.com/developit/htm) (Apache License 2.0),
  bundled in `serve/web/preact.js` with their notices.
- Saguaro is open source under the [MIT License](LICENSE); the notices of Project Maya, Strata, ggml, exllamav3 and
  beellama.cpp stay with every copy.

</details>
