<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner-dark.svg">
    <img src="docs/media/banner-light.svg" width="640" alt="Saguaro - big MoE models on the GPUs you already have">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/ksanislo/saguaro/releases"><img src="https://img.shields.io/github/v/release/ksanislo/saguaro?color=f2643c" alt="release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-e8508a" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/NVIDIA-CUDA-76b900" alt="NVIDIA CUDA">
  <img src="https://img.shields.io/badge/AMD-ROCm-ed1c24" alt="AMD ROCm">
  <img src="https://img.shields.io/badge/Apple-Metal-999999" alt="Apple Metal">
</p>

<p align="center">
  GLM-5.3-Flash · DeepSeek-V4.1-Flash · MiniMax-M3.1-Flash · Qwen3.8-Flash-Next · Hy4-Flash · Inkling 2 Mini<br>
  One gaming GPU or a multi-card server: what doesn't fit in VRAM runs from RAM and SSD. Keep your AI fully local.
</p>

<br>

| **Fits the machine you have** | **Elastic memory** |
| :-- | :-- |
| The setup measures your GPUs, RAM and SSD and picks the model, quant and layout. NVIDIA and AMD are equals, with kernels tuned for each. | Experts live in VRAM, then RAM, then NVMe, and move as you chat. Context you don't use costs nothing - up to 1M tokens. |
| **Serves many at once** | **One server, many users** |
| Built for multi-user serving: several conversations decode together, each with its own priority (your chat goes first, background agents yield), and every one is saved and resumed where it left off. One model, a whole team or a fleet of agents, as many at once as your memory holds. | Web chat, a live Monitor in the browser and the terminal, and OpenAI- and Anthropic-compatible APIs with tool calls, serving many clients at once with fair scheduling and per-request priority. |

## Quick start

```sh
git clone https://github.com/ksanislo/saguaro.git && cd saguaro
./saguaro.sh          # checks the PC, fetches the model files, builds, starts
```

Then open **http://127.0.0.1:8080**. Windows: `START-SAGUARO.bat`. Options: [setup guide](docs/SETUP.md).

## Speed, measured by us

| Machine | Model · quant | Context | Writing | Reading |
| :-- | :-- | --: | --: | --: |
| 4x Tesla T4, 2x Xeon E5-2660 v2 | Qwen3.8-Flash-Next · UD-Q4_K_XL | 1M | **45.4 tok/s** | 953 tok/s |
| 4x Tesla T4, 2x Xeon E5-2660 v2 | GLM-5.3-Flash · Maya-L IQ3_S | 1M | **17.3 tok/s** | 364 tok/s |
| 2x Tesla T4 | Inkling 2 Mini · UD-Q4_K_XL | 128K | **72.3 tok/s** | 1456 tok/s |
| RX 9070 XT 16 GB, 96 GB RAM | Qwen3.8-Flash-Next · UD-Q4_K_XL | 64K | **27.5-40.9 tok/s** | 524 tok/s |
| Apple M2 Max, 32 GB unified memory | Qwen3.8-Flash-Next · GSQ-RCO IQ3_S | 256K | **10.5 tok/s** | 169 tok/s |

<sub>`./saguaro.sh --bench` style: greedy 256-token answers, an 8K-token prompt. Four chats at once on the 4x T4 with
Qwen3.8-Flash-Next: 95 tok/s together. Every figure, ours and users': [BENCHMARKS.md](docs/BENCHMARKS.md).</sub>

## Runs here on

| | 4x Tesla T4 | RX 9070 XT | Tesla P40 | Apple M2 Max 32 GB |
| :-- | :-: | :-: | :-: | :-: |
| Qwen3.8-Flash-Next | ✓ | ✓ | ✓ | ✓ |
| Inkling 2 Mini | ✓ | ✓ | ✓ | |
| GLM-5.3-Flash | ✓ | self-tests | | |
| DeepSeek-V4.1-Flash · MiniMax-M3.1-Flash · Hy4-Flash | ✓ | | | |

<sub>Our test machines, run before every release. The engines also build for other NVIDIA and AMD cards and Windows -
see [what you need](docs/SETUP.md#what-you-need) and the [models](docs/MODELS.md).</sub>

<details>
<summary><b>See it run</b> - <code>./saguaro.sh top</code> on the 4x T4</summary>

```text
Qwen3.8 Flash Next · UD-Q4_K_XL · 4 × Tesla T4 · PCIe Gen3 x16

DECODE · TOK/S                                              PREFILL · TOK/S
 49.6                                                       0.0
 2 chats · peak   107 · all chats   32.6                    last   70.8 · peak  134k

 GPU   LAYERS MEMORY             USED GB LOAD  POWER W   TEMP PCIe MB/s
 GPU 0  0-10   ████████████████ 15.7/16.0  40% 70.9/70    58°C         2
 GPU 1  11-23  ████████████████ 15.7/16.0  42% 50.4/70    63°C         2
 GPU 2  24-35  ████████████████ 15.7/16.0  36% 44.6/70    55°C         1
 GPU 3  36-47  ████████████████ 15.7/16.0  61% 66.9/70    61°C       288

 EXPERTS  67.9% VRAM ████████████████████████████████████████   61.2 tok/s ·  12.1 ms/tok RAM ·   0.0 tok/s SSD
```
</details>

---

<p align="center">
  <a href="docs/USING.md">Using it</a> ·
  <a href="docs/MODELS.md">Models</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/SETUP.md">Setup</a> ·
  <a href="docs/SETTINGS.md">Settings</a> ·
  <a href="docs/AMD_SAGUARO.md">AMD</a> ·
  <a href="docs/WINDOWS.md">Windows</a> ·
  <a href="docs/METAL.md">Mac</a> ·
  <a href="docs/TROUBLESHOOTING.md">Help</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

<p align="center"><sub>
  Built on <a href="https://github.com/mw00/project-maya">Project Maya</a> and <a href="https://github.com/Niko1221/Strata">Strata</a>.
  MIT licensed; each model keeps its own licence. Notices: <a href="NOTICE.md">NOTICE.md</a>.<br>
  <sub>GitHub's contributors list includes the Project Maya and Strata authors whose code Saguaro builds on: it records their authorship of that code, not involvement with or endorsement of Saguaro, which is an independent project they do not officially support.</sub>
</sub></p>

<details>
<summary><sub>Full credits and licences</sub></summary>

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
