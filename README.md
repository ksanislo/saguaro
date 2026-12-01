<h1 align="center">Saguaro</h1>

<p align="center"><b>GLM-5.3-Flash (321 B), DeepSeek-V4.1-Flash-1017 (748 B), MiniMax-M3.1-Flash (428 B),
Qwen3.8-Flash-Next, Hy4-Flash (220 B) and Inkling 2 Mini (26 B) on your own GPUs</b><br>
private and fast · one server and one web UI for every engine · several chats at once · up to 16 GPUs ·
AMD and Windows too · chat, pictures, OpenAI- and Anthropic-compatible API</p>

<p align="center">
<a href="https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/glm.svg" alt="GLM-5.3-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-M-Derisked-IQ2_S-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/glm-m-derisked.svg" alt="GLM-5.3-Flash Maya-M-Derisked downloads"></a>
<a href="https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/deepseek.svg" alt="DeepSeek-V4.1-Flash Maya downloads"></a>
<a href="https://huggingface.co/peasantsmith/MiniMax-M3.1-Flash-Maya-GGUF"><img src="https://raw.githubusercontent.com/mw00/project-maya/badges/minimax.svg" alt="MiniMax-M3.1-Flash Maya downloads"></a>
</p>

<p align="center">
<a href="#quick-start"><b>Install</b></a> · <a href="#the-models">Models</a> ·
<a href="#how-fast-is-it">Speed</a> · <a href="#using-it">Using it</a> · <a href="#what-you-need">What you need</a> ·
<a href="#something-went-wrong">Help</a> · <a href="#credits">Credits</a>
</p>

Models this size usually need a datacenter. Saguaro runs them on the hardware you already have - each model has
an engine built for it, which keeps the experts your conversation uses most on the GPU, the next ones in RAM and
the rest on your NVMe SSD, and moves them as you chat. It measures your GPUs, CPU, RAM and SSD and tunes itself
to them; one server, one dashboard and one API sit in front of every engine. Nothing leaves your machine.

Saguaro is an independent fork: it unites [Project Maya](https://github.com/mw00/project-maya)'s engines
(GLM / DeepSeek / MiniMax / Hy4 / Inkling) and Strata's Qwen3.8-Flash-Next engine (`engines/qfn`) - the
[Credits](#credits) and [NOTICE.md](NOTICE.md) say exactly what comes from where - and tunes the whole thing for the
hardware people actually have: NVIDIA from Pascal (Tesla P40) and Turing (Tesla T4) to the newest RTX cards, AMD
RDNA 3 and 4 (RX 9070 XT), one card or several, and CPUs from AVX1 up.

- **One server, one web UI, six model families:** every engine behind the same dashboard, monitor and API; the
  Models page switches between them.
- **For one card up to four:** Qwen3.8-Flash-Next writes 45 tokens/s on four Tesla T4s (UD-Q4_K_XL) and 17.8 on a
  single Tesla P40 (IQ3_S); the table below has each model's one- and multi-card figures, and
  [real users' numbers are in docs/BENCHMARKS.md](docs/BENCHMARKS.md#how-fast-is-it).
- **Several chats at once:** up to 8 answered together with GLM-5.3-Flash, DeepSeek-V4.1-Flash,
  MiniMax-M3.1-Flash and Qwen3.8-Flash-Next - for agents that run several sessions, or several people on one PC.
- **Elastic VRAM:** the expert tiers stretch over every card, RAM and the SSD - the setup measures them and picks
  the split; give a model more or less of the pool without touching the model files.
- **Long context:** up to 1M tokens with GLM-5.3-Flash, DeepSeek-V4.1-Flash and Qwen3.8-Flash-Next on a few consumer
  cards; most models we add get there too.
- **Kernels for the card you have:** tensor-core paths written for Turing (T4, RTX 20), Pascal's own paths (P40,
  GTX 10), RDNA 3 / 4 paths, and CPU lanes that run on AVX1 as well as AVX2 and AVX-512.
- **Fast:** up to 149 tokens/s on two RTX 5090s and an RTX 4090, 30+ on a single RTX 5090.
  [Real numbers from real users](docs/BENCHMARKS.md#how-fast-is-it).
- **Plugs into your tools:** OpenAI- and Anthropic-compatible API with tool calls, ready for coding agents.
- **Everything in the box:** a chat and a live monitor in the browser, pictures, thinking levels, a one-command
  setup.

## Quick start

```sh
git clone https://github.com/ksanislo/saguaro.git && cd saguaro
./saguaro.sh
```

The first run checks the PC, asks which model you want, downloads it, builds everything once and **starts the
model**. Then open `http://127.0.0.1:8080`. The same command starts it again right away later;
`./saguaro.sh --setup` sets it up again (another model, other GPUs). `./setup.sh` is the same command. Windows:
`START-SAGUARO.bat` instead. More in [Install](#install).

## <a name="the-models"></a><a name="deepseek-v41-flash-1017-new"></a><a name="minimax-m31-flash-new"></a>Supported models

The setup recommends a quant for your PC; to pick one yourself, give its setup id:
`./setup.sh --model glm-maya-s24`. How the Maya tiers are named, and what every quant needs:
[docs/MODELS.md](docs/MODELS.md#how-the-quants-are-named).

| Model | Engine | Quants (default marked) | Size | Needs | NVIDIA | AMD | Pictures | --model id |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **[GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)**<br><sub>zai-org · MIT · 321 B, 18 B active · up to 1M context</sub> | `saguaro-glm` | **Maya-S** (default) · Maya-S24 · Maya-XS · Maya-M · Maya-M-Derisked · Maya-L · turboderp's EXL3 3.05 / 4.05 bpw | 73.4-156.3 GB (Maya) · 125.3 / 165.2 GB (EXL3) | one GPU or more; the memory pool (VRAM + RAM) picks the tier | V100 / RTX 20 and newer, up to 16 cards | builds and runs; its GPU self-tests pass on an RX 9070 XT | yes | `glm-maya-s` / `-s24` / `-xs` / `-m` / `-m-derisked` / `-l` · `EXL3-3.05bpw` / `EXL3-4.05bpw` |
| **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)**<br><sub>DeepSeek · MIT · 748 B · up to 1M context</sub> | `saguaro-ds4` | **Maya-S** (default) · Maya-XS · unsloth's GGUFs · LibertAIDAI's EXL3 2.9 / 3.5 bpw · orcarouter's abliterated (`--ds4-quant`) | 277 / 340 GB (Maya, with the Engram tables) | about 230 GB of VRAM + RAM hold it all; with less, the experts that do not fit are read from the SSD | V100 and newer; Linux and Windows | the engine compiles for HIP (gfx1201 checked); it has not run on an AMD GPU yet | yes, with the GGUFs (EXL3: RTX 30 / A100 on) | `deepseek-maya-s` / `-xs` |
| **[MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)**<br><sub>MiniMax · [MiniMax Community License](LICENSE.minimax-m31) · 428 B, 23 B active · up to 1M context</sub> | `saguaro-mm3` | Maya-XS · Maya-S · Mia-AiLab's EXL3 3.5 bpw (no fixed default: the setup recommends by this PC's memory) | 93 / 122 GB (Maya) · 197 GB (EXL3) | about 250 GB of VRAM + RAM hold it all; the experts that do not fit are computed on the CPU | V100 and newer; Linux and Windows | the engine compiles for HIP (gfx1201 checked); it has not run on an AMD GPU yet | yes | `minimax-maya-xs` / `-s` · `MiniMax-M3.1-Flash` |
| **[Hy4-Flash](https://huggingface.co/tencent/Hy4-flash)**<br><sub>Tencent · [Tencent Hy License](LICENSE.hy4-flash) · 220 B · one conversation at a time</sub> | `saguaro-hy4` | **Maya-S** (default; measured size) · Maya-XS · Maya-M · Maya-L - every size beside one shared 63.4 GB n-gram table | 44.8-89.5 GB + the 63.4 GB table | made for four equal 16 GB cards: Maya-S on 4x Tesla T4 writes ~32 tokens/s (clocks locked) | V100 and newer, Linux; four equal 16 GB cards get the layout measured on 4x Tesla T4 | its engine has not run on an AMD GPU; the setup does not offer it there | yes - measured on 4x T4 (FP16 path) | `hy4-flash-maya-s` / `hy4-flash-maya-xs` / `hy4-flash-maya-m` / `hy4-flash-maya-l` |
| **Ling-3.2-air**<br><sub>inclusionAI · MIT · 512 experts a layer, 8 a token · up to 256K context · one answer at a time</sub><br><sub>its engine `saguaro-ling` builds and is in the default CUDA build; on AMD its HIP compile has never been run, so there the setup stops on it in one line before it builds or downloads anything</sub> | `saguaro-ling` | **Maya-S** (default; the size measured upstream) · Maya-M · Maya-L - Project Maya's GGUF quants, read in place (no pack) | 36.9 / 46.0 / 59.2 GB | the memory pool (VRAM + RAM) picks the size: ~48 GB holds Maya-S at its full 262K; the experts that do not fit are computed from RAM, the rest read from the SSD (the split measured once on this PC) | Pascal (sm_61) and newer - second class there: the engine's FP32 / DP4A kernels (a CPU without AVX2 takes the lane's AVX1 rows); one card or several (the layers split); Linux and Windows | not offered on AMD yet (the engine builds for NVIDIA; its HIP compile has never been run) | yes (its 0.9 GB vision file; the engine borrows VRAM only while a picture is read) | `ling-3.2-air-maya-s` / `-m` / `-l` · `ling-3.2-air` (a GGUF of your own: `--model-dir`) |
| **[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)**<br><sub>Thinking Machines · Apache 2.0 · 26 B · reads pictures · one conversation at a time</sub> | `saguaro-ik2` | unsloth's UD-Q4_K_XL | 18.3 GB with its vision tower | one or two 16 GB cards: ~40 tokens/s on one Tesla T4, ~51 on two, ~71 on an RX 9070 XT (measured) | NVIDIA from 8 GB cards (V100 / T4 / RTX 20 and newer); one or two cards | builds and runs on one AMD RDNA 3 / 4 GPU of 12 GB or more (measured on an RX 9070 XT) | yes | `inkling-2-mini` |
| **[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)**<br><sub>Qwen · [Qwen Community License 1.0](LICENSE.qwen-community-1.0) · 125 B, 10 of 512 experts a token · reads pictures</sub> | `saguaro-qfn`<br><sub>Strata's engine</sub> | **UD-Q4_K_XL** (default) · Q8_0 · GSQ-RCO IQ3_S · Coder IQ1_M · Blackfrost-AI's CYBER-FROST-3.8 Q5_K_M (its fine-tune, a quant of its own) | 111 / 177 GB (Q4 / Q8_0) · 112.5 GB (CYBER-FROST) | one 16 GB card with ~96 GB of RAM, or up to four equal NVIDIA cards; Linux | V100 and newer, Pascal too (measured on a Tesla P40); one card of 16 GB+, or up to four equal ones taking the 48 layers in turn | runs on one RDNA 3 / 4 card of 16 GB+ with ~96 GB of RAM (measured on an RX 9070 XT); not built for Windows | yes (the tower's reader is built for your cards; no AMD picture run measured yet) | `qwen3.8-flash-next` / `-q8_0` · `cyber-frost` |

The setup recommends, with no model set up yet: Inkling 2 Mini on one or two NVIDIA cards under 24 GB or one
16-23 GB AMD RDNA 3 / 4 GPU; Hy4-Flash on four equal 16 GB cards; on other AMD PCs, GLM-5.3-Flash in the largest
quant that fits VRAM + RAM. `./saguaro.sh --check` prints the layout it would write for your cards, or the reason it
does not fit. CYBER-FROST-3.8 is Blackfrost-AI's fine-tune of Qwen3.8-Flash-Next, run by the same engine as a quant
of its own (`--model cyber-frost`; its old ids resolve to it). Beside Project Maya's quants of GLM, DeepSeek, MiniMax and Hy4, the
setup offers community-provided ones of most models - **each model's files, drafters, pictures and options:
[docs/MODELS.md](docs/MODELS.md).**

## Quality

A quant trades size for how close it stays to the original model, and each one is measured by whoever made it:
the Maya quants' numbers are on each model's Hugging Face card, and Saguaro scores its own fixed question set with
[tools/quality_score.py](tools/quality_score.py). How every family is measured, the Maya bench results and the
engine-divergence checks: [docs/MODELS.md](docs/MODELS.md#quality).

## How fast is it?

Real machines measured by users, most with `./saguaro.sh --bench` (decode: three greedy 256-token answers; prefill:
an 8K-token prompt unless the row says otherwise). Share yours: `--bench`, then `--report`, in a
[GitHub issue](https://github.com/ksanislo/saguaro/issues). The tables - every machine per model, Saguaro's own
measurements and the several-chats figures - are in
**[docs/BENCHMARKS.md](docs/BENCHMARKS.md#how-fast-is-it)**: up to 148.6 tokens/s writing an answer
(GLM-5.3-Flash on 2x RTX 5090 + an RTX 4090), 184.2 with DeepSeek-V4.1-Flash on 8x RTX 5090 and `--parallel 4`,
45.4 for Qwen3.8-Flash-Next on four Tesla T4s, and ~72 for Inkling 2 Mini on two T4s with `--tp 2`. A token is
about ¾ of a word, and the speed holds as a conversation grows.

## <a name="saguaro-top"></a>In the terminal: `./saguaro.sh top`

The same Monitor figures without a browser: `./saguaro.sh top` (`saguaro.py --top`,
`START-SAGUARO.bat top`) is a btop-style terminal view of the running model - and since it reads
the server's own `/metrics` and `/health` (its port and key from the run config, or `--url` /
`--key`), it never wakes an unloaded model. It fits itself to your terminal: truecolor where
`COLORTERM` says so, else 256 colours, else 16, else none; braille graphs, else blocks, else
ASCII - all the way down to a plain VT100 with `--vt100`. Keys: `q` quit, `c` colours, `g`
graph, `p` pause, `?` help. `--once` prints one frame and exits (for logs and tests), `--plain`
writes one plain frame per interval; on a llama-swap host point it at the engine's own port,
not the swap's. Every option: [docs/MONITOR.md](docs/MONITOR.md).

```text
saguaro-top Saguaro 1.2.4-pre                                                                          [ Writing · 2   ]
Qwen3.8 Flash Next · UD-Q4_K_XL · 4 × Tesla T4 · PCIe Gen3 x16

DECODE · TOK/S                                              PREFILL · TOK/S
 49.6                                                       0.0        
 2 chats · peak   107 · all chats   32.6                    last   70.8 · peak  134k
                                                            ⡐⠒⠊⠊⠉⠉⠉⠢⢂⠤⣀⢁⡠⠤⢄⢄⠔⠉⠑⠒⠒⠉⠉⠔⢂⠤⠤⡈⠒⠑⠑⠒⠤⠤⠊⠑⠒⠒⠑⠑⠒⢂⠤⠤⠤⠒⠉⠉⠑⠉⠑⠊⠉⠑⠢⠤⡠⠤⠤⡐
                                                                                          ⢄⣀⣀⣀⣀⠤⠢⢄⣀⣀⣀⣀⣀⣀⡈⠒⠒⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⡠⠤⢄
 Time/token   16.3  VRAM hit   98.4%  MTP kept  30/66   Requests    743

 NOW   Writing  2  Reading  0  Queued  0
 thinking N #11   "Read ./PLAN-u84a-merge.md (and ./ref/ if present) and carry it…   21.7 ░░░░░░░░░░   136/32.0k    0:11
 thinking N #10   "Read ./REVIEW-BRIEF.md and carry it out. The plan is ./PLAN-ds…   27.9 ░░░░░░░░░░    46/32.0k    0:06

 STATE    P #ID   CONVERSATION                                                TURNS    CTX     CACHE   OUT  TOK/S   TIME
 thinking N #11   "Read ./PLAN-u84a-merge.md (and ./ref/ if present) and car…     6   334k   0.4+3.6   136   21.7   0:11
 thinking N #10   "Read ./REVIEW-BRIEF.md and carry it out. The plan is ./PL…    42   105k   0.4+0.9    46   27.9   0:06
 Idle     - #5    "Read ./PLAN-u84a-merge.md (and ./ref/ if present) and car…   338   328k   0.4+3.5   448      -     2m
 Idle     - #4    "Read ./PLAN-ds4-elastic.md (and ./ref/ if present) and ca…   153   260k   0.4+2.7   469      -    30m
 Idle     - #9    "Read ./REVIEW-BRIEF.md and carry it out. The plan is ./PL…    51   121k   0.4+1.0   440      -    47m
  +5 more conversations

 GPU   LAYERS MEMORY             USED GB LOAD  POWER W   TEMP PCIe MB/s
 GPU 0  0-10   ████████████████ 15.7/16.0  40% 70.9/70    58°C         2
 GPU 1  11-23  ████████████████ 15.7/16.0  42% 50.4/70    63°C         2
 GPU 2  24-35  ████████████████ 15.7/16.0  36% 44.6/70    55°C         1
 GPU 3  36-47  ████████████████ 15.7/16.0  61% 66.9/70    61°C       288
 All           ████████████████ 62.9/64.0   45%  233/280   63°C       293

 EXPERTS  67.9% VRAM ████████████████████████████████████████████████   61.2 tok/s ·  12.1 ms/tok RAM ·   0.0 tok/s SSD
 CONTEXT  19.3% 1.62M/8.39M █████████████████████░░░░░░░░░░░░░░░░░░░░░░  300k VRAM 1.32M RAM 2.22M parked ×9  4.56M free
 SYSTEM CPU  46% · RAM 165.3/ 251.9 GB · disk r     3 w     1 MB/s
```

## What you need

| | |
| --- | --- |
| **GPU - NVIDIA** | compute capability 7.0 or newer, measured from the V100 / RTX 20 on: one card, or up to 16 that share the model; more VRAM is faster. Pascal (Tesla P40 / P100, GTX 10) runs Qwen3.8-Flash-Next, GLM-5.3-Flash, Inkling 2 Mini and Ling-3.2-air with its own kernels (Ling takes 6.1 cards: P40 / GTX 10, not the P100) (Qwen on a P40: 17.8 tok/s, users' 2x Tesla P40 at 28.0 tok/s and 3x Tesla P100 at 17.9 tok/s with GLM, #212/#214 and #479/#504 - [docs/BENCHMARKS.md](docs/BENCHMARKS.md#measured-on-saguaro)). Qwen3.8-Flash-Next takes one card of 16 GB or more, or up to four equal ones |
| **GPU - AMD** | RDNA 3 (RX 7900 XT / XTX), RDNA 4 (Radeon AI PRO R9700 / RX 9070) and the Strix Halo / Gorgon Halo APUs (Radeon 8060S / 8065S) with ROCm 7: GLM-5.3-Flash, Qwen3.8-Flash-Next and Inkling 2 Mini build and run there (measured on an RX 9070 XT, gfx1201, ROCm 7.1); the DeepSeek and MiniMax engines compile for HIP and have not run on a card yet; Hy4-Flash is not offered on AMD. RDNA 2 (RX 6800 / 6900, Radeon PRO V620 / W6800) builds with the portable kernels - run once on a PRO V620. Which models build today, with pictures: [docs/AMD_SAGUARO.md](docs/AMD_SAGUARO.md#what-runs-on-amd) |
| **Windows** | 10 / 11 native (not WSL2): `START-SAGUARO.bat`, with the GLM-5.3-Flash, DeepSeek and MiniMax engines ([docs/WINDOWS.md](docs/WINDOWS.md)); the other engines are Linux only for now. AMD on Windows incl. Strix Halo / Gorgon Halo: [docs/AMD_SAGUARO.md](docs/AMD_SAGUARO.md) |
| **Mac** | Apple Silicon: `./saguaro.sh --backend metal`, GLM-5.3-Flash only ([docs/METAL.md](docs/METAL.md)); built and unit-tested on GitHub's Macs, not run with the real model by us (we have no Mac) - if you run it, please tell us how it went in an issue |
| **RAM** | More RAM keeps more experts close and is faster; Qwen3.8-Flash-Next wants about 96 GB beside its 16 GB card |
| **Disk** | **a fast NVMe SSD** with room for the model (~100 GB for GLM-5.3 · Maya-S, ~160 GB for GLM-5.3 · Maya-L, ~350 GB for DeepSeek V4.1 · Maya-S, ~470 GB for unsloth's Q8 GGUF of it, ~95 GB for MiniMax M3.1 · Maya-XS, ~200 GB for MiniMax-M3.1-Flash's EXL3 quant, 111-177 GB for Qwen3.8-Flash-Next, 44.8-89.5 GB plus a shared 63.4 GB table for Hy4-Flash, 18.3 GB for Inkling 2 Mini) and its picture encoder (1.1 GB). Not a hard disk |
| **System** | Linux (x86-64; a CPU with AVX2 is best), the NVIDIA driver, CUDA 12.x (CUDA 13 works for RTX 20 and newer, not for the V100 or Pascal), g++, Python 3.10+ |

The setup checks all of this, prints the exact command for anything missing, and installs nothing system-wide.

## Install

Run the two commands in [Quick start](#quick-start) and answer a few questions (Enter takes the recommended
choice). The setup shows every download before it starts it and builds everything once (plus the download:
GLM-5.3-Flash's engine about 20-40 minutes) and **starts the model**. Then open `http://127.0.0.1:8080`.
Ctrl+C stops it, and `./setup.sh` starts it again right away.

- **Windows:** `START-SAGUARO.bat` instead of `./setup.sh` - see [docs/WINDOWS.md](docs/WINDOWS.md).
- **AMD:** [docs/AMD_SAGUARO.md](docs/AMD_SAGUARO.md).
- **Intel Arc:** not supported by Saguaro's engine; a community report of the Maya-XS DeepSeek GGUFs on llama.cpp's
  SYCL backend: [docs/INTEL_ARC.md](docs/INTEL_ARC.md).
- **Model files downloaded another way** (a download manager, another PC, a Hugging Face cache):
  `./saguaro.sh --import-model FOLDER` finds Saguaro's files in FOLDER by size and checksum, whatever they are
  called, and moves them into place (`--copy` when FOLDER is on another drive; the originals stay). Files that do
  not match are left alone.
- **Every option** (GPUs, context, a model folder you already have, remote access, ...):
  [docs/SETUP.md](docs/SETUP.md).

> **The start takes a few minutes:** the engine pins most of the free RAM (all but about 6 GB) for its expert
> tier, so other programs get little RAM while Saguaro runs.

## Updating

The dashboard's **Settings › About and updates** says when a new version is out, and its **Update** button does
it: Saguaro downloads the new code (git), compiles only the engine files that changed and starts again with the
same model - the model is not downloaded again, and your settings stay. By hand: `git pull`, then `./setup.sh`
([docs/SETUP.md](docs/SETUP.md#next-time-and-updating)). Releases:
[github.com/ksanislo/saguaro/releases](https://github.com/ksanislo/saguaro/releases).

## Using it

- **In the browser:** chat (kept in your browser: search, pins and folders, per-chat instructions and thinking
  level, edit and regenerate, HTML previews), a live **Monitor** of the model and your hardware, a context size
  and port you change in Settings, and **Models**: every model set up on this machine, switching to another and
  each one's engine settings.
- **Your apps and coding agents:** an OpenAI-compatible API at `http://127.0.0.1:8080/v1` and Anthropic's at
  `http://127.0.0.1:8080/v1/messages` (Claude Code: `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`), with tool calls
  streamed as the model writes them; the Responses API too: [docs/RESPONSES.md](docs/RESPONSES.md).
- **Thinking** Off, Low, High or Max, **pictures** in the chat and in both APIs, and **from another device**:
  `./saguaro.sh --setup --host 0.0.0.0 --api-key <secret>` (always set a key). **Tuning:**
  `./saguaro.sh --calibrate` tunes the engine to your hardware in 10-15 minutes.
- What each of these does in full - the browser, the Saved line, the APIs, thinking, pictures, per-model options:
  **[docs/USING.md](docs/USING.md)**.

## Something went wrong?

Run **`./saguaro.sh --report`** (Windows: `START-SAGUARO.bat --report`) right after a slow answer or an error,
and attach the `saguaro-report.txt` it writes to a
[GitHub issue](https://github.com/ksanislo/saguaro/issues). It holds your hardware, your setup and the engine's
speed lines; nothing is sent anywhere by itself. The engine's own log is `saguaro-<model>.log` in the Saguaro folder.

- **Slow, with the SSD busy all the time:** not enough free RAM for the experts. Close programs or add RAM.
- **Port 8080 is in use:** Saguaro is already running, or `--port 8081` starts another one. Settings > Port moves
  Saguaro to another port for good (it starts again there).

Build failures, the Windows GPU-memory and page-file fixes, an interrupted download:
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Where to go next

- Installed and curious: [docs/USING.md](docs/USING.md) · every setting: [docs/SETTINGS.md](docs/SETTINGS.md)
- Every model's files, quants and options: [docs/MODELS.md](docs/MODELS.md) · its quality:
  [docs/MODELS.md#quality](docs/MODELS.md#quality) · its speed: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- Every setup option: [docs/SETUP.md](docs/SETUP.md) · more fixes: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
- Your platform: AMD [docs/AMD_SAGUARO.md](docs/AMD_SAGUARO.md) · Windows [docs/WINDOWS.md](docs/WINDOWS.md) ·
  Mac [docs/METAL.md](docs/METAL.md) · Intel Arc [docs/INTEL_ARC.md](docs/INTEL_ARC.md)

## Support

Saguaro is free and open source. Every release is run before it ships on the machines we have: 4 x Tesla T4 (Turing, AVX1
Xeons), an RX 9070 XT (RDNA 4) and a Tesla P40 (Pascal); Mac support is only built and unit-tested on GitHub's virtual Macs.

Speed reports, bug reports and pull requests are welcome: [CONTRIBUTING.md](CONTRIBUTING.md) says what helps
most.

## Credits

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
