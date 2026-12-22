# Muse Glimmer 1.5 30B

**[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** (Meta; 27.8 B text parameters,
dense - no experts - beside a 1.8 B vision tower, 29.6 B in all) is a small general model with a **1 M context** that
reads pictures and video, on its own engine, `saguaro-glimmer`. It arrives in its own 1.4.x release; until it ships,
Saguaro does not offer it and there is no interim way to run it. It stays an extra model: no PC's default moves to it.

Back to [the models](../MODELS.md) and the [README](../README.md).

## What it is

A dense causal transformer: 52 layers in a local-local-local-global pattern - 39 sliding-window layers (window 2048)
and 13 global layers with no position encoding - GQA 32 Q / 2 K/V heads of 128, a sigmoid output gate before the
output projection, SwiGLU 6656 -> 19,968, a 202,048-token vocabulary, logits scaled and tanh-softcapped. The vision
tower is a ViT-G/14 (50 layers) for pictures and video. A DFlash-2 block drafter (5 layers, block 16) drafts ahead of
the model and every draft is verified.

Dense means every weight is read for every token: there are no experts to give way, and long prompts read slower than
on the mixture-of-experts models - that is physics, not code. In exchange the whole model is one piece: it fits one
card, and a conversation's K/V is small.

## The licence, and the notice at download

**Apache-2.0, plus the Muse Glimmer Usage Policy.** Apache-2.0 permits use, modification, redistribution and
commercial use, with the licence and the notices kept. The Usage Policy forbids listed uses (illegal activity,
weapons, critical infrastructure, deception, malware and others), says the model is not for people under 18, asks
deployers to disclose known dangers and never to present outputs as human-written. There is no MaaS or revenue
clause.

At download the setup shows two lines and installs the repo's `LICENSE` and `USAGE_POLICY.md` next to the model:

> Muse Glimmer is Apache-2.0 with the Muse Glimmer Usage Policy: LICENSE and USAGE_POLICY.md are installed next to
> the model.
>
> Not for users under 18.

## The files

Every file the setup offers is a published one, pinned by its Hugging Face revision and sha256; the download checks
each file's sha256. Saguaro makes no quant of its own and nothing is re-quantized.

The default pack, on every host, is Meta's INT4 Q4_K - the model's own trained recipe (weights INT4, activations and
K/V quantisation-aware-trained) - about 19 GB in all, from
[meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF):

| File | Size | What it is |
| --- | ---: | --- |
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15.69 GB | the model, INT4 Q4_K |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.88 GB | the DFlash-2 drafter, Q4_K |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1.66 GB | the picture and video tower (Q4_1 / Q8_0 weights, BF16 projector) |

Beside the default pack, per host class:

| PC | Offered beside the default pack |
| --- | --- |
| A multi-card server (four 16 GB cards, a Tesla T4 box) | ggml-org's Q8_0 pack - the model (29.6 GB), its drafter and its mmproj - the high-accuracy option |
| One 16 GB card (an RX 9070 XT) | - |
| A Tesla P40 (24 GB) | - |
| A Mac (32 GB) | - |

Importable as published - matched by size and sha256, `./saguaro.sh --import-model FOLDER`: ggml-org's Q4_K_M (19.3
GB) and BF16 (55.7 GB) files with their drafters and mmprojs, and unsloth's ladder from UD-IQ2_XXS (10.7 GB) to
UD-Q6_K_XL (26.3 GB), its Q8_0 and BF16. unsloth's NVFP4 files target Blackwell FP4 tensor cores: not for the cards
Saguaro supports - a copy on hand is recognised, never offered.

## Context

Up to the model's own reach, 1,048,576 tokens (1 M). The K/V is small. The default is the format the model was
trained in - global K/V in INT4 (group 32) - with INT8 one config setting away; both are checked against the FP16
reference before they ship:

| | Per token | 128K | 256K | 1M |
| --- | ---: | ---: | ---: | ---: |
| Global K/V, 13 layers, INT4 (the default) | 4,160 B | 0.51 GiB | 1.02 GiB | 4.06 GiB |
| The same in INT8 (the config setting) | 6,760 B | 0.83 GiB | 1.65 GiB | 6.60 GiB |

The 39 local layers are a fixed 82 MB ring a conversation (window 2048 + 16); the drafter adds a fixed 42 MB. The
global K/V lives in VRAM, then in host RAM as a conversation grows. FP16 K/V is not offered - it is the accuracy
checks' base.

## Pictures and video

The tower's weights are streamed from RAM per encode on every host - nothing of the tower is held between pictures -
and where the activations of an encode do not fit beside the configured contexts, the picture encodes on the CPU
instead (slower; the engine uses the GPU whenever the free VRAM at that moment covers it). The tower's own limits:
up to 4,096 tokens a picture; video at 2 frames a second, up to 600 frames, 256 tokens a frame (compression 4) - a
full 600-frame video is up to ~150K tokens (600 x 256, before compression), a long prompt read, limited by the
context, not by the tower.

## Thinking, sampling, tool calls

- **Reasoning effort** low / medium / high / xhigh - the template's "Reasoning strength" 8 / 32 / 256 / 512. The
  default is **xhigh**; "thinking off" is low (there is no "off"); a client's "max" reads as xhigh. A reasoning run
  leaves 32K tokens for the answer itself.
- **Sampling defaults** (the model's own `generation_config.json`): temperature 1.0, top_p 0.95, top_k 64.
- **Tool calls** in the ATEM format, streaming as they generate: named tools, deferred tools (a name and a
  `tool_search` tool) in namespaces, a required call prefilled. The OpenAI- and Anthropic-compatible APIs, streaming
  and stop, as for the other models. A turn ends on the end-of-text or end-of-turn marker.
- **Several conversations at once:** the engine decodes them together, and the dense weights are read once a step
  whatever the row count, so a few conversations cost little more than one until the card's int8 units saturate.

## What fits where

It runs on NVIDIA from Pascal (compute capability 6.1) on - the Tesla P40 on its FP32 / DP4A kernels - and on AMD and
on the Mac. The plans' figures below are VRAM and RAM arithmetic, before any measurement; the engine's own
`--plan` answers for your cards once it ships. Conversations are what the card holds with no picture in flight; a
picture counts its activations (~1.8 GiB on one card) against the guarantee while it encodes, and where they do not
fit, that picture encodes on the CPU:

| PC | Layout | Weights a card | Conversations at 1M / 256K / 128K |
| --- | --- | ---: | --- |
| Four 16 GB cards (a Tesla T4 box) | tensor parallel over all four | 3.47 GiB | 4 / 18 / 34 |
| One 16 GB card (an RX 9070 XT) | Q4_K with ~10% of the FFN rows on the CPU | 12.80 GiB | one conversation, up to ~360K |
| A Tesla P40 (24 GB) | Q4_K + the drafter, one card | 13.89 + 1.74 GiB | 256K default; 1M for one conversation |
| A Mac (32 GB) | Q4_K + the drafter, inside 24.5 GiB | 14.60 GiB | 1 / 6 / 12 |
| One T4 or 16 GB RTX | as the 16 GB card row: the CPU slice + a short context | ~12.8 GiB | 0 / 1 / 3 |
| A 24 GB card (3090 / 4090 / 7900 XTX) | one card + the drafter | 13.89 GiB | 1 / 5 / 10 |

On the P40 the 1M conversation is allowed but loud on the context bar, one conversation at a time. On a 16 GB card a
game wins the PC back: the engine pauses and gives back what it can while it plays.

## Speed

(measured at release)

## What is not supported yet

- **Turbo:** none yet - the family declares no turbo mode; it comes back when a lossy one is proposed for this model.
- **NVFP4 files:** Blackwell-only (above) - never offered on the cards Saguaro supports.
- **A default:** it stays an extra model whatever the tests say; the setup never recommends it in a PC's default.