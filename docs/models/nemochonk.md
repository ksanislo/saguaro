# NemoChonk - Mistral 5 Nano and Flash

**NemoChonk** is Mistral 5's mixture-of-experts family in two sizes, one family on one engine, and you pick either at
setup:

- **Nano** - **[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview):**
  95.2 B parameters, 6.7 B active a token. A big server holds it whole; one strong card runs it with the experts the
  card does not hold computed from RAM.
- **Flash** - **[NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview):**
  422 B parameters, 24 B active a token. Only a big server holds it (its experts alone are 215.6 GB); smaller PCs run
  it from the SSD, with a warning.

Both land together in their own 1.4.x release - one family, both geometries, "so folks can go either way at their
discretion" - and until it ships, Saguaro does not offer them. Both read pictures and have a 1 M context.

Back to [the models](../MODELS.md) and the [README](../README.md).

## What it is

**Nano** is 40 blocks of three kinds of layer: 32 GDP mixers (a gated delta product - a recurrent state, not
attention, and no RoPE), 8 DSA sparse-attention mixers (a lightning indexer picks the top 2,048 keys a token), and 28
latent MoE FFNs (512 MXFP4 experts in a 768-wide latent, top-10 of them, beside a BF16 shared expert), plus 4 dense
FFNs. A 262K Tekken vocabulary, a 1-layer MTP head (depth 3) that drafts, and the Pixtral vision tower.

**Flash** is the same design at 92 sublayers - 40 GDP, 12 DSA, 36 MoE, 4 dense - at a wider geometry. The engine reads
each file's geometry from the file itself; the two sizes are one family plug-in.

No RoPE and a recurrent mixer mean the 1 M context is native: there is no scaling switch to turn, and the K/V is
cheap (below).

## The licence, and the notice at download

The weights are under Mistral's **Mistral 5 Ecosystem Open-Weight** licence (a "modified MIT"): use, copy, modify,
distribute, sublicense, sell, fine-tune and make derivatives are permitted, keeping the notice ("Attribution notice:
2026 - Mistral" and the permission text) with every copy. One condition: **a business that operates a
Model-as-a-Service, or an organisation with more than $1B in revenue, needs Mistral's commercial licence before any
use.** (MaaS = third parties get meaningful control of the inputs or parameters through an API; end-user products with
the model embedded in specific features, and pure relays, are not covered.) Your own PC and your own agents are not a
MaaS business.

At download the setup shows a short notice and installs `LICENSE.mistral5` next to the model (as for Hy4-Flash):

> a MaaS business or a >$1B organisation needs Mistral's commercial licence

The GGUFs carry the full text in their metadata (`general.license.text`); the release card adds that use "must not
infringe third-party rights".

## The files

Saguaro makes no quants: the setup offers only published GGUFs, read as published (each pinned by its Hugging Face
revision and sha256 at download, nothing re-quantized), and imports community GGUFs as they are. The per-host default
is the fastest published file that fits and passes the accuracy bar, picked by measurement on the engine; the small
card's default is decided - unsloth's UD-IQ2_XXS.

**Nano**, from ggml-org's and unsloth's GGUF repos and the community's:

| File | From | Size | What it is |
| --- | --- | ---: | --- |
| MXFP4+BF16 | ggml-org | 59.9 GB | the release bytes: MXFP4 experts, BF16 everything else - setup's primary |
| Q2_K | ggml-org | 44.2 GB | the small file: Q2_K experts beside MXFP4 ones. (ggml-org no longer publishes an IQ2_M; this is its small file now.) |
| UD-Q4_K_XL | unsloth | 53.38 GB | two shards; despite the name, as published it has the MXFP4 file's composition (MXFP4 experts, Q8_0 dense, no Q4_K tensor) |
| UD-IQ2_XXS | unsloth | 26.76 GB | the smallest file - the Tesla P40's default at 256K |
| IQ3_S+Q8 | community | 45.9 GB | IQ3_S experts, Q8_0 dense (its release notes: KL 0.0197) - a candidate default on the big hosts until measurement picks |
| mmproj | ggml-org | 1.83 GB | the Pixtral picture tower (1.67 B parameters, Q8_0), a separate GGUF |
| MTP | ggml-org | 3.53 GB | the MTP drafter (its own head and embedding), shipped with every pack |

**Flash**, landing with Nano:

| File | From | Size |
| --- | --- | ---: |
| MXFP4 | [ggml-org](https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF) | 233 GB |
| Q2_K | ggml-org | 192 GB |
| MTP (the drafter) | ggml-org | 9.4 GB |
| mmproj | ggml-org | 1.9 GB |
| IQ1_S (92) .. IQ3_XXS (175) .. Q3_K_XL (197) | [Xylolabs](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GGUF) | 92-197 GB |
| IQ2_XXS | [magnitudedev](https://huggingface.co/magnitudedev/NemoChonk-Flash-422B-A24B-Preview-GGUF) | 125 GB |

The Xylolabs files carry no MTP drafter and no mmproj; magnitudedev's embed the MTP (beside a 6.5 GB MTP file and a
3.4 GB mmproj). A community quant that changes or disappears is not a dead end: the setup records the file's sha256
and repo revision, the accuracy check runs per file, and ggml-org's files stay the primary.

## Context

Up to the trained reach, 1,048,576 tokens (1 M), native. The K/V is int8 at every context - the plan's rule, no
FP16 and no nvfp4 - and the indexer's keys with it:

| | Per token | 1M | Where it lives |
| --- | ---: | ---: | --- |
| Main K/V (9 attention layers, int8) | 4,752 B | 4.98 GB | VRAM window, then host RAM: decode gathers only the 2,048 picked rows a layer |
| Indexer keys (int8) | 1,188 B | 1.25 GB | VRAM: every decode step scores all of them |
| GDP recurrent state | - | 31.7 MB fixed | VRAM (parkable with the conversation) |

A conversation at 1 M holds 6.23 GB (5.80 GiB) of K/V and keys. On a Tesla P40 the small file runs 256K by default;
1M loads with an over-allocation warning - loud on the context bar - and is never refused; the bigger files load
there with a loud warning too, never refused.

## Pictures

The Pixtral tower (30 layers, patch 14, merge 2, up to 1540 px) reads pictures through the published mmproj GGUF, in
the same external vision process as the other models. Pictures only - video is not in this family's support.

## Thinking, sampling, tool calls

- **Reasoning effort:** low / high / max. A reasoning run leaves 32K tokens for the answer itself.
- **Sampling defaults** (the model card's): temperature 1.0, top_p 1.0, min_p 0.005.
- **Tool calls:** the [TOOL_CALLS] / [ARGS] format, streaming as they generate, in-string markers included; the
  OpenAI- and Anthropic-compatible APIs, streaming and stop, as for the other models.
- **Drafting:** the model's own MTP head (1 layer, depth 3) drafts tokens ahead; every draft is verified, so greedy
  answers are identical with drafting on or off.
- **Several conversations at once:** the engine decodes them together in one batch, and the dense part of the model
  - which dominates decode here - is shared by the rows.

## What fits where

It runs on NVIDIA from Pascal (compute capability 6.1) on, and on AMD (ROCm); the Mac's Metal kernels are planned
inside metal-unify. The plans' figures below are before any measurement; the engine's own `--plan` answers for your
cards once it ships:

| PC | Nano | Flash |
| --- | --- | --- |
| Four 16 GB cards (a Tesla T4 box) | every published layout fits with all experts resident (MXFP4+BF16: ~54 GiB across the cards); no expert leaves VRAM at one to two conversations | fits only as RAM-tier + card-cache - its experts alone are 215.6 GB in MXFP4 |
| One 16 GB card (an RX 9070 XT) | MXFP4+BF16 or the community IQ3_S+Q8, ~75-90% of the experts on the CPU's AVX-512 lane, the rest on the card; a game wins the PC back | streams from the SSD, with a warning |
| A Tesla P40 (24 GB) | unsloth UD-IQ2_XXS at 256K; the bigger files load with a loud warning, never refused | streams from the SSD, with a warning |
| A Mac (32 GB) | the small file, supported with a warning and never the Mac default; the Metal kernels are planned inside metal-unify | streams (IQ1_S the least), with a warning, never the default |

## Speed

(measured at release)

## What is not supported yet

- **Turbo:** none yet - the family declares no turbo mode.
- **Ablation / steering, a family-only planner, SYCL:** all skipped for now; they come back when a lossy Turbo mode
  exists for this model.
- **FP8:** not in this release - BF16 as Mistral released it, no FP8 rounding and no FP8-checkpoint input; FP8 matrix
  hardware, where it pays, is on the after-1.4 list.
- **Saguaro-made quants:** never - published files only, read as published.