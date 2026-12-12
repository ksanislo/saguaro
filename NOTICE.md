# Saguaro

Saguaro is a fork of [Project Maya](https://github.com/peasantsmith) (itself a fork of Strata), run on a 4 x Tesla T4 box:
GLM-5.3-Flash, DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next (engines/qfn, from Strata), MiniMax-M3.1-Flash, Hy4-Flash and
Inkling 2 Mini (both engines from Project Maya v1.1.72) under one server.

Credits: Project Maya (Peasant Smith and the Project Maya contributors) and Strata (Niko1221 and the Strata contributors) -
their MIT License and copyright notices are kept unchanged in LICENSE and engines/qfn/LICENSE and apply to this code.
Model weights keep their own licenses (LICENSE.deepseek-v41, LICENSE.minimax-m31 - MiniMax Community License,
LICENSE.qwen-community-1.0, LICENSE.hy4-flash - Tencent Hy License; Inkling 2 Mini: Apache 2.0). Third-party pieces keep theirs (serve/web/fonts/OFL.txt, serve/web/LICENSE.lucide.txt, ...).

Strata packs (.strata): src/strata_fmt/ and tests/strata_ref.h port Strata v0.2.19's container reader, manifest
parser, S_K / SF4 / Q8_ROW decode arithmetic and Inkling name map (engine/src/artifact/strata_reader.cpp,
engine/src/inkling2/ink_json.h, ink_gguf_loader.h, engine/src/quant/sk_codecs.cpp; MIT License, Copyright (c) 2026
Strata contributors - https://github.com/Niko1221/Strata). Strata's packs on Hugging Face are Apache 2.0.

Verify-window graph variant (engines/qfn): the pipelined window's and the batch window's zero-doorbell verdict is
taken once at launch (refresh_ar's read of the host residency table) and served by the stored decision -
include/strata/core/window_graph.hpp, Verifier::pl_launch / service / batch_launch_rows / batch_serve /
batch_poll in src/core/verify.cpp, and window_graph_test - ported from Strata PR 9342 (the fix for the window
launching the wrong graph while a prompt borrows expert slots; MIT License, Copyright (c) the Strata contributors,
as above).

Strata #9295 (the Turing prompt path, engines/qfn): the prompt block scorer's per-call CTA range (scores_thread_br,
SAGUARO_SCORES_THREAD_BR - qsa_select.cu) and the prompt attention's Turing conflict-free probability layout (Smem2T's
p2 (even, odd) pairs and the rotated q.k partials - qsa_prompt_attn.cu) are ported from Strata (MIT License,
Copyright (c) 2026 Strata contributors - https://github.com/Niko1221/Strata); the same bits as the code they replace,
and qsa_scores_parity now covers the scorer's new small-context range.
gfx12 (RDNA4) defaults (engines/qfn): the --draft dflash2 window cap of 4 and draft-confidence default of 0.10 on
Linux RDNA4 (src/program/generate.cpp's dflash2 load block), and the arch_defaults table's SAGUARO_Q8_PACKED plus
the SAGUARO_CKPT_POOL / SAGUARO_SLOT_CKPT_MOVE / SAGUARO_SLOT_COPY_DIRECT / SAGUARO_SLOT_COPY_BATCHSYNC batch-stack
rows for gfx1200 / gfx1201 (src/core/arch_defaults.cpp, pinned by arch_defaults_test): ported from Strata PR 9169
and PR 9165 (CyberZenSec; the +14.9..64.8% and +15..65% bit-exact decode measurements are theirs - MIT License,
Copyright (c) the Strata contributors, as above).

The QFN engine's --expert-cache auto slot cap (engines/qfn's include/strata/core/expert_cache.hpp's cap_auto_cache_slots, src/program/generate.cpp's auto-sizing branch, and expert_cache_cap_test) ports Strata #9449 (MIT License, Copyright (c) 2026 Strata contributors - https://github.com/Niko1221/Strata): the auto cache's slot count is now capped unconditionally at the model's n_layers * n_experts - one slot per (layer, expert) pair - and at a loaded profile's pair count when there is one (the tighter ceiling, #831's shape), so the no-profile path no longer sizes the cache for phantom slots the model has no expert to fill. Strata's 5090: the cache fell 23.67 -> 16.88 GiB and prefill gained up to +26.8% from the headroom. The cap is pure arithmetic in a host-only header (the residency_report.hpp pattern) that a CPU test pins; the per-layer caps and Metal's auto cap are untouched.

SSD expert page cache (engines/qfn's FileExpertSource - engines/qfn/src/core/expert_source.cpp - the generate
engine's --ssd-expert-cache-mib / --ssd-expert-cache-headroom-mib / --drop-expert-pages, and the
file_expert_source_test's cache test): ported from Basalt (https://github.com/jesdga95/basalt, MIT License,
Copyright (c) 2026 Jesús Gulfo), PR 1781's bound on the file pages mapped experts keep - an LRU page budget for
the experts served from the file (madvise DONTNEED on their page-rounded ranges past the budget), a headroom
floor that checks MemAvailable less the cache's own pages, and the option to give the pages back to the file
cache on evictions and releases (POSIX_FADV_DONTNEED after the madvise); all three default off.

PolyStrata (BasinKV sparse KV offload, engines/qfn/src/basinkv/): basinkv.hpp / basinkv.cpp / basinkv.cu and their
tests port PolyStrata's src/poly/basinkv.hpp / .cpp / .cu, basinkv_host_test.cpp and basinkv_test.cu (the opt-in
SAGUARO_BASINKV* mode; MIT License, Copyright (c) the PolyStrata contributors -
https://github.com/simplexai-labs/PolyStrata). The port is itself a clean-room implementation informed by BasinKV
(Zellige AI, https://github.com/zellige-ai/basinkv, Apache-2.0) and the OasisKV lookahead-prefetch architecture
(Xiao, Cho, et al., arXiv:2608.08097, 2026). The same files name their source at the top of each.

PolyStrata (draft-head port, engines/qfn): src/kernels/cuda/mtp_head2.cu and
include/strata/kernels/mtp_head2.hpp carry PolyStrata's engine/src/poly/qwen4.cu q4_head2_* kernels (the 2-bit
MTP draft head, SAGUARO_MTP_HEAD2 - their STRATA_QWEN4_DRAFT_HEAD2=1, commit ef3f90eab), and
data/draft_vocab_qwen4.bin is their terminal/data/draft_vocab.bin (the curated 106K draft vocabulary of commit
9fb8d0ce0); MIT License, Copyright (c) the PolyStrata contributors -
https://github.com/simplexai-labs/PolyStrata. The kernel files name their source at the top.

The QFN engine's PcieAuto fast-link rule - SAGUARO_PCIE_FAST_LINK (engines/qfn/include/strata/core/pcie_fast_link.hpp,
engines/qfn/src/core/pcie_fast_link_test.cpp, and its generate.cpp wiring) - ports Strata PR #8859's
STRATA_PCIE_FAST_LINK (MIT License, Copyright (c) 2026 Strata contributors - https://github.com/Niko1221/Strata):
the opt-in shape, the measured-link gate (>= 20 GB/s, and >= 0.75 of the CPU pool's rate when PcieAuto refines)
and the jump to pcie_frac 1.0 are upstream's; the 0.60 ceiling, the 1.85 pool factor and the discrete gate's
reading are this tree's.

The fused MoE prompt experts' Q4_K / i-quant down projections on AMD gfx12 (engines/qfn, SAGUARO_PF_FUSED_IQD,
engines/qfn/src/prefill/moe_fused_iq.cu) re-implement the idea of Strata PRs #8795 and #8791 (Niko1221/Strata; MIT
License, Copyright (c) 2026 Strata contributors - https://github.com/Niko1221/Strata). Strata's Qwen4 engine is a
different codebase, so this is a re-implementation of the fused Q4_K-down / gfx12 int8-down path, not a patch.

The QFN engine's --batch slot VRAM reclaim and range guards - SAGUARO_BATCH_SLOT_RECLAIM, slot_drafter_rows and
fit_solo_windows (engines/qfn/include/strata/program/batch_groups.hpp, engines/qfn/src/program/batch_groups_test.cpp,
and their generate.cpp wiring) - port Strata PR 8765's --batch fixes (MIT License, Copyright (c) 2026 Strata
contributors - https://github.com/Niko1221/Strata): the reclaim's shape (the not-kept slot sessions' carves freed
so the expert cache holds them), the two range guards (the slot drafter's rows capped at the window; the requests'
own windows cut to the verifier's rows at serve start) and the error strings they guard are upstream's; this tree's
slot machinery is this tree's - the share_rope borrow that makes Strata's rope-table rebuild unnecessary, the absent
wide_read arm and --lookup-max-t flag the helpers' comments name, and the switch itself.

The opt-in CUDA device stack limit, `SAGUARO_CUDA_STACK_BYTES` (src/core/device.cu and
engines/qfn/src/core/device.cu), ports the idea of Strata PR 9092 + #8973 (Strata; MIT License, Copyright (c) 2026
Strata contributors - https://github.com/Niko1221/Strata): an opt-in `cudaDeviceSetLimit(cudaLimitStackSize)`
behind a switch, default off. An idea port, not a code port - no Strata code was read or copied; the switch, its
wiring and the measured stack-frame figures (docs/SETTINGS.md) are this tree's own.

Q5_0 expert dots (engines/qfn/src/kernels/cuda/iq_kernels.cu's vec_dot_q5_0_q8_1): ported from Basalt
(https://github.com/jesdga95/basalt, MIT License, Copyright (c) 2026 Jesus Gulfo), commit f8cefca6 "kernels: the
Q5_0 expert dot takes its -16 offset against the quantized activations": the constant -16 per-weight offset now
multiplies the sum of the quantized activations the codes meet (the dp4a chain's own sum, as Q5_1's min term does),
not the q8_1 block's float sum (ds.y), which misses the activations' rounding - SwiGLU outputs are not zero-mean, so
a Q5_0 expert down came out with about twice the error of every other down type.
Strata (DFlash2 speedups, engines/qfn): include/strata/spec/suffix_copy.hpp and the copy-ahead skip in
src/program/generate.cpp port Strata's 7afbfa4 (PR #9326, the lossless suffix copy-ahead DFlash2 skip), and
include/strata/spec/dflash2_vocab_band.hpp, df2_topk_band in src/kernels/cuda/dflash2.cu and the band path in
src/core/dflash2.cpp port Strata's 2824b77 (the dynamic restricted Qwen4 vocabulary band with its mid-vocab
fallback); the opt-in SAGUARO_DF2_FASTDRAFT mode. The two commits are the PR's FITQ-independent pair, ported
onto this tree's DFlash2 drafter (Strata is MIT; the credit above covers their code). The copy-ahead gate and
the band's algorithm are adapted from GPTware TensorFold (Copyright 2026 GPTware / TensorFold contributors,
Apache License 2.0); the ported files and their unit tests (src/spec/suffix_copy_test.cpp,
tests/core/dflash2_vocab_band_test.cpp) name their source at the top.

PolyStrata (batch slots that draft, engines/qfn): the Mac build's --batch slots draft MTP proposals
(metal/src/engine/window.cpp's per-slot groups and folds, src/core/mtp.cpp's per-slot draft K/V and its synchronous
draft round, src/core/verify.cpp's per-slot commit, src/program/generate.cpp's lifted gate) informed by PolyStrata
#578 (da1ce90a) and #651 (06b531c6), merged - MIT License, Copyright (c) the PolyStrata contributors -
https://github.com/simplexai-labs/PolyStrata. Their engine is a separate tree (engine/src/poly/) and touches no .metal
files; this is our window engine written against it, not a copy.

Qwen4-35B-A3B prompts are tokenized with Qwen's own chat encoder, serve/qwen4_encoding.py (encoding_qwen4.py from
Qwen/Qwen4-35B-A3B; Copyright Qwen, Apache License 2.0 - LICENSE.qwen4), kept unchanged but for its header.

Qwen4-35B-A3B's MTP graft, tools/qwen4_graft.py (the model step of --update, saguaro.py's graft_qwen4_models), ports
MTP/graft_mtp.py from unsloth/Qwen4-35B-A3B-GGUF (Unsloth; the repository's license, Apache License 2.0 -
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): the byte-range patch's logic (the GGUF header walk to the
blk.40 range, the ranged download, the two sha256 checks, the in-place patch and its read-back), adapted to this
project's catalog, tables and records.

Basalt: the suffix drafter's 8-gram index, dirty reset and incremental sync in src/spec/suffix_drafter.cpp and
include/maya/spec/suffix_drafter.hpp (with src/spec/suffix_drafter_test.cpp's unit tests) are ported from Basalt
(MIT License, Copyright (c) 2026 Jesús Gulfo - https://github.com/jesdga95/basalt, commits 97bf1f16, d7558e4e and
f790236b).

PLE reader robustness (engines/qfn/src/ngram/ple_reader.cpp and its selftest): ported from Basalt
(https://github.com/jesdga95/basalt, MIT License, Copyright (c) 2026 Jesús Gulfo), commit ce7c648a's PLE reader
fixes - the row cache inserts with a single lookup, a row straddling two pages is planned as one slice per page so
its second page coalesces with the rows starting there and is read once, `open`'s table-size check is in difference
form and cannot wrap 64 bits, and the I/O worker naps until a fault-injected completion is due (no busy spin) and
unwinds in-flight tickets if the read wait ever ends early.

engines/qfn's draft policy carries two ports from jesdga95/basalt (MIT License, Copyright (c) 2026 Jesús Gulfo -
https://github.com/jesdga95/basalt): the calibrated draft-acceptance bins (draft_cum.hpp's a6052564, as the optional
SAGUARO_SPEC_CAL prior) and the cost-aware draft rule's survival estimate and log-odds blend (the DraftRule controller,
behind SAGUARO_SPEC_DRAFT_RULE), itself a port of NInfer's speculative controller (https://github.com/Neroued/ninfer,
Neroued and contributors, Apache-2.0).

Qwen4's fused hyper-connection read and its pending control-vector write follow basalt's decode write-gate exp
consistency fix (jesdga95/basalt 2bf7cb03, PR #1580 - the gate family built on the precise expf, matching the other
gate paths; MIT License, Copyright (c) 2026 Jesús Gulfo), behind the SAGUARO_GR_EXPF_GATES build option (default
off): engines/qfn's src/kernels/cuda/fused_gr.cu and src/kernels/cuda/cvec.cu.

PolyStrata (engines/qfn): the GPU NUMA affinity bind (`SAGUARO_NUMA_CARD`, off by default) ports PolyStrata's PR 607 -
their engine/src/poly/cpu_topology.hpp's GPU-node decision helpers and engine/src/poly/engine.cpp's stay_near GPU-node
half - into engines/qfn (include/strata/platform/gpu_numa.hpp, src/platform/numa_cpus.cpp's
numa_allowed_cpus_by_node, src/program/generate.cpp's bind block); MIT License, Copyright (c) the PolyStrata
contributors - https://github.com/simplexai-labs/PolyStrata. Their page-cache branch is not ported (this tree has no
stay_near's expert spans to sample). The files name their source at the top. Contributing branch:
saguaro/q1-port-numa-gpu-affinity.

The Turing int8 prompt path for Qwen4's IQ packs (engines/qfn/src/prefill/moe_fused_iq.cu, SAGUARO_PF_FUSED_SM75)
is an idea port of PolyStrata's commit 097a4628a (PR #340, "Turing int8 prompt products for Qwen4"): the codebook
formats' gate/up on the int8 tensor cores at 2 warps a row. PolyStrata is MIT (Copyright (c) 2026 Niko1221 and the
Strata contributors / VecSzn and the PolyStrata contributors - https://github.com/simplexai-labs/PolyStrata); the
kernels are this project's own - the source commit is not reachable from this tree, so no code was copied.

Qwen4-35B-A3B's DFlash2 drafter (`--draft dflash2`) runs Strata's Dflash2Drafter and its CUDA kernels (MIT, credited above) on the RadixArk/Qwen4-35B-A3B-Dflash2 block-drafter checkpoint (Apache License 2.0 - https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2, revision e2d573467f835d61d460885e34eb2b0fdd52f187), packed from its config.json and model.safetensors into the DF2P v1 format the Flash-Next drafter reads.

DeepSeek's `--mmap-experts auto` part copy carries Project Maya's PR 1649 (router0mail;
https://github.com/mw00/project-maya; MIT License, Copyright (c) the Project Maya contributors): the decision rule
(`copy_part_auto`, `kAutoPartMin` in src/ds4/ds4_prompt_mem.hpp) and its test block (tests/ds4_prompt_mem_test.cpp)
are the PR's, and src/ds4/ds4_model.cu's `copy_experts` wiring (the budget, the start line and the flow's DMA of the
copies) adapts the PR's hunks to this tree - opt-in behind `SAGUARO_DS4_COPY_PART=1`, default off, where upstream's
is on with `--mmap-experts auto`.

GLM-5.3-Flash's prompts on Pascal: src/kernels/cuda/glm_batch.cu's register-tiled FP32 prompt attention
(mla_attn_f32t_kernel, SAGUARO_GLM_PREFILL_ATTN_TILED) and src/core/glm_prefill.cu's dense projections through MMQ
(SAGUARO_GLM_PASCAL_MMQ) port mw00/project-maya PRs #1653 and #1650 (autemetry-james; MIT - the Project Maya credit
above covers their code): the two kernels as proposed, the settings renamed SAGUARO_* and defaulted off until the
P40 A/B, and the PRs' glm-dsa-only clamp / FP16-guard calls dropped with the tree that has no glm-dsa prompt path.

Free RAM under cgroup limits - include/maya/platform/host_ram.hpp, tools/host_mem.py and the RAM readers rewired
onto them - re-implemented from the idea of Basalt PR 1670 (https://github.com/jesdga95/basalt, MIT License,
Copyright (c) 2026 Jesus Gulfo), commits 8a16349bb + f61c39009: every RAM reading a decision is sized from takes
min(MemAvailable, the room under this process's cgroup limits - v2 memory.max - memory.current, v1's equivalent),
so a container or a systemd slice with a limit sizes from the room it may use, not the host's figure (the class of
1.3.5's start OOM).  No Basalt code is copied; engines/qfn's strata::core::host_available_memory, already in this
tree, was the reference.

DeepSeek's exact-FP32 prompt-chunk all-reduce (src/ds4/ds4_kernels.cu: allreduce_dma_f32 and the
ar_sum_zc_kernel / ar_from_zc_kernel kernels, the ar_zc_blocks grid cap) ports Project Maya's PR
#1609 + #1610 (TheOfficialAmos; mw00/project-maya, MIT License - LICENSE): a tensor-parallel group's
prompt-chunk all-reduce summing the members' partials exactly, in FP32 and in member order, when
SAGUARO_DS4_AR_F16=0 (before, the setting reached the decode only and a prompt chunk's all-reduce
stayed FP16), and the opt-in SAGUARO_DS4_AR_ZC_BLOCKS cap on the zero-copy all-reduce kernels' grid
(the same bits at any value) - reimplemented for this tree's SAGUARO_ env-var names and the chunk's
F32-sized rows and sums.

A finite half range for the K/V cache - the int8/fp16 K/V writers and their readers across engines/qfn, the src/ tree,
hy4 and ling, and the shared q8_1_finite.hpp (q8_1_finite, q8_group_quant) they all run - re-implemented from the idea
of Basalt PR 1999 (https://github.com/jesdga95/basalt, MIT License, Copyright (c) 2026 Jesús Gulfo), an open PR at
head f305d2492e: every K/V writer holds its value and its int8 group's stored scale inside fp16's finite range and caps
the code so code * scale cannot round back to inf, and every reader of an int8 KV scale reads a scale already stored as
inf or NaN as 0, so a huge activation cannot poison attention (the class of a saved conversation that every later turn
restored and failed the same way).  No Basalt code is copied; the arithmetic is re-implemented as this tree's own -
engines/qfn's strata::kernels and include/maya/kernels q8_1_finite.hpp.

PolyStrata (serve): the held dead tool-markup block - the output parser's hold of a tool call written as markup it
cannot read (Qwen4's function tag without its '=', serve/frontend.py's OutputParser), so a real call in the same
reply drops it instead of the client rendering the dead XML beside a call it already made - re-implements the idea
of PolyStrata's PR 598, fix/tool-markup-beside-call (their ToolMarkupHold in terminal/serve); MIT License,
Copyright (c) the PolyStrata contributors - https://github.com/simplexai-labs/PolyStrata.  No code copied: their
hold is an event-level filter over their parser's events, ours the parser's own hold at its malformed-call path;
the file names its source in the comments.

The Windows serve-shutdown fixes in serve/qfn_engine.py and serve/server.py (never closing a pipe a reader thread
still blocks on, waiting out a kill TerminateProcess refused on a child stuck in ExitProcess, and never starting a
second engine beside one that has not ended) port the idea of Project Basalt's fixes (jesdga95/basalt, commits
720f7f35c and c9b7991e5; MIT License, Copyright (c) 2026 Jesús Gulfo -
https://github.com/jesdga95/basalt): the shapes were re-implemented for this tree's drivers, no code copied.
A layer split's later cards price their post-cache workspace as its own line and refuse at start when it leaves no
room for a single expert slot (engines/qfn's src/program/generate.cpp, SAGUARO_SPLIT_POSTCACHE_MIB), following
Basalt's StagePostCache split-budget work (jesdga95/basalt dd152e485 / d1ce85075 - the later stages' post-cache
allocations priced from exact sizing instead of filling the card to the reserve and failing after model load;
MIT License, Copyright (c) 2026 Jesús Gulfo).

The chunked GDN prompt recurrence (engines/qfn's src/prefill/gdn_chunk.cu) returns its failure - a workspace
allocation or a refused launch - to the caller, which falls back to the plain recurrence, instead of exiting the
process on a layer split's per-request stage threads, following Basalt's error-exit class (jesdga95/basalt
a5b22d996 - the prompt path's exits become error returns so the server reports the failed request and keeps
serving; MIT License, Copyright (c) 2026 Jesús Gulfo).

The server's start names the Python package the model's tokenizer could not import (serve/server.py's load, the
failed page and the /health error carry "the model's tokenizer needs a Python package this start lacks
(No module named 'regex'); install it - for a missing 'regex': pip install regex"), following Basalt's
tokenizer-package check (jesdga95/basalt 5c135698f - the tokenizer's packages fail the model's checks, not the
first request; MIT License, Copyright (c) 2026 Jesús Gulfo).

Qwen3.8-Flash-Next's DFlash2 and DMTP drafters load on SAGUARO_PRIMARY_DEVICE, not device 0
(engines/qfn's src/program/generate.cpp), following Strata PR #9240 (Stickman803 - on a host whose primary is
not device 0 the drafter would otherwise read the verifier's taps across devices, an access violation right
after the first verify window; MIT License, Copyright (c) the Strata contributors -
https://github.com/Niko1221/Strata).
engines/qfn's three bitwise kernel speed-ups port shapes from Basalt (jesdga95/basalt, MIT License, Copyright
(c) 2026 Jesús Gulfo - https://github.com/jesdga95/basalt): the native router's pick loop
(src/kernels/cuda/native_router.cu, with include/strata/kernels/native_router_pick.hpp) sorts each lane's experts
once and pops the winner (c6dc00aa6's shape), its argmax running as two integer reductions instead of a float
butterfly (e93ed1a79's); the prompt attention's shared-memory scores table is transposed
(src/kernels/cuda/qsa_prompt_attn.cu, 63b10c087's layout); and the q4_0 prompt-attention gather loads aligned uint4
windows through the register pipeline instead of 2-byte chains (the same file, with
include/strata/kernels/q4_win.hpp; af804272d's shape).  The upstream commits are not reachable from this tree, so no
upstream code was read or copied - the kernels are this project's own, re-implemented from the intake survey's
descriptions (REPORT-up-basalt-1211.md's Top 10 #7-#9).

The 12-11 wave ports from Project Maya itself (mw00/project-maya - the project this fork is built on; MIT License,
copyright notices kept unchanged in LICENSE, credited above): the DS4 GGUF-family CPU-lane flow (69a21668aa, with
4a7b9d504e's longest-jobs-first half and f4dfb09448's look-ahead order fix; src/ds4/ds4_model.cu), the DS4
lane-calibration and watchdog fixes (fce044666b's #1580 and 3164a6db2b's #1561; src/ds4/), the #1318 where()
handshake diagnostics (2b59fc5825, 33f781d4c8, 6dc7b29d4e), the loop-guard memo (1c6718767f's #1142;
serve/loop_guard.py), the answer-room reserve (bf6d03395f; serve/server.py), the GLM sleep-backoff event waits
(open PR #1667's 1f103646ca, sleep-backoff half; src/core/glm_fast_state.hpp, src/core/glm_window.cu) and the Ling
one-pass top-k (e0f2f25154's #1521; src/ling/ling_main.cu).

Turing fused prompt experts (engines/qfn/src/prefill/moe_fused_iq.cu): the sm_75 fused prompt-expert kernels - the
Turing format set and pair check (kT75Formats, t75_setup, t75_pair_ok, t75_ww), the PR 9285 down-projection kernels
(IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K) and the PR 9283 W8 warp-specialized form (behind SAGUARO_PF_FUSED_W8) - are ported
from Strata's src/prefill/moe_fused_iq.cu (MIT License, Copyright (c) 2026 Strata contributors -
https://github.com/Niko1221/Strata, PRs #9285 and #9283). The port is itself a clean-room implementation informed by
Strata's kernels; the source and the PRs are named in the port's commits (the file's inline comments mark the 9285 parts).

The expert cache's elastic-shrink residency fix - engines/qfn's ExpertCache::shrink retiring the residency entries of
the tail it unmapped (src/core/expert_cache.cpp), admit bounded by the live slot count (the per-layer range clamped and
the shared counter against it), device_slot / slot_tail null past the live end (the .cpp and include/strata/core/
expert_cache.hpp), and the prompt path's per-expert blob pointer failing with a named error instead of reading through
a dead slot (src/prefill/prefill.cpp's three resident-expert reads; tests/core/expert_cache_segmented_test.cpp's new
checks) - ports the shape of Basalt's open PR #2373, fixing their issue #1942 (https://github.com/jesdga95/basalt, MIT
License, Copyright (c) 2026 Jesús Gulfo): a prompt read right after an elastic-KV shrink hit a stale residency entry
and read a slot the driver no longer maps (their access violation; our trigger is the --vram-elastic VRAM command).
The PR's diff was read (gh, into scratch/) and its three parts re-implemented against this tree's tables (the cache's
residency_ beside the engine's own host_res); no Basalt code is copied.

The engine-log folder's recreation at start/restart - the parent mkdir before each of the engine log's opens
(serve/server.py's Engine.__init__ and the two vision-log opens at the starts, serve/qfn_engine.py's driver log) -
ports the shape of Basalt's commit 7731f3b1 (their issue #2334; https://github.com/jesdga95/basalt, MIT License,
Copyright (c) 2026 Jesús Gulfo): open() creates the file, not its folder, and their restart() re-entered __init__
with the stored spawn args, so a deleted log folder wedged every restart until an operator recreated it.  The
per-open mkdir and the test (serve/test_restart_recovery.py's DeletedLogFolderRestart) are this tree's own; no
Basalt code is copied.

The implicit Release default - cmake/default_build_type.cmake, run as a top-level include (appended to
CMAKE_PROJECT_TOP_LEVEL_INCLUDES before project(), removed after; the post-project() default deleted from
CMakeLists.txt) - ports Basalt's commit 68317419 (their issue #2312; https://github.com/jesdga95/basalt, MIT
License, Copyright (c) 2026 Jesús Gulfo), carried nearly as-is: the variable prefix and the comments are adapted,
the logic is Basalt's.  CMake 4.x with MSVC initializes the build type to Debug before project() runs, so a default
set after project() never fired there.

The CUDA toolkit-root default - the four lines before find_package(CUDAToolkit) in CMakeLists.txt and
engines/qfn/CMakeLists.txt, setting CUDAToolkit_ROOT to CMAKE_CUDA_COMPILER_TOOLKIT_ROOT when neither the variable
nor the environment sets it - ports Basalt's commit fb5aba0a (their issue #2280; https://github.com/jesdga95/basalt,
MIT License, Copyright (c) 2026 Jesús Gulfo) nearly as-is: the comments are this tree's, the block is theirs.
Without it, FindCUDAToolkit can resolve cudart/cuBLAS from a distribution package's library root beside a newer
nvcc, and the engine silently runs against the older cuBLAS - about half the prefill throughput in upstream's
measurement (their issue #2280's body).

Names kept for compatibility: MAYA_* / STRATA_* settings, the engines' file names, session formats and version strings.

An agent's re-rendered reply (serve/qfn_engine.py's TurnReuse, serve/server.py's prepare): the serve-side
re-injection of the engine's own tokens for the last assistant turn, so a client that sends the conversation back
with the answer re-written does not make the whole prompt be read again.  Ported in idea from Strata's PR 9262 and
the stacked PR 9363 (https://github.com/Niko1221/Strata, MIT License, Copyright (c) 2026 the Strata contributors);
the code here is our own, and the exactness rule (a mismatch beyond that turn falls back to the client's own
prompt) is ours.
