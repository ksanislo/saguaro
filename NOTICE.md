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

Names kept for compatibility: MAYA_* / STRATA_* settings, the engines' file names, session formats and version strings.
