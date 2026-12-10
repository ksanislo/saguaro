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

Qwen4-35B-A3B prompts are tokenized with Qwen's own chat encoder, serve/qwen4_encoding.py (encoding_qwen4.py from
Qwen/Qwen4-35B-A3B; Copyright Qwen, Apache License 2.0 - LICENSE.qwen4), kept unchanged but for its header.

Qwen4-35B-A3B's MTP graft, tools/qwen4_graft.py (the model step of --update, saguaro.py's graft_qwen4_models), ports
MTP/graft_mtp.py from unsloth/Qwen4-35B-A3B-GGUF (Unsloth; the repository's license, Apache License 2.0 -
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): the byte-range patch's logic (the GGUF header walk to the
blk.40 range, the ranged download, the two sha256 checks, the in-place patch and its read-back), adapted to this
project's catalog, tables and records.

Free RAM under cgroup limits - include/maya/platform/host_ram.hpp, tools/host_mem.py and the RAM readers rewired
onto them - re-implemented from the idea of Basalt PR 1670 (https://github.com/jesdga95/basalt, MIT License,
Copyright (c) 2026 Jesus Gulfo), commits 8a16349bb + f61c39009: every RAM reading a decision is sized from takes
min(MemAvailable, the room under this process's cgroup limits - v2 memory.max - memory.current, v1's equivalent),
so a container or a systemd slice with a limit sizes from the room it may use, not the host's figure (the class of
1.3.5's start OOM).  No Basalt code is copied; engines/qfn's strata::core::host_available_memory, already in this
tree, was the reference.

Names kept for compatibility: MAYA_* / STRATA_* settings, the engines' file names, session formats and version strings.
