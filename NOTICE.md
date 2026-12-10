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

The QFN engine's --batch slot VRAM reclaim and range guards - SAGUARO_BATCH_SLOT_RECLAIM, slot_drafter_rows and
fit_solo_windows (engines/qfn/include/strata/program/batch_groups.hpp, engines/qfn/src/program/batch_groups_test.cpp,
and their generate.cpp wiring) - port Strata PR 8765's --batch fixes (MIT License, Copyright (c) 2026 Strata
contributors - https://github.com/Niko1221/Strata): the reclaim's shape (the not-kept slot sessions' carves freed
so the expert cache holds them), the two range guards (the slot drafter's rows capped at the window; the requests'
own windows cut to the verifier's rows at serve start) and the error strings they guard are upstream's; this tree's
slot machinery is this tree's - the share_rope borrow that makes Strata's rope-table rebuild unnecessary, the absent
wide_read arm and --lookup-max-t flag the helpers' comments name, and the switch itself.

Qwen4-35B-A3B prompts are tokenized with Qwen's own chat encoder, serve/qwen4_encoding.py (encoding_qwen4.py from
Qwen/Qwen4-35B-A3B; Copyright Qwen, Apache License 2.0 - LICENSE.qwen4), kept unchanged but for its header.

Qwen4-35B-A3B's MTP graft, tools/qwen4_graft.py (the model step of --update, saguaro.py's graft_qwen4_models), ports
MTP/graft_mtp.py from unsloth/Qwen4-35B-A3B-GGUF (Unsloth; the repository's license, Apache License 2.0 -
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): the byte-range patch's logic (the GGUF header walk to the
blk.40 range, the ranged download, the two sha256 checks, the in-place patch and its read-back), adapted to this
project's catalog, tables and records.

Names kept for compatibility: MAYA_* / STRATA_* settings, the engines' file names, session formats and version strings.
