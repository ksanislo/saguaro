# BLOCKED.md - the plan's template-source step needs the pack, and the pack is outside the worktree

The plan's required step "Read the template from the GGUF" (PLAN-nc-chat-format.md:4-6 - the pack at
/opt/llm/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf) cannot be done
from this worktree, and the coder deferred its byte-identity cross-check to REPORT-nc-chat-format.md follow-up 1.

**Why.** The run rules refuse any read, list or write outside the worktree (explicitly: no /opt/llm), and the only
toolchain path granted is the HIP syntax checker's /data/llm/toolchains. The pack's GGUF is under /opt/llm/models,
so neither the coder nor this review could execute the plan's command. Reading it anyway would end the run.

**What was tried / what stands in its place.** The coder sourced the template from the repository's own history
instead: tools/nemochonk/chat_template.jinja at commit 00d97d20a (blob
a28f9322efc2068139b8991bcb2a11739262261a, sha256
2ad40121a3faf537e7c3e74cce0317d1695849261b2669f344a0ca12941303a0) - the template the NemoChonk server family has
carried as the pack's official template since v1.2.23, identical through v1.2.29. The new pin
(tools/mistral5/chat_template.jinja) is byte-identical to that blob (reviewer re-verified both hashes against
git), and the reworked module matches the template shape the plan itself describes ([INST] / [THINK] /
[TOOL_CALLS] name [ARGS]). The one link no worktree agent can check: that this repo-history blob equals the
published GGUF's `tokenizer.chat_template` key.

**What would unblock it (manager action, one command).** With pack access, run either:

    python3 tools/strata_tokenizer.py --gguf /opt/llm/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --out scratch/

and compare the extracted template byte-for-byte with tools/mistral5/chat_template.jinja (or read the GGUF's
`tokenizer.chat_template` key and compare), then merge if they match. No code change is expected unless the
published GGUF differs from the repo's history - in which case this review's FIX-FIRST row 1 returns to the coder
with the real text. (Or: grant the worktree a read exception for that one pack path and re-run the review.)

Review verdict: FIX-FIRST on this single ground (REVIEW-RESULT.md, plan-conformance row 1); rows 2-8 of the plan
are done, both test modules pass (30/30, 9/9), and the HIP syntax check is clean (103/103 + 82/82, gfx1201).