# GLM-5.3-Flash on the model host: report (2026-12-26)

Branch saguaro/q1-glm-host-143. No card was used and no engine was started, so nothing here is proven to generate text.
Today's program saguaro-glm stays the default; it never turns the new mode on.

## What there is

- docs/design/GLM-ON-HOST.md: who does what, what the host lacks, the units.
- include/saguaro/core/glm_pack_index.hpp: the pack rules moved out of glm_model.cu, used by the engine and the plan.
- models/glm/glm_pack.hpp: reads a pack folder, places the layers on 1 to 16 cards, sizes each card and a chat's state.
- src/core/glm_host.cu: the engine loaded without chats; each call is bound to the chat's memory, which the host owns.
- models/glm/glm_model.cpp: load, prompt read, one token a step, the expert cache giving way and taking back.
- `saguaro-model` registers the family (GPU builds: with the engine; others plan only).

Refused with the reason: verify windows, pictures, EXL3 packs, SAGUARO_GLM_SEQS > 1, KV_RESIDENT, SLOW, DFLASH, EXPERT_HELPER.

Also fixed: a missing header key after the first was not noticed; the context length was never read.

## Checked

- CPU tests: glm_host_pack_test (39 checks, a made-up pack), glm_spec_test, glm_mem_route_test: 3 of 3 pass.
- `--plan` on the real Maya-L-IQ3_S pack with four made-up 15,945 MiB cards (saguaro-model-fake), split 12,23,34, two chats of
  262,144 tokens: valid, by the pack folder and by a shard's path. Dense bytes a card equal the live engine's load lines.
- CUDA: every changed source compiles (glm_host, glm_model, glm_fast_path, glm_prefill, glm_model.cpp, register.cpp,
  the host's main.cpp, generate.cpp); host_main.cpp in the CPU build.
- HIP (gfx1201) syntax: 9 of 9 files clean: the five engine files, the family's two, the host's two.

## Not checked

- Any run on a card: load, text, speed, memory, give-way.
- The estimates of 512 + 448 MiB a card beside the weights.
- The CUDA programs `saguaro-model` and `saguaro-glm` are not linked yet: the full engine build did not finish in the time.
  First step for the next person: `ninja -C build-host -j4 maya saguaro-model`. Name clashes between engines would show there.
- The other host tests (host_*_test, serve/test_model_host.py) were not run after the registration change.

## Card test (4 T4, clocks locked)

Config for serve/server.py (a copy, port 8091 or up, own session folder):

    {"engine": "model-host", "exe": "<worktree>/build-host/saguaro-model", "family": "glm",
     "pack": "/opt/llm/models/GLM-5.3-Flash-Maya-L-IQ3_S/pack",
     "tokenizer": "/opt/llm/models/GLM-5.3-Flash-Maya-L-IQ3_S/pack/tokenizer",
     "devices": [0,1,2,3], "layout": "12,23,34", "max_context": 262144, "parallel": 1, "draft": 0}

with the live config's SAGUARO_GLM_* environment, less SEQS, the CONV_* / SHADOW / SPEC keys, KV_RESIDENT and SPLIT.
Reference: saguaro-glm with the same environment and SAGUARO_GLM_NO_MTP=1. Same prompts, greedy, 256 tokens: 30, 500 and 25,000
tokens, then a second turn on the longest, then two chats in turn.

Pass:
1. Load ends without "state layout is not the one the family declares"; free VRAM a card stays above 256 MiB.
2. First token's logits: KL to the reference within the reference's own run-to-run KL (the engine is not bit-repeatable).
3. The second turn and the switch between chats answer without "recurrent state stands at".
4. Solo decode and the 25,000-token read within 3 % of the reference without drafts.

The default cannot move on this test: today's engine drafts and runs chats together, this path does not yet.

## Next unit

Rows together (unit 3 in the design file), then MTP drafts (unit 4).
