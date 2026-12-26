# GLM-5.3-Flash on the model host: report (2026-12-26)

Branch saguaro/q1-glm-host-143. No card was used and no engine was started, so nothing here is proven to generate text.
Today's program saguaro-glm stays the default; it never turns the new mode on.

## What there is

- docs/design/GLM-ON-HOST.md: who does what, what the host lacks, the units.
- include/saguaro/core/glm_pack_index.hpp: the pack rules moved out of glm_model.cu, used by the engine and the plan.
- models/glm/glm_pack.hpp: reads a pack folder, places the layers on 1 to 16 cards, sizes each card and a chat's state.
- src/core/glm_host.cu: the engine loaded without chats; each call is bound to the chat's memory, which the host owns.
- models/glm/glm_model.cpp: load, prompt read, the step, the expert cache giving way and taking back.
- The step (src/core/glm_host.cu, rows_pass in glm_rows.cu): one path for one chat and for many. One row runs the token path's
  layers, two to eight rows the batched ones, more go in groups of eight. A lane a card: the next group starts while later
  cards still work on the one before.
- The experts' copy in RAM is counted in the plan, a share a card. The load takes the size the plan counted.
- SAGUARO_STEP_GROUP_MIN in the host: from how many chats on a second step starts beside the first (4 as before).
- `saguaro-model` registers the family (GPU builds: with the engine; others plan only).

Refused with the reason: verify windows, pictures, EXL3 packs, SAGUARO_GLM_SEQS > 1, KV_RESIDENT, SLOW, DFLASH, EXPERT_HELPER.

Also fixed: a missing header key after the first was not noticed; the context length was never read.

## Checked

- `saguaro-glm` and `saguaro-model` link with CUDA from the final sources. No symbol clash between GLM and the other engines.
  20 Glimmer kernels exist twice, in the GPU and in the CPU library; the program took the GPU ones by link order (design
  file, gap 6).
- CPU tests pass: glm_host_pack_test (46 checks), glm_spec_test, glm_mem_route_test, glimmer_spec_test, qfn_spec_test,
  host_loop_test, host_place_test, host_devices_test, host_pictures_test, scheduler_test, scheduler_replay_test,
  mem_planner_test, store_test, host_e2e_py, host_fake_cards_py. These use made-up cards or other engines, not the GLM step.
- `--plan` on the real Maya-L-IQ3_S pack with four made-up 15,945 MiB cards, split 12,23,34, two chats of 262,144 tokens:
  valid, 976 / 1140 / 1125 / 971 expert slots.
- HIP (gfx1201) syntax: every changed GPU file, the family's model file and the host's main file are clean.

## Not checked

- Any run on a card: load, text, speed, memory, give-way, several chats in one step, steps under way at once.
- `saguaro-glm` itself: its batched and pipelined steps now go through rows_pass too, so it needs a run against v1.4.2 before
  a release (same prompts, 1, 2 and 8 chats, with and without SAGUARO_GLM_SPLIT_ROWS).
- The estimates of 512 + 448 MiB a card beside the weights, and 32 MiB more with several chats.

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
5. "parallel": 8 and 2, 4, 8 chats at once: each chat's text as good as alone, and the total speed at least the reference's.
   Two chats once more with SAGUARO_STEP_GROUP_MIN=1; the faster setting is the one to keep.

The default cannot move on this test: today's engine drafts, this path does not yet.

## Next unit

MTP drafts (unit 4 in the design file, with a plan). Not started.
