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
- CPU tests pass: glm_host_pack_test, glm_spec_test, glm_mem_route_test, glimmer_spec_test, qfn_spec_test,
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

## The review's seven faults

From saguaro-q1-glm-host-review-143/REPORT-glm-host-review-143.md, each checked against this branch's code first.
"Rule tested" means a CPU test covers the function the engine now calls; the engine itself ran nowhere.

1. The last position of a full context was refused: true, fixed (host_step_fits). Rule tested. saguaro-glm's own pipelined step
   (multi_issue) has the same limit, one token early; left as it is.
2. The pool could take the prompt path's VRAM: only where the host sized no cache, or less was free than planned. Fixed: the pool
   leaves 448 MiB, or more where the machine was seen to need more (host_pool_avail). No size from the host: every expert only
   on a card known to hold them all, else the floor (pool_bytes). Rules tested.
3. SAGUARO_GLM_RAM_GB once per card: not so. The engine counts it once for all cards (`static total, remaining` in fast_setup) and
   each card takes its share, so 64 was 64 over four cards. What was wrong: with it set, the cards' shares were the engine's
   and not the plan's. Now the family always hands out the shares, by the experts a card does not hold. Tested.
4. SAGUARO_GLM_SLOW=0 and SAGUARO_GLM_EXPERT_HELPER=0 were refused after the load: true, and SAGUARO_GLM_DFLASH=0 counted as a
   file name. All three are refused at any value before the load. Tested.
5. Give-way without the elastic pool did nothing: true (an old ROCm, no virtual memory, SAGUARO_GLM_ELASTIC_POOL=0). Such a pool now
   starts at the size it may keep with every chat at its longest, and give_way hands out the VRAM left free. Where the elastic
   pool should work and its allocation fails, the load is refused with the reason. The size is tested, the giving is not.
6. The prompt path's pinned RAM was not booked: true. It is 8.4 GiB over four cards here (chunks of 8,192 tokens), not the
   6.4 GiB a card the review names. Booked per card, and kept out of the automatic RAM tier. Tested. Not counted: the CPU
   lane's results while a prompt is read, up to about 1 GiB a card in the worst case.
7. The grouped rows' buffers were not booked: true, 28 to 46 MiB a card. Booked with the engine's own formula, now one shared
   function (same bytes as before on 20,000 random shapes). Tested.

Checked: `saguaro-glm` and `saguaro-model` link with CUDA; glm_host_pack_test (73 checks), glm_spec_test, glm_mem_route_test and
host_e2e_py pass; HIP syntax is clean on the six changed engine files and glm_model.cpp; `--plan` on the real pack is valid with the same expert slots as before (976 / 1140 / 1125 / 971).
saguaro-glm: every changed line runs only in host mode, except the window's size, which is the same number.

Needed from the merge (saguaro-q1-ports-merge-144):
- DevicePlace::host_bytes is now RAM tier + prompt RAM. With the tier in Placement::expert_ram_bytes, keep `d.host_bytes = c.pinned`.
- In bind(), keep the merge's use of cfg.expert_ram_bytes; keep this branch's book_prompt_ram() and the new `full` argument of
  host_mode(). share_ram_tier() is the merge's text word for word.
- host_main must go on passing the plan to bind() (BindInput::plan): fault 5's fix reads each card's expert_vram from it.

Card tests to add: a chat stepped to the last token of its context; SAGUARO_GLM_RAM_GB=64 on four cards, the "RAM tier" lines adding up
to 64 at most; SAGUARO_GLM_ELASTIC_POOL=0 with two chats that grow; pinned RAM after a 25,000-token read against the plan.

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
