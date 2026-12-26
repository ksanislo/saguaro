# REPORT mm3-host-143: MiniMax-M3.1-Flash on the shared model host

Branch `saguaro/q1-mm3-host-143`, base f0959635ef. Design and unit list: `docs/design/MM3-ON-HOST.md`.
Nothing ran on a card and no engine was started. `saguaro-mm3` stays the default engine; nothing in `serve/` or `families/` changed.

## What is there

- Unit 1 is written: load, prefill and greedy decode of up to 8 chats through `saguaro-model --family mm3`, one or several cards
  (layer split), experts in VRAM / pinned RAM / CPU lane / files, experts leaving and coming back as chats grow (CUDA only).
  It calls today's engine (`src/mm3`), no second copy; the conversations' memory is the host's (`Options::host_kv`, off for
  `saguaro-mm3`).
- The declaration, the pack reader and the memory plan (`models/mm3/mm3_spec.hpp`) use the engine's own functions, moved into
  headers without a GPU include.
- One line in the shared host loop: a logits window placed in host memory is now marked as host memory on a device build. Before,
  the mark said "card" for any device build. GPU families with `logits_dev` >= 0 are unaffected.
- The engine is a library (`mm3_engine`) that both programs link.
- Refused by name: more than 8 chats, tensor parallel, other layouts, cards below 7.0, a context too large for a card's layers,
  pictures, drafts, a K/V window, an unreadable pack, a build without the engine.

## Proven

- `mm3_spec_test` (made-up 6-layer pack, CPU build): 108 checks, 0 failed: geometry, state bytes, placement on 1 and 2 cards,
  every refusal except pictures / drafts / K/V window, each layer's cache runs filled once and never shared.
- `describe` on the real pack through the family library (not through `--plan`): 60 layers, 78,720 bytes a position. Four 16 GB cards
  at 32K, one chat: about 2,600 of 7,296 experts in VRAM; at 262K about 1,520.
- Python: test_build_stamp 41, test_check_qfn_dlcm 13, test_check_win_macros 16, test_stamp + test_changed + test_hip_syntax_check 60: OK.
- HIP syntax check, only this branch's files: 16 of 16 clean (gfx1201).
- CUDA (sm_75): `mm3_model.cu`, `mm3_kernels.cu`, `mm3_exl3.cu`, `mm3_gguf.cu`, `mm3_tp.cu`, `mm3_dspark.cu`, `mm3_vision.cu` and the family's
  Model with the engine compile.
- NOT finished when the time ran out (box load ~100): `ds4_iq.cu` (unchanged here) was still compiling, so neither `saguaro-mm3`
  nor `saguaro-model` has been linked, and `saguaro-model --plan --family mm3` has not been run. The host's own files
  (`host_main.cpp`, `host_loop.cpp`) compile on the CPU build. Continue with
  `make -C build-host -j4 maya-mm3 saguaro-model` and `make -C build-cpu -j4 saguaro-model`; run `--plan` from build-cpu.
- Not built: the engine's own tests (`mm3_*_test`), and the host's tests after the one-line change in `host_loop.cpp`.

## Not proven

- Any answer, speed or memory figure on a card. The booked `work` / `slack` / `scratch` bytes follow the engine's allocation list
  by hand and were never compared with a real load.
- That `saguaro-mm3` answers as before: its changes are behind `host_kv`, but no card run was made.
- `give_way` is all or nothing for one request (the engine's `ctx_take`): it answers 0 when it cannot free the whole amount.

## Missing

K/V window, learned profile, pictures, DSpark, several stages at once, tensor parallel, logits on the card: units 2-8 of the design
file. No give-way on AMD. RAM for experts and parked chats can be promised twice (design file, "What the host lacks", item 1).

## The card test

mangonel, 4 x T4, cards held (hold file first), `P=/opt/llm/models/MiniMax-M3.1-Flash-Maya-S/pack`, 32K context, one chat:

    SAGUARO_MM3_PROFILE=/opt/llm/saguaro/data/expert-profile-mm3.bin build-host/saguaro-model --family mm3 --pack $P \
      --devices 0,1,2,3 --parallel 1 --max-context 32768 --chunk 1024 --serve

Reference: this branch's `saguaro-mm3 --pack $P --gpus 0,1,2,3 --max-context 32768 --chunk 1024 --kv-streaming off`, no DSpark,
and the same `SAGUARO_MM3_PROFILE` file as `--profile`. These command lines were not run.
The same token ids to both: a short prompt, a 2,000-token one, a 12,000-token one; 256 greedy tokens each.

Pass:
1. The load finishes, and each card's used memory is at most the plan's figure (`--plan`, same flags).
2. Each answer reads correctly and the first 32 tokens match the reference. Later splits only at near ties: this engine is not
   bit-repeatable (experts on card or CPU round differently), so run the reference twice and compare against that spread.
3. A second message in the same chat reuses the first turn; `--parallel 2` with two chats answers both correctly.
4. Prompt and decode speed within 10 % of the reference; if lower, compare the resident-expert counts in both start lines first.
5. `saguaro-mm3` from this branch against its base commit: same start lines, same speed.

Start with one card and `--max-context 8192` if the four-card load fails: the plan leaves room for about 60 experts there, so it is
slow, and only shows that it runs.

## Next unit

Unit 2, the K/V window: without it 262,144 tokens take 19.2 GiB of VRAM per chat across the cards.
