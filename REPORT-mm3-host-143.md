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
- Unit 2, the K/V window: a chat's K/V past the window sits in pinned RAM, booked in the plan; the runtime's store slides it, today's
  gather copy brings a prompt chunk's old blocks to the card. The host picks a window by itself when that keeps more experts in VRAM.
- The RAM promised twice is closed: the store's limit for parked chats is the host room less what the family pinned for experts
  (`Model::expert_ram()`), and the mm3 pool leaves room for the K/V tier and for parking.
- Refused by name: more than 8 chats, tensor parallel, other layouts, cards below 7.0, a context too large for a card's layers,
  pictures, drafts, an unreadable pack, a build without the engine.

## Proven

- `mm3_spec_test` 150 checks, 0 failed (131 of them also under ASan + UBSan, before the review fixes): geometry, state bytes, placement on 1 and 2 cards, the refusals of a
  bad config or pack, every cache row at its address with and without a window, and a chat in the runtime's own store with a
  256-position window: read, decoded, rewound below the window, parked, brought back - every earlier row still there.
- Host tests on the CPU build, all passed: host_loop (it covers the `host_loop.cpp` line), host_place (with the new `keep_room` checks),
  host_pictures, host_devices, host_signals, host_e2e_py, conv_cache, mu7_host_residency, glm_fake_host, mm3_serve_wire, mm3_state_gate.
- `host_fake_cards_py` passed (NemoChonk and Glimmer over simulated cards, through the changed host files).
- `saguaro-model` links on the CPU build. `--plan --family mm3` answers there without per-card lines (the CPU build knows no card).
- Per-card plans of the real pack, from the host's own `--plan` over simulated cards (a scratch program, not committed), 4 x 15,945 MiB:

  | chats x context | window | fits | experts in VRAM at full context |
  |---|---|---|---|
  | 1 x 32K | none | yes | 2,565 of 7,296 |
  | 1 x 262K | off | yes | 1,212 |
  | 1 x 262K | 32K (chosen by the host) | yes | 2,195 |
  | 2 x 262K | off | no, card 0 is 1.62 GiB short | |
  | 2 x 262K | 32K | yes | 1,831 |
  | 1 x 1M | 32K | yes | 1,094 |

- Python: test_build_stamp 41, test_check_qfn_dlcm 13, test_check_win_macros 16, test_stamp + test_changed + test_hip_syntax_check 60: OK
  (130 together, repeated with the window).
- HIP syntax check of this branch's engine, family and host files, with the window: 16 of 16 clean (gfx1201), in a folder of its own.
- CUDA build (sm_75): `saguaro-mm3` links with the window, `mm3_kv_test` too. With every card hidden these pass: mm3_sampler, mm3_lane_plan,
  mm3_slots, mm3_kv_host_growth, mm3_park, mm3_spec. `mm3_lane_test` cannot run on this machine: CMake builds it for AVX2, the CPUs have
  AVX1 (illegal instruction in its random number generator; none of its files changed here).
- `saguaro-model` links on the CUDA build with the MiniMax engine in it (sm_75, 15:51 PST). It was not started.
- After the review's fixes, run again: both CUDA links, HIP syntax (16 of 16), mm3_spec (150 checks, both builds), host_loop, host_place, and
  the simulated-card plans of 1 x 32K, 1 x 262K and 2 x 262K (same figures as above). The other tests in this list were not repeated.

## Not proven

- Any answer, speed or memory figure on a card. The booked `work` / `slack` / `scratch` bytes follow the engine's allocation list
  by hand and were never compared with a real load.
- That `saguaro-mm3` answers as before: its changes are behind `host_kv`, but no card run was made. One exception to "behind the
  switch": without K/V streaming the attention now compares each key's position with `split` (0 there). Same result by reading;
  the cost was not measured (step 5 below).
- The window's kernels: `mm3_kv_test` has a new part (a split inside a block, against the whole cache, bit for bit, with 0, 96 and 3
  gather slots). It needs a card and was not run.
- A give-way that frees only part, and the extra experts in the unused gather room, on a real card.
- The decode speed with old blocks read over PCIe, and the graphs dropped at each slide.

## Missing

Learned profile, pictures, DSpark, several stages at once, tensor parallel, logits on the card: units 3-8 of the design file. No
give-way on AMD. The gather slots are booked past 32K also without a window (their room then holds experts). NemoChonk also pins
experts in RAM and does not report them through `expert_ram()` yet.

## The review's faults (REPORT-mm3-host-review-143.md), checked against this branch with the window in it

All seven were still there.

| Fault | Now | Test that fails without the fix |
|---|---|---|
| 1 give-way answers 0 | A card gives what its coldest experts free, also when that is less than asked; an expert whose leaving frees no granule stays. `saguaro-mm3` keeps all or nothing. | yes (`pick_cold`, `src/mm3/mm3_take.hpp`) |
| 2 drafts refused at the first step | `--draft` above 0 and prompt lookup are refused before the load, by name (seen with `--plan --draft 2`). | yes |
| 3 `set_host_kv` applied partly | Every layer is checked before the first is written. | the check has a test; that it runs first is by reading (the caller is GPU code) |
| 4 gather slots without a window | Not allocated when the plan runs no window; their room holds experts (about 13 to 19 more a card at 262K). They stay booked, see below. | yes (`load_slots`) |
| 5 `SAGUARO_MM3_ATTN_SPLIT` past 16 | Engine and plan read the setting through one function. | yes |
| 6 small fixed buffers | Booked. The links' staging (only with `MM3_HOST_STAGE=1`) is not. | no |
| 7 graph memory | Open: no true figure without a card. A card whose experts may be asked back runs no graphs; the first pass rule below checks the rest. | no |

## Needed from the merge (shared host files, not changed here)

- **Experts' RAM:** this branch adds `Model::expert_ram()` (model.hpp), `keep_room()` (host_plan.hpp, with a check in host_place_test) and
  one line in host_main.cpp. If the merge settles on another way, drop these; mm3 only needs to report the pool it really pinned after
  `bind()` (`Mm3Model::expert_ram`), and the plan's `expert_ram`, `host_capacity` and `kv_pinned` at `bind()`.
- **The window before `describe()`:** a field in `ModelConfig` (0: none), and the spec described again once the window is settled. Then
  the gather slots are booked only with a window and `load_slots` can go.
- **`host_loop.cpp`:** the two lines that mark a host-memory logits window as host memory must survive the merge; without them mm3
  refuses its first step on a device build.
- `CardBudget::make_room` already books what a give-way really gave, so fault 1 needs nothing there.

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

6. The window: first `build-host/mm3_kv_test` (one card, passes with 0 failures). Then the first command with `--max-context 262144`
   and `--kv-window 32768`: a 60,000-token prompt with a fact in its first 2,000 tokens, asked for at the end; the answer must have it
   and read like the same run with `--kv-window 0`. Then edit an early message (the window goes back) and ask again.

Start with one card and `--max-context 8192` if the four-card load fails: the plan leaves room for about 60 experts there, so it is
slow, and only shows that it runs.

## Next unit

Unit 3, the learned expert profile (load and save in the family), after the card test above.
