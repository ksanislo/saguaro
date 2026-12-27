# REPORT ports-merge-144: six ported engines and the experts' store in one program

Branch saguaro/q1-ports-merge-144, 2026-12-26. CPU only: no card was used, no engine was started with a real model.
**No ported engine has produced a token yet.** Every switch is off, so today's programs stay the default.

## What is merged

Base saguaro/q1-merge-142d. All real merges (`--no-ff`), in the plan's order:

| Port | Commit | Round |
|---|---|---|
| experts-tier-143 (the shared store) | 0850f77da9, then d4f0fde12f | review fixes in |
| ik2-host-143 (Inkling 2) | 688107bb46, then b4fe9d342f | review fixes in |
| ling-host-143 (Ling-3.2-air) | 4e5020162b, then de1a9e711c | review fixes in |
| ds4-host-143 (DeepSeek-V4.1) | 9f2092becb, then 6673babe12 | review fixes in |
| mm3-host-143 (MiniMax-M3.1) | 3dc60b9dc1, then 0c11c86aec | review fixes in |
| glm-host-143 (GLM-5.3) | f481ee3b8b, then 07472082fe | review fixes in |
| hy4-host-143 (Hy4) | 4aa4f70273, then 4098f97c71 | review fixes in |
| merge-142d's newer commits | f637beddfd | 9980a39d36 after it only adds a review file, left out |

## One registration

`app/model_host/families.hpp` is the table: family, register function, the GGUF architectures it serves. `main.cpp` and the
tests' program with made-up cards call it. The root CMakeLists has one list, `SAGUARO_HOST_FAMILIES`; from it come the options
`SAGUARO_HOST_IK2, _LING, _DS4, _MM3, _GLM, _HY4` (all OFF), the links and the defines. `tools/build_stamp.py` has the same list, and a test
fails when the places differ. A new family is one row and one name.

## Conflicts and how they were settled

| Where | What clashed | Settled |
|---|---|---|
| `CMakeLists.txt`, `main.cpp`, `host_main.cpp`, `build_stamp.py`, `setup.py` | six copies of "register my family" | the table above |
| `host_plan.hpp`, `host_main.cpp`, `model.hpp` | four ways to book the experts' RAM | one, next section |
| `runtime/experts` | Inkling 2 had an older copy | the library's newest; QFN's forwarding header stays |
| `models/mm3`, `models/glm`, `models/ds4` and their tests, second round | the fixes were written against each port's own RAM figure | fixes kept, moved to the one booking |
| MiniMax's `load_slots()` and `pool_bytes()` | worked around what the host could not say | removed; the host says it now |
| GLM's `host_mode()` | a new `full` argument beside the merge's grant | both kept |
| `src/ds4/ds4_model.hpp` | new options on both sides | all kept |
| `models/ik2`, four files, second round | the port's fixes against the ledger here | the port's own resolved copies, read first |
| `REVIEW-RESULT.md` | came back with the store's fixes | stays deleted |
| `host_loop.cpp`, two lines | a logits window in host memory on a device build | kept; `window_where_case` in host_loop_test fails without them |

**Name clashes between engines.** Ling, Inkling 2, MiniMax and Hy4 each compile their own copy of DeepSeek's or Hy4's CPU and kernel
sources with other settings, under the same names. In one program the linker would have mixed them or refused. With a family's
switch on, its copy is built under its own namespace (`ds4` becomes `ds4_ling`, and so on). With it off nothing changes.

## How the experts' RAM is booked

1. The family asks: `Placement::expert_ram_bytes`, the most it can use (`expert_ram_whole`: also experts that are on a card;
   `expert_ram_pinned`: counts against ROCm's limit). `expert_file_bytes` is a read cache for the drive.
2. The plan grants (`grant_expert_ram`, `planner.hpp`): nothing while every expert is on a card; else what the cards lack, at most what
   the chats' own state leaves.
3. The family gets the grant as `ModelConfig::expert_ram_bytes` and must stay within it.
4. After the load a family says what it really holds (`Model::expert_ram_held`: MiniMax, Ling, GLM, DeepSeek, NemoChonk without
   its switch). For the others the whole grant counts.
5. Parked chats get the host's room less that figure (`chats_room`). Each byte is counted once.

The host also keeps a ledger (`app/model_host/host_ram.hpp`, `BindInput::ram`). Inkling 2 and NemoChonk's shared store write into it
themselves; the figures of point 4 go in after the load and at every quiet moment. Hy4's 4-bit copies are not in it: they are made in
the background, and the engine has no call that says how many there are. The load prints what is held and what was granted.

Removed: DeepSeek's `cache_rest_in_ram`, MiniMax's `expert_ram()` and `keep_room()`, Ling's four fields, and the experts inside
Inkling 2's and GLM's `host_bytes`.

Figures of the real packs (`--describe`, headers only), and what `expert_ram_test` finds with cards that hold about a third:

| Family | Asks, GiB | Off the cards in the test | Granted | On a machine with 32 GB |
|---|---|---|---|---|
| NemoChonk, with or without its switch | 32.00 | 14.46 | 14.46 | 14.46 |
| Inkling 2 (whole) | 11.46 | 5.11 | 11.46 | 11.46 |
| Ling (whole) | 29.00 | 15.90 | 29.00 | 27.75 |
| DeepSeek | 140.67 | 104.67 | 104.67 | 27.75 |
| MiniMax (pinned) | 102.43 | 54.58 | 54.58 | 27.00 |
| GLM (pinned) | 116.85 | 83.73 | 83.73 | 27.00 |
| Hy4 IQ2_XXS (4-bit copies, larger than the experts) | 62.86 | 20.36 | 47.53 | 27.75 |

DeepSeek is now booked at its experts' own sizes: 151 GB instead of 176 GB (spare slots and 1 GiB of margin included).
Hy4 reads its experts through the page cache, which is not booked; only its 4-bit copies are, and it makes none beyond the grant.

**What changes with every switch off:** NemoChonk with experts off the cards. Its RAM copies are now taken off the room for
parked chats; before, that RAM was promised twice.

MiniMax's second wish is in too: `ModelConfig::kv_window` tells a family whether a K/V window is in use. The host describes the
family once with the window open and again when it is settled, so the gather slots are booked only with a window.

**Inkling 2 needs all of its RAM.** It cannot read experts from the drive. A family says so with `Placement::expert_ram_must`; when an
expert is off the cards and the grant is short, the plan is now invalid and says how much is missing. Before, `--plan` said valid and
the load refused.

## The cards' generation

`topology_of` now fills the cards' compute capability on CUDA, HIP (the gfx version) and the test cards. Until now it was always 0: Inkling 2
planned every card as a Pascal one, and MiniMax's refusal of cards below 7.0 never fired. Both work now. The test cards count
as a T4 (`MODEL_HOST_TEST_FAKE_CC`). With every switch off one thing can change: cards of equal VRAM and different generation no longer
count as equal when the layout is chosen.

## A cancelled chat

A client's cancel used to be seen only between two read calls, up to 16,384 tokens on four cards. `HostLoop` now raises the stop flag for
the chat being read too, so the read ends at the family's next piece and what it read stays usable. `cancel_between_pieces_case`
tests it on both kinds of memory and fails without the change. A cancel for another chat stops nothing.

## Builds and tests

| Check | Result |
|---|---|
| CPU build of everything, six switches on | links |
| `ctest` on that build | 262 of 262 passed; after it one variable was renamed in `models/ik2`, then rebuilt and the Inkling and host end-to-end tests passed again |
| CUDA build (sm_75), six switches on | links: `saguaro-model`, the six engines' own programs, `ik2_card_test`, `hy4_host_check`, `mm3_kv_test` |
| HIP, syntax only (gfx1201), changed files | clean: 45 files, then 33 after the last merges; no HIP link was tried |
| Python tests that touch the changed lists | the lists' own tests pass. In a run of 694 tests of `tools/` and `serve/` 21 did not: each fails on the base in the same way (no `jinja2` or `regex` here, the update tests, the version file) |
| All switches off against the base, `--describe` and `--plan` on real packs | Glimmer on 1, 2 and 4 cards and NemoChonk on 4 the same byte for byte |

With all switches off three things differ: NemoChonk with experts off the cards (above), `--help` names `--kv`, and the generation of mixed
cards.

**Size and load.** `saguaro-model` for CUDA is 227 MB with all six; with one of them it is 101 to 146 MB (DeepSeek the largest). Starting it
(`--help`, no card visible, best of ten) takes 137 ms against 87 to 95 ms, and 222 MB of RAM against 213 to 216. What the kernels cost on a
card at the load is not measured.

## Checks by hand

`--plan` on four made-up T4s with the real packs: GLM (layers 12, 23, 34, two chats at 262,144), MiniMax (262,144, it picks a window of 32,768),
DeepSeek and Ling on one card and Inkling 2 on one and two are valid. MiniMax on 6.1 cards is refused by name.

## Still open

- **No card test of any port.** All of the below is CPU work.
- kernel-names-143 (520d56ee3e) was finished while this ended and is not merged here. Until then two libraries define the same 20 Glimmer kernels, one for the
  GPU and one for the CPU. In the CUDA program the GPU ones win: the link map names `glimmer_linear.cu.o`, `glimmer_attn.cu.o` and
  `glimmer_prefill.cu.o` of `libmaya_kernels.a`, and none of the three CPU files that hold the twins. That depends on the link
  order, so it must be checked again after a change to the links. Not checked for a HIP link.
- DeepSeek copies its experts only when all of them fit with 16 GiB to spare, else it reads them from the files. The plan does not
  know that margin; after the load the parked chats get the RAM it did not use.
- Hy4's 4-bit copies are not in the ledger (above).
- Host RAM that is not pinned has no line of its own in the plan. DeepSeek's Engram cache (256 MiB) therefore counts as pinned; it matters on
  ROCm only.
- Ling and Inkling 2 keep every expert in RAM, also those on a card.
- Inkling 2 also asks at the load how much RAM is free at that moment. Other programs can make it refuse a plan that was valid.
- The K/V window is chosen with MiniMax's gather slots booked, so a context that fits only without them gets a window.
- A plan whose expert cache is below its floor still says valid in `--plan`'s JSON, and the load refuses it. The base does this too, so it is left.
- DeepSeek and MiniMax packs are folders without an architecture name: the config must name the family.

## What the engines still do differently for no reason

- Six stores for experts in RAM. Only NemoChonk (behind a switch) and Inkling 2 use the shared one.
- DeepSeek's and Hy4's CPU rows exist up to four times in the program, one build for each engine.
- K/V format: Ling reads `kv` from the config, Inkling 2 and GLM read an environment variable, the others have one format.
- Giving way: GLM, MiniMax, Ling and NemoChonk hand back experts; DeepSeek only room it did not use; Inkling 2 and Hy4 nothing.
- Steps with several chats: DeepSeek, GLM and MiniMax share a step, Inkling 2 only with every expert on the card; Ling and Hy4 run one chat after another.
- Only Hy4 has a second switch at run time (`SAGUARO_HY4_HOST=1`).
- Drafts and pictures are refused by all six, each with its own wording.

## Card tests, cheapest first

Build once: `cmake -S . -B build-cuda -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
-DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON` with the six `-DSAGUARO_HOST_<NAME>=ON`. Exact commands and pass rules: each port's
REPORT file. Hold the cards and lock the clocks first.

| # | Test | Cards | Model on mangonel |
|---|---|---|---|
| 0 | `mm3_kv_test` (no model) | 1 | none |
| 1 | Inkling 2: `ik2_card_test` against `saguaro-ik2`, experts on the card, then in RAM | 1, then 2 | `/opt/llm/models/Inkling-2-Mini-T4-NVFP4-IQ3_XXS/Inkling-2-Mini-T4-NVFP4-IQ3_XXS.gguf` (14 GB) |
| 2 | NemoChonk with `SAGUARO_NC_EXPERT_TIER` 0 and 1 | 1 or 2 | `/opt/llm/models/NemoChonk-Nano-95B-A7B-Preview-UD-Q2_K_XL` |
| 3 | Ling: plan, then text and speed against `saguaro-ling` | 1, 2, 4 | `/opt/llm/models/Ling-3.2-air-Maya-S/Ling-3.2-air-Maya-S-IQ2_XXS.gguf` (37 GB) |
| 4 | GLM, with `saguaro-glm` itself against v1.4.2 | 4 | `/opt/llm/models/GLM-5.3-Flash-Maya-L-IQ3_S/pack` |
| 5 | MiniMax, then its K/V window | 4 | `/opt/llm/models/MiniMax-M3.1-Flash-Maya-S/pack` |
| 6 | DeepSeek: `bench/ds4_host_check.py` | 1 | `/data/llm/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO/pack-maya`, see below |
| 7 | Hy4: `hy4_host_check`, equal bit for bit | 1 | not ready, see below |

- DeepSeek: its `ds4.txt` names `/opt/llm/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO`, which no longer exists. It needs a link to the ZFS
  folder (slow load) or a copy on the NVMe (191 GB free there today; the six shards with the Engram file are about 266 GB).
- Hy4: no packed folder exists here, and `/data/llm/models/Hy4-Flash-Maya-S-IQ2_S/Maya-S` holds only shard 1 of 2.
- GLM, beyond its report: the last token of a full context; `SAGUARO_GLM_RAM_GB=64` on four cards; `SAGUARO_GLM_ELASTIC_POOL=0` with two chats;
  the pinned RAM after a 25K read.
- Every family: cancel a long read, then send the same prompt again; it must report reused tokens.
- In every test compare the load's "RAM store" line and the process's RAM with the plan: that is the new booking.
- One more, for the merge itself: today's `saguaro-model` with NemoChonk or Glimmer, all switches off, against the base.
