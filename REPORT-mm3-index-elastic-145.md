# REPORT-mm3-index-elastic-145: MiniMax's index takes card room as the chat grows, not for the whole context

Unit `mm3-index-elastic-145`, on base `saguaro/q1-int-144` (branch `saguaro/q1-mm3-index-elastic-145`), per
`PLAN-mm3-index-elastic-145.md`; `ref/RULES.md` binds. CPU tests, a CUDA build and a HIP syntax pass only -
no card, no engine, no `nvidia-smi`.

## What this is

The model host booked the sparse attention's index keys on the card for the whole context: the index part is
`Tier::vram`, and `card_demand` counts its `bytes_per_cell` into the card's K/V guarantee for every position of
the context, whether the chat uses them or not. That is 1.82 GiB a chat at 131072 on one card (the room audit's
section 3, `ref/REPORT-room-audit-144.md:78-85`) - "booked, unused at start", room that stands empty while the
chats are short and that the experts could have held instead. The old engine's elastic index did not do this: it
mapped `el_pos` rows at the load and grew the rest "as it grows - VRAM short, the coldest resident experts of that
GPU give their slots" (`src/mm3/mm3_model.cu:686-688`). Ken's rule for every engine - context not in use costs
nothing - is what the old engine followed and the host had not.

This unit ports the elastic index to the model host. Behind `SAGUARO_MM3_INDEX_GROWS`, the index becomes a growing
part: the plan books it at the load's cells and not the whole context, the layer split prices it at the load's
cells as the old engine's split prices it at `el_pos`, and the experts give way as the region grows - the give-way
this family already wires. The full context stays reachable while the card holds the part at the context beside the
expert cache's floor. **Off by default until measured on a card** (`ref/RULES.md:7`); the off path is the
whole-context expression byte for byte, as every unit before had it.

## The mechanism (file:line)

### The old engine (the reference, not touched here)

- `src/mm3/mm3_model.cu:686-688` - the elastic index: `o.max_ctx` rows, `el_pos` of them mapped at the load and the
  rest as it grows; `int el_pos = 0` at `:688`.
- `ctx_ensure` (`:702`) grows the mapping to a position, calling `ctx_take` (`:766`) - "at least `bytes` of d's VRAM
  freed: the coldest resident experts ... leave" (`:762`) - when VRAM is short; `ctx_give` (`:884`) takes them back
  at an idle point.
- The layer split prices the index at `min(ctx, el_pos)` and the K/V at `kv_resident`
  (`src/mm3/mm3_model.cu:2379-2384`).

### QFN and Inkling on the host (the plan's item 1 references)

The plan asks how QFN and Inkling do the same on the host - the state part's growth, the experts' give-way,
what the plan books at the load. QFN has the answer; Inkling has the give-way but no elastic state. (The
review of this branch - `REVIEW-RESULT.md`, finding F1 - is why this record is here.)

- **QFN - the state's growth: the elastic K/V** (`models/qfn/qfn_kv_room.cpp`, driven from the engine's serve
  program - `engines/qfn/src/program/generate.cpp:993-1000`, "the elastic K/V (--kv-grow):
  models/qfn/qfn_kv_room.cpp"): the K/V pools "hold physical memory only for the cells the requests reach"
  where before they were "Allocated for the whole --max-context up front" (`qfn_kv_room.cpp:15-17`).
  `KvRoom::ensure` grows the K/V to the cells a request reaches (`:50-174`; the `kvg.grows` counter at `:163`),
  `KvRoom::trim` gives the cells back when a request needs far fewer (`:178-264`).
- **QFN - the experts' give-way**: when the K/V needs room, "slots just below the prompt path's loan give up
  their experts (the CPU computes those from RAM, like any miss) and their whole chunks are mapped into the
  K/V; a later short request hands them back and the slots are refilled with the profile's hottest experts"
  (`:17-19`). The give loop walks the slots down from the prompt path's loan; an expert there hotter than the
  coldest loan-region resident moves into that one's slot, "the cache then holds what a smaller cache would"
  (`:66-69`, `:89-132`), and the trim remaps the chunks back and refills the slots from the profile
  (`:226-244`). The host's give-way is QFN's shape: `give_way_rank` (`app/model_host/host_plan.hpp:549-553`)
  is the host's copy of QFN's (`engines/qfn/src/program/evict_conversations.hpp:58-62`), and `CardBudget` is
  "QFN's give-way against its resident budget" (`host_plan.hpp:555-561`, the struct at `:562+`): a growth past
  the budget makes the family's cache give way - at most down to its floor - and a quiet point takes back what
  the conversations no longer fill. This unit's index growth rides that give-way
  (`models/mm3/mm3_runtime.cpp:445-460`, wired at `app/model_host/host_main.cpp:1240`).
- **QFN - what the plan books at the load**: the conversations' state at the load's cells, booked as used
  (`load_state_bytes`, `host_plan.hpp:374-387`); the growth's transient `(full + 1) / 2` and the allocator's
  rounding in the must (`host_plan.hpp:179-182`); the K/V window booked at the window's cells, not the
  context's - "QFN's `--kv-resident` planning" (`host_plan.hpp:107-109`, the engine's `plan_demand`:
  `kv_resident_cells` + the pinned total).
- **Inkling - no elastic K/V on the host, said so** (ref/RULES.md:5, "invent only where neither has an
  answer, and say so"): `models/ik2`'s only "elastic" is the vision tower's `idle_s`
  (`models/ik2/ik2_tower.hpp:42`, "elastic_idle_s" - the picture reader leaving the card this long after its
  last picture; nothing to do with the K/V). Its state parts are fixed at the describe - `kv_global` (VRAM, or
  the windowed `Tier::both` with the K/V window on, ik2-kvstream-144), `kv_ring`, `conv_hist`, `draft_rec`
  (`models/ik2/ik2_spec.hpp:418-428`) - and none grows. What Inkling has is the give-way: `SAGUARO_IK2_HOST_GIVE`
  sizes the offload path's cache with the state at the load's cells (`ik2_model.cpp:48-51`,
  `c.keep_now = host_keep(s, 0, load_cells(ctx_), ...)`), "the chats' growth takes the rest back through
  give_way / take_back" - `Ik2Model::give_way`/`take_back` over the engine's thread, the host's `CardBudget`
  asking in whole slots (`ik2_model.cpp:306-323`). And Inkling's plan books the full context: `host_keep` is
  "the VRAM card `dev` keeps for the host's own allocations: `rows` conversations' state at the full context,
  the room its growth copies through, the logits and the host's margin" (`ik2_spec.hpp:342-357`).
- **What this unit took from them**: nothing invented. The growing index part is the old mm3 engine's elastic
  index (above: `mm3_model.cu:686-688`, `:702`, `:762-766`, `:884`), and the give-way is the host's QFN-shaped
  `CardBudget` this family already wires. QFN's elastic K/V is the engine-level VMM analogue of the same idea -
  physical memory only for the cells reached, the experts giving and coming back - and Inkling has no state
  growth to reference.

### The model host (this unit)

- **The growing part** - `include/saguaro/model/model.hpp:129-134`: `StatePart::grows`, "a per-cell `Tier::vram`
  part that grows with the conversation instead of being kept for the whole context: the plan does not book its
  whole-context footprint into the card's guarantee ... only the growth's transient, and the family's give-way
  (`Model::give_way`) lends the room as the region grows." The Store already grows such a region (`ensure_cells`,
  `runtime/conv/src/store.cpp:988`, doubling from `initial_cells`); this only moves the plan's booking off the
  load's back.
- **The switch** - `models/mm3/mm3_spec.hpp:155-158`: `index_grows_on()` reads `SAGUARO_MM3_INDEX_GROWS` (`== 1`),
  off by default. It is a family development switch, documented in the source and here, as the family's other
  off-until-measured switches are (`SAGUARO_MM3_DEV_LOGITS`, `SAGUARO_MM3_STAGES`); it is not a user setting, so it
  carries no `docs/SETTINGS.md` row and is not in `tools/test_settings_doc.py`'s checked list.
- **The index part** - `models/mm3/mm3_spec.hpp:345`: `part("index", g.ix_dim * 2, Tier::vram, index_grows_on())`.
  On, the index is `grows`; off, `Tier::vram` at the whole context exactly as before. The part's `bytes_per_cell`
  and `blocks` are the same either way - only `grows` and the plan's booking differ.
- **The plan's booking** - `app/model_host/host_plan.hpp:173-182`: `card_demand` leaves a growing part's
  `bytes_per_cell` out of `device_kv_bytes_per_token` (`if (!p.grows)`, `:178`), so its whole-context footprint is
  out of the guarantee; `full = cells * bytes_per_cell` is still computed (`:179`), so the growth's transient
  (`(full + 1) / 2`, `:182`) and the allocator's rounding (`alloc_slack(full)`, `:181`) - the headroom a growing
  region needs - are booked as before. The must is therefore identical off and on (the test pins this); the
  guarantee and the need drop by exactly `rows x context x index bytes`.
- **The layer split** - `models/mm3/mm3_spec.hpp:167-176`: with the switch on the split prices the index at
  `min(ctx, kIndexElasticCells)` and the K/V at the whole context; `kIndexElasticCells = 4096` (`:45`) is the
  Store's `initial_cells` default (`runtime/conv/include/saguaro/conv/store.hpp:73`), as the old engine's split
  prices the index at `el_pos` (`mm3_model.cu:2384`). Off, the state term is the whole-context expression
  `parallel x ctx x kv_layer_bytes` byte for byte (the same association order, so the float rounding the split's
  `split_layers` depends on is unchanged).
- **The give-way** - `models/mm3/mm3_runtime.cpp:445-460`: the family's `give_way`/`take_back` overrides, already
  wired ungated, lend the room as the region grows - the coldest resident experts give their slots and a quiet
  point takes them back. This is the give-way the host wires at load (`app/model_host/host_main.cpp`'s
  `book_as_used`).
- **The placement note** - `models/mm3/mm3_spec.hpp:347-351`: with the switch on the load line names it by name, as
  the dev-logits and DSpark notes do.

## Before / after - the index's share of the card

The index is 256 bytes a position a layer (128 BF16 index keys) x 60 layers = **15,360 B a position**; the K/V is
1,312 B a position a layer x 60 = 78,720 B a position, unchanged by this unit and windowed as before (`Tier::both`).
The index is never windowed (`Tier::vram`), so its whole-context reservation is a per-cell booking in the
guarantee, and the switch takes exactly that booking off the load's back.

| card | chats | context | index reserved before = freed by the switch | of it booked, unused at start |
|---|---|---|---|---|
| 16 GiB | 1 | 131072 | 1.875 GiB | 1.82 GiB |
| 16 GiB | 2 | 131072 | 3.75 GiB | 3.63 GiB |
| 16 GiB | 1 | 65536 | 0.9375 GiB | 0.879 GiB |
| 16 GiB | 2 | 65536 | 1.875 GiB | 1.758 GiB |
| 24 GiB | 1 | 131072 | 1.875 GiB | 1.82 GiB |
| 24 GiB | 2 | 131072 | 3.75 GiB | 3.63 GiB |
| 24 GiB | 1 | 65536 | 0.9375 GiB | 0.879 GiB |
| 24 GiB | 2 | 65536 | 1.875 GiB | 1.758 GiB |

The figures do not depend on the card size: the index's share is `chats x context x 15,360 B` whether the card is
16 or 24 GiB. The card size decides whether the whole plan is valid (the room audit's table), not the index's
share - so the 16 and 24 GiB rows carry the same index figures, as the audit's mm3 table's do.

"Booked, unused at start" is the room audit's framing (`ref/REPORT-room-audit-144.md:57`): the whole-context
reservation less the load's 4096 cells, `(context - 4096) x 15,360` - the headroom that stands empty while the
chats are short. The switch frees the whole-context booking (`context x 15,360`); of that, the load's 4096 cells
(60 MiB) stay in use and the region grows past them by the experts' give-way. The audit's 1.82 GiB (1 chat at
131072) is `(131072 - 4096) x 15,360`; the planner's guarantee drop is `131072 x 15,360 = 1.875 GiB`; the 60 MiB
between them is the load's cells.

The reservation scales with the context, so the elastic index is worth more at the model's longer contexts: at
262144 it is 3.75 GiB a chat, at 1048576 (the menu's reach, `docs/models/minimax-m3.1-flash.md:55`) 15 GiB a chat.
The table gives the plan's two contexts - 131072 and the trained 65536 (the family pack's `kTrained`, the setup's
fallback where nothing larger fits); the test below pins the menu's 1048576 too - the plan's "the model's full
context" read both ways, the figures scaling linearly in the context (the review's nit N1).

## The code's figures (verification)

The CPU test computes these with the planner itself. `test_index_grows`
(`models/mm3/tests/mm3_spec_test.cpp:823-968`) pins the four things the plan names:

- **The declaration**: off keeps the index `Tier::vram` at the whole context and marks nothing growing; on marks
  only the index growing - the same part, the same bytes, the same placement, the note by name.
- **The plan's figures** at 16 and 24 GB with 1 and 2 chats at 131072, at the trained 65536 and at the menu's
  1048576 - the model's own reach (`docs/models/minimax-m3.1-flash.md:55`; the plan's "the model's full
  context" read both ways, the review's nit N1): the
  index's whole-context footprint leaves the guarantee and the need - by exactly `rows x context x ix` - and the
  must is untouched.
- **Growth over the line and a restored long chat**: the Store grows the index region past the load's cells, and a
  park and a bring-back keep it resident at the grown size (the region comes back sized by the chat's tokens,
  `runtime/conv/src/store.cpp`'s `part_to_host` and `make_resident`).
- **Give and take back**: the `CardBudget` over this family's cache makes room for a growth past the budget (the
  experts give way, at most down to their floor) and a quiet point takes it back.

`392 checks, 0 failed` (the 360 the review re-ran, plus the 32 the menu's 1048576 context adds - 2 cards x 2
chats x the 8 figure checks; the review's nit N1). The code's index formula is confirmed on the family's 6-layer pack: `ix = 1536`
(`= 6 layers x 256`, 256 = ix_dim 128 x 2 BF16), and the guarantee drops by exactly `rows x context x 1536`
(16 GiB / 1 chat / 131072: 1,031,798,784 -> 830,472,192, a drop of 201,326,592 = 1 x 131072 x 1536). The table
above applies the same formula to the real model's 60 layers (`ix = 60 x 256 = 15,360`).

## The trade-off, stated plainly

Before, the load reserved the whole-context index: the CTX-3 check verified it fit beside the experts, and a chat
could grow to the full context without ever meeting a full card - but the reservation was "booked, unused at
start", costing the experts that room at the load (the room audit's open question 4). After, the load does not
reserve the index: the plan is the more likely to be accepted and the experts keep the room at the load, and the
index's room is lent dynamically by the give-way as the region grows.

The cost: the plan-time check no longer verifies the whole-context index fits beside the experts at their floor.
The guarantee is carried by the give-way, and a chat that grows past what the card holds - the experts at their
floor and the region still needing more - fails by name at growth time rather than the load being refused. This is
the same trade the old engine's elastic index made (`el_pos` grew by taking the coldest resident experts,
`src/mm3/mm3_model.cu:2366-2367`) and the one QFN's elastic K/V (`models/qfn/qfn_kv_room.cpp:15-21`) and
Ling's elastic K/V (`src/ling/ling_elastic.hpp:1-8`) make; Ken's rule - context not in use
costs nothing - is what it buys. Whether the full context is reachable on a given card - whether the experts at
their floor plus the whole-context index fit - is exactly the room audit's open question 4, and card test 2 below
measures it.

## The CUDA build and the HIP syntax pass (the plan's scope line - no card)

The plan's scope line is "CPU + CUDA build + HIP syntax only: no card", and ref/RULES.md:4 binds: build only
the targets the change touches (at most 6 jobs, `nice -n 10`), and for HIP compile only the changed files with
the command from `compile_commands.json` - never the full `hip_syntax_check.py` sweep, which the integration
runs once. (The branch's first record here said "no CUDA, no HIP" on two claims this worktree falsifies: a
direct-include-only grep missed that the changed `model.hpp` rides a CUDA/HIP translation unit by inclusion,
and a PATH probe missed the toolchains the plan names. The review - `REVIEW-RESULT.md`, finding F2 - is why
this section is what it is now; the checks below were run to carry the plan's scope line out.)

The changed files are three headers (`include/saguaro/model/model.hpp`, `models/mm3/mm3_spec.hpp`,
`app/model_host/host_plan.hpp`) and one CPU-only test (`models/mm3/tests/mm3_spec_test.cpp`); none is a
`.cu`/`.cuh`, but the exposure is not zero. The true exposure, traced over every `.cu`/`.cuh` in the tree
(340 files; `scratch/trace_includes_fix.log`) and over every entry of the HIP database's compile_commands
(`scratch/hip_exposure.py` -> `scratch/hip_exposure.log`):

- **`models/ling/ling_host.cu` is the only CUDA/HIP translation unit that reaches a changed header**: it
  includes `model/model.hpp` via `models/ling/ling_spec.hpp:31` (also `ling_host.hpp:4`, `ling_draft.hpp:18`,
  `ling_vision_host.hpp:19`), and it is compiled by nvcc into `ling_model`
  (`models/ling/CMakeLists.txt:8,12-13`) and as LANGUAGE HIP in the HIP build (same file, the
  MAYA_ENABLE_HIP branch). No `.cu` reaches `mm3_spec.hpp` or `host_plan.hpp`.
- The HIP database's `.cpp` entries reach the changed headers more widely: `host_plan.hpp` rides
  `app/model_host/host_main.cpp` alone, `mm3_spec.hpp` rides `models/mm3/mm3_runtime.cpp` and
  `models/mm3/register.cpp` alone, and `model.hpp` rides some 45 further `.cpp` TUs (the family hosts, the
  store, the host app) - the pre-existing surface, the branch's one added field carrying no HIP-conditional,
  the same sources the CPU build compiles (`saguaro_host` built in the CPU rebuild), and the integration's
  one-time full sweep covers the rest.
- `mm3_spec_test.cpp` is a CPU-only test, not in the database (the configure's tests are off) - no HIP part,
  no check owed, said so.

Both checks were run here - builds and syntax passes only: no GPU test binary, no engine, no
`nvidia-smi`/`rocm-smi` load.

- **CUDA** - the one target the change touches: `ling_model`, the target that compiles `ling_host.cu`
  (`models/ling/CMakeLists.txt:12-13`). Configured `-DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75` (the repo's default
  arch, `tools/build.py:45`) `-DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`, tests off
  (`scratch/build-cuda`, its CMakeCache verified), then built with nvcc 13.1.115, -j6, `nice -n 10`, the
  target's objects removed first so `ling_host.cu` and `register.cpp` compile fresh
  (`scratch/cuda_build_fix.log`): **"Built target ling_model"**, `ling_host.cu.o` compiled, `libling_model.a`
  linked, rc 0 - no warning in a changed file or in `ling_host.cu` (the target's build log carries none at
  all).
- **HIP** - through the one-time configure the brief names (`tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`; its
  758-entry database at `scratch/hip-syntax/configure/compile_commands.json`, its full sweep stopped at the
  database write - the integration runs the sweep once), `-fsyntax-only` through the database's own recorded
  commands (the tool's `entry_command`: the entry's flags, `-o`/`-c` dropped, `-fsyntax-only` appended) for
  the changed headers' translation units: `models/ling/ling_host.cu` **rc 0, clean for gfx1201**
  (`scratch/hip_fix_models_ling_ling_host.cu.log`; 4 warnings, every one pre-existing and outside the diff -
  `ling_host.cu:682`'s `cudaSetDevice` nodiscard, disclosed in the prior review `eb1b4b0141`, and the ROCm
  headers `amd_hip_runtime.h:206`, `amd_device_functions.h:82,149`), and the three `.cpp` TUs that directly
  include the branch's new headers - `host_main.cpp`, `mm3_runtime.cpp`, `models/mm3/register.cpp` - **rc 0,
  no warning** each (`scratch/hip_fix_*.log`).

The CPU tests verify the change's C++ side: `mm3_spec_test` 392/0, and `store_test` and `host_place_test` -
the two targets that construct `StatePart` positionally - compile and pass, so the new field's placement
(before `ring`/`ring_live`) breaks no initializer; every positional `StatePart` init in the tree sets eight
fields (through `blocks`), and the `ring` fields are set by assignment.

## The card commands (the manager's - none run here)

One machine has held this model: mangonel, 4 x T4 (sm_75); hold the cards first (`tools/card_hold.py`).
`P=/opt/llm/models/MiniMax-M3.1-Flash-Maya-S/pack`, and the learned profile at
`/opt/llm/saguaro/data/expert-profile-mm3.bin`. None of these commands was run - the branch had no card. The
smallest machine that holds the model goes first: try one card with `--devices 0`, else two, else the four. This
engine is not bit-repeatable: where a step compares two runs, run the reference twice and compare against that
spread. The draft is orthogonal to the index; these runs carry no `--draft`.

1. **The elastic index on / off, and the plan's figure** (the switch's gate; the room audit's open question 4 - one
   card, a long-context chat beside experts). Elastic, the switch on:

       SAGUARO_MM3_INDEX_GROWS=1 SAGUARO_MM3_PROFILE=/opt/llm/saguaro/data/expert-profile-mm3.bin \
         build-host/saguaro-model --family mm3 --pack $P \
         --devices 0 --parallel 1 --max-context 131072 --chunk 1024 --serve

   Reference - the same host, the switch off (the index at the whole context, as every unit before had it):

       SAGUARO_MM3_PROFILE=/opt/llm/saguaro/data/expert-profile-mm3.bin \
         build-host/saguaro-model --family mm3 --pack $P \
         --devices 0 --parallel 1 --max-context 131072 --chunk 1024 --serve

   and `--plan` with the same flags for each (the plan's figure, no serve).

   Pass: the elastic run's load line "the index keys grow with the conversation (SAGUARO_MM3_INDEX_GROWS=1): the
   plan books the index at the load's cells, not the whole context, and the experts give way as the region grows"
   and the placement's note say it; `--plan` shows the elastic run's card figure lower by the index's whole-context
   share (the table: 1.875 GiB at 1 chat / 131072) and the experts' room higher by it; a chat grown toward the
   context never meets a full card - as the index region grows the experts give way (the give-way lines
   "mem.give owner=expert cache ... for a conversation's ...") and at a quiet point they come back; the grown
   chat's greedy tokens match the reference run within its spread; no CUDA error on stderr.

2. **The full context beside the experts at the floor** (the room audit's open question 4, the card that decides
   it): the elastic run above grown to the model's full context, with a second chat beside it so the experts have a
   floor to give down to:

       SAGUARO_MM3_INDEX_GROWS=1 SAGUARO_MM3_PROFILE=/opt/llm/saguaro/data/expert-profile-mm3.bin \
         build-host/saguaro-model --family mm3 --pack $P \
         --devices 0 --parallel 2 --max-context 131072 --chunk 1024 --serve

   Pass: the plan is valid (need <= capacity) with the index out of the guarantee; both chats answer correctly as
   they grow; where the card cannot hold the whole-context index beside the experts at their floor, the growth
   fails by name (the conversation's index region cannot grow) rather than hanging or corrupting. The manager
   grades the trade-off this report states: whether the 1.875 GiB a chat frees keeps the experts the room the old
   engine's elastic index (`el_pos`) would have - the old program with its elastic index on is the behaviour being
   matched (`build-host/saguaro-mm3 --pack $P --gpus 0 --max-context 131072 --chunk 1024`, `SAGUARO_MM3_ELASTIC`
   on from 32768 by default, `docs/SETTINGS.md:2306`).

## Checks run (no card)

- `mm3_spec_test`: 392 checks, 0 failed (`scratch/build/models/mm3/mm3_spec_test`,
  `scratch/mm3_spec_test_fix.log`; the review's nit N1 - the menu's 1048576 context added to the test's loop,
  the 360 the review re-ran plus 32).
- `store_test`, `host_place_test`: built clean (the `StatePart` layout's positional-init consumers).
- `tools/check_env_ban.py`: rc 0 - "3204 reads, all in the allowlist (2350 pairs)"; the new switch is read in
  `models/mm3/`, which the check does not scan (it scans `src/` and `engines/` and every `.py`), as the family's
  existing `SAGUARO_MM3_STAGES` / `SAGUARO_MM3_DEV_LOGITS` reads are not.
- `tools/gen_env_switch_table.py --check`: rc 0 (the generated `serve/env_switches.py` is unchanged - the scan
  takes `src/`, `engines/`, `models/qfn`, `runtime/mem`, not `models/mm3`).
- `tools/test_settings_doc.py`: 5 OK (the switch is a family development switch, no `docs/SETTINGS.md` row owed).
- The CUDA build and the HIP syntax pass: carried out and green - the section above (the one touched target
  `ling_model` built with nvcc 13.1, -j6, `nice -n 10`, no warning in a changed file or in `ling_host.cu`;
  `-fsyntax-only` clean for gfx1201 on `ling_host.cu` and on the three `.cpp` TUs that directly include the
  branch's headers, through the one-time configure's database). No GPU test binary run, no engine, no
  `nvidia-smi`/`rocm-smi` load: the card tests are the manager's, below.

## Commits

- `bc43007fab` - MiniMax on the model host takes card room for its index as the chat grows (the port: step 2).
- `e13676f040` - MiniMax's elastic index pinned: the plan's figures, the growth, the give-way (the tests: step 3).
- this report (step 3's record), committed named-path `-f` past the shared git-dir exclude, the branch's way.

The review's fixes (`REVIEW-RESULT.md`, verdict FIX-FIRST): `103aafb44d` the QFN/Inkling reference record
(F1); `23a54951a3` the CUDA build + HIP syntax pass carried out and the record corrected (F2); this commit's
test + figures (N1 - the menu's 1048576 context pinned too); N2 recorded, not fixed - each in
`FIX-REPORT-mm3-index-elastic-145.md`.