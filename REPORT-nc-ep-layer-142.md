# REPORT-nc-ep-layer-142 - per-layer EP off/on (ELASTIC-HOST-PLAN §4, step 5)

Base `saguaro/q1-merge-142a`. Switch `SAGUARO_NC_EP_PER_LAYER=1`, OFF until measured (unset/0 =
the old whole-pair behaviour, byte-for-byte the code path it had). One log line at build when on:
`models/nemochonk/model/nc_experts.cpp:246`.

## Step 1 - §4 against today's code

§4 still describes the code: `give_vram` called `ep_off(dev)` before evicting any chunk
(`nc_experts.cpp:486` before), and `ep_off` walked every layer of the pair and evicted the far
card's experts for all of them; `ep_on` restored the pair only when every chunk of both pools was
allocated (`whole`, old `nc_experts.cpp:646-655`). Two things §4 predates, both kept: the
by-number split of speed2 (`77d97405ea`, `ep_assign_layer` now takes no use counts) - `ep_on`
per layer re-derives with the same `ep_assign_layer`, so a take-back restores the load's split,
not a use-ranked one; and `build()` already drops EP for a short card's pair alone
(`nc_experts.cpp:297-313`), which is untouched. The graph key is still the single global
`NcModel::ep_on()` (`nc_model.cpp:2625`) and capture is still gated off (`can_capture` false);
scoped graph invalidation is step 6, not this step.

## What changed

- `models/nemochonk/model/nc_experts.hpp:138-141,160` - `ep_off_layer(int)`, `ep_on_per_layer(int)`,
  the build-time `ep_per_layer_` flag.
- `models/nemochonk/model/nc_experts.cpp:241-246` - the switch, read once at `build()`, logged.
- `models/nemochonk/model/nc_experts.cpp:487-536` - `give_vram`: legacy keeps the upfront
  `ep_off(dev)`; per-layer mode evicts the coldest chunks first, records the layers whose experts
  were actually evicted, and only then turns those layers off. A chunk of only free slots, or a
  chunk on one layer's experts, touches no other layer's EP.
- `models/nemochonk/model/nc_experts.cpp:618-639` - `ep_off_layer`: one layer's far experts leave,
  `far_dev = -1`; legacy `ep_off` now delegates to it per pair layer.
- `models/nemochonk/model/nc_experts.cpp:641-699` - `ep_on_per_layer`: the layers `dev`'s pair
  lost are re-derived by number and checked as a set against the slots allocated now (not
  "every chunk back"), so a layer comes back as soon as its split fits; other pairs are never
  touched, and a layer that is not resident after `fill_free` is put straight back off. This set
  check, not one layer at a time, is forced: restoring one layer while its neighbours stay off
  would overload its owner, which holds every off layer's experts.
- `models/nemochonk/model/nc_model.cpp:2860-2864,2887-2891` - comments only: `give_way` /
  `take_back` still drop the whole graph cache on any move. Safe (never a stale replay), and the
  recorded step of an untouched layer is dropped, not kept - keeping it is step 6.
- `models/nemochonk/tests/model_place_fake_test.cpp:575-` - the fake-card test (below).

No GPU code was added or changed; the two `.cpp` files above are host code compiled into the
GPU libraries, so HIP/CUDA syntax was checked (below). The test file has no GPU part: it is a
`gpu::fake` test, built only on the CPU build (`models/nemochonk/CMakeLists.txt:441-452`).

## Tests (CPU only, one at a time)

New test, at `NcExperts` over `gpu::fake` with 32 synthetic layers (4 experts each, half on the
far card - the tiny fixture has only 3 MoE layers, so one 32-slot chunk touches all of them
there and cannot discriminate): with the switch on, one chunk given on card 1 turns EP off only
for the layers that chunk evicted (the rest keep every expert's card, far ones included), off
layers are all their owner's; the chunk back re-pairs every layer, every expert resident, on the
load's by-number split. Answers: the H1 block in the same test (switch off) pins bit-for-bit
logits through `NcModel::give_way` / `refill_experts` / `take_back` against the single-card
reference; the new block pins residency and homes, and the switch-off path is unchanged code.

Results:

- `nemochonk_model_place_fake_test`: 947 checks, 0 failed (includes the new per-layer block and
  the unchanged H1 whole-pair block).
- `nemochonk_model_place_fake_test_pooled` (`NEMOCHONK_LANE_POOL=1`): passed.
- `nemochonk_graph_fake_test`: 58 checks passed (whole-cache invalidation drop).
- HIP: `tools/hip_syntax_check.py` configured once (gfx1201, 674 entries); the full sweep was
  stopped and only the two changed files were run through their `compile_commands.json` entries
  with `-fsyntax-only`: `nc_model.cpp` and `nc_experts.cpp` both exit 0.
- CUDA: `nemochonk_model` built with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  `-DCMAKE_CUDA_ARCHITECTURES=75`, `-j6`: exit 0 (pre-existing `exl3.cu` warnings only).

## Card test still owed (manager only, no GPU run here)

Name: `nc-ep-layer-142` paired-card A/B - two T4s (P2P pair), one chat then two, decode of a
fixed prompt, `SAGUARO_NC_EP_PER_LAYER=1` against unset, with a give-way forced on one card
mid-run (a second chat admitted past the expert cache floor) and a take-back at the next quiet
point. Pass rule: (1) with the switch on, the untouched layers stay paired - decode tok/s after
the give-way is above the switch-off run's, and no layer that kept EP is re-captured or
re-uploaded (watch the `SAGUARO_NC_EP_PER_LAYER=1` line and `gave_vram` / upload counts);
(2) greedy tokens identical to the switch-off run on both arms; (3) after the take-back, every
layer is paired again and decode returns to the pre-give-way rate within measurement noise.
Fail (do not switch on) if (2) differs or (1) shows EP off for layers the give-way did not touch.

## Open questions

- Scoped graph invalidation (step 6): the whole-cache drop on any give/take-back is still in
  place; with capture still gated off this costs nothing yet, but it must land before capture is
  enabled or one layer's move re-captures the whole step.
- `ep_on_per_layer`'s set check means a take-back that regrows only part of a pool restores
  nothing until the final assignment fits the allocated slots - correct, but the win is on the
  give-way side (untouched layers keep EP); measure whether the A/B shows that alone is enough.
- Per-expert freeing inside a chunk (§4, L) was not done: chunk granularity still decides which
  layers a give-way touches. Revisit only if the card A/B shows chunk size still hurting.
