# Inkling 2 on the model host: state at the end of this run

Branch `saguaro/q1-ik2-host-143`, from f0959635ef. No GPU was used and no engine was started. **Nothing here has
produced a token yet**: the code compiles and its CPU tests pass; the card test below decides whether it works.
`saguaro-ik2` stays the default.

## What is there

- `models/ik2`: the family `ik2` (architectures `inkling2`, `inkling2_loop`), registered in `saguaro-model`. It
  declares geometry, state parts and placement from the GGUF's headers, for one card or tensor parallel over a pair.
- `ik2_engine`: today's src/ik2 built a second time as a library (`SAGUARO_IK2_HOSTED`, calls in
  src/ik2/ik2_host.hpp). Load, prompt pass and one-token step are the engine's own; the chat's state is the host's.
- Experts in RAM for one card: `HostExperts` over runtime/experts (merged from 40b280829f) and the engine's own dynamic
  offload path. A GGUF whose experts do not fit is served from RAM instead of refused.
- Several chats in one shared step (up to 8 rows a pass) on one card that holds every expert; elsewhere one after another.
- With the hosted blocks removed, ik2_main.cu differs from the old file in five places that now read `stride[0]` where
  they read `slot_bytes`; the two are equal in `saguaro-ik2`.
- `src/ik2/ik2_config.hpp`: the GGUF configuration reader, moved out of the Metal engine unchanged.
- `ik2_card_test`: greedy tokens through the family without the host, for the card check.
- `docs/design/IK2-ON-HOST.md`: who does what, what the host lacks, the units left.

## Tests

| Check | Result |
|---|---|
| ik2_host_test (parts, addresses, placement, refusals, every expert's bytes in RAM; synthetic GGUF) | 111 checks, 0 failed |
| ik2_hosted_call_test (a call that throws, the calls behind it, a read's stop flag) | 15 checks, 0 failed |
| ik2_store_test (grow, checkpoint, park, save, load by a new store; host memory, FP16 and FP8) | 25 checks, 0 failed |
| serve.test_model_host with the toy host | 60 ran, 0 failed, 24 skipped (they need a card or the fake-card build) |
| host_loop_test | OK |
| ctest: ik2_convs, host_loop, host_devices, scheduler_replay, host_e2e_py (CUDA build, no card visible) | passed |
| ctest: host_place, host_pictures (build without CUDA) | passed; host_place aborts in the CUDA build without a card (Glimmer calls cudaSetDevice) |
| experts_source_test (merged code, not this branch's) | 1 failed check in 1 of 9 runs, see below |
| tools.test_layering | 9 tests, OK |
| HIP syntax (gfx1201): ik2_main.cu both ways, models/ik2, host_mem.cpp, main.cpp, host_main.cpp | all rc 0 |
| CUDA, sm_75: `saguaro-model` and `ik2_card_test` | built and linked |
| CUDA, sm_75: `saguaro-ik2` | built and linked |

Not run: any card, any token, the full ctest suite. On a card nobody has seen: the offload path over the family's RAM,
the shared step, the graphs kept a chat.

experts_source_test failed once at source_test.cpp:496 (the ledger's bytes against the store's, after threads that read,
give way and swap). The other eight runs passed. The experts-tier branch has since changed this very path (50410ff7fd,
"does not forget pages a reader outlasted"); that commit is not merged here and was not tested against this failure.
This family calls neither give_way nor replace on the store.

The needs for Inkling-2-Mini-T4-NVFP4-IQ3_XXS, one chat, FP16 K/V (32,768 bytes a position, as families/ik2.py has it):
one card at 16,384 positions 15.41 GiB; a pair at 131,072 positions 11.70 GiB a card. The work buffers in these
figures are an estimate.

## Limits against today's engine

- One T4: the state is reserved at the full context from the start, so a long context leaves fewer experts in VRAM even
  while the chat is short. Today's engine lends that room to experts; the host path does not yet.
- Experts in RAM need all of them in RAM (12 to 15 GiB for the Mini) and 2 GiB more; there is no reading from the drive.
- Several chats with experts in RAM or on a pair run one after another.
- No drafting, no pictures, no K/V streaming, no Strata packs, at most two cards.
- A single chat's logits pass through host memory on every token; the cost is not measured.

## Card test (first thing to run)

Claim the cards and pin the clocks as usual. Configure with `-DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON`, build
`saguaro-ik2 ik2_card_test saguaro-model`; B is the build folder.

    M=/opt/llm/models/Inkling-2-Mini-T4-NVFP4-IQ3_XXS/Inkling-2-Mini-T4-NVFP4-IQ3_XXS.gguf
    python3 -c "print(','.join(str(1000 + i * 7919 % 50000) for i in range(3000)))" > ids.txt
    export SAGUARO_IK2_KV=f16

One T4 (`CUDA_VISIBLE_DEVICES=0`):

    $B/saguaro-ik2 --model $M --max-context 8192 --chunk 2048 --drafting off --kv-streaming off --tokens @ids.txt --gen 128
    $B/models/ik2/ik2_card_test --pack $M --max-context 8192 --tokens @ids.txt --gen 128
    $B/models/ik2/ik2_card_test --pack $M --max-context 8192 --tokens @ids.txt --gen 128 --move

Experts in RAM, one T4, the same prompt (needs about 14 GiB of free RAM):

    $B/saguaro-ik2 --model $M --max-context 65536 --chunk 2048 --drafting off --kv-streaming off --tokens @ids.txt --gen 128
    $B/models/ik2/ik2_card_test --pack $M --max-context 65536 --tokens @ids.txt --gen 128
    $B/models/ik2/ik2_card_test --pack $M --max-context 65536 --tokens @ids.txt --gen 128 --slots 1024

Several chats, one T4, small enough that every expert stays in VRAM:

    $B/models/ik2/ik2_card_test --pack $M --max-context 4096 --tokens @ids.txt --gen 64 --chats 2

Pass rule: with experts in RAM the three `generated:` lines agree (the load's log must say the experts are read from
RAM); `--chats` prints "the same ids alone and shared" for each chat. A late difference between alone and shared may be
a near tie between two kernels: look at the token before calling it a fault.

A pair on one socket (`CUDA_VISIBLE_DEVICES=0,1`): the same three, with `--tp 2` for saguaro-ik2 and `--devices 2` for
ik2_card_test.

Pass rule for the first block and the pair: within a layout, the three `generated:` lines are the same 128 ids. `--move` relocates the K/V in
mid-answer, as the host's growth does. The prompt passes 2,048 tokens on purpose, so it is read in two passes.

Then the host itself, with nvidia-smi's peak a card noted beside the plan's `need_bytes`:

    $B/saguaro-model --pack $M --devices 0 --parallel 1 --max-context 8192 --plan      (one T4)
    $B/saguaro-model --pack $M --devices 0,1 --parallel 1 --max-context 131072 --plan  (the pair)

Pass rule: both plans are valid, and the memory used stays at or under the need. After that, a real chat through
serve/server.py, and tokens a second and prompt speed against saguaro-ik2 before any default changes.

For the review's fixes, on cards:

- One T4 at `--max-context 65536 --parallel 1`: the plan's cache slots against the pool the engine's log reports (it must not
  be smaller), and nvidia-smi's peak against `need_bytes`.
- A P40: the same at 131072. No line about the prompt pass by layers, and the peak under the plan.
- Stop the service during a long read: it ends within one pass of 2,048 tokens.

## The review's faults (REPORT-ik2-host-review-143), checked and fixed

| Fault | True? | What was done | CPU test that fails without it |
|---|---|---|---|
| 5. An exception hangs the caller | yes | `CallGate` (src/ik2/ik2_hosted_call.hpp): the call returns the exception's words, every later call is refused with them, the caller never waits for a dead thread. The engine must be started again: its tables are not trusted after a throw | ik2_hosted_call_test: aborts without the catch |
| 1. The prompt pass's scratch is not booked | yes, but not fatal at the load: it is made only with 20 GiB free, so never on a 16 GB card | not made on the host at all: only `saguaro-ik2`'s own loop uses that pass. Saves up to about 1.5 GiB of VRAM on a P40 and, at 1M context, about 448 MiB of pinned RAM (from the formulas) | none (engine code; card check above) |
| 2. Pinned staging and the fetch stage are not booked | yes | `cache_stream_bytes` = stage (36 MiB for IQ3_XXS, 103 MiB for UD-Q4_K_XL, tables included) + the 1 GiB the engine leaves free there; `host_bytes` = 20 MiB of staging | yes, both |
| 3. A valid plan, then no RAM at the bind | yes | the RAM is asked in `bind` before the engine starts, where the plan's slots leave experts off the card. `--plan` itself still says valid: see below | yes |
| 6. Refusals that take memory first | a: no, a Strata pack never reached the engine, but the words were wrong; b: only for a direct `load`, the family refuses q4 before; c: yes | a: refused by name in `read_geometry` and `load`. b: refused in `load` before the thread starts. c: a failed open gives everything back | a and c yes; b none |
| 7. A stop is seen late | yes in the first pass | the flag is read before every pass, the first included. A decode step stays whole: it is one pass, and the host samples every row of a step that returns ok | yes (`in_passes`) |
| 8. Work buffers not listed | partly: `g_stage` is not made on the host, `g_w16` was in the figure | every buffer listed in `work_bytes`; with Pascal's upcasts (93 MiB) on a card not known to be newer. IQ3_XXS: 1.35 GiB up to 256K (under the engine's 1.5 GiB reserve, so no change), 2.11 GiB at 1M (was 1.99) | yes, for the decode buffer and the upcasts |
| 4. Experts do not give way | partly: the full context of every chat is reserved, so no chat starves; the room is wasted, not missing | a plan only: docs/design/IK2-ON-HOST.md, "Unit 3" | - |

`saguaro-ik2` did not change: ik2_main.cu with the hosted blocks taken out is the same text before and after.
The figures are read from the code, not measured. A stop still waits for the pass that runs.

**For the shared files** (not touched):

- `--plan` says valid although the RAM granted for the experts is less than the family needs and `expert_ram_whole` is set.
  `mem::grant_expert_ram` could refuse there; the family can only refuse in `bind`.
- `topology_of` does not fill `DeviceFact::cc_major`. So this family plans every card as Pascal, and mm3's refusal of cards
  below 7.0 never fires.

## Trial merge into saguaro/q1-ports-merge-144 (40319ca6ae)

Four files conflict, all in models/ik2; ik2_main.cu, ik2_model.cpp and the CMake files merge by themselves.

- `ik2_experts.cpp`: take this branch's file and hand the new `mem::Ledger* ledger` through `open` and `take` to `OsHostMem`.
- `ik2_experts.hpp`: that branch's `open`, and the ledger in `take`.
- `ik2_spec.hpp`: that branch's side (the loop over `host_bytes` stays deleted), with `work_bytes(g, ctx, tp, pascal)`.
- `ik2_host_test.cpp`: that branch's side, with `d0.host_bytes == fam::pinned_bytes(g)` in place of `== 0`.
- Worth adding there: the check of the granted `cfg.expert_ram_bytes` in `ram_for_experts` too, so that a short grant is
  refused before the dense weights are loaded and not after.

Resolved this way (files in build-host/tmp/mg/models/ik2, not committed), ik2_host_test passes 112 checks and ik2_store_test 25.
The merged tree was not built with CUDA.

## Next unit

The card test and its fixes. Then drafting: docs/design/IK2-ON-HOST.md, unit 2, says why the window's records must be part
of the chat's state. Nothing of it is written yet.
