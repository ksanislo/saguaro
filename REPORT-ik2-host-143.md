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
| ik2_host_test (parts, addresses, placement, refusals, every expert's bytes in RAM; synthetic GGUF) | 93 checks, 0 failed |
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

## Next unit

The card test and its fixes. Then drafting: docs/design/IK2-ON-HOST.md, unit 2, says why the window's records must be part
of the chat's state. Nothing of it is written yet.
