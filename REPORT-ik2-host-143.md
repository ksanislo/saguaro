# Inkling 2 on the model host: state at the end of this run

Branch `saguaro/q1-ik2-host-143`, from f0959635ef. No GPU was used and no engine was started. **Nothing here has
produced a token yet**: the code compiles and its CPU tests pass; the card test below decides whether it works.
`saguaro-ik2` stays the default.

## What is there

- `models/ik2`: the family `ik2` (architectures `inkling2`, `inkling2_loop`), registered in `saguaro-model`. It
  declares geometry, state parts and placement from the GGUF's headers, for one card or tensor parallel over a pair.
- `ik2_engine`: today's src/ik2 built a second time as a library (`SAGUARO_IK2_HOSTED`, calls in
  src/ik2/ik2_host.hpp). Load, prompt pass and one-token step are the engine's own; the chat's state is the host's.
- With the hosted blocks removed, ik2_main.cu is the old file line for line, so `saguaro-ik2` is unchanged in source.
- `src/ik2/ik2_config.hpp`: the GGUF configuration reader, moved out of the Metal engine unchanged.
- `ik2_card_test`: greedy tokens through the family without the host, for the card check.
- `docs/design/IK2-ON-HOST.md`: who does what, what the host lacks, the units left.

## Tests

| Check | Result |
|---|---|
| ik2_host_test (parts, addresses, placement, refusals; synthetic GGUF, no GPU) | 82 checks, 0 failed |
| ik2_metal_engine_test after the reader moved (CPU path) | 8 checks, 0 failed |
| tools.test_layering | 9 tests, OK |
| `saguaro-model` built without CUDA: `--describe` and `--plan` on the real one-T4 pack | answers; see below |
| HIP syntax (gfx1201): ik2_main.cu both ways, ik2_model, ik2_state, main.cpp, host_main.cpp | all rc 0 |
| CUDA, sm_75: ik2_main.cu with SAGUARO_IK2_HOSTED | compiles |
| CUDA, sm_75: `ik2_engine` built; `ik2_card_test` linked against it (by hand, with CMake's link line) | links |
| CUDA: `saguaro-model` linked | **not built in this run** (the box was loaded by other builds): build it before the card test |

Not run: the full ctest suite, serve.test_model_host, the store round trip for this family's parts, any card.
`--plan` in a build without CUDA knows no card's memory, so it prints the needs and calls the plan invalid.

The needs for Inkling-2-Mini-T4-NVFP4-IQ3_XXS, one chat, FP16 K/V (32,768 bytes a position, as families/ik2.py has it):
one card at 16,384 positions 15.41 GiB; a pair at 131,072 positions 11.70 GiB a card. The work buffers in these
figures are an estimate.

## Limits against today's engine

- One T4 holds only about 16K positions in FP16 beside this pack's experts: today's engine moves experts to RAM to go
  further, the host path refuses instead. For one-card users this is the gap that matters most.
- One chat (`--parallel 1`), no drafting, no pictures, no K/V streaming, no Strata packs, at most two cards.
- The logits pass through host memory on every token; the cost is not measured.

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

A pair on one socket (`CUDA_VISIBLE_DEVICES=0,1`): the same three, with `--tp 2` for saguaro-ik2 and `--devices 2` for
ik2_card_test.

Pass rule: within a layout, the three `generated:` lines are the same 128 ids. `--move` relocates the K/V in
mid-answer, as the host's growth does. The prompt passes 2,048 tokens on purpose, so it is read in two passes.

Then the host itself, with nvidia-smi's peak a card noted beside the plan's `need_bytes`:

    $B/saguaro-model --pack $M --devices 0 --parallel 1 --max-context 8192 --plan      (one T4)
    $B/saguaro-model --pack $M --devices 0,1 --parallel 1 --max-context 131072 --plan  (the pair)

Pass rule: both plans are valid, and the memory used stays at or under the need. After that, a real chat through
serve/server.py, and tokens a second and prompt speed against saguaro-ik2 before any default changes.

## Next unit

Card check and its fixes; then experts in RAM for one-card users or drafting, whichever the measurements favour. The
brief's order says drafting; the one-T4 context limit above is the argument for experts in RAM first.
