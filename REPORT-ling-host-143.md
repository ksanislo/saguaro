# Ling on the shared model host: report

Branch `saguaro/q1-ling-host-143`, base `f0959635ef`, 2026-12-26 (PST). Nothing ran on a GPU and no engine was
started: **whether Ling loads or answers through `saguaro-model` is not known yet.** `saguaro-ling` stays the default.

## What is written

- `models/ling/`: the family `ling` (`bailingmoe3`). It reads the GGUF header, declares the state parts and places the
  blocks on one or several cards; `ling_host.cu` is the Model: load, read, steps of one token for several chats (one
  after another in a step). Growth, parking and saves are the host's. No kernel is copied or changed.
- `src/ling`: `Options::host_state` (off), the seam the family uses; the file reader moved to `ling_gguf.hpp`; the
  engine's sources are one library, `ling_engine`, used by both programs.
- K/V in both of today's formats: `f16` (the default, as today) and `q8` (`--kv` / config key `"kv"`).
- 1M context with today's YaRN step. The rows' rope level is stored beside the rows, so rollback, park and save keep it.
- The experts' RAM is in the plan and handed to the engine; the chats may hold only the rest.
- The expert pool grows back at a quiet point after it gave way, to its size at the load.
- `docs/design/LING-ON-HOST.md`: inventory, the seam, what the host lacks, how it moves onto `runtime/experts`, units.

Shared files touched: `model.hpp` (`Caps::kv_formats`, `Placement::expert_ram_bytes`, `ModelConfig::kv`,
`ModelConfig::expert_ram_bytes`), `app/model_host`, `serve/model_host.py`, `CMakeLists.txt`, `setup.py`, three tools.
A family that sets none of the new fields is planned as before.

## Checks

| Check | Result |
|---|---|
| `saguaro-model` and `saguaro-ling`, CUDA 13.1, sm_75, GCC of mangonel | both compile and link |
| HIP syntax, gfx1201, ROCm 7.1 headers: 10 files (`src/ling`, `models/ling`, `app/model_host`), with `tools/hip_syntax_check.py`'s own configure and sweep limited to them | 10 of 10 compile; nothing linked for HIP |
| `ling_spec_test`: header, parts and plan on a made-up file; two chats through growth, park, rollback, save and restore in `f16` at 4K and `q8` at 16K | 86 checks, 0 failed (plain memory stands in for the cards; no Ling arithmetic) |
| `ling_yarn_test`, with the way back added (formulas in double, not the FP16 kernel) | 44,000 checks, 0 failed |
| `ling_unit_test`, `ling_capture_test`, `ling_mv_heads_test`, `ling_gu_clamp_test` | pass |
| `host_place_test` (experts' RAM and `--kv` added), `host_loop_test`, `host_devices_test`, `scheduler_replay_test`, `host_e2e_py` | pass |
| `host_fake_cards_py` (NemoChonk and Glimmer through the changed host, on fake cards) | 22 run, 1 skipped, 0 failed |
| `serve.test_model_host` run alone | 60 run, 53 skipped (they need built programs; the two host tests above run them), 0 failed |
| tools: build stamp, POSIX guards, pre-75, QFN DLCM | pass |
| `--plan` on the published pack, CPU build | read; `--kv q4` refused by name; `valid: false`, as that build knows no card: **no valid plan has been seen on real card sizes** |

## Not checked

`saguaro-ling` against its old build (the seam is off there, but the file was edited), sm_61, the server with a Ling
model-host config. `pool_take_gpu`, the graph sets a chat and the row turn on a card have no CPU test at all.

## Differences from `saguaro-ling` to know

- A new prompt longer than 262,144 is read in calls: its first part is computed plain, not at the YaRN level.
- All `--parallel` chats are guaranteed the full context, so several chats at 1M on one T4 are refused by the plan.
- A card whose pool must give way later starts one expert short in each block.
- A stop is seen between read calls only (up to 16,384 tokens on 4 cards at the full chunk).

Missing: drafts, pictures, tensor parallel, reads beside answers.

## Card test

1 x T4 first, then 2 x T4 (0,1) and 4 x T4, clocks locked, cards held by the hold file, own port.
Pack: `/opt/llm/models/Ling-3.2-air-Maya-S/Ling-3.2-air-Maya-S-IQ2_XXS.gguf`.

1. `build-ling/saguaro-model --plan --pack <pack> --devices 0 --max-context 32768 --parallel 4`: valid.
2. Server A: today's Ling config on card 0 at 32K, drafts off. Server B: the same with `"engine": "model-host"`,
   `"exe": "build-ling/saguaro-model"`, `"family": "ling"`, `"devices": [0]`, `"max_context": 32768`, `"parallel": 4`,
   a fresh `session_dir`.
3. On both, temperature 0, 256 tokens: a short prompt, a 3K and a 20K prompt; then a second turn on each.
4. On B: 4 chats at once; each alone again; stop B, start it, continue the 20K chat (it must report reused tokens).
5. On B with a context that makes the plan say "give way": grow one chat until `mem.give` is logged, end it, let it
   idle, look for `mem.take_back` and `takes ... expert slots`; ask again.
6. Steps 3 and 4 with `"kv": "q8"` on both.
7. 4 x T4, `max_context` 1048576, `parallel` 1: a 255K prompt, then a turn that passes 262,144, then a fact from the
   start of the prompt; stop, start, ask again; then edit that turn so that the chat falls below the line, ask again.
8. On 1 x T4, compare the two RAM lines at the load (`the experts' copies in RAM take ..., the plan booked ...`).

Pass: allocated is at most booked on every card and in RAM; A and B give the same text, or part only at a near-tie
(top-2 logit gap within A's own spread between two chunk sizes); a chat in step 4 answers as it does alone and after the
restart; the answers after step 5 are the ones before it; step 7 finds the fact each time; no fault; read and decode speed
of B within 3 % of A for one chat. Any of these failing keeps the family off.

## Next unit

Moving the experts outside VRAM onto `runtime/experts` once that branch is merged (unit 3): RAM by expert instead of by
block, and RAM that gives way to parked chats. Drafts follow.
