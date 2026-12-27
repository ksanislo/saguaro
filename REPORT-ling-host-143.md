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
| `ling_spec_test`: header, parts and plan on a made-up file; two chats through growth, park, rollback, save and restore in `f16` at 4K and `q8` at 16K | 92 checks, 0 failed (plain memory stands in for the cards; no Ling arithmetic) |
| `ling_yarn_test`, with the way back added (formulas in double, not the FP16 kernel) | 44,000 checks, 0 failed |
| `ling_unit_test`, `ling_capture_test`, `ling_mv_heads_test`, `ling_gu_clamp_test` | pass |
| `host_place_test` (experts' RAM and `--kv` added), `host_loop_test`, `host_devices_test`, `scheduler_replay_test`, `host_e2e_py` | pass |
| `host_fake_cards_py` (NemoChonk and Glimmer through the changed host, on fake cards) | 22 run, 1 skipped, 0 failed |
| `serve.test_model_host` run alone | 60 run, 53 skipped (they need built programs; the two host tests above run them), 0 failed |
| tools: build stamp, POSIX guards, pre-75, QFN DLCM | pass |
| `--plan` on the published pack, CPU build | read; `--kv q4` refused by name; `valid: false`, as that build knows no card: **no valid plan has been seen on real card sizes** |

## The review's faults (`REPORT-ling-host-review-143.md`), checked in the code

| # | Found | Done | CPU test (each fails with its fix taken out) |
|---|---|---|---|
| 1 | True, other effect: no wrong answers, as an unread expert's entry in the slot table stays -1. But the review's "a second quiet point does retry" is not so: the pool stood at its load size, so the empty slots were lost for good | The pool grows over the experts it read; the other granules go back, and only what is kept is reported. Eight failed reads end a layer's turn | `ling_unit_test`, `seam::refill` |
| 2 | True for the host's stop | The flag reaches the read: the first card feeds no further chunk, the others finish those fed, so all cards stand at one position and the tokens read stay valid (`Status::stopped`). The engine's own `stop_flag` is not usable here: it leaves the cards at different positions. On one card a call is one chunk already | `ling_unit_test`, `seam::ReadFeed`: 3 threads as cards, 5 stop points |
| 3 | True, and more was missing: the prompt kernels take 72 MiB a card at the first read (`ds4_iq.cu`, `light_buf`) | The BLAS handle has its own 32 MiB workspace (QFN: `engines/qfn/src/prefill/gemm.cu`, `Gemm::init`), and both are booked. 144 MiB for code and 8 MiB a chat for its recorded step remain guesses; AMD 320 MiB, Hy4's figure | `ling_spec_test` |
| 4 | True | `card 0 is named twice` | `ling_spec_test` |
| 5 | True | Under the host the engine's prompt rows follow the plan's chunk and cannot grow after it; all pinned buffers are booked, and the load prints both figures | `ling_spec_test` (the booking; not the engine's allocation) |
| 6 | True, not reachable from the host | The engine refuses the host's state with `parallel` above 1, tensor parallel or the drafter | `ling_unit_test` |

Minors: the four device buffers are booked; the context refusal names the limit it used. Left as they are, since
`saguaro-ling` must not change: the VMM calls that return nothing, the buffers of a constructor that throws.

**A fault in `saguaro-ling` itself, not fixed here** (`ling_model.cu`, the end of `prefill`, "Restore the 1-2 borrowed tail
layers"): after a failed drive read the expert is still entered as resident, so its slot holds prompt rows and is
computed with: wrong answers. It needs the elastic cache off, experts on the drive and a read error. `encode` and
`vreclaim` keep the entry in the same way. Under the host nothing is borrowed, so it does not occur there.

**A client's cancel** is still seen between read calls only (up to 16,384 tokens on 4 cards): the host raises its flag only
when it ends, and that is in the shared files.

`saguaro-ling`: every change is behind `host_state` or a null flag, by reading; it compiles and links, and was not run.

## Merge into `saguaro/q1-ports-merge-144`

Tried with `git merge-tree` against `2805f8d31f`: no conflict. The merged tree's `ling_spec_test` passes (92 checks); the merged
programs were not built. That branch's `expert_ram_held` and `expert_ram_whole` for Ling stand. `cfg.expert_ram_bytes` is the
only figure Ling takes; 0 means every expert outside VRAM is read from the drive.

## Not checked

`saguaro-ling` against its old build (the seam is off there, but the file was edited), sm_61, the server with a Ling
model-host config. The card side of `pool_take_gpu`, the graph sets a chat and the row turn have no CPU test.

## Differences from `saguaro-ling` to know

- A new prompt longer than 262,144 is read in calls: its first part is computed plain, not at the YaRN level.
- All `--parallel` chats are guaranteed the full context, so several chats at 1M on one T4 are refused by the plan.
- A card whose pool must give way later starts one expert short in each block.
- A client's cancel is seen between read calls only (up to 16,384 tokens on 4 cards at the full chunk).
- Its BLAS calls use a fixed 32 MiB workspace: rounding may differ, and a GEMM that needs more would fail the read by name.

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
9. On 4 x T4: end the server while it reads a 100K prompt; start it, send the prompt again: it reports reused tokens and
   answers as without the stop.
10. After the first 20K read of step 3: the card's used memory against the plan's line, with 1 and with 4 chats. This gives
    the two figures of fault 3 that are guesses.

Pass: allocated is at most booked on every card and in RAM, pinned buffers included; A and B give the same text, or part only at a near-tie
(top-2 logit gap within A's own spread between two chunk sizes); a chat in step 4 answers as it does alone and after the
restart; the answers after step 5 are the ones before it; step 7 finds the fact each time; no fault; read and decode speed
of B within 3 % of A for one chat. Any of these failing keeps the family off.

## Next unit

Moving the experts outside VRAM onto `runtime/experts` once that branch is merged (unit 3): RAM by expert instead of by
block, and RAM that gives way to parked chats. Drafts follow.
