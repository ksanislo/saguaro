# Ling on the shared model host: report

Branch `saguaro/q1-ling-host-143`, base `f0959635ef`, 2026-12-26 (PST). Nothing ran on a GPU and no engine was
started: **whether Ling loads or answers through `saguaro-model` is not known yet.** `saguaro-ling` stays the default.

## What is written

- `models/ling/`: the family `ling` (`bailingmoe3`). It reads the GGUF header, declares the state parts and places the
  blocks on one or several cards; `ling_host.cu` is the Model: load, read, greedy or sampled steps of one token for
  several chats (one after another in a step), give-way of the expert pool. Growth, parking and saves are the host's.
- `src/ling`: `Options::host_state` (off), the seam the family uses; the file reader moved to `ling_gguf.hpp`; the
  engine's sources are one library, `ling_engine`, used by both programs. No kernel is copied or changed.
- `saguaro-model` registers the family and picks it from the file's architecture.
- `docs/design/LING-ON-HOST.md`: inventory, what the host lacks, the units.

## Checks

| Check | Result |
|---|---|
| `ling_spec_test` (CPU build): geometry, parts, placement on 1, 2 and 5 cards, refusals; parts through grow, park, save, load on host memory | 53 of 53 checks |
| `tools.test_build_stamp`, `test_check_posix_guards`, `test_check_pre75` | 60 tests OK |
| `tools.test_check_qfn_dlcm` | 13 tests OK |
| CUDA 13.1 compile, sm_75: `src/ling/ling_model.cu` and `models/ling/ling_host.cu` | both compile |
| ROCm 7.1 clang `-fsyntax-only`, gfx1201, same two files | no errors; flags set by hand, NOT `tools/hip_syntax_check.py` |
| Declaration over the header of the published IQ2_XXS file (no weights read) | 42 blocks, 8,064 B a position, 74.9 MiB fixed a chat, 20,480 experts of 1.45 MiB; 4 x T4 holds all of them |
| `ling_spec_test` with address and undefined-behaviour sanitizers | 53 of 53, no finding |
| `saguaro-model`, CPU-only build, on the published file | links; `--describe` and `--plan` recognise the family and print it. The plan's verdict is `valid: false`, as this build knows no card's memory: a real verdict needs the device build |
| `saguaro-model` and `saguaro-ling`, CUDA build | NOT finished: the link of either program after the `ling_engine` split is unproven |

Not run: `saguaro-ling` against its old build (the seam is off there, but it was edited), the other CUDA archs
(sm_61), the full HIP check, `ctest` as a whole, the server with a Ling model-host config.

## Missing (details in the design file)

Context past 262,144 (YaRN), drafts, pictures, tensor parallel, INT8 K/V: refused or absent. The RAM copies of the
experts are not in the host's plan. An expert pool that gave way does not grow back. A stop is seen only between read
calls (up to 16,384 tokens on 4 cards at the full chunk). The work buffers' figure in the plan is computed, not measured.

## Before the card test

Finish `make -C build-ling -j4 saguaro-model saguaro-ling` (configured, partly built), then run `ctest` in it and
`tools/hip_syntax_check.py`.

## Card test

1 x T4 first, then 2 x T4 (0,1) and 4 x T4, clocks locked, cards held by the hold file, own port.
Pack: `/opt/llm/models/Ling-3.2-air-Maya-S/Ling-3.2-air-Maya-S-IQ2_XXS.gguf`.

1. `build-ling/saguaro-model --plan --pack <pack> --devices 0 --max-context 32768 --parallel 4`: valid.
2. Server A: today's Ling config on card 0 at 32K, with drafts off.
   Server B: the same config with `"engine": "model-host"`, `"exe": "build-ling/saguaro-model"`, `"family": "ling"`,
   `"max_context": 32768`, `"parallel": 4`, a fresh `session_dir`.
3. On both, temperature 0, 256 tokens: a short prompt, a 3K and a 20K prompt; then a second turn on each.
4. On B: 4 chats at once; each alone again; stop B, start it, continue the 20K chat (it must report reused tokens).
5. On B: grow one chat until the pool must give way.

Pass: the load line's "allocated" is at most "booked" on every card; A and B give the same text, or part only at a
near-tie (top-2 logit gap within A's own spread between two chunk sizes); a chat in step 4 answers as it does alone,
and after the restart; no fault in step 5; read and decode speed of B within 3 % of A for one chat.
Any of these failing keeps the family off.

## Next unit

Unit 2 of the design: the experts' RAM store sized by the host's plan, and `take_back`. It comes before drafts because
parked chats can overbook RAM until then.
