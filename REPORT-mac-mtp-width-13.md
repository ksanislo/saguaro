# mac-mtp-width-13: the two Metal drafting fixes on the 1.3.x line

**State:** branch saguaro/q1-mac-mtp-width-13 from v1.3.13 (115ebcfaa). Not run with a real model, not released. Whether it becomes 1.3.14 is the owner's decision. The faults and the 1.4 measurements are in REPORT-mac-mtp-width.md (2000a4df6, 1.4 line).

## Commits
- e04c5dd9c: the drafter's `qsa_prep` race, a clean cherry-pick of e6b114256.
- e2bff7a46: per-slot positions for batch windows, and raw indexer keys held until commit; a port of 059fca457.

## Differences from 059fca457
- `window.cpp`, slot allocation: the larger tail buffer is allocated without 1.4's memory-owner argument, which 1.3.13 does not have.
- `window.cpp`, includes: only `qsa_tail.hpp` and `mrope.hpp`; the 1.4 memory headers around them do not exist here.
- `stubs_saguaro.cpp`: the header comment no longer lists the per-slot positions as a stub (1.4 still has the old line).
- Every other changed line is the same as in 1.4.

## Places checked in 1.3.13 (by reading)

| Place | Result |
|---|---|
| `run` | The table is filled from the server's table. Windows of 2 or more rows hold their keys; both the first encode and the cached list set it. |
| `run_rows` | Each group fills and binds its own positions. Both the first encode and the cached list set `mrope0` and `hold`. |
| `commit`, `commit_rows` | Move the kept keys into the tail. Every caller of `run` with more than one row commits, or drops the state. |
| `mtp_draft` | Uses the slot's own positions; the main conversation uses the server's table. |
| `mtp_prefill` | Uses the server's table, as in 1.4. See the gap below. |
| `prompt_chunk`, `pc_chunk` | One dispatch, all rows kept: `hold` and `mrope0` are 0, the tail is written directly. |
| Checkpoint save, restore, sizes | Still copy the 4 tail cells per layer. The format is unchanged. |
| `reset`, slot allocation | Use the larger tail. The drafter's own tail stays at 4 cells: it never holds keys. |
| K/V resize | Does not touch the tail or the batch position buffer. |
| `QsaArgs` | Same 8 fields in `window.cpp`, `qsa.metal` and the four tests that declare it. Buffer indices are unchanged. |

## Host side (`generate.cpp`)
**It does what the fix needs, and no host change was made.** `slot_rope_enable` is on with `--vision` and batch slots, unless `SAGUARO_PICTURE_SERIAL=1`. The slot's positions are set before its first window on every path that starts a reply:
- a read into the slot, text or picture;
- a fast-lane read;
- a grouped read;
- 1.3.13's extra path, which reads in the main context and copies into a slot (1.4 removed it).

A restored session goes through the same paths. A restored picture conversation gets its positions rebuilt from the request.

**One gap, also in 1.4:** a text prompt on the fast lane (up to 96 new tokens) that follows a picture read. `mtp_prefill` still reads the picture's table there, so the drafter's prompt keys get the wrong positions. This affects only how many drafts are accepted, not the verified text.

`SAGUARO_YARN_ELASTIC` also asks for a slot's positions, but its Metal side is a stub that stops the engine, as before.

## Tests (M2 Max, no model)
- `qsa_parity` passes with plain, identity and random positions, including the new check of 2-8 row windows.
- That check fails with the old tail handling put back, and also with `mrope0` ignored in the kernel.
- ctest 2/2 (1.3.13 registers two). All 16 parity programs, `arena_budget_test`, `ctx_check_test` and `wrap_split_test` pass.
- `token_chain` and `prompt_chain` build; they need a model and were not run.

## Not verified without a model
- The missing table write in `run_rows`: no kernel test reaches it.
- Drafting on and off giving the same text, repeatability over fresh starts, pictures, two answers at once, speed.
- A session saved by stock v1.3.13 restoring here. By reading, it loads. **Its cells keep the wrong rotations stock wrote**, so a continued old conversation may differ from a fresh one until it is read again.

`/Users/ken/llm/saguaro-mac-port13-smoke.sh` covers these except speed.
