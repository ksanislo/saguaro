# REPORT-ds4-read-yield-145 — DeepSeek's long read gives way inside the engine's chunk, and is read in the chunk the card has room for

**Base** `saguaro/q1-int-144` · **Plan** `PLAN-ds4-read-yield-145.md` · **Rules** `ref/RULES.md` (1.4.1 + 12-28) · CPU + CUDA build + HIP syntax only: **no card, no GPU of any kind**.
Two commits: `77227c5e47` (step 1), `99c141d4eb` (step 2). 9 files, +349/-34.

## 1. Step 1 — the read gives way inside the engine's chunk (`77227c5e47`)

**The fault.** `ReadCtx::yield` was not handed to the engine (`models/ds4/ds4_runtime.cpp`, the old `reads_yield`
comment) because the engine's yield can report `fed() == 0` when the flag is seen before the first chunk starts:
`forward_chunks`'s wait loop set `halt_k = halt_seen + 1` with `halt_seen == -1`, so `halt_k == 0`, no chunk ran and
`took = run.p0[0] - run.p0[0] = 0`. The host reads a stopped call with `done 0` and no parts as a cancel
(`runtime/sched/src/host_loop.cpp:1178`, `read_ended`; the plan cites :1170), so a yield there would end a read the
plan meant to keep.
Ling has the guard (`src/ling/ling_host_seam.hpp:51`, `blk > 0` — one block is always read); the engine did not.

**What changed.**

- `src/ds4/ds4_read_yield.hpp` (new, pure — no device, no engine): `ReadYield::takes / halt_at / tokens_read`, the
  port of Ling's `ReadFeed`. `takes(stop, yield, started)` = `stop || (yield && started >= 0)`: **a yield is taken
  only once one chunk is through; a Stop never is** (a cancel ends the read wherever it stands, `done 0` and all —
  that is the cancel's own meaning). `halt_at` clamps to the run's own count, and `tokens_read` is the chunks before
  the end, or all of them once the end is past the last chunk.
- `src/ds4/ds4_model.cu`: the wait loop now asks through `ReadYield::takes` and cuts at `ReadYield::halt_at`, and
  the run's `took` comes from `ReadYield::tokens_read`. `halt_seen` is now read **under `halt_mu`** (it is the
  device threads' figure, `chunk_go`); the clamping changes nothing today (`halt_seen <= n-1`, so `halt_seen+1 <= n`).
  **Several cards:** the halt point stays the run's one figure — the last chunk *any* device started — so every
  device still stops at the one chunk all of them reach (`past_halt` / `chunk_go` untouched).
- `models/ds4/ds4_runtime.cpp`: `prefill()` hands the read's own `ReadCtx::yield` to the engine for the length of
  its `feed()` (`Impl::read_yield`, set under `engine_mu`, cleared the moment the feed and its settle return, on
  every path), beside the host's stop flag `bind()` already wired into `set_yield`. The engine polls the flag only
  inside `feed()`'s run of chunks, so no later call can see a pointer this one owned.
- The two comments that described the old state — `models/ds4/ds4_runtime.hpp:43-45` and the `reads_yield` comment
  in `ds4_runtime.cpp` (the ones `int-review3-144`'s L1 flagged) — now say what the code does.

**Where it bites, and where it does not (said plainly).** The host's read chunk is the engine's own chunk unless
`--chunk` names another (`app/model_host/host_main.cpp:1154` takes `model->read_chunk()`, which is
`Model::prompt_chunk()`; `host_loop.cpp:500` only ever makes it *smaller*, and the K/V window halves it). A call of
one engine chunk is `plan_chunks`'s `even_chunk(n, chunk, 0)` = a single chunk, so there is nothing inside it to
give way at and the host's own ordering (`reads_yield`, the read that has the least left) is what serves that case.
The wiring bites when the host's read chunk is longer than the engine's — `--chunk 16384` against an 8192 engine
chunk, or `SAGUARO_DS4_CHUNK` — and it is the follow-up the old comment named. The engine's side is also a fix for
the old program: `src/ds4/ds4_main.cpp`'s `prompt_piece` loops `while (P.done < total)` on `m.fed()`, so a
`fed() == 0` there was a spin, not a give-way.

## 2. Step 2 — the chunk priced at the load's cells (`99c141d4eb`)

`ref/REPORT-room-audit-144.md` open question 2: with the give-way on, `work_of` (`models/ds4/ds4_pack.hpp`, the
`taken` block at :369-379 before this unit) still priced the read chunk as if every chat stood at the whole context,
so long reads stay slower than `saguaro-ds4`'s — the documented "shorter chunk than `saguaro-ds4`, slower long reads"
(`docs/design/DS4-ON-HOST.md`).

**What changed** (all of it behind `SAGUARO_DS4_HOST_GIVE_WAY`, the engine's own switch, off until measured):

- `load_cells(ctx) = min(ctx, 4096)` — the host's Store's first size (`host_main.cpp`'s `cells0` /
  `StoreConfig::initial_cells`) — and `host_give_way()`, read the way `models/ik2/ik2_spec.hpp`'s `host_give()`
  reads its own (the engine reads it through `saguaro_env`, so the name carries the prefix; `models/` is outside
  `tools/check_env_ban.py`'s TREES, as ik2's read is).
- `work_of`'s `taken` is now a function of the cells it prices (`taken_at`), and the chunk is picked at the load's
  cells with the give-way on: the chats grow from there and the experts give their room back (unit 2), so the room
  `chunk_pick()` prices against is the bigger one.
- **The chunk's buffers must still fit when the chats have grown.** Read first, as the plan says: saguaro-ds4's
  lent buffers (`SAGUARO_DS4_BORROW`) — `chunk_pick`'s "the card's room for experts holds them twice",
  `Impl::borrow_begin` laying the run's rows in the tail and `borrow_end` handing them back, and
  `el_loan_guard` giving the conversations' given granules back first when a loan would reach into them. So with
  the give-way on the rows must **lend**: where they cannot, `work_of` falls back to the whole context's price and
  its own buffers — byte for byte what it was, the worst case, never a chunk the grown chats' room cannot stand.
- One clause of the load's line (`ds4_runtime.cpp`'s "prompt chunks of at most …") says which price the chunk took.
- `docs/design/DS4-ON-HOST.md`, "The rows of a prompt chunk": the paragraph now says the price is the load's with
  the give-way on and why the rows must then lend.

## 3. Tests run and their results (CPU only; one module at a time)

| module | result |
|---|---|
| `ds4_read_yield_test` (new — the plan's "a yield before the first chunk, in the middle, at the last") | **1/1 passed** |
| `ds4_pack_test` (the plan's "the chunk by card size and chats") | **3392 checks, 0 failed** |
| `ds4_spec_test`, `ds4_mem_route_test`, `ds4_tower_test` (the family's others, rebuilt against the changed header) | all passed |
| `tools/check_env_ban.py` | rc 0 — "3204 reads, all in the allowlist (2350 pairs)" |
| `tools/gen_env_switch_table.py --check` | rc 0 |

`ds4_read_yield_test` (`tests/ds4_read_yield_test.cpp`, new; `CMakeLists.txt` next to `ds4_read_group_test`, no
GPU, no engine) covers, over a 4-chunk run of 8192 tokens: **before the first chunk** (the yield is held on the
first pass, taken once one is through, `fed() == 8192` — never 0), **in the middle** (16384), **at the last** (the
whole call, `halt_at` clamped), a **Stop before the first chunk** (taken at once, its cut before every chunk),
**several cards** (one halt point and one figure of tokens for the run, both devices' view), and the property over
every run shape (1/2/3/8/16 chunks, every `started`): a yield never ends a call with nothing read.

`ds4_pack_test` adds `load_cells` / `host_give_way`, and the chunk by card size and by chats over
`{131072, 1048576}` x `{6..32 GiB}` x `{1, 2, 8}`, the switch set both ways: the give-way's room is never less, the
rows never fewer, a lending chunk books the base alone and a booked one its own, a card that cannot lend either way
keeps the old price exactly, and at least one card takes a longer chunk with it on (16 GiB / 8 chats at 1M: 8192 →
16384; 24 GiB / 8 chats: 16384 → 32768; 12 GiB / 2 chats: the rows into expert slots, the card's booked chunk bytes
2.2 GiB → 0.4 GiB). At 131072 on this fixture's small geometry no card changes — the K/V the give-way frees (~80 MB
a chat) does not reach a `chunk_pick` boundary there; the 1M rows do.

## 4. Builds (no GPU used)

- **CUDA**: `maya-ds4` — the target that owns both changed sources (`src/ds4/ds4_model.cu`,
  `models/ds4/ds4_runtime.cpp`) — built with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  `-DCMAKE_CUDA_ARCHITECTURES=80`, `-j6`, `nice -n 10`: **rc 0**. The 39 warnings in the log are pre-existing ones
  in `src/core/weights.cpp`, `src/ds4/ds4_kernels.cu` and `src/kernels/cuda/*`, none in a changed file.
  (`saguaro-model` was not built: the same two objects compile into it and no new symbol crosses a target —
  `ds4_read_yield.hpp` is header-only.)
- **HIP**: `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201` configured once (`scratch/hip-syntax`); its full sweep of
  the database was **stopped as soon as `compile_commands.json` was written** (the integration runs that once).
  `-fsyntax-only` through the database's own commands, per changed file: `src/ds4/ds4_model.cu`,
  `models/ds4/ds4_runtime.cpp`, `models/ds4/register.cpp` (the three the HIP build compiles for this family) —
  **all clean, rc 0**. `ds4_model.cu`'s 1082 warnings are the same count as the pristine file at `HEAD~2` compiled
  the same way (1082): none new.
- **No HIP part, so no HIP check owed** (said, not deferred): `src/ds4/ds4_read_yield.hpp` (a pure host header, no
  device code), `models/ds4/ds4_pack.hpp` and `models/ds4/ds4_runtime.hpp` (pure host code — checked through the
  TUs that include them), `tests/ds4_read_yield_test.cpp` and `models/ds4/tests/ds4_pack_test.cpp` (CPU tests, not
  in the database: that configure runs `MAYA_BUILD_TESTS=OFF`), `CMakeLists.txt`, `docs/design/DS4-ON-HOST.md`.

## 5. Card tests for the manager (none run here — no card, no GPU, no engine, no nvidia-smi/rocm-smi)

**The switch's name is `SAGUARO_DS4_HOST_GIVE_WAY`** (`saguaro_env` prepends the prefix and takes no bare fallback).
`docs/design/DS4-ON-HOST.md:202,212` and `ref/REPORT-room-audit-144.md` §7 write it `DS4_HOST_GIVE_WAY=1`, which
the engine does not read — left as it is (outside this plan), but the runs below must use the prefixed name.

1. **The yield inside a read.** A long read with the host's read chunk longer than the engine's
   (`--chunk 16384` against an 8192 engine chunk, or `SAGUARO_DS4_CHUNK=8192` with `--chunk 16384`), a second
   request arriving mid-read. Pass: the read ends at a chunk boundary with `new_read` advanced by whole chunks
   (never 0), the late prompt is answered after it, the read goes on and finishes, and the answers are the no-yield
   run's. A `STOP` during a read still cancels it (the guard holds a *yield*, not a Stop).
2. **Several cards.** Two GPUs, the same procedure: every device stops at the one chunk all of them reach, the
   state ends at the same position on both, the read continues and finishes.
3. **The give-way's chunk.** `SAGUARO_DS4_HOST_GIVE_WAY=1` on a 16/24 GiB card at 1M with 2 chats: the load's line
   says "priced at the load's cells", the planned chunk is longer or its rows are in expert slots, the long read is
   faster, and the answers equal the switch-off run's.
4. **The grown chats beside a lent chunk.** With it on, grow a chat past the load's cells while a long read runs:
   no "the prompt path's room on CUDA…", no `LOAN GUARD` refusal that ends the read, and the answers unchanged.
5. **Off.** Byte-identical to today: the price, the chunk and the answers as before the unit.

## 6. Open questions for the manager

1. **The host's read chunk vs the engine's.** With `--chunk` unset the two are equal, so a `prefill()` call is one
   engine chunk and the new give-way has nothing inside it to end (the host's ordering serves that case). Either
   cap the host's read chunk at the engine's, or seat the read the way mm3's does — its own loop over the engine's
   chunks with the same `a > 0` guard (`models/mm3/mm3_runtime.cpp:272-282`, and the comment at `:240-245` says
   the same thing about its own call being usually one forward). Not done here: the plan asked for the guard and
   the wiring, and the seat's read-in-parts is a bigger change.
2. **The take the engine may clear.** `work_of` runs before the load, so it prices the load's cells whether or not
   the engine's take stands; `host_take_clear` (unit 2 step 4's four conditions) clears it after. If it is cleared
   on a card, the plan's chunk is still the load's price — card test 4 is where that would show.
3. `ref/REPORT-room-audit-144.md` §8.1 (flip the give-way on by default after the card tests) and ds4 unit 2's
   step 4 / step 6 gaps (`REPORT-ds4-give-144.md`) still stand; this unit's price assumes the take stands.
4. The docs' `DS4_HOST_GIVE_WAY=1` commands (§5 above) — worth a one-word fix somewhere, not done here.

## 7. Constraints honoured

No GPU of any kind ran: no CUDA/HIP test binary, no engine start, no `nvidia-smi`/`rocm-smi`. No path outside the
worktree was read, listed or written except the two toolchain paths the brief names for the HIP configure and
`/opt/llm/saguaro/.venv/bin/python`; temp files, the configure folders, the logs and the two scratch scripts are
under `scratch/`. Relative paths only; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; the test
modules run one at a time; `serve/qfn_engine.py` untouched; no new `SAGUARO_*` setting (the family reads the
engine's existing switch, as `models/ik2` does — `models/` is outside the env lint's TREES, and the pair is not in
`config/env_reads_allow.txt` for that reason, as ik2's is not). This report is committed with `-f` past the shared
git-dir exclude (the branch's standing pattern), named-path add, no `git add -A`, no attribution lines, nothing
pushed.