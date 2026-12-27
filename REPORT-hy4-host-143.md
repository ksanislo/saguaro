# Hy4-Flash on the shared model host: unit 1

Branch `saguaro/q1-hy4-host-143`. Design and the list of units: `docs/design/HY4-ON-HOST.md`.
Nothing here has run on a card. `saguaro-hy4` stays the engine that serves Hy4-Flash.

## What there is

- `models/hy4/`: the family `hy4` for `saguaro-model`: geometry from the packed folder or from the GGUF's header, four
  state parts (latent rows, pooled indexer keys, rings, the last 8 tokens), experts as cache slots, a one-card placement.
- `src/hy4/`: `Options::external_state` + `Model::bind_state` / `settle` / `state_shape`: a start that allocates no
  conversation memory and runs each forward over the memory the host names. Off by default; without it the plan, the
  allocations and the step are as before (one null check beside the head's ring).
- `Hy4Family` (bind, prefill, decode) over today's engine and its own objects: no second copy of any kernel.
- Two switches, both off: the build `-DSAGUARO_HOST_HY4=ON` (else `saguaro-model` declares and plans the family and
  `bind()` says why it does not serve), and the run `SAGUARO_HY4_HOST=1`. One log line at the load.
- Refused by name: several cards, another layout, drafts, pictures, a logits window on the card, a bare GGUF at `bind()`.

## Proven, and not

- CPU: `hy4_spec_test` 50 checks, 0 failed: a small made-up model as a folder and as a GGUF give the same declaration;
  sizes worked out by hand; the refusals; the parts through the host's Store (growth at sizes that are no multiple of a
  group, checkpoint, park, save and load).
- CPU: ctest 6 of 6: that one and `hy4_plan`, `hy4_ring`, `hy4_snap`, `hy4_conv`, `hy4_elastic`. `tools/test_build_stamp.py`
  41 of 41; `check_posix_guards.py` and `check_env_ban.py` clean. `check_non_linux.py`, `check_hip_compat.py` and
  `test_rename_upstream.py` ran into my time limit: no result. The rest of the suite was not run.
- `saguaro-model --plan` / `--describe --family hy4` answer on the CPU build for a made-up pack with Hy4-like sizes. The
  verdict there is "no card memory known"; the per-card verdict needs a GPU build. No real Hy4-Flash pack was read.
- By mistake the CPU build's `saguaro-model --serve` was started once on that made-up pack with no input: it ended at the
  handshake, before any load. No GPU was used.
- CUDA (sm_75): `saguaro-hy4` and `hy4_host_check` (the family with the engine's objects, the Store, the device memory)
  build and link, and so does `saguaro-model` with `-DSAGUARO_HOST_HY4=ON` (the engine is in it). None of them was run.
- HIP: `-fsyntax-only` (gfx1201) of the 6 changed C++ / CUDA sources that are not the CPU test: 6 of 6 clean.

Not proven: any load, read, decode, speed or VRAM figure on a card. The card test below is written, not run.

## What is missing

- The step runs a step's chats one after the other (correct by construction, no gain). Unit 3.
- Several cards, drafts, pictures, 8-bit rows, K/V streaming, give-way to a growing chat: units 4 to 8.
- The host has no line for the RAM the CPU lane's experts want (page cache). The engine's 4-bit copies of them are booked
  only in the merge of the ports (`Placement::expert_ram_bytes`), not on this branch alone.
- No warm-up on this path: the first request pays the kernels' first launches.
- `families/hy4.py`, the setup and the config still start `saguaro-hy4`.

## The card test

One T4 or larger, idle, the packed Maya-S (`<model>/saguaro-hy4`), about 64 GB of free RAM for the page cache.
Every routed expert on the same side in both runs, so the two must be equal bit for bit.

    cmake -S . -B build-cuda -DMAYA_ENABLE_CUDA=ON -DSAGUARO_HOST_HY4=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
          -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
    cmake --build build-cuda --target hy4_host_check -j4
    export SAGUARO_HY4_NO_WARMUP=1 SAGUARO_HY4_ROUTE=l SAGUARO_HY4_Q4X=0 SAGUARO_HY4_HOT=0 SAGUARO_HY4_HOST=1
    T=$(find build-cuda -name hy4_host_check -type f)
    $T --pack <model>/saguaro-hy4 --gpu 0 --ctx 8192 --gen 48 --share 0 --mode engine > engine.txt
    $T --pack <model>/saguaro-hy4 --gpu 0 --ctx 8192 --gen 48 --share 0 --mode host   > host.txt
    cmp engine.txt host.txt

Pass: both end with 0, `cmp` finds no difference (96 lines: two chats, 48 tokens each, the token and a hash of its
logits), and the host run says "the answer from the checkpoint is the same". The host run interleaves the chats, moves
their memory as they grow (32 cells at first) and repeats the first answer from its checkpoint.
Run `--mode engine` twice first: if it differs from itself, the bar is that spread, not equality.
Then the speed: `saguaro-model` against `saguaro-hy4 --chunk 1024 --drafting off`, the same share of experts, one chat,
a 16K prompt and 256 tokens: within 3 % before anything is switched on.

## Next unit

Run the card test. Then unit 2 (the logits left on the card in the host's window), then unit 3 (several chats in one
step), which is what the host is for.

## The review's faults (REPORT-hy4-host-review-143.md), each checked in the code

| Fault | Verdict | What was done |
|---|---|---|
| 1 stale Engram history after a failed settle | **not a fault; the proposed fix would make one** | order kept, now stated and tested |
| 2 buffer sizes never checked | real, not reachable through the Store | `StateView` carries the bytes; `state_holds` refuses in the engine and in the adapter |
| 3 the plan's work is not the engine's scratch | real | one sum for both, `src/hy4/hy4_scratch.hpp`; the staging slots counted too |
| 4 first-use buffers unbooked | real | 74 MiB kept free by the engine's plan on the external path (CUDA) and in `work_bytes` |
| 5 host RAM unbooked | real | pinned staging in `host_bytes`; `HY4_PSTREAM` refused; the 4-bit copies: in the merge tree |
| 6 no give-way | real | plan only: docs/design/HY4-ON-HOST.md section 6 |
| 7 ring slack refused after the load | real | refused before it, and only where it changes the rings |
| 8 n-grams longer than the tail | real | `engram.bin`'s sizes read at the declaration, refused by name |
| 9 guard looser than the options | real, inert today | `external_refusal(Options)`: exactly what the adapter sets |

**Fault 1.** The review says the tail stays behind when the forward passes and the wait fails. It does, and so does the
position: the host adds a chunk's tokens only after a good status and drops the chat after a bad one
(`runtime/sched/src/host_loop.cpp`, `fail(r, ..., true)`, then `fed.insert`). A call made again at the same position needs
the tail from BEFORE it. With the tail written before the wait, the repeated call would read the failed chunk's own
tokens as its history. The test makes both failures and repeats the call; with the review's order it fails.

**Fault 3, sizes** from the real header of Maya-S-IQ2_S (read only, nothing loaded): scratch 1493 MiB at 32K and 1507 at
262K, first use 74, staging slots 331: `work_bytes` 1897 and 1911 MiB; the old estimate said 1349 and 1363. Pinned: 397 MiB.
A longer dense prompt span the engine picks by itself is not booked: it only takes room its plan leaves over.

`saguaro-hy4`: the sums moved unchanged (the old in-class formula against the new function on 200,000 random geometries:
0 differ); every other engine change is behind `external_state`. Not compared on a card.

Checks: `hy4_spec_test` 84 of 84 (was 50); with each fix taken out it fails (12 mutations, 12 caught). The engine's own
use of the 74 MiB and its `bind_state` check are compiled, not covered by a CPU test. ctest: the 6 Hy4 tests built here
pass. CUDA (sm_75): `saguaro-hy4`, `hy4_host_check`, `saguaro-model` with Hy4 build and link. HIP syntax: 5 of 5 files.
`test_build_stamp` 41, the env and POSIX checks clean. Nothing ran on a card, no engine or server was started.

Not measured: cuBLAS's own workspace (left to the engine's 0.75 GB reserve); the first-use sizes are from the source.

**Merging** into `/data/llm/saguaro-q1-ports-merge-144` (tried with `git merge-tree` against 61a7272794): no conflict, and the
merged tree's `hy4_spec_test` passes, 87 of 87. Its booking of the 4-bit copies (`copies_bytes`, `cfg.expert_ram_bytes` ->
`Options::copies_ram_bytes`) stays as it is. To know: the `hy4` rows of `expert_ram_test.cpp` hold the old dense figure
(7526001972 bytes a card); the real one is now about 548 MiB more. The test passes a table, so it does not fail by itself.
