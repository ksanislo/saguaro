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
- CUDA (sm_75): every source changed under `src/hy4` compiles (`hy4_model.cu`, `hy4_main.cpp` and the rest of the folder).
  NOT linked: the box was busy and `src/hy4/ds4/ds4_iq.cu` (unchanged) had not finished compiling, so `maya-hy4`,
  `hy4_host_check` and `saguaro-model` with `-DSAGUARO_HOST_HY4=ON` have never been linked with these changes.
- HIP: `-fsyntax-only` (gfx1201) of the 6 changed C++ / CUDA sources that are not the CPU test: 6 of 6 clean.

Not proven: any load, read, decode, speed or VRAM figure on a card. The card test below is written, not run.

## What is missing

- The step runs a step's chats one after the other (correct by construction, no gain). Unit 3.
- Several cards, drafts, pictures, 8-bit rows, K/V streaming, give-way to a growing chat: units 4 to 8.
- `work_bytes` in the placement is an estimate; the engine's own plan is the real check at the load.
- The host has no line for the RAM the CPU lane's experts want (page cache), nor for the engine's 4-bit copies of them.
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
