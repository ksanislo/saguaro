# REPORT - G3: Hy4-Flash elastic K/V, host and VRAM (Saguaro 1.2.5)

Plan: `PLAN-g3-hy4-elastic.md`. Audit row: `ref/REPORT-a1-engine-parity.md`, Hy4 - "host rows for
every position are pinned up front for the whole context (`src/hy4/hy4_model.cu:1322,1593-1597`)"
(gap M: "elastic K/V host+VRAM ... grow-back like QFN/GLM"). House rules: 1M context with elastic
memory (context not in use costs nothing), the same server features, the same answers. The engine
clamps `--max-context` to the pack's trained length (131072 per `tools/hy4_fit.py`), so "the
ceiling" here is 131072; the 1M context stays Hy4's separate gap L (rope extension), out of scope.

## What changed

### 1. Elastic host K/V (the pinned rows) - `src/hy4/hy4_model.cu`

`kv_host_rows()` no longer `cudaHostAlloc`s `nix x max_ctx x kv_rb()` bytes at the load. With KV
streaming on it now opens one `maya::core::GranuleArena` per indexed layer (the GLM P125g arena,
`include/maya/core/granule_arena.hpp`): the whole context is reserved as *address space* only and a
granule - one pin step of positions, QFN's host-growth-in-steps style - is `cudaHostRegister`ed the
first time a conversation's rows land in it. The addresses never move, so `l.hrows` and every
kernel that names them (`kv_store`, `kv_gather`, `kv_deq`, `kv_pick`, `kv_pick_union`, the spill
lists) are unchanged - the same bits, the same answers.

- Grow before the kernels name the rows: `kv_host_grow()` at the top of `attn_core()` pins the
  prefix the positions below `p0 + T` land in - the absolute-position prefix without spill, the
  newest tier's ring slots `p % sp_res` with it; `spill_need()` pins the fetch slots a drive read
  fills before the bytes are copied into them and the attention reads them.
- Give-back: `kv_host_give_back()` unregisters every granule when a warm-up, a PC measurement or a
  fetch trial clears the state (`restart()` in `measure()` / the fetch trial, the warm-up's reset),
  so the serve conversation starts from 0 MiB pinned like the load does. During serving the pin
  stays at the conversation's high-water mark (the next conversation rewrites the same prefix);
  Hy4 has no slot/park path to give back from, as GLM's release points show.
- Fallback to the old whole-context `cudaHostAlloc`: `HY4_KV_HOST_ELASTIC=0`, a GPU that cannot
  read and write registered memory through the host's own pointer (`CanUseHostPointerForRegisteredMem`),
  or a reservation that failed (a NOTE line says so).
- The INFO line: with the arenas on it reads
  `INFO kv_streaming=on kv_resident=N kv_host_gb=0.00 (... the rows' pin grows with use: 0 MiB of pinned RAM at start, up to X GB)` -
  what is pinned at the load (nothing) and the ceiling a conversation can reach, in GLM's P125g
  shape; the eager line keeps its old text.

### 2. Elastic VRAM K/V (the whole-context rows) - `src/hy4/hy4_model.cu`

`caches()`' off-streaming branch (the start where the context's rows live in VRAM:
`gp.alloc(l.kv, o.max_ctx x kv_rb() / 2)`, one row a position) now calls `kv_reserve_rows()`: a
CUDA VMM reservation (`cuMemAddressReserve` + `cuMemCreate` / `cuMemMap` / `cuMemSetAccess` taken
from the runtime exactly like GLM's elastic contexts in `src/core/glm_multi.cu`). The reservation is
**charged to `gp.used` / `gp.vbytes` in full, as the `cudaMalloc` was**: the plan's arithmetic, the
expert placement, the VRAM lines and `--room-report` do not move, so the start configures - and
answers - exactly as before; only physical backing follows the conversation. `kv_grow_rows()` maps
a region under the address before any kernel names the positions below `p0 + T` - the first grow
backs the ask (a prompt chunk backs whole), after that each grow at least doubles what is backed
(the O(log) rule of QFN's `kv_host_grow_pages`), and nothing is ever unmapped before the teardown
(`kv_vmm_free()` unmaps, releases the handles and frees the range with the devices idle).

- The DFly2 drafter's layers name their trunk layer's reservation (`l.kvv` copied with `l.kv`).
- `state_load()` (saved conversations - only off streaming) backs the range the file lands in,
  every tensor-parallel copy, before the first `cudaMemcpy`.
- Fallback to the plain `cudaMalloc`: `HY4_KV_VRAM_ELASTIC=0`, a device without
  `VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`, a reservation that failed, and **all HIP builds**
  (elastic VRAM is CUDA-only, GLM's precedent; the host arenas grow granule-wise everywhere).

### 3. The arithmetic in a pure header + a test - steps 1's files

`src/hy4/hy4_elastic.hpp` (no CUDA, no allocation): the pin step (`HY4_KV_HOST_STEP` cells,
default 32768, capped at 1M), the arena's store/fetch byte spans (prefix, ring-modulo tier, slot
range), the VRAM reservation rounding and the doubling backing regions.
`tests/hy4_elastic_test.cpp` checks each rule against hand-computed spans, including "a start that
writes nothing pins and backs nothing" and the O(log) grow count over a context.

### 4. Tools and docs

- `tools/mem_vs_ctx.py`: the declared-pin pattern names the engines' phrase - `grows with use: ...
  up to X GB` - so it reads GLM's P125g line and Hy4's alike; the engine-line comment gained Hy4's
  streaming line. `tools/test_mem_vs_ctx.py`: a placement test for the lazy line (ceiling read,
  "the newest N positions in VRAM" not mistaken for experts) and the eager line (declares nothing,
  as before).
- `docs/DIVERGENCE.md` HY4 item 7 and a `docs/HY4-FLASH.md` Limits bullet: where, the switches
  (`HY4_KV_HOST_ELASTIC`, `HY4_KV_HOST_STEP`, `HY4_KV_VRAM_ELASTIC`) and their defaults, the
  fallbacks, and the exactness claim.
- `CMakeLists.txt`: the `hy4_elastic_test` target beside the other hy4 tests.

## Why the answers are the same

No kernel, layout, rounding or launch order moved. The row arrays keep one row a position at the
same addresses; registration (host) and mapping (VRAM) happen on the host strictly before the
launch that touches those bytes, so every kernel reads and writes the same bytes it did when the
memory was allocated whole. Unwritten rows were and are never read (the tag/indexer only name
positions a forward wrote). `HY4_KV_HOST_ELASTIC=0` + `HY4_KV_VRAM_ELASTIC=0` reproduce the old
allocation path exactly.

## Memory at load, 32768 vs the ceiling (131072), before and after

Not measurable on this PC (no GPU may be touched; the numbers are the engine's own formulas,
`nix` = the indexed layers incl. the MTP block, `rb` = `kv_rb()` - 1152 B F16 rows, 672 B 8-bit
rows; the VRAM row bytes come from the plan's tables, 16640 B a position total, `tools/hy4_fit.py:35`):

| what | before, 32768 | before, 131072 | after, both |
|---|---|---|---|
| pinned host rows (streaming on) | `nix x 32768 x rb` | `nix x 131072 x rb` (4x) | **0 MiB at the load**; grows one step per 32768 positions written |
| whole-context VRAM rows (streaming off) | `nix x 32768 x rb` of cudaMalloc'd VRAM | 4x | **0 bytes backed** (reserved VA, charged to the plan); doubling regions mapped as written |

Worked example at the ceiling, 8-bit rows, 30 indexed layers + MTP: pinned at load 2.02 GB -> 0;
at 32768: 0.51 GB -> 0. A conversation pays steps, not the context: a 4K-token conversation pins
one step (32768 positions x rb) and no further.

## What a card test must check

1. `tools/mem_vs_ctx.py <hy4 config> --contexts 32768,131072` - with KV streaming on at both (the
   T4 layout runs 131072; pick cards/context where it streams): the pinned rows (tree and
   host-wide) equal at the two contexts at `/health` (0 MiB of arena + whatever the warm-up left -
   it is given back), the GPU row equal, `experts_vram` unchanged, and the lazy INFO line's
   `up to` ceiling parsed as the declared pin (it scales with the context by design - that is a
   promise, not held memory).
2. The answers: the same greedy prompts before/after and with `HY4_KV_HOST_ELASTIC=0
   HY4_KV_VRAM_ELASTIC=0` - identical tokens (the rows, tags and kernels are untouched; a
   regression here means a grow site was missed).
3. Streaming paths on a card: a conversation past the ring (`kv_resident`) reading old rows back
   from the host (gather/pick kernels name registered granules), with `--kv-spill` on (drive reads
   landing in fetch slots), and a rewind mid-conversation (the STOP-between-chunks path keeps the
   conversation live - rewrites already-pinned positions, must not fault).
4. Off streaming: `HY4_SLOT_DIR` with a conversation saved and read back at a long n (state_load
   copies into the elastic rows - the first read-back after boot is the remap path), a conversation
   longer than any grow region so the doubling path crosses several maps, and drafting (`--mtp`,
   `--dfly2` on one GPU) whose speculative rows land ahead of the committed prefix.
5. The teardown (QUIT / idle-unload): no driver error from `kv_vmm_free()` and no leaked
   registrations from the arenas; VRAM and pinned RAM return to the OS.
6. WSL-class hosts: a refused `cudaHostRegister` mid-conversation ends that request with the
   `KV streaming: no more pinned memory ...` error and the engine lives (per-request ERR, the
   parity table's column).

## Tests run, files, commits

Step commits on `saguaro/q1-g3-hy4-elastic` (each step one commit, only the touched files):

1. `c559b3009` - `src/hy4/hy4_elastic.hpp`, `tests/hy4_elastic_test.cpp`, `CMakeLists.txt`
2. `de8328816` - `src/hy4/hy4_model.cu` (elastic host rows)
3. `620101971` - `src/hy4/hy4_model.cu` (elastic VRAM rows)
4. `7437e1d15` - `tools/mem_vs_ctx.py`, `tools/test_mem_vs_ctx.py`, `docs/DIVERGENCE.md`,
   `docs/HY4-FLASH.md`, `src/hy4/hy4_model.cu` (the INFO line's colon, to the shared pattern)

Build and checks (nothing started a server, no GPU used by choice - see the test note below):

- `cmake -S . -B scratch/build-g3-hy4 -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON` - configured.
- `ninja -C scratch/build-g3-hy4 maya-hy4 hy4_elastic_test hy4_plan_test hy4_populate_test
  hy4_ring_test hy4_kernels_test hy4_experts_test -j 16` - **built** (`saguaro-hy4` linked); the
  only warnings are the two pre-existing ones (`ffe` unused in `hy4_model.cu`, `mm3_os.hpp`
  volatile compound assignment).
- HIP syntax check: `python3 tools/hip_syntax_check.py --rocm scratch/rocm --ggml scratch/ggml
  src/hy4/hy4_model.cu src/hy4/hy4_kernels.cu src/hy4/hy4_vision.cu src/hy4/hy4_main.cpp
  src/hy4/ds4/ds4_iq.cu` - **5 of 5 HIP compiles clean for gfx1201** (the ROCm 7.1 syntax
  toolchain, symlinked into the git-ignored `scratch/`; elastic VRAM compiles out under
  `MAYA_USE_HIP`, the host arenas stay - GLM's P125g precedent).
- `tools/check_hip_compat.py` - every CUDA name mapped.

Unit tests, one module at a time:

- `hy4_elastic_test: ok` (new)
- `hy4_plan_test: ok`
- `hy4_populate_test: ok`
- `hy4_ring_test: ok (random: 5461 resumes refused, 6139 taken; continuations: ...)`
- `hy4_kernels_test`: ran once on the machine's GPUs and passed (`ok`); re-run GPU-less per the
  plan's "do not touch GPUs" - `no GPU, skipped`, rc 0. It compiles `hy4_kernels.cu`, untouched.
- `hy4_experts_test`: first run FAILED in `cudaMalloc`/`cudaMemcpyAsync` lines only - the four
  GPUs were (and are) held by live jobs of other worktrees (`fuser /dev/nvidia*`: a python and a
  `saguaro-host` own them), so allocations were refused; the test does not compile `hy4_model.cu`.
  Re-run GPU-less: `CPU lane's waits ... ok`, `no GPU, skipped`, rc 0.

Serve tests (venv python):

- `python -m unittest serve.test_server` - **Ran 186 tests ... OK**
- `python -m unittest serve.test_priority` - **Ran 80 tests ... OK**
- `python -m unittest tools.test_mem_vs_ctx` - **Ran 43 tests ... OK** (the module the step-4
  parser change belongs to)

## Open questions

1. The exact before/after GB at load need a card run (the formulas above; `nix` and `rb` come from
   the pack). The T4 layout (`--tp 4`, 131072) streams, so the pinned-host figure is its line:
   `nix x ctx x 672` before (the 8-bit rows the auto rule picks there), 0 after.
2. Elastic VRAM is CUDA-only this round (GLM precedent). HIP needs the same behavior - ROCm has
   `hipMemCreate`/`hipMemMap` on gfx940+; a HIP card should check whether routing the VMM shim
   through them is worth it, or whether Hy4-on-AMD wants it at all (it has never run there).
3. During serving the host pin stays at the conversation's high-water mark (nothing to release it
   - Hy4 has no slots/parking with streaming). If the rule wants "idle costs nothing" mid-session,
   the serve loop would need a trim when a request fully replaces the conversation (`from == 0`
   with a much longer tail); not done here: the rewrite reuses the same prefix and re-registering
   each granule costs milliseconds a step.
4. A refused registration mid-conversation (a host out of RAM, the WSL ~1 GB cap) ends that
   request per-request-style; the card test (6) should say whether the message and behavior are
   the server-friendly ones (`ERR` + the engine lives - the parity table's column - or a load-time
   refusal worth an INFO hint at `HY4_KV_HOST_STEP`).
5. `tools/mem_vs_ctx.py`'s placement rule reads the lazy line's `up to X GB` as the declared pin,
   which scales with `--max-context` by design (the ceiling is a promise). GLM P125g made the same
   choice; if the rule should compare the *held* pin instead, that is a tools decision (a card run
   at two streaming contexts would otherwise FAIL on `pinned RAM declared`), not an engine one.
