# G7 - MiniMax-M3.1: elastic by default, host K/V grown in steps (Saguaro 1.2.5)

Engine: `src/mm3` (saguaro-mm3). Audit row: ref/REPORT-a1-engine-parity.md, MiniMax-M3.1 -
the two M gaps it names: (1) elastic index keys opt-in `SAGUARO_MM3_ELASTIC`
(src/mm3/mm3_model.cu:492-539), (2) host K/V pinned whole-cache (src/mm3/mm3_model.cu:107,484).
Both are default-on now, the second grown in steps the way QFN's streamed host copies are
(`engines/qfn/include/strata/core/kv_host_growth.hpp`). Answers unchanged: the kernels were not
touched - the elastic index keys are exact (DIVERGENCE item 3, "the kernels are unchanged"), and
the elastic host cache hands the kernels the same rows at the same addresses; a registration only
decides when a page of RAM exists behind them.

## What changed

### Step 1 - elastic index keys default on (commit 7755b9516)

`Model::Impl::load`, the `SAGUARO_MM3_ELASTIC` block (src/mm3/mm3_model.cu:1902-1927): unset now
means `el_pos = 32768` (rounded up to the VMM granule's position count), i.e. on **where it
fits**: the virtual-memory API answers, no `SAGUARO_MM3_IC_STREAM`, no `--tp`, and a context
longer than the start (else `el_pos` stays 0, silently - the NOTE prints only when the switch was
asked for and refused). `SAGUARO_MM3_ELASTIC=<positions>` asks another start, `=0` keeps the old
whole-context carve. Everything downstream (`kv_of`'s plan, the layer weights, `ctx_take` /
`ctx_give`, the KV gather) already keyed off `el_pos`. **One coupling rides the new default:**
`kvg_ensure` gates the prompt K / V gather on `el_pos` and `SAGUARO_MM3_KV_GATHER` defaults to 1, so
the default config now exercises the gather path on int8 streaming as well, which the old default
did not (DIVERGENCE item 2: bit-identical; card test 11 checks the gather against the host rows on
the defaults, and the load INFO names it). `saguaro.py` needed no change: the setup writes no
`SAGUARO_MM3_*` elastic env, so the engine's new default is the live default.

### Step 2 - the streamed host K/V grows in steps (commits caaa99287, b044d632f)

`--kv-streaming`'s host cache (every position of every layer, read over PCIe where the VRAM ring
no longer holds a key) is no longer one `cudaHostAlloc` of the whole context. It is one
`MAP_NORESERVE` `mmap` range for the whole context (addresses only, no RAM) whose pages
`cudaHostRegister` pins **per conversation as its forwards reach them** - QFN's rule: the first
grow pins ONE step (32768 positions by default, `SAGUARO_MM3_KV_HOST_ELASTIC=0` pins whole as
before, `SAGUARO_MM3_KV_HOST_STEP` picks the step), a later grow doubles what is backed, and a
trim gives whole steps back (unregister + `MADV_DONTNEED`). A grow registers `[backed, target)` as
ONE `cudaHostRegister` and its start goes on the conversation's `kvh_runs` list: `cudaHostUnregister`
only takes a registration's base, so trims (and teardown) cut at a run start (`kvh_trim_bound`) and
unregister each run at the base it was pinned at, releasing pages only after a successful unregister -
a trim boundary is never an interior pointer of a registration, and the unit test asserts it. The
arithmetic lives in `src/mm3/mm3_kv_host_growth.hpp` (mm3_kv_host_growth_test.cpp unit-tests it,
registered in CMakeLists beside the other CPU mm3 tests).

- New in `Model::Impl` (src/mm3/mm3_model.cu): the `KvSlab` records (one per layer x
  conversation: the K-codes / K-scales / V-codes / V-scales arrays and their bytes a position),
  `kvh_backed` and `kvh_runs` per conversation, `kvh_register/unregister`, `kvh_ensure`, `kvh_trim`, and
  `kvh_host_wanted` (env, Linux, `max_ctx % 4096 == 0` so every carve offset and step boundary
  lands on a page border, and a load-time probe that a `cudaHostRegister`ed page's device address
  IS its host address on every card - what QFN proves before trusting pieces mode; refused,
  unprovable or no mmap: the old whole-pin with a NOTE).
- The forwards already promise "positions 0..n are live" at `ctx_ensure` (Model::forward,
  forward_rows, pipe_tick, state_load) - `kvh_ensure` rides the same call, `kvh_trim` rides
  `ctx_trim` (ctx_fit's request boundary). Grows register fresh pages only - no live registration
  is ever re-made and no pointer moves, so no device wait and no kernel change; only the trim
  syncs, exactly where ctx_trim already did.
- `plan_memory`: with the elastic host on, the RAM no longer shrinks `--max-context` at the load
  (the NOTE gives the full-context GB the steps grow toward); with `=0`, today's clamp stays.
- A grow that runs out of RAM fails that request with ERR (the same per-request path as an
  index-key refusal at src/mm3/mm3_main.cpp:1222); the engine runs on.
- Teardown unregisters every live run at its own base (a single unregister at the slab base would free
  only the first step) and munmaps the range. `kv_ram_bytes` / the VRAM lines'
  `kv_ram` stay the whole-cache figure - it is the context panel's *budget*, and that is what the
  elastic range reserves.
- The `--tp` path (src/mm3/mm3_tp.cu) still pins its host cache whole - untouched, like the
  elastic keys before it.

### Step 3 - docs (commit bbddec4ad)

`docs/DIVERGENCE.md` item 3 became "Elastic context: index keys and the streamed host K/V grow,
they are not carved for --max-context" (new defaults + the host-side switch); `docs/SETTINGS.md`
gained the `SAGUARO_MM3_ELASTIC`, `SAGUARO_MM3_KV_HOST_ELASTIC` and `SAGUARO_MM3_KV_HOST_STEP`
rows.

## Files

- src/mm3/mm3_model.cu - both defaults, the elastic host cache (alloc, ensure/trim, teardown, INFO)
- src/mm3/mm3_kv_host_growth.hpp - new: the grow/trim arithmetic (pure, no GPU)
- tests/mm3_kv_host_growth_test.cpp - new: its unit test
- CMakeLists.txt - register mm3_kv_host_growth_test (CPU-only, like mm3_slots_test)
- docs/DIVERGENCE.md, docs/SETTINGS.md - the two rows of the story

No server change, so serve/server.py and serve/qfn_engine.py are untouched (the extractor had
nothing to run).

## What ran

- **sm_75 build** (CUDA 13.1) in the new dir `scratch/build-g7-mm3`:
  `cmake -S . -B scratch/build-g7-mm3 -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON`
  then `cmake --build ... --target maya-mm3 mm3_kv_host_growth_test mm3_slots_test
  mm3_sampler_test mm3_lane_plan_test mm3_lane_test -j 32` -> **built, exit 0**
  (scratch/build-g7-mm3.log / ...b.log; `saguaro-mm3` links). Zero warnings from mm3_model.cu;
  the 31 log warnings are the pre-existing mm3_kernels.cu #128-D / mm3_os.hpp #3012-D pair in
  files this task did not touch.
- **HIP checks**: `python tools/check_hip_compat.py` -> OK ("every CUDA name ... has a mapping" -
  the diff adds only cudaHostRegister / Unregister / RegisterMapped / RegisterPortable /
  GetDevicePointer, all mapped in include/maya/hip_compat/cuda_runtime.h);
  `python -m unittest tools.test_hip_compat` -> **5 tests OK**. The clang HIP syntax sweep
  (`tools/hip_syntax_check.py`) **could not run here: no ROCm on this PC** (/opt/rocm/llvm/bin/clang++
  not found) - the name scan stands in, and the new code is only CUDA-runtime calls plus Linux
  mmap/madvise behind `#if defined(__linux__)`.
- **Engine unit tests**, each alone, from the sm_75 build dir (the GPU ones - mm3_kv_test,
  mm3_kernels_test, mm3_exl3_test, mm3_gguf_test, mm3_link_test - were left for a card, per the
  plan's no-GPU rule):
  | test | result |
  |---|---|
  | mm3_kv_host_growth_test (new) | ok |
  | mm3_slots_test | ok |
  | mm3_sampler_test | OK (0 of 13107 distributions differ) |
  | mm3_lane_plan_test | passed |
  | mm3_lane_test | **SIGILL - pre-existing, environment**: the target is compiled `-mavx2 -mfma
    -mf16c` (CMakeLists.txt:932) and this host is an AVX1-only Xeon E5-2660 v2 (no AVX2/FMA in
    /proc/cpuinfo); none of its inputs (tests/mm3_lane_test.cpp, src/mm3/mm3_cpu.cpp,
    src/kernels/cpu/exl3_cpu.cpp) differ from 0d2ab4afd |
- **Server tests**, each alone, `/opt/llm/saguaro/.venv/bin/python -m unittest`:
  | test | result |
  |---|---|
  | serve.test_server | Ran 197 tests, OK (78 s) |
  | serve.test_priority | Ran 80 tests, OK (112 s) |

## What a card test must check

1. **The load says the new thing** (T4, the live config, `--max-context` > 32768): INFO carries
   `elastic context: index keys for 32768 positions ...` and `KV streaming elastic: the host
   cache pins as a conversation grows (...)`, the KV line ends `... steps up to N GB, pinned with
   use` plus - int8 streaming - the gather coupling this default now exercises (`... gather into
   VRAM (SAGUARO_MM3_KV_GATHER=1 by default, =0 reads the host rows)`), and the resident expert
   count is the elastic one (1929, not the whole-carve 1468).
2. **RAM follows use, not --max-context**: pinned host K/V at load ~ one step (32768 positions x
   the INFO's KB-a-position x conversations), NOT the INFO's `kv_ram_bytes`; a 262K or 1M config
   loads on a PC whose RAM could never pin the whole cache, and RSS climbs in whole steps
   (`conversation d pinned N MB more host K / V` lines) only as a conversation deepens.
3. **Same answers**: greedy, thinking-off, deep read (past the 32768 ring) + 256-token answer,
   run with the defaults, then with `SAGUARO_MM3_ELASTIC=0` and again with
   `SAGUARO_MM3_KV_HOST_ELASTIC=0` - tokens identical, logits bit-identical.
4. **Index keys take and give**: past 32768 positions the log shows `CUDA0 gave X experts' VRAM`;
   the idle engine gives them back (`took X experts back`) and the Monitor's pool line recovers
   (PLAN-vram-live books).
5. **Trim**: after a long conversation ends, the next ctx_fit gives whole steps back - RSS drops
   by step-sized amounts and the conversation's next grow re-pins with a log line; no fault at
   any point (the trim syncs, like ctx_trim). Give-backs are whole registrations at their own
   bases, so a trim whose step boundary falls *inside* a run (a deep prompt's step, then a trim to
   mid-run) must still let the next grow re-pin: no `not registered (RAM?)` ERR and no
   `HostMemoryAlreadyRegistered` on that slot afterwards.
6. **Saved conversations** (`SAGUARO_MM3_SLOT_DIR`): save + restore a > step-position
   conversation - state_load pins its rows before writing them (no fault), the greedy answer
   after restore equals the cold read.
7. **Out-of-RAM grow**: with RAM capped low (cgroup / ulimit), a deep read fails with the one
   `KV streaming: ... not registered (RAM?)` ERR for that request only; the engine answers the
   next request.
8. **`--parallel 2` + `SAGUARO_MM3_PAR_STREAM=1`**: the two conversations' host arrays back
   independently (a grow line names one conversation), each trim frees only its own slabs.
9. **Every KV format**: default int8, plus `--kv-cache bf16` (no scale arrays - the slab's 2-array
   shape) and fp8 / fp4 once each, read past the ring.
10. **HIP (gfx1201)**: the address probe passes on ROCm's flat VA (no "registered page's device
    address is not its host address" NOTE), and the elastic load / deep read / restore answers
    match the NVIDIA run.
11. **Gather parity**: with the defaults (elastic + int8), `SAGUARO_MM3_KV_GATHER_CHECK=1` agrees
    on a deep read (it compares the gathered copy against reading the host rows).

## Open questions

1. `ctx_room` reports only the elastic index keys, so a request admitted into a host cache the
   RAM cannot grow fails mid-step with ERR instead of waiting - the audit's "a refused read fails
   only the request" shape. Should `room()` also weigh the next host step (a `kvh_room`), or is
   the fail-one-request behaviour the house want?
2. Elastic host K/V is Linux-only (mmap/madvise; the probe + pieces rule). QFN has a Windows
   path too - does MM3's `--kv-streaming` matter on Windows enough to grow one?
3. The `--tp` path (mm3_tp.cu) still pins its host cache whole - follow it like this card did
   the layer-split path?
4. 1M: the elastic index step + elastic host remove both context caps the audit named for MM3
   (VRAM index carve, RAM whole-cache pin) - but 1M on MM3 has never been *loaded* on a card
   (audit open question 2 kept). The card test above is the first measurement.
5. The trim does a full `cudaDeviceSynchronize` on every card whenever it gives a step back -
   fine at request boundaries; worth a cheap dirty-flag only if a `--parallel` QPS test shows it.
6. Whether `saguaro.py` should ever write these names (the engine defaults now match the live
   config, so the setup stays silent - same call as `SAGUARO_KV_HOST_ELASTIC` in QFN).
