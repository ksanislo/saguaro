# REPORT - S7: MiniMax parks and restores conversations off the serve thread, into preallocated buffers

ref/AUDIT-engine-parity.md item 11 (MiniMax was the only "no"). Branch `s7-mm3-park-offthread`, on top of `998bbb4d5`.
Everything is in `src/mm3/` and its tests; nothing else was touched, `serve/qfn_engine.py` and the QFN source included.

| commit | what |
|---|---|
| 246c7f81d | step 1: today's park / restore path, file:line, what it copies, where it allocates |
| 6cd775682 | step 2: `Model::park_bytes/begin/capture/write/end` - the copy split from the file write |
| de65fc09e | step 3: `src/mm3/mm3_park.hpp` (ParkPool, ParkQueue) + `tests/mm3_park_test.cpp` + its CMake rule |
| 02a9bf7d3 | step 4: `SlotStore` queues the park off the serve thread, with the one wait and the end-of-run flush |
| (this) | the report, and the new `SAGUARO_MM3_PARK_MB` line in `docs/DIVERGENCE.md` |

**Files:** `src/mm3/mm3_model.hpp` (the `park_*` API), `src/mm3/mm3_model.cu` (the same, each park job's own gate /
copy stream and events on `ParkJob` - the second review round moved them off `Dev` -, the grown-once scratch),
`src/mm3/mm3_park.hpp` (new), `src/mm3/mm3_meta.hpp` (new, the `.meta` layout and its
token offset - the review round), `src/mm3/mm3_main.cpp` (`SlotStore`, both serve
loops), `tests/mm3_park_test.cpp` (new), `CMakeLists.txt` (its test rule), `docs/DIVERGENCE.md` (the switch),
this report. `serve/` was not touched, so `serve/qfn_engine.py` needed no re-extract.

## Step 1 - today's park / restore path (before this change)

*(the file:line below are of the base `998bbb4d5`; steps 2-4 shifted `mm3_main.cpp` and `mm3_model.cu`)*

**Where it runs.** A conversation's state is "parked" (saved) and "restored" (read back) by `SlotStore`,
`src/mm3/mm3_main.cpp:398-579`, and every call sits on the serve thread, inside the request:

* the solo serve loop's switch block: `src/mm3/mm3_main.cpp:676-691` - `slots.save(m, state)` at `:679`
  (the cache the request is about to drop), `slots.load(m, r.ids, from, got)` at `:681` (the saved one the
  request continues best);
* `--parallel`'s admission: `src/mm3/mm3_main.cpp:1395-1409` - the same pair for the sequence it picked
  (`slots.save` `:1397`, `slots.load` `:1399`), inside `admit()`, which the loop calls only *between* decode
  steps (`:1550`) - so while it runs, the other N-1 conversations get no step at all;
* `QUIT`: `:625`; the engine's end under `--parallel`: `:1553-1560` (every idle conversation's cache, one by one).

Both are called *before* the read's own clock (`t0` at `:696`, `g.t0` at `:1416`), so no PP / DONE line ever
shows their time: from the protocol's side the request simply starts late.

**What it copies** (`Model::state_save`, `src/mm3/mm3_model.cu:4635-4668`; `Model::state_load`, `:4669-4732`;
`state_ok()` `:4614-4619` = KV streaming, one cache a conversation, no DSpark draft):

* every layer's K / V rows [0, n) out of the **host streaming copy** - `kvh.q.kc / ks / vc / vs` (the quantized
  caches) or `kvh.kc / vc` when the format is BF16 (`:4651-4652`), written straight to the file a layer at a
  time by `rows_io` (`:4628-4633`);
* every layer's **index keys** [0, n): the rows still in VRAM (`min(n, icr.rv)`) copied D2H out of `l.ic` with a
  synchronous `cudaMemcpy` on the null stream (`:4661`), the rest taken from the host tier `icr.h` (`:4660`);
* the file's bytes per position per layer: K codes + K scales + V codes + V scales + 128 BF16 index-key values -
  with the default INT8 K / V and 4 KV heads `4 * 132 * 2 + 256 = 1312` bytes a layer a position, i.e. ~1 KB
  times the layer count for every position of the conversation (`INFO kv_bytes_token=` plus the index keys).
* Nothing else is parked: MiniMax has no recurrent state (that is GLM / Hy4) and its checkpoints are the DSpark
  draft's, which exclude saving altogether (`state_ok()` `:4615`). The VRAM ring's tags are not in the file: a
  restore rebuilds them (`:4707-4729`).

**How long it holds the serve thread** - from the code, everything below is waited on inline:

1. `cudaDeviceSynchronize()` on **every** GPU (`:4641-4644`, and again in the restore at `:4678-4681`): under
   `--parallel` that waits for the *other* conversations' queued forwards too, not just the parked one's;
2. per layer a synchronous D2H `cudaMemcpy` of the index keys (`:4661`, the null stream: it drains that GPU);
3. the file write of the whole image - `std::fwrite` of every K / V row of the conversation (`:4653-4654`, and
   `:4662` for the keys): gigabytes to the SSD, at the SSD's speed; then the `.meta` write, the two renames and
   the folder trim (`mm3_main.cpp:521-541`);
4. a restore is the same in reverse: `fread` of every row straight into the live host caches (`:4690-4692`), an
   H2D upload of the index keys, `ic_bounds_all` + `cudaStreamSynchronize` a layer (`:4701-4706`), and the last
   `ring` positions uploaded into the VRAM ring in runs, plus the tags (`:4713-4729`).

So a park of a 32k-token conversation (~3 GB with the default formats) blocks the serve loop for the whole
device drain + 3 GB of writes, and a restore for 3 GB of reads + uploads, while every other conversation waits
in `admit()`. The audit's "no" is about exactly this.

**Where it allocates as it goes.** Per park and per restore:

* `std::vector<uint16_t> ic((size_t) n * I.g.ix_dim)` - a whole conversation's index keys, freshly allocated in
  `state_save` (`:4646`) and again in `state_load` (`:4683`);
* `std::vector<int> tag((size_t) R, -1)` per layer in the restore (`:4709`);
* the token vectors: `SlotStore::save`'s `Slot sl; sl.toks = state` copy (`mm3_main.cpp:536-540`) and `load`'s
  `state.assign(...)` (`:573`), plus `std::vector<int> got` at each call site (`:680`, `:1398`);
* the C runtime's stdio buffers for the `.bin` / `.meta` files it opens on the spot (`:511`, `:522`, `:563`).
A restore under memory pressure can therefore fail part-way - `state_load` has already written some layers'
rows into the live caches when a later `fread` fails; the caller only gets `-1` and clears the cache
(`mm3_main.cpp:686-690`, `:1404-1408`).

## Step 2 - the copy split from the write (`src/mm3/mm3_model.cu:4786-4974`)

The state image is the file's bytes in one block, so the copy can run somewhere else and the file later:

| call | thread | what it does |
|---|---|---|
| `park_bytes(n)` (`:4808`) | either | what `state_save` would write: `n * layers * (K codes + K scales + V codes + V scales + 128 BF16 index keys)` |
| `park_begin(n, dst, bytes, err)` (`:4812`) | **serve** | takes one of four pre-made job slots (their `plans` vectors reserved at the first park - a later park allocates nothing), records per layer the source pointers of the **bound** conversation (`kvh.kc / q.kc / q.ks / q.vc / q.vs`, `l.ic`, `icr.h`, `min(n, icr.rv)`) and where each array's rows go in `dst`, and records the job's **gate** event on every GPU's stream. No device wait, no allocation. The slot's `live` flag is an atomic and is set LAST, once the job is whole - a `park_begin` beside a finishing park's worker cannot take a half-torn slot. |
| `park_capture(id, err)` (`:4894`) | **worker** | the one wait: `cudaEventSynchronize` on the job's `gate` on each GPU - everything the parked caches could still be written by, and NOTHING the conversations beside queued after it (the old `cudaDeviceSynchronize` waited for those too). Then every row: the K / V arrays memcpy'd out of the host streaming copy, the index keys' VRAM rows `cudaMemcpyAsync`'d on the job's own stream (`ParkJob::park_s`, `mm3_model.cu:511`) after `cudaStreamWaitEvent(park_s, gate)`, and finally the job's `done` events waited for. A job's stream and events belong to that one job (made at its slot's first park, kept for the next): two parks in flight share no CUDA handle, and the serve thread touches only `d.s`. |
| `park_write(id, f, err)` (`:4970`) | **worker** | one `fwrite` of the image: the same bytes, in the same layer order, as `state_save` writes. |
| `park_end(id)` (`:4984`) | **worker** | waits for the job's park-stream work on every GPU, empties the slot and clears its `live` LAST - the slot reads free to the next `park_begin` only once it is wholly empty. |

`state_save` / `state_load` keep their old shape (the inline fallback and every restore still use them) but no
longer allocate per call: the index-key rows and the ring tags live in one grown-once scratch each
(`Impl::ic_scratch`, `Impl::tag_scratch`, `mm3_model.cu:521-522`).

## Step 3 - the pool and the worker (`src/mm3/mm3_park.hpp`, host-only, no CUDA)

**`ParkPool`** (`:37-185`) is the staging RAM: `open(cap)` is ONE allocation (`new uint8_t[]`, never value-filled
- nobody reads a byte before the park writes it) plus a fixed array of block slots; `lease(bytes)` first-fits a
hole, aligned to 64, and splits it, `release()` puts the run back and merges with its neighbours, so the arena
comes back whole. Nothing in `lease` / `release` allocates after `open()`: a park picks a hole and marks it used.
The cap is the cap - a park bigger than what is free is refused, never grown into.

What is gone is the per-park allocation of the conversation's own bytes: the arena, the block slots, the job `plans`
and the grown-once `ic_scratch` / `tag_scratch` are all opened or reserved once. A park is not *literally*
zero-allocation, and the review's L1 is right to say so: each one still makes a few small objects of its own - the
`Park` and its node in `SlotStore::parks` (`mm3_main.cpp:665`, `:632`), one `shared_ptr<Entry>` and two
`std::function`s in the queue (`mm3_park.hpp:194-195`, `:212`) - bytes of bookkeeping beside the gigabytes of state
the old path allocated and copied, and nothing on the copy's own path.

Its size (`SlotStore::park_setup`, `src/mm3/mm3_main.cpp:531-546`): `SAGUARO_MM3_PARK_MB` MiB when set (0: the
background park is off and every save is the inline one above), else **a quarter of the RAM budget the engine
already publishes for exactly this - the pinned host K/V, `INFO kv_ram_bytes`** - clamped to [512 MiB, 4 GiB].
The pool is opened once per serve loop (solo or `--parallel`, never both), and `close()` gives the whole arena
back at the engine's end - and refuses to while any block is leased.

**`ParkQueue`** (`:188-351`) is the mover, in two stages of their own so a slow SSD never holds up the next
park: stage 1 lands the bytes (`Model::park_capture`), stage 2 writes the files. Every job carries its own `key`
and the `cache` it was copied from (0 solo, the sequence's number under `--parallel`), so the waits name exactly
what the serve loop needs - `wait_copy(key)`, `wait_cache_copy(cache)`, `wait(key)`, `flush()` - and a wait for
one conversation's park never waits for another's. `reap()` hands the finished jobs (ok / err / key / lease) to
the serve thread, which frees their blocks; `stop()` joins the threads after their queues drained.

**The host-memory rule (P125z2's lesson), and how it is guaranteed.** A buffer a queued GPU copy may still read
or write is never freed or unregistered until that copy completed:

1. **the pool cannot hand out a pending block.** `copy_pending(id)` is set the moment the park takes the block
    (with its gate already recorded, `mm3_main.cpp:660-664`); `release(id)` returns false and gives nothing back
   while it is set (`mm3_park.hpp:144-152`), and a block that is not released is by construction never in a hole,
   so no other park can be leased those bytes. `tests/mm3_park_test.cpp` pins all of that with a faked copy.
 2. **the pending flag is only cleared after the copies are waited for.** `park_capture` ends with
    `cudaEventSynchronize` on the job's own park-done events (`mm3_model.cu:4958-4966`); only then does the worker
    clear it (`mm3_main.cpp:595-599`), and `park_end` waits once more on the job's park streams for the paths that fail
    before that. `SlotStore` frees the block in `reap()`, which only ever sees jobs that reached a terminal phase.
3. **the arena itself outlives every copy of every park.** The pool has no path that frees or re-registers a
   block (there is no `cudaHostRegister` on it at all: the arena stays pageable memory, exactly like the
   `std::vector` scratch the old code D2H'd into), `close()` refuses while anything is leased, and
    `SlotStore::finish()` (`mm3_main.cpp:561-567`) does `flush()` - every park in flight, copies included, landed -
    before `stop()` and `close()`. Both serve loops call it while the `Model` is still alive, so the park slots' streams
    and events are destroyed after (`~Impl`, `mm3_model.cu:1278-1291`). And `SlotStore` declares its `queue` after
    `pool` and `parks` (`mm3_main.cpp:433-438`): members destruct in reverse, so even a `finish()` skipped by an
    exception leaves a `~ParkQueue` whose drained jobs still find the `Park`s and the pool alive.
4. **the same rule for the source side, which is memory that CAN go away:** the parked cache's rows are the live
   streaming copy, and its index keys are elastic (`SAGUARO_MM3_ELASTIC` unmaps them, `kvh_trim` /
   `cudaHostUnregister` + `MADV_DONTNEED` gives host runs back). Those only shrink for a sequence through
   `ctx_fit` / `ctx_ensure` of *that* sequence - and the serve loop always waits for that cache's copy
   (`await_cache`) before it binds, restores into, or reads a new conversation over it. No copy is ever left
   pointing at rows that were given back under it.

## Step 4 - the serve loops (`src/mm3/mm3_main.cpp`)

* solo, `serve():884-907`: the cache the request drops is parked (`slots.save(m, state)`), then
  `slots.await_cache(0)` and only then the read-back / the read. The conversation is "parking" between those: its
  copy lands while the serve thread does the restore bookkeeping, and its **file** is written behind, during this
  request's read and decode - which is the multi-second part that used to block.
* `--parallel`, `admit():1613-1632`: the same for the sequence it picked (`slots.save(m, S.state, best)`,
  `slots.await_cache(best)`). A sequence whose park is still copying that nobody needs stays untouched while its
  file is written; a request that takes a sequence whose park is still copying waits for **that** copy only -
  other conversations' decode steps and every park's file write run beside it. `pick_slot` and its rule (and
  `mm3_slots_test`) are untouched.
* a conversation **still parking** is not parked twice (`save()` checks the pending parks' tokens as it checks the
  saved ones, `:670-674`), and a request that continues a parking conversation past the cache waits for that one
  park by name before its read-back, because its file is exactly the read it wants (`load():745-756`).
* `QUIT`, the engine's end (`:833`, `:1776-1784`) park what is left, and `SlotStore::finish()`
  (`:585-592`) waits for every park of the run before the engine exits, then stops the threads and gives the
  pool's RAM back.
* **unchanged, on purpose:** the `.bin` bytes (the image is `state_save`'s byte order, layer by layer), the
  `.meta` bytes (same two magics, identity, token count, tokens), the `conv-<hash>` names, the `.tmp` + rename
  discipline, the folder trim and the `NOTE sessions:` wording. No protocol line changed and none was added: the
  worker prints nothing - the serve thread prints the NOTE lines when it reaps (`reap():535-548`), so the
  protocol stream is still written by one thread only. One thing does move, and the manager's card test should
  expect it: a background park's `saved a conversation ...` NOTE is printed when the park is reaped, which is the
  *next* request through `await_cache` (`:552-556`, which calls `reap():535-548`) rather than the one that
  triggered the save - the wording, the
  arguments and the single-threaded stream are unchanged, only the request boundary it lands on. The only new line
  in the log is one start-up NOTE naming
  the pool ("conversations are set aside off the serve thread, into X GB of pooled RAM"); `READY`, `INFO`, `PP`,
  `T`, `STAT`, `DONE`, `ERR` are untouched.
* fallbacks: `SAGUARO_MM3_PARK_MB=0`, a park bigger than the pool, all four job slots busy, or a park that would
  not start all fall back to the inline save quoted in step 1 - byte-identical behaviour to before this change.

## Tests

Each module run on its own, `ctest --test-dir scratch/b-sm75 -R '^<name>$' --output-on-failure`:

| module | result |
|---|---|
| `mm3_park_test` (new) | **Passed** (0.01 s) |
| `mm3_slots_test` | **Passed** |
| `mm3_lane_plan_test` | **Passed** |
| `mm3_kv_host_growth_test` | **Passed** |
| `mm3_sampler_test` | **Passed** (42.5 s) |
| `mm3_lane_test` | **not runnable here**: `ILLEGAL` (SIGILL) - it is built `-mavx2 -mfma -mf16c` and this box's CPU is a Xeon E5-2660 v2 with no AVX2; none of the files it links (`mm3_cpu.cpp`, `src/kernels/cpu/exl3_cpu.cpp`) were touched |
| `mm3_exl3_test`, `mm3_gguf_test`, `mm3_kv_test`, `mm3_kernels_test`, `mm3_link_test` | not run - GPU tests, and this box has no GPU (the plan: no GPU, no servers) |

(The review's M1: none of the runnable ones touched the `.meta` / token offset, so the fix round added the
`meta_rules()` section below and re-ran every module above at the fixed tip - all pass.)

`tests/mm3_park_test.cpp` (265 lines, host-only, the copies faked) pins:

* **reuse**: a block, a second after it, both released, the next park gets the *same address* - and `base()` never
  moved, so the arena was never reallocated;
* **cap**: a lease bigger than the arena refused, a lease bigger than what the parks in flight left refused,
  exactly the rest accepted, then nothing more;
* **alignment**: every block starts on a cache line (a 63-byte lease still pushes the next to +64);
* **free runs merge**: three neighbours given back hand the whole arena to the next park;
* **no free while a copy is pending**: `copy_pending` → `release` says no, the bytes stay held, the next park gets
  *the other half and never the pending one*, and only after `copy_done` does the block go back;
* **the worker**: two parks with their copies held on separate gates - `wait_copy` for the one returns while the
  other is still held, each park's own copy happens before its own write, the files land in the order queued, a
  job whose write fails is reported `ok=false` with its message, `reap()` is empty afterwards, waiting for an
  already-finished park does not wait, and their blocks are releasable afterwards (pool empty again);
* **the `.meta` behind a park's state image** (`mm3_meta.hpp`, the review's H1): the bytes as the folder has always
  held them (two magics, `il`, `ident`, `nt`, the tokens), `bytes(n)`, every token read back from
  `block + img + toks_off()` first-to-last with nothing of the trailing magic among them - `toks_off()` is
  `24 + ident`, and the test fails against a `32 + ident` offset - the same bytes read back through the folder's
  reader are the same tokens, and another model's identity or a file cut short is refused.

## Build

* **CUDA sm_75**, CUDA 13.1 (`/usr/local/cuda`), NEW dir `scratch/b-sm75`:
  `cmake -S . -B scratch/b-sm75 -G Ninja -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DMAYA_BUILD_TESTS=ON` (the test default is OFF in the published
  tree, which has no `tests/CMakeLists.txt`; it was turned on to build the tests above), then
  `ninja maya-mm3` → `saguaro-mm3` linked, from a cleaned target: 62/62 steps, no errors -
  `scratch/build-sm75-final.log`. `build.ninja` passes `--generate-code ...compute_75,code=sm_75` to every CUDA
   compile (the configure says "Saguaro: maya-mm3 for 75"). The warnings in the log are the pre-existing EXL3 /
   sparse-attention ones; `-Wall`-level output names nothing in `mm3_main.cpp`, `mm3_model.cu` or `mm3_park.hpp`.
    The review-fix round rebuilt it from the same dir (`ninja maya-mm3`: `mm3_main.cpp` + the new `mm3_meta.hpp`,
    no warnings) and re-ran the modules above. The second review round (the park jobs' own stream / gate / done
    objects, the atomic job-slot flag, the `SlotStore` member order) rebuilt it in a NEW dir `scratch/c-sm75` with
    the same configure line: 60/60 steps, no errors (`scratch/build-sm75-c.log`), and re-ran the modules above from
    there - all pass (sampler 40.5 s); `check_hip_compat.py` re-run, still passes.
* **HIP syntax check: NOT run** - `tools/hip_syntax_check.py` needs ROCm's clang and this box has none
  (`/opt/rocm/llvm/bin/clang++ not found`; no `hipcc`, `clang++` or `amdclang++` on PATH). What was checked
  instead: `tools/check_hip_compat.py` passes ("every CUDA name and header the HIP build compiles has a mapping,
  and no inline PTX"); the CUDA calls the change adds (`cudaStreamCreateWithFlags`,
  `cudaEventCreateWithFlags`, `cudaEventRecord`, `cudaEventSynchronize`, `cudaStreamWaitEvent`, `cudaMemcpyAsync`,
   `cudaStreamSynchronize`, `cudaGetDevice` / `cudaSetDevice`) are all already used in these same files, and
   `mm3_park.hpp` / `mm3_meta.hpp` are plain C++ / std with no CUDA name at all (which is why their test builds and
   runs without a GPU). Re-run after the fix round: `check_hip_compat.py` still passes.

## Open questions

1. **HIP not compiled here** (no ROCm on this box, see Build). `mm3_model.cu` did change this time, so only a
   ROCm box's `tools/hip_syntax_check.py` or a real AMD build closes that - the mapping check and the fact that
   no new CUDA name is used are the evidence in hand.
2. **The pool's default size.** A quarter of `INFO kv_ram_bytes`, clamped to [512 MiB, 4 GiB], holds a couple of
   default-format parks of ~16k positions; a conversation bigger than the free pool is written inline as today.
   The manager's card test can watch both paths by setting `SAGUARO_MM3_PARK_MB` (e.g. `=0` for the old inline
   behaviour, small to force the fallback on a long chat). Is a quarter the right share, or should it be a share
   of the *free* RAM (the QFN park pool trims against `park_free_mib` / PSI; MiniMax has no such governor yet)?
3. **The arena is pageable**, so the index keys' D2H is still a synchronous copy (as the old per-call
   `std::vector` scratch was) - correctness unchanged, one DMA not overlapped. Pinning it would be faster but is
   exactly the RAM this engine must not pin twice (the streamed K/V is already pinned), and P125z2's rule is about
   not pulling registration out from under a queued copy; if it is done later, it must be one
   `cudaHostRegister` at `open()` and one unregister after `finish()`'s flush.
4. **`--parallel`'s pick still counts a parking sequence as free.** The plan's "waits for that copy only" is what
   is implemented (and it keeps `pick_slot`'s tested rule); the alternative - prefer an idle-and-not-parking
   sequence, which avoids the wait but can hand a request a worse cache - is a tuning call worth a card test.
5. **`parked=` on the VRAM lines is still the constant 0** (`mm3_model.cu`, parity item 9): the pool's held bytes
   would be the natural thing to publish there now, but item 9 is a different audit line and was left alone.
