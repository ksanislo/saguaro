# REPORT - S7: MiniMax parks and restores conversations off the serve thread, into preallocated buffers

ref/AUDIT-engine-parity.md item 11 (MiniMax "no"). Branch: this worktree, on top of `998bbb4d5`.

| commit | what |
|---|---|
| (this) | step 1: today's park / restore path, file:line, what it copies, where it allocates |
| step 2 | `Model::park_*`: the park's copy split from its file write, so both can run off the serve thread |
| step 3 | `src/mm3/mm3_park.hpp`: the preallocated park pool + the park worker, and their test |
| step 4 | `SlotStore`: the park queued on the worker, the waits, the flush - protocol and file format unchanged |

## Step 1 - today's park / restore path (before this change)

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

*(Steps 2-4 below describe the change; written as they land.)*
