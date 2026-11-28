# P125w - GLM's pinned latent cache must start empty on HIP too (Saguaro 1.2.5)

Mortar's card test (`tools/card_tests/glm_pinned_start.sh`, run 2026-11-28,
`ref/glm-card-mortar-20261128.out`): ctx 32768 starts with 0 MiB pinned, ctx 262144 with
2813 MiB - "pinned latent cache: 2.95 GB of pinned RAM at the load, the whole cache
(no lazy arena on this device)" (`ref/engine-262144-pinned-lines.txt:2`) - and the 262144
20K read took 1.79x the 32768 one (floor 1.30). P125g's granule arena exists in the tree;
on HIP it is never opened. Section 1 (step 1) is where the lazy arena is chosen, why the
choice lands on the eager pin at AMD, and what that pin costs; sections 4-8 are the fix, the
logging, the tests and builds run here, and what the mortar card owes.

## 1. Where the lazy arena is chosen

`Glm5Model::kv_stream_make` - `src/core/glm_model.cu:936`.

* The gate: `src/core/glm_model.cu:958-964`. One attribute decides everything:
  `cudaDeviceGetAttribute(&can, cudaDevAttrCanUseHostPointerForRegisteredMem, dev_)`
  (line 959; a failed query also counts as "no"). The arena opens only on
  `can && K->arena.open(host_bytes, kv_pin_granule(host_bytes), aerr)` (line 964), and the
  lazy path uses the arena's HOST pointer as the device pointer (`d = K->host_arena`,
  line 966) - exactly what the attribute promises: a device may name registered memory at
  its host address.
* The arena itself: `include/maya/core/granule_arena.hpp` - `open()` (line 61) reserves the
  whole range with plain `mmap(MAP_NORESERVE)` (`reserve_`, line 166); `ensure()` (line 106)
  backs (zeroes) and pins one granule at a time through the caller's `Pinner` -
  `KvPinner` (`src/core/glm_model.cu:897-908`) is `cudaHostRegister(Mapped|Portable)`,
  which the HIP shim maps to `hipHostRegister`
  (`include/maya/hip_compat/cuda_runtime.h:97-100`). The growth hook `kv_pin`
  (`src/core/glm_model.cu:1051`) and the give-back `kv_unpin` (1077) work on both platforms
  already; only the gate never lets HIP in.
* The fallback: `src/core/glm_model.cu:969-977` - ONE
  `cudaHostAlloc(host_bytes, Mapped|Portable)` at the load plus a
  `cudaHostGetDevicePointer` whose result the layers' rows use. On HIP the shim maps that
  to `hipHostMalloc` (`cuda_runtime.h:78`), so the whole cache is pinned TTM memory before
  a byte of conversation exists, and `pin_slabs` stays empty (`kv_pin` is a no-op,
  `arena.empty()` at line 1052). The fallback's own line is the one mortar printed
  (1015-1019).

## 2. Why the choice is off on HIP

Not a missing VMM API. The granule arena is not a VMM arena: host-side it is
`mmap` + `hipHostRegister` per granule, and both exist on ROCm (QFN registers tens of GiB
of mmap'd tiers exactly that way on AMD, `engines/qfn/src/core/pinned.cu:447-526`, and its
host K/V copies grow piece-by-piece with `cudaHostRegister`,
`engines/qfn/src/core/layer.cpp:607-646`). The device-side VMM equivalents the plan names
(`cuMemAddressReserve`/`cuMemMap` vs `hipMemAddressReserve`/`hipMemMap`) live in
`engines/qfn/src/core/vmm.cpp:246` and bound *VRAM* ranges - there is no host-memory VMM on
either platform, so nothing here waits on them.

The gate fails on the attribute alone. The HIP shim maps
`cudaDevAttrCanUseHostPointerForRegisteredMem` to
`hipDeviceAttributeCanUseHostPointerForRegisteredMem`
(`include/maya/hip_compat/cuda_runtime.h:29`), and ROCm reports that attribute as
unsupported/0 - while its flat VA keeps a registered page's device address EQUAL to its
host address anyway. That divergence is documented and empirically settled in this repo by
P124e, on mortar's very card: "HIP reports it unsupported although ROCm's flat VA keeps the
address" (`engines/qfn/src/core/layer.cpp:655-656`), "the attribute is a promise, this is
the proof (HIP: unsupported attribute, flat VA nonetheless, P124e on mortar's RX 9070 XT)"
(`layer.cpp:695-697`) - `probe_registered_page_address()` (`layer.cpp:698-712`) registers
one mmap'd piece, asks `cudaHostGetDevicePointer`, and the answer is the same pointer; QFN
earned pieces mode on mortar with it (`layer.cpp:727-738`). GLM's `kv_stream_make` has no
such probe: attribute-0 falls straight to the eager `hipHostMalloc`, and the observed
"2.95 GB ... (no lazy arena on this device)" is that line.

`hipHostRegister` itself is not the limit either: it takes mmap'd anonymous memory (backed
first, as `GranuleArena::back_` does), Portable|Mapped like every pin in this engine, and
the QFN probe on mortar registered and unregistered pieces all day. The registration limits
that remain are the same ones CUDA has (the ~1 GB `cudaHostAlloc` cap under WSL -
`glm_model.cu:973-975` wording; a refusal to pin shows up mid-conversation on `kv_pin`'s
err, not at the load).

The AMD-specific reason the eager pin matters MORE than on NVIDIA is the repo's own note on
AMD host memory: `hipHostMalloc` hands out **TTM pages**, and the driver's pinned-TTM pool
is capped around half of system RAM - the `saguaro/amd-ds4mm3` branch's whole fix was
"the pinned pool registered from an mmap instead of hipHostMalloc's TTM pages
(`SAGUARO_MM3_POOL_REGISTER`)" (docs/DIVERGENCE.md:317-321, gains up to decode 0.39 -> 4
tok/s on a model bigger than RAM). On mortar (96 GB RAM) the eager fallback eats 2.95 GB of
TTM pages at ctx 262144 (11.8 GB at 1M) whether or not a conversation writes a byte; Maya-L
does not fit the box, every read streams ~40 GB of experts a chunk through the PAGE CACHE,
and pinned RAM taken from it is exactly the 1.79x read the card test caught.

## 3. What the fallback pins

At ctx 262144, per split part with DSA layers: one `hipHostMalloc` of
`host_bytes = n_blocks * page * row_bytes * n_dsa_layers` = 2.95 GB (measured 2813 MiB of
pinned RAM at the load), device-mapped, Portable - the whole ceiling, at the load, on
mortar's TTM pool, before any conversation exists. At ctx 32768 streaming is off (the
context fits the resident pool, `kv_resident_cells`) so nothing is pinned - which is why
the card test's two phases disagree today.

## 4. Fix (step 2, commit 390fc2eee)

The gate became the promise OR the proof, P124e's rule with the proof QFN built on
mortar's own card:

* `probe_registered_host_pointer()` (`src/core/glm_model.cu`, beside `KvPinner`): mmaps one
  4 KB page, backs it (the arena backs a granule before registering it too), registers it
  with `KvPinner`'s own flags (`Mapped|Portable`), and asks `cudaHostGetDevicePointer` for
  its device address. The answer is the page's own address - the arena opens; it is anything
  else (or the registration is refused) - the eager pin stays, exactly as before. Windows is
  answered `false` without the round trip (WDDM moves the address, and QFN's `kv_host_alloc`
  never registers there either, `layer.cpp:614`).
* The decision itself is `maya::core::lazy_wanted(promise, probe)`
  (`include/maya/core/granule_arena.hpp`), driver-free so the CPU test can hold it.
  `kv_stream_make` opens the arena on `lazy_wanted(can != 0, proved)` and prints one line
  when the probe overrules the refused attribute ("... a registered page answers with its
  own address: the latent cache grows with use").
* Everything downstream was already platform-neutral: the growth is the arena's per-granule
  `hipHostRegister` (the plan's growth-in-pinned-chunks - `GranuleArena::ensure` +
  `KvPinner`, shim `cuda_runtime.h:97-100`), `kv_pin`/`kv_unpin` already ran on HIP, the
  layers' rows stay one arena pointer each, and the cache's contents and the reads are
  unchanged. On CUDA where the attribute says yes nothing new runs (the probe is not even
  called).

## 5. Logging, test, build, HIP check (step 3, commit bc0ca9083)

* Logging: the pinned START was already printed ("pinned latent cache grows with use:
  0 MiB of pinned RAM at start, up to M GB" - now reached on HIP too), and each GROWTH step
  says so: `glm kv: CUDA<d> latent cache grew with use: N -> M MiB pinned, ceiling X GB`
  (`kv_pin`, once per call that pinned more - quiet inside a granule, printed on a refused
  step before its err ends the request; `KvStream` gained `dev` because `kv_pin` is static).
  The wording deliberately clears the two grep shapes the card test reads from the engine
  log (`pinned latent cache:`, `pinned latent cache grows with use:`) and mem_vs_ctx's
  declared-pin patterns (`Gi?B of pinned RAM`, `up to M GB`), so the card test still reads
  the load line as the pinned start and the growth lines are the visible trail.
* Test: `granule_arena_test` 46 -> **50 checks, exit 0** - `lazy_wanted`'s truth table
  (promise alone opens, as on CUDA; probe overrules a refused attribute, the HIP/mortar
  case; both refused keeps the eager pin).
* Build: **saguaro-glm for CUDA sm_75 in the new `scratch/build-p125w`**
  (`cmake -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75` + `ninja maya`): 128/128
  targets, exit 0, the 48 warnings are all pre-existing kernel warnings - zero from
  `glm_model.cu`, `glm_fast_state.hpp` or `granule_arena.hpp`.
* HIP check: `tools.test_hip_compat` **5 OK** - every CUDA name the new code compiles under
  HIP (`cudaHostRegister`, `cudaHostGetDevicePointer`, `cudaHostUnregister`, the attribute)
  has its mapping in `include/maya/hip_compat/`. The compiler-side `tools/hip_syntax_check.py
  --arch gfx1201` could NOT run here: this box has no ROCm install (`SAGUARO_HIP_SYNTAX_ROCM`
  unset, no `/opt/rocm`; it stops at its own compiler check). The new lines use only
  already-mapped names and host code that granule_arena_test compiles - but the gfx1201
  `-fsyntax-only` pass (or mortar's build) is owed.

## 6. Files

Changed: `include/maya/core/granule_arena.hpp` (`lazy_wanted`),
`src/core/glm_model.cu` (the probe, the gate, the probe's line, the growth step line,
`K->dev`), `src/core/glm_fast_state.hpp` (`KvStream::dev`, the fallback comment),
`tests/granule_arena_test.cpp` (the gate's truth table), this report. serve/ and engines/
untouched; no generated file touched.

## 7. Card test after (manager, mortar - owed)

`tools/card_tests/glm_pinned_start.sh` with `SAGUARO_TEST_EXE` at a mortar HIP build of this
tree. Expected: ctx 262144 starts with the same pinned bytes as ctx 32768 - both 0, the load
line reading "pinned latent cache grows with use: 0 MiB of pinned RAM at start, up to 2.95
GB" beside the new probe line - the growth trail (`glm kv: ... grew with use`) appearing
during the reads - and the 262144 read within 1.30x of the 32768 one. If ROCm 7.1 on
gfx1201 answers the probe "no" after all, the engine logs no probe line, keeps the eager
fallback, and the test fails as it does today - that answer is what the card run decides.

## 8. Open questions

* The probe's verdict on mortar (section 7) - the fix stands or falls with it; everything
  else in the tree says the flat VA answers with its own address there.
* `hipHostRegister` of the LAST (short) granule: a cache whose `host_bytes` is not a whole
  page multiple ends its last slab's granule unaligned to a megabyte; ROCm's behavior on a
  page-multiple-but-short registration is untested here (CUDA shipped it with P125g; 20K
  reads never reach the tail anyway).
* A card that passes the attribute but would fail the probe: the CUDA path still trusts the
  attribute without probing (unchanged from P125g; QFN probes every device - GLM does not,
  to keep the CUDA load exactly as shipped).
* `tools/mem_vs_ctx.py` real-log parsing of the new growth line was not exercised (its
  module is not plan-named; the patterns provably do not match the growth wording).
* The gfx1201 HIP `-fsyntax-only` compile of the changed sources (needs a ROCm copy; only
  `tools.test_hip_compat` ran here).
