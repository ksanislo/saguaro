# P125w - GLM's pinned latent cache must start empty on HIP too (Saguaro 1.2.5)

Mortar's card test (`tools/card_tests/glm_pinned_start.sh`, run 2026-11-28,
`ref/glm-card-mortar-20261128.out`): ctx 32768 starts with 0 MiB pinned, ctx 262144 with
2813 MiB - "pinned latent cache: 2.95 GB of pinned RAM at the load, the whole cache
(no lazy arena on this device)" (`ref/engine-262144-pinned-lines.txt:2`) - and the 262144
20K read took 1.79x the 32768 one (floor 1.30). P125g's granule arena exists in the tree;
on HIP it is never opened. This report is step 1: where the lazy arena is chosen, why the
choice lands on the eager pin at AMD, and what that pin costs.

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

## 4. Fix (step 2) - planned

## 5. Logging, test, build, HIP check (step 3) - planned
