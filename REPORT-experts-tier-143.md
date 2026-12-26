# Report: the experts' tiers on the shared host (2026-12-26)

Branch `saguaro/q1-experts-tier-143`, base f0959635ef. Design and QFN sources: `docs/design/EXPERTS-ON-HOST.md`.
No family uses it yet and nothing ran on a card.

## What exists

Library `saguaro_experts_tier` (`runtime/experts`), CPU only, no GPU headers:

- moved from the QFN engine, which now uses these through forwarding headers: `reader_fence.hpp`, `pcie_model.hpp`,
  `ram_budget.hpp`, `direct_read.hpp`. `generate.cpp` is untouched. One small change in the move: `read_direct` returns
  false when no direct handle is open.
- new: `source.hpp` + `tiered_source.hpp` (one interface), `ram_store.hpp` (RAM), `file_tier.hpp` (drive), `host_mem.hpp`
  (allocation, pinning, ledger), `upload_ring.hpp` (decode uploads, whole-layer streaming), `work_queue.hpp`,
  `cpu_lane.hpp` (who computes what, rows per thread and NUMA node), `tier_need.hpp` (bytes for the plan),
  `ram_evictable.hpp` (give-way step 5 of the broker).

## Tests (CPU, all run on this branch)

| Test | Result |
|---|---|
| `experts_source_test` (made-up experts; short read, no memory, stop in the middle, give-way beside readers and copies, ledger) | 884 checks, 0 failed; also on ext4 with direct reads in use |
| `experts_ring_lane_test` (both rings, claims, lane plan, row split) | about 2,505 checks (the number varies by a few), 0 failed |
| both under address + undefined-behaviour sanitizers | clean |
| `experts_source_test` under the thread sanitizer | clean; it does not understand the fence's memory barrier (g++ warns), so this is no proof of the fence |
| `experts_ring_lane_test` under the thread sanitizer | clean |
| give-way with the wait for readers taken out | 3 checks fail, as they must |
| `relief_fence_test`, `evict_experts_test`, `experts_residency_test`, `experts_residency_sim_test`, `pcie_model_test` | pass |
| `file_expert_source_test` (QFN's own, built by hand against the fake GPU library) | pass |

Compile checks of the QFN sources that include the moved headers: CUDA headers, 18 of 19 .cpp files clean, among them
`generate.cpp` and `expert_source.cpp`; `native_expert_parity.cpp` not checked (needs llama.cpp's headers); the one
.cu file built with nvcc for sm_75. HIP syntax check: `expert_source.cpp` and the six new .cpp files clean.

Not done: a full engine build, the whole test suite (stopped at 5 %, too slow on the shared box), Windows and Mac
compiles. The Windows half of `direct_read.hpp` was moved unchanged but not compiled; the new code's Windows and Mac
branches have never been compiled.

## How a family uses it

```cpp
experts::ExpertLayout x = my_layout(headers);                    // files, parts, strides; x.check(sizes, err)
experts::TierNeed need = experts::tier_need(x, f, r, u, 16);      // before the load: host_must, card_ring -> DevicePlace
r.budget = experts::expert_ram_budget(asked, available, kv, headroom, need);
experts::OsHostMem mem(backend, &ledger, available_fn);
experts::TieredSource src(x, mem);
src.open(hottest_first, f, r, err);                               // fills the RAM store
experts::RamEvictable give(src);                                  // register with the broker
experts::plan_layer(ids, n_tok, k, x.n_expert, slot_of, can_upload, share, plan);   // each layer: hits, upload, cpu
src.begin(layer, cpu_ids, n, batch, err);                         // then wait_some(): compute each expert as it lands
experts::RowSplit rows(n, n_rows, unit, threads_per_node);        // rows.run(node, task, my_cpu_kernel)
```

## What is missing

- **Wiring into a family.** The family brings its kernels, a `Mover`, and the event behind `CopyToken`; the threads that
  take `RowSplit`'s tasks and `StreamRing`'s reads are not here either.
- **The host's plan has no field for the RAM store** (`Placement`), so `--plan` cannot print it. Proposed in the design
  file, not built: the host's shared files are being changed by five others.
- From QFN, not brought over: zero-copy reads of a mapped GGUF, the page-cache gate, pinning in steps, undoing a pin to
  give more back (the pinned front part never goes back), locked pages on Windows.
- **Not measured, only chosen:** the ring's slots shared by a card's layers (QFN: per layer), reads ahead limited to a
  quarter of the drive's cache.

## What a card run must show, per family, before it is switched on

1. All experts in RAM: same text as today's engine, decode and prompt speed within the run-to-run spread.
2. Half the experts on the drive: same text; the drive's cache at its planned size in the ledger, and process RAM no
   higher than the plan's figure.
3. A give-way and take-back during a long answer: no wrong text, no pause beyond `quiet_ms` plus the read.
4. Upload ring on against off: hits, late and wasted copies from `UploadStats`, decode speed for one and two chats.
5. Pinning the RAM store while loading beside a full page cache: no out-of-memory stop.
