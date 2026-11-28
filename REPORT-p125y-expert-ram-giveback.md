# P125y report — under host-RAM pressure the expert RAM tier gives RAM back BEFORE a conversation is dropped

## Step 1 — where things are (file:line at 463c09b26 / HEAD 2ced907cd)

### The pressure check and the drop decision (the P124x path)
- `engines/qfn/src/program/generate.cpp:19018-19104` — `park_tick`, the serve-thread tick (called at 19415 between
  batch pumps, 19445 on the idle wait, 23245 between solo windows; ~1 s cadence, never while `park_busy`).
  - samples `strata::core::sample_host_memory()` (19029, `include/strata/core/conversation_memory.hpp`), PSI
    `/proc/pressure/memory` (19042), swap `host_swap_used_bytes()` (19048).
  - credits the engine's own pinned tier + K/V pool back out of the shortage (19037-19040, P124a;
    `src.resident_bytes()` = the ARENA size, not the live tier), the credit stops at the hard floor and with swap
    above the bar (P124x).
  - `pk::pressure_need` / `pk::severe` / `pk::psi_high` / `pk::swap_high` decide (19049-19052); pooled park buffers
    go to the OS first (19057-19065); then `pk::plan` releases parked entries (19067-19069) and the drop line prints
    "dropped N tokens (pressure ... the engine's own pinned tier gives no calm), on disk: ..." (19083-19101).
  - THE DEFECT: the only RAM the tick can reclaim is park RAM. The expert tier is credited (19031-19036) and never
    asked. Nothing calls `relieve_ram` under host-RAM pressure.
- The pure policy: `engines/qfn/include/strata/core/park_policy.hpp` — `Limits` (30-43), `Memory` incl. `own_pinned`
  (45-61), `pressure_need` (117-125), `severe` (101), `swap_high` (105), `plan` (132-175: on-disk oldest first
  `Do::drop`, then unwritten `Do::write_drop`, `Do::drop_unsaved` only under the hard floor (161) or budget with no
  folder (162)). Test: `engines/qfn/src/core/park_policy_test.cpp` (CMake target `park_policy_test`,
  engines/qfn/CMakeLists.txt:170-172).
- The Python side only renders the events (`engines/qfn/serve/server.py:1073-1074,1527-1536` parse
  `sess_event=dropped sess_why=...`); no change needed there.

### Where the expert RAM tier is sized and pinned
- `engines/qfn/src/core/expert_source.cpp:3607-4314` `FileExpertSource::pin_cache_complement`:
  - budget path 3666-3748 (CS-T `--resident-budget-gib`: experts kept in `rank` order, hottest first — the arena is
    laid out hottest-first); `detail::clamp_resident_budget` 3677 (`expert_source.cpp:97`).
  - `cudaHostAlloc` whole-arena pin 3935-3957 — immovable afterwards.
  - paced path (#1250) 4011-4077: pages taken in 1 GiB steps, then ONE `cudaHostRegister` of a prefix
    (`SAGUARO_PARTIAL_PIN`/`SAGUARO_PARTIAL_PIN_GIB` 4001-4010), cut at an expert boundary 4039-4045;
    `lock_off = partial_pin` (4063); the tail above it gets `strata::platform::lock_resident` (mlock) 4112-4115 —
    the P125q memlock tail whose failure the card saw ("mlock failed (raise ulimit -l)": platform/memory.cpp:166-207).
  - the state that defines what is unpinnable: `complement_pinned_/complement_registered_/complement_pin_limit_/
    complement_partial_/complement_lock_off_/complement_locked_` — expert_source.hpp:1222-1229; `pinned()`
    answers "inside the registered prefix" (expert_source.cpp:4777-4788), `device_alias` 4790-4798, `pcie_layer`
    4800-4804; the serve start registers only the hottest share on purpose (generate.cpp:9384-9405).

### What can be unpinned safely at runtime (P124e's machinery)
- `FileExpertSource::relieve_ram` — expert_source.cpp:3494-3605. Two phases under `complement_mu_`: flip
  `complement_offsets_[i] -> kNoComplement` (readers then route to the files), munlock the run, wait the grace
  window (`SAGUARO_KV_RELIEF_GRACE_MS`, default 250 ms), then `madvise(MADV_DONTNEED)` — a CPU reader that latched
  the blob never sees zeroed bytes (comments 3494-3506, r2/r3 findings at 3514, 3529-3540).
- Declines: `cudaHostAlloc` arena (3509), Windows (3511), non-page-aligned pageable fallback (3519), the
  registered prefix `keep_below = complement_pin_limit_` (3520) — pages the card reads over PCIe mid-window.
- Who calls it today: only the K/V host-pin path — `strata::core::set_host_relief` (generate.cpp:6909-6922; the
  handler device-syncs every GPU first), `host_relief` (layer.cpp:1508-1517) called from
  layer.cpp:1022/1052/1129 on a refused `cudaHostRegister` grow. Never under the park tick's pressure rules.
- In-flight reads / lend slots / CPU lanes: a trimmed expert's later reads fall back to the files (offset
  kNoComplement; `blob()`/`resident_blob()` re-check per call, 3616-3618, 4316-4319); lend-region experts are plain
  complement slots (nothing pins them beyond the same lock/registration); the CPU pool may latch a blob pointer for
  the layer — the grace window covers it; the GPU may DMA the REGISTERED prefix during a verify window — that is why
  the prefix is untouchable while serving. Unregistering it (`cudaHostUnregister`; HIP: `hipHostUnregister`,
  include/strata/platform/hip_compat/strata_hip.h:129) is only safe with the engine idle: no windows in flight
  (`pipe_inflight()`, `conc_serving`, `in_prompt_read`, `share_live`, `cy_held_n`, `adm_active` — the guards
  turn_tick already uses, generate.cpp:19107-19124) and the cards synced (what `set_host_relief`'s handler does);
  after unregistering, `pinned()/device_alias()/pcie_layer()` must answer false first so no new window reads the alias.
- Adaptive-tier writers of `complement_offsets_` (`commit_exchanges` 4474, `commit_flip` 4524, `install_resident`
  4683) all hold `complement_mu_`; `exchange_cache_complement` can make a TRIMMED index live again at another place,
  so a take-back must re-check `offsets[idx] == kNoComplement` before restoring its old place (and skip indices the
  staged-promotion queue `ram_queued` holds).
- Live tier figures for the floor/credit: `resident_expert_stats(count, bytes)` (expert_source.cpp:4322ff, P125s) =
  what the copy holds NOW after trims; `complement_bytes_` (1215) = the tier pin built = the take-back target.

### The card shape to fix (ref/park-card-mortar-20261128.log)
- 68 GiB complement, 62.2 GiB registered (line 106/119), mlock of the 5.8 GiB tail refused (ulimit -l 8 MiB, line
  119). At 6.8 GiB free / 5.5 GiB swap the 2.4 GB 111K-token park was dropped (line 702); relief existed but only
  answered K/V grows of ~0.02 GiB (lines 562-568).

## Steps 2-3
(continued below as implemented)
