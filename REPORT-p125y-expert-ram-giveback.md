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

## Step 2 — the give-way order, implemented (commit ec66d35d8)

- New pure policy: `engines/qfn/include/strata/core/ram_giveback_policy.hpp`
  (`giveback::tier_give_bytes` - the ask capped by the tier above its floor; `giveback::tier_take_back_bytes` -
  rate-limited regrow, only while calm: no pressure, no swap over the bar, no stalls, known telemetry, and the
  step itself must not take available RAM to the park's free floor). Unit test
  `engines/qfn/src/core/giveback_policy_test.cpp` (CMake target + ctest, registered beside `park_policy_test`).
- `park_policy.hpp`: `Limits::keep_unsaved` (default off - `park_policy_test` unchanged). With it, under the hard
  floor an unwritten entry is `write_drop` (file complete first, RAM back when the write ends) instead of
  `drop_unsaved`: never "on disk: no - dropped unsaved".
- `park_tick` (generate.cpp):
  - the own_pinned credit is now the tier's LIVE bytes (`resident_expert_stats`, P125s) - RAM a give-way returned
    is RAM the pressure must see (the P124a arena-size credit assumed the tier never shrinks);
  - after the pooled-park-buffer trim and before any conversation release: while `(pressed || hard)` and the
    engine is quiet (the `!conc_serving && !in_prompt_read && !share_live && !cy_held_n && !adm_active &&
    !pipe_inflight()` guards `turn_tick` uses), `src.relieve_ram_floor(min(ask, step), floor, &n, true)` loops
    until the ask is answered or nothing more can go, logging
    **"saguaro serve: expert RAM tier gives back %.2f GiB (coldest %lld experts) for RAM pressure ..."**;
  - what it gave counts as `pending_bytes` in `pk::plan` (the same shortage is never asked twice), so a tier
    that answered the whole ask releases NO conversation;
  - `park_lim.keep_unsaved = sdir != nullptr`;
  - the calm early-return does the take-back: `giveback::tier_take_back_bytes` + `src.restore_resident`, one
    round per `SAGUARO_EXPERT_TIER_TAKE_S`, logging **"saguaro serve: expert RAM tier takes back %.2f GiB
    (re-pins %lld hot experts from the files) ..."**.
- `FileExpertSource`:
  - `relieve_ram_floor(bytes, floor_live_bytes, experts_given, allow_unpin)` - P124e's two-phase give-way with
    the floor judged on the copy's live bytes, an expert count, and the trimmed places remembered
    (`complement_trims_`, coldest first). `relieve_ram(bytes)` delegates (floor 0, no unpin) and keeps its old
    log line, so the K/V grow path is unchanged;
  - `allow_unpin` (the idle serve tick only): when the ask reaches into the GPU-registered prefix, the device
    alias and pinned marks are nulled first (so `pinned()/device_alias()/pcie_layer()` refuse every new window),
    `cudaHostUnregister` undoes the registration (it undoes the WHOLE region - that is why the kept share is
    registered again), the coldest registered experts are trimmed too, and `re_register_prefix` puts the driver
    pin back on the hottest share of what stays, cut at an expert boundary (the #1250 rule). A refused
    unregister restores the old state. The windows that existed were drained by the caller-side device sync
    (`set_host_relief`'s handler), and none can be enqueued while the serve thread sits in the call;
  - `restore_resident(bytes, experts_taken)` - walks the trims hottest-first, re-reads the blob from the files
    into its arena place BEFORE re-publishing the offset (a reader never sees the zero page the give-way's
    `MADV_DONTNEED` left), re-checks under `complement_mu_` that the adaptive tier has not re-homed the expert
    meanwhile, skips indices the staged-promotion queue holds, retakes the working-set lock inside the span the
    pin asked for (`complement_lock_end_`, best-effort - where the P125q ulimit refused it at start it refuses
    again and the bytes stay pageable, as they were), and re-registers the prefix once the tier is back to it;
  - `has_trims()`, `tier_target_bytes()`; the pin records `complement_lock_end_`, `close()` clears the new state.
- Knobs: `SAGUARO_EXPERT_TIER_FLOOR_GIB` (0), `SAGUARO_EXPERT_TIER_STEP_GIB` (8),
  `SAGUARO_EXPERT_TIER_TAKE_GIB` (4), `SAGUARO_EXPERT_TIER_TAKE_S` (10).
- `serve/qfn_engine.py` untouched: the new lines are engine stderr, not `sess_event=` INFO fields, so the
  extractor had nothing to re-run.

## Step 3 - CUDA/HIP

- No CUDA-only calls in the new path: every CUDA name the diff adds
  (`cudaHostUnregister`, `cudaHostRegister`, `cudaHostGetDevicePointer`, `cudaSuccess`, `cudaGetLastError`, ...)
  is mapped in `engines/qfn/include/strata/platform/hip_compat/strata_hip.h` (cudaHostUnregister ->
  hipHostUnregister at :129), the header the HIP build forces onto the include path
  (engines/qfn/CMakeLists.txt:71,223-227). The main-tree scan `tools/check_hip_compat.py` passes.
- CUDA sm_75: `QFN_GGML_DIR=../strata-main/third_party/llama.cpp bash tools/qfn/build.sh scratch/p125y-build`
  -> **"QFN BUILD OK ec66d35d8 -> scratch/p125y-build"**, 180/180 targets (saguaro-qfn + libstrata_kq.so +
  libstrata_kq_tab.so), zero FAILED.
- HIP syntax check: `tools/hip_syntax_check.py` needs a ROCm clang (`--rocm`, default `/opt/rocm`) and this host
  has none (`FileNotFoundError: /opt/rocm/llvm/bin/clang++ not found`) - the clang-level HIP sweep is the
  manager's side or a ROCm-equipped PC; here it was covered by the name mapping above (the only class of break
  the check exists for in a call-level diff) plus the clean CUDA compile of the same sources.

## Tests run (one at a time, as the plan names them)

| module | how | result |
|---|---|---|
| `giveback_policy_test` (new; the plan's "unit test of the give-way order") | standalone g++ -std=c++20; then CMake/CTest in `scratch/p125y-early` and `scratch/p125y-build` | **22 checks passed** (all three) |
| `park_policy_test` (its header gained `keep_unsaved`, default off) | standalone g++; CTest in `scratch/p125y-build` | **56 checks passed** - unchanged behaviour |

Nothing else was run: the full suite, servers and GPUs are out of scope per the plan (the give-way/take-back
execution paths, the unregister step included, are card-test material: tools/card_tests/park.sh on mortar and
Paul's box after this lands - "the 100K conversation stays parked or restores from disk; the expert tier shrinks
instead; reads afterwards correct").

## Files changed

- new: `engines/qfn/include/strata/core/ram_giveback_policy.hpp`, `engines/qfn/src/core/giveback_policy_test.cpp`
- `engines/qfn/include/strata/core/park_policy.hpp` - `Limits::keep_unsaved`
- `engines/qfn/include/strata/core/expert_source.hpp` / `engines/qfn/src/core/expert_source.cpp` -
  `relieve_ram_floor`, `restore_resident`, `re_register_prefix`, the trim records, the unpin step, live-credit state
- `engines/qfn/src/program/generate.cpp` - `park_tick` give-way order + take-back, env knobs, live-tier credit
- `engines/qfn/CMakeLists.txt` - the `giveback_policy_test` target

## Open questions

1. The clang HIP syntax sweep (hip_syntax_check.py) could not run here - no ROCm on this host. The name-level
   requirement (hipHostUnregister equivalence) is met; a ROCm PC should run the sweep once.
2. The give-way's quiet-engine gate means pressure arriving mid-window is answered from park RAM for that second
   (the next quiet tick gives the tier back); parking/prompting storms between turns are exactly when relief runs.
   If a storm with zero quiet moments ever bites, the fallback is the K/V-grow relief already wired.
3. A cudaHostAlloc'd (non-paced) arena stays immovable (the driver owns it whole); Windows keeps the old rule
   (VirtualLock is the whole range). Both decline politely, as P124e did.
4. Floor default is 0 GiB (give until the pressure clears; the registered prefix / arena are hard floors anyway).
   If the card shows a decode too cold after a give-way before the take-back catches up, raise the default.
5. `park_tick` answers pressure only while the conversation cache is enabled (`conversations.enabled()` gates the
   tick); a cacheless rig never sees the tier give-way. Untouched - the card's rig has the cache on.
6. CHANGELOG entry was not added (the release rounds add them at merge time); the card test after this is the
   manager's step, per the plan.

