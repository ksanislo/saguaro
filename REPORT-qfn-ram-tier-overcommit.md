# REPORT - qfn-ram-tier-overcommit

**Branch:** `saguaro/q1-qfn-ram-tier-overcommit` (base `0f8aac4cf1`, v1.3.6-rc1)
**Plan:** `PLAN-qfn-ram-tier-overcommit.md`
**Date:** 2026-12-10

## The problem

The 1.3.6-rc1 gate on Paul's box (31 GB RAM, one Tesla P40 24 GB, Qwen4-35B-A3B UD-Q4_K_XL) OOM-killed the engine.
The gate engine log:

```
--ple-io auto: the PLE table is 10.73 GiB and only 0.00 GiB of room are left
(20.71 GiB available, less the 19.92 GiB expert tier, 0.74 GiB of committed K/V
and the 4.00 GiB the plan keeps beside every consumer)
```

The engine went on with a 19.92 GiB RAM tier on 20.71 GiB available; anon RSS reached 22.4 GB and the kernel
OOM-killed it (the box also runs another 7.5 GB server). Three bugs, found in sequence:

1. **Engine:** with no `--resident-budget-gib`, the stock config's expert arena loaded the whole expert set into
   RAM (19.92 GiB) without checking it against MemAvailable. The #633 check only *warns* when `available < need`,
   so the arena loaded and the kernel killed the process.
2. **Setup (RAM):** `./saguaro.sh --setup --yes --no-start --ram-budget-gib 12` on that install wrote no
   `--resident-budget-gib` and no `installer.ram_budget_gib` into the config, and `--update` ignored the flag -
   so the engine never got a budget and fell into bug 1.
3. **Setup (GPU):** a `--yes` re-run rewrote the install's GPU choice from `"gpu": [1]` to `[1, 0]`
   (+ layer_split 33, parallel 2), because the keep-the-config's-cards rule only fired for a multi-card config.

## Changes

### Part 1 - engine: the expert RAM tier never exceeds MemAvailable (`0c3e45edb5`)

The 19.92 GiB default is the whole expert set: `ArenaExpertSource::open` computes `want = lay.total` and loads
the entire arena. The fix ports the room rule QFN already uses for the PLE table (`ple_auto.hpp`) to the expert
tier's default sizing.

- `engines/qfn/include/strata/core/expert_source.hpp`
  - `tier_room(physical, commit, kv, headroom)` - the PLE room rule turned around: the free RAM less the
    committed K/V and the headroom, saturating, never over the reading. Sizes the tier's default.
  - `clamp_resident_budget(requested, physical, commit, kv, headroom)` and `expert_tier_want(..., physical,
    commit, kv, headroom)` - count the committed K/V in the what-fits sizing. A NAMED budget's clamp stays the
    headroom-only room it was (its cap being the caller's P124x); only the *default* (no named budget) counts K/V.
  - `pin_cache_complement` declaration gains a trailing `uint64_t kv_bytes = 0`.
- `engines/qfn/src/core/expert_source.cpp`
  - The what-fits clamp passes `what_fits ? kv_bytes : 0`.
  - The #403 no-budget whole-complement check now uses `tier_room` with the K/V in it, so the auto tier yields
    its room to the K/V and the PLE decision counts the size the tier really takes.
- `engines/qfn/src/program/generate.cpp`
  - The stock shape (no `--resident-experts`, no `--resident-budget-gib`, no `--mmap-experts`, no shared arena)
    now flips to the resident file tier sized to the room when the arena's whole load does not fit it - the
    hottest experts by profile rank kept in RAM, the rest read from the files, one log line saying so - and to
    the file tier outright when no room is left beside the K/V and the headroom (the documented low-RAM mode).
  - `pf.kv` is computed before `pf.tier`; `kv_committed` is passed to both `pin_cache_complement` calls.
  - Guarded by `#if !defined(SAGUARO_GPU_METAL)` - Metal's arena is the streamed one the Mac setup sizes
    (`SAGUARO_METAL_ARENA_GB`, the 1.3.5-rc4 Mac gate's fix), so it is untouched.
- `engines/qfn/src/core/ple_auto_test.cpp` + `engines/qfn/tests/core/file_expert_source_test.cpp` - pins updated.

**Sizing on Paul's box after the fix:** 14.75 GiB tier, 0.25 GiB room, direct (was 19.92 GiB tier, 0.00 room).

### Part 2 - setup: the RAM question is asked with the expert set (`2090497ab4`)

`set_up_qwen4` asked `qfn_ram_question` with the fit's `spill_gib` - 1.43 GiB on that big card, what is left
after the cards' VRAM - under the 8 GiB floor (`QFN_RAM_TIER_FLOOR_GIB`) the question skips at, so the question
was skipped and `--ram-budget-gib 12` was never written. `--update` ignored the flag the same way.

- `saguaro.py`
  - New module-level helper `qwen4_expert_gib(m, q, gguf=None)` (after `qfn_ram_question`, ~1338) =
    `Q4F.weights_gib(m, q, gguf=gguf) * (1.0 - Q4F.dense_fraction(m))` - the weights less the dense part, what
    the stock shape's one arena loads. On Paul's box: 21.710 GiB.
  - `set_up_qwen4` (~11998) now passes `experts = qwen4_expert_gib(m, q, gguf=own)` to `qfn_ram_question`
    instead of the fit's `spill_gib`. The early return still guards a genuinely small expert set.
- `tools/test_setup_qwen4.py`
  - New test `Setup.test_the_ram_answer_is_written_on_pauls_box` on a fake 31 GB P40 PC: the spill skips the
    question even with the flag (the bug), the expert set is asked and gives tier 8 / answer 12.0, an update
    keeps it, and the config carries `--resident-budget-gib 8` + `installer.ram_budget_gib` 12.0.

### Part 3 - setup: a `--yes` re-run keeps the install's own GPU set (`b8d28458f5`)

`set_up_qwen4` and `set_up_qfn` both kept the old GPU set only when `len(prev.get("gpu") or []) > 1`, so a
single-card install `[1]` on a multi-card box was re-picked by `--yes` to every suitable card (`[1, 0]`).

- `saguaro.py`
  - New helper `keep_config_gpus(a, prev)` (before `choose_gpus`, ~2270): keeps the config's cards at any size
    unless `--gpu`/`--gpus` names them. A card that is gone still fails the picker's check, as the multi-card
    case always did.
  - `set_up_qfn` (~11298) and `set_up_qwen4` (~11968) now call `keep_config_gpus(a, prev)` instead of the
    inline `len(...) > 1` condition.
- `tools/test_setup_qwen4.py`
  - New test `Qwen4Gpus.test_the_rerun_keeps_the_install_gpu_set`: the single-card install is kept and flows
    through `choose_gpus` to `[1]` (not the picker's `[0, 1]`), the multi-card install as before, `--gpu`/`--gpus`
    win, no prior set keeps nothing.

### CHANGELOG (`fe1fba28b0`)

Three `- **Fixed: ...**` lines under `### Saguaro 1.3.6 (release candidate rc1, 2026-12-10)`, one per part.

## Tests run (CPU only, one at a time)

| Test | Result |
|---|---|
| `ple_auto_test` (rebuilt, `g++ -std=c++20 -Wall -Wextra -Werror -O2`, run `CUDA_VISIBLE_DEVICES= nice -n 19`) | 61 checks pass, rc 0 |
| `file_expert_source_test` clamp/tier_room pins (verified verbatim through a scratch TU `scratch/ram-tier/clamp_pins.cpp`) | OK |
| `tools.test_setup_qwen4` (full module) | 110 tests OK |
| `tools.test_setup_qfn` (full module, for the shared QFN path) | 219 tests OK (1 skipped, pre-existing) |
| `py_compile saguaro.py` | OK |

`qwen4_expert_gib('35b-a3b','ud-q4_k_xl')` = 21.710 GiB (verified).

## GPU tests left to the manager

This worktree has no usable CUDA/HIP toolkit (the host `/usr/local/cuda` is outside the worktree), so the
following could not be run here and are the manager's:

1. **Engine build** - `generate.cpp` and `expert_source.cpp` full syntax-check / build (the house precedent
   accepts this; the CPU-only `ple_auto_test` and the scratch-TU pins cover the sizing rule).
2. **`file_expert_source_test` ctest** - the full test needs the CUDA toolkit; its clamp/tier_room pins were
   verified verbatim through a scratch TU here.
3. **Gate re-run on a Paul-like box** - the end-to-end proof: `./saguaro.sh --setup --yes --no-start
   --ram-budget-gib 12` on a 31 GB RAM + P40 box with Qwen4-35B-A3B UD-Q4_K_XL, then start and confirm the
   engine loads the 14.75 GiB tier (not 19.92), keeps `"gpu": [1]`, and does not OOM.

## Open questions

1. **Arena fallback's empty-rank behavior on profile-less configs.** When the stock shape flips to the resident
   file tier, the hottest experts are kept by profile rank. A config with no profile (no `--resident-profile` /
   rank file) yields an empty tier - all experts read from the files. This matches today's `--resident-budget-gib`
   without a profile, but it is worth confirming the manager wants the empty-rank case to fall to pure file reads
   rather than warn.
2. **The QFN path also fixed (part 3).** The plan's part 3 is about Qwen4, but `set_up_qfn` carried the identical
   `len(prev["gpu"]) > 1` condition, so the fix was applied to both. `tools.test_setup_qfn` (219 OK) confirms no
   regression. Flag if the QFN behavior should differ.
3. **Named-budget clamp unchanged.** A NAMED `--resident-budget-gib` keeps its headroom-only clamp (cap = the
   caller's P124x); only the *default* (no named budget) now counts K/V. This is intentional (the named budget is
   the user's explicit choice), but confirm the manager agrees the named path should not also shrink to K/V room.