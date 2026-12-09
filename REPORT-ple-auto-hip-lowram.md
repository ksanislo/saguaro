# REPORT-ple-auto-hip-lowram

**Question (the plan's):** does `--ple-io auto` count the expert RAM correctly on AMD (HIP) low-RAM boxes?

**Answer: yes.** The audit found no accounting gap: every RAM consumer allocated after the `--ple-io auto`
decision is in `expert_tier_want` or `pf.kv` (or is the decision itself), on HIP exactly as on CUDA. The
HIP build is this same tree under the cuda→hip shim, and the decision's accounting is platform-agnostic.
The HIP-specific twist the plan points at - TTM's half-RAM limit on `hipHostMalloc` pages - is a
residency/speed constraint, **not** a RAM-accounting error, and cannot cause an OOM the decision should
have prevented. Nothing was missing, so no shared code changed (CUDA is trivially byte-identical: nothing
was touched). The plan-named CPU test case (a 32 GB AMD box, stock config) was added as a regression guard.

Base: the branch was fast-forwarded from `ec20e9978` to `d4762a34c` (`release/1.3.5`, v1.3.5-rc5) - the
plan's base - before any work. CPU only throughout; no GPU, no engine, no `nvidia-smi`/`rocm-smi`, no
`nvcc`/`hipcc` (this host has neither).

---

## 1. The decision and what it counts

`--ple-io auto` resolves at `engines/qfn/src/program/generate.cpp:7179-7290`, after the K/V is pinned and
after the expert tier's budget is capped, before the tier pins itself. It builds `pleauto::Facts` and calls
the pure rule (`engines/qfn/include/strata/core/ple_auto.hpp:59-92`):

- `pf.tier = expert_tier_want(...)` (`generate.cpp:7203`) - the host RAM the engine's expert RAM WILL take
  for this config, computed BEFORE the decision with the tier's own sizing functions.
- `pf.kv = resident::committed_kv_bytes(qsa_kv_host_bytes(), qsa_kv_host_step_bytes())`
  (`generate.cpp:7212`) - the K/V the host has committed (`resident_policy.hpp:41`: backed + the one
  elastic growth step).
- the decision itself: `room = available - tier - kv - 4 GiB` (`kReserveBytes`); `ram` when the table fits
  the room, else `direct` with the row cache sized from the room's eighth.

`expert_tier_want` (`engines/qfn/include/strata/core/expert_source.hpp:130-140`) is **pure arithmetic on the
config flags and the loaded layout - no platform input** - and gives the figure for every shape:

| config shape | `expert_tier_want` returns |
|---|---|
| named budget (`--resident-budget-gib N`, after the cap above the decision) | `N` |
| resident mode on auto (no budget) | the what-fits clamp (`clamp_resident_budget`, available less headroom less 256 MiB) |
| **stock**: no resident flag and no `--mmap-experts` | the ARENA: `expert_bytes + max_blob` (the layout's total plus one blob of slack - the figure `ArenaExpertSource::open`'s #633 check uses) |
| `--mmap-experts`, no budget | `0` (the file cache is the tier) |

The Metal gate (1.3.5-rc4) added one platform block - `pf.tier += ple_auto_window_bytes()` under
`SAGUARO_GPU_METAL` (`generate.cpp:7207-7211`) - because the Metal decode window's arena lands after the
choice. **There is no HIP equivalent, and the audit confirms none is owed** (section 3).

## 2. The HIP build's expert RAM paths

The HIP build is the same source tree with `engines/qfn/include/strata/platform/hip_compat/` first on the
include path; `strata_hip.h:119-131` maps the runtime names:

- `cudaHostAlloc` → `strata_host_alloc` → `hipHostMalloc` (adds `hipHostMallocCoherent` for mapped);
- `cudaHostRegister` → `hipHostRegister`; `cudaFreeHost` → `hipHostFree`; `cudaHostGetDevicePointer` →
  `hipHostGetDevicePointer`.

The engine's expert RAM takes two shapes, both claimed after the decision and both counted by
`expert_tier_want`:

1. **The ARENA** (the stock config's shape - no `--resident-*` flag, no `--mmap-experts`):
   `ArenaExpertSource::open` (`expert_source.cpp:6391`) builds a `PinnedArena`
   (`expert_source.cpp:6590-6595`), which `reserve()`s an anonymous (or huge-page) mapping and
   `register_now()`s it with the driver (`pinned.cu:450-509` → `pin_register` → `cudaHostRegister` →
   `hipHostRegister`). Registered memory is **out of TTM's accounting** (section 4). Its RAM is the layout's
   total plus one blob of slack → `expert_tier_want`'s arena arm. ✓
2. **The resident complement** (named budget or auto tier, `--mmap-experts` + `--resident-*`):
   `FileExpertSource::pin_cache_complement` (`expert_source.cpp:3938`) allocates the copy with
   `cudaHostAlloc` (`expert_source.cpp:4298` → `hipHostMalloc` on HIP), with a paced `cudaHostRegister`
   path and a pageable `malloc` fallback (`expert_source.cpp:4321-4345`). Its RAM is the tier's bytes →
   `expert_tier_want`'s named/auto arms. ✓ (It is pinned later, at `generate.cpp:10260`, inside
   `pin_cache_complement`, which also builds the bl30 host-RAM plan.)

The K/V host copy (`pf.kv`'s consumer) is allocated in `layer.cpp` (`kv_host_alloc`, `layer.cpp:639`, via
`host_alloc_guarded` → `cudaHostAlloc`/`cudaHostRegister`) and is committed at the decision, counted by
`pf.kv`. ✓

## 3. The audit: every RAM consumer after the decision

Tracing `generate.cpp` from the decision (`:7290`) onward, the host-RAM consumers are:

| consumer | where | counted? |
|---|---|---|
| expert arena (stock shape) | `arena_src.open`, `generate.cpp:7501` | `expert_tier_want` (arena arm) ✓ |
| expert complement (resident tier) | `pin_cache_complement`, `generate.cpp:10260` | `expert_tier_want` (named/auto arms) ✓ |
| K/V host copy | `layer.cpp`, committed before the decision | `pf.kv` ✓ |
| PLE table (ram mode) | the decision reopens it | the decision itself ✓ |
| conversation cache | auto pool | sizes itself from the RAM free at serve start; counted as nothing by design (`host_ram_plan.hpp:33-35`) |
| small buffers: FileExpertSource stage (`expert_source.cpp:1891`), doorbells (`layer.cpp:3934`), verify-window mapped (`verify.cpp:460-473`) | various | not counted, but MiB-scale and present on CUDA too; absorbed by the 4 GiB margin |

The only host allocation compiled under a HIP guard anywhere in the engine is the verify window's mapped
buffer (`verify.cpp:463`, `hipHostMalloc` for the coherent doorbell/flag pages) - MiB-scale, the same
purpose as CUDA's `host_alloc_guarded` at `verify.cpp:470`, absorbed by the margin. **No large,
HIP-specific RAM consumer is missing from `expert_tier_want` or `pf.kv`.** The accounting is complete and
identical to CUDA's.

## 4. The HIP-specific finding: TTM's half-RAM limit (speed, not accounting)

The plan points at TTM (memory note `amd-host-memory-rocm`, `docs/SETTINGS.md`). The fact, in the tree:

- `docs/SETTINGS.md:2142` (`SAGUARO_MM3_POOL_REGISTER`): "on AMD the allocator's pages count against TTM's
  limit (half the RAM), past which the kernel swaps them out."
- `src/mm3/mm3_model.cu:442-447`: the same, measured on mortar's own box - a 69 GB `hipHostMalloc` pool on
  91 GB of RAM swapped in/out at 100-400 MB/s and read a 1K prompt at 3.5 tok/s; **registered memory stays
  out of that accounting** (which is why mm3 defaults to `mmap` + `cudaHostRegister` on AMD Linux).

On HIP the resident complement's `hipHostMalloc` (`expert_source.cpp:4298`) is the allocator path, so on a
low-RAM AMD box a large auto tier (the what-fits clamp can reach available − headroom − 256 MiB, e.g.
15.75 GiB on 20 GiB available) can approach or pass TTM's limit (half the RAM), past which the kernel swaps
the pages. **This is a residency/speed matter, not a RAM-accounting gap:**

- it cannot cause an OOM the decision should have prevented: swapped pages leave RAM (they move to swap),
  and a refused `hipHostMalloc` falls back to a pageable allocation (`expert_source.cpp:4321-4345`) whose
  bytes `expert_tier_want` already counted against MemAvailable;
- the ARENA (`hipHostRegister`) is out of TTM's accounting entirely;
- the decision counts the tier's bytes against MemAvailable regardless of TTM, so the PLE table still goes
  `direct` when the sum is over - the OOM the rc2/rc4 gates hit cannot recur from this path.

**Precedent.** The GLM engine hit exactly this shape and fixed it for speed: `glm-mortar-slowload` made
AMD's Linux pin the RAM tier through the registered path on one NUMA node too (`eec44daf5`,
`glmfast::tier_registers` in `glm_memory.hpp`), because a single-node AMD box had been pinning the whole
tier through `cudaHostAlloc` → `hipHostMalloc` and swapping past TTM's limit. That fix is **not in this
tree** (`eec44daf5` is not an ancestor of `d4762a34c`; it sits on the unmerged `saguaro/q1-glm-mortar-slowload`
branch) and it is the GLM engine, not QFN. The QFN `FileExpertSource` complement has no equivalent
registered-path treatment -
a candidate for a future **speed** task on a low-RAM AMD box, disclosed in section 7, but not an accounting
gap and so not this plan's.

## 5. What changed

- **No shared code changed.** The audit found nothing missing, so the plan's fix clause did not fire. CUDA
  behaviour is byte-identical trivially (nothing was touched); the same is true of HIP and Metal.
- **One test case added** (the plan names it): `engines/qfn/src/core/ple_auto_test.cpp`, a new block
  "PLAN-ple-auto-hip-lowram: a 32 GB AMD (HIP) box, the stock config" (commit `7fcefd954`). It drives the
  pure rule with the rc2 box's figures on a 32 GB AMD machine (~20 GiB available, the arena's 18.25 GiB
  counted by `expert_tier_want`, Qwen4's 10.73 GiB IQ4_NL table, no K/V yet) and pins: the stock shape
  counts the arena; the decision is `direct` with the arena's size in the line; and the sum (table + arena
  + margin) over the available RAM - `ram` would OOM, `direct` is what the box gets. The block's comment
  records the audit's conclusion (platform-agnostic accounting; TTM is speed, not accounting) so the shape
  is named and guarded in the suite. Additive only - the standing 50 checks are byte-for-byte unchanged.

Files touched: `engines/qfn/src/core/ple_auto_test.cpp` (one commit). This report (force-added past the
shared `info/exclude` that names `REPORT-*.md`, the house way). The PLAN stays uncommitted per the house
rule; `scratch/` is gitignored (the test binary and build log).

## 6. Tests run and their results (CPU only, the plan's module, one at a time)

- **`ple_auto_test`** (header-only, no model, no GPU, no temp file): rebuilt
  `g++ -std=c++20 -Wall -Wextra -Werror -O2 -Iengines/qfn/include` (g++ 14.2.0) - **zero warnings**, rc 0;
  run: **54 checks passed, rc 0** (50 standing + 4 new). The new line printed:
  `ple_auto_test: 32 GB AMD box, stock config (arena counted): the PLE table is 10.73 GiB and only 0.00
  GiB of room are left (20.00 GiB available, less the 18.25 GiB expert tier, 0.00 GiB of committed K/V and
  the 4.00 GiB the plan keeps beside every consumer): direct, with a 65536-row cache ...`
  The file's missing trailing newline is pre-existing and untouched (last bytes `0a 7d`, xxd-verified).
- **Not run:** `generate.cpp` / `expert_source.cpp` full `-fsyntax-only` - neither was changed, and both
  include `<cuda_runtime.h>` whose toolkit lives outside the worktree (the same line the ple-auto-oom /
  ple-auto-oom2 / ple-locked-double-count runs and the CI's CPU-only blocks take); left to the manager.
- No GPU binary, no engine, no `nvidia-smi`/`rocm-smi`; nothing was built GPU-side.

## 7. GPU / hardware tests left to the manager

1. **HIP build + binary on a low-RAM AMD box** (the shape this plan audits): with the stock config, confirm
   the `--ple-io auto` decision line counts the arena ("less the 18.25 GiB expert tier") and picks `direct`,
   and the engine starts without an OOM kill. With the production shape (`--resident-budget-gib 8`), confirm
   the decision and the bl30 host-RAM plan line.
2. **TTM witness (speed, optional):** on a low-RAM AMD box with the tier on auto (`--resident-cpu-experts`,
   no budget), watch the complement's `hipHostMalloc` against TTM's limit (half the RAM): if decode slows to
   a crawl under memory pressure, the QFN complement's GLM-style registered path (`eec44daf5`'s
   `tier_registers`) is the candidate fix - a future speed task, not an accounting one.
3. **APU / UMA observation:** on an integrated AMD GPU the expert cache is sized from the OS available less
   a desktop reserve (`generate.cpp:7774-7800`, `uma_cache.hpp`) because "free VRAM" is system RAM; confirm
   the cache beside the PLE table does not push the box over (the ple decision does not count the cache -
   it is sized from what is left after the decision, so it cannot over-commit, but a card run is the
   witness).
4. **`ple_auto_test` in the tests-on tree** (ctest) and the auto-ram-vs-auto-direct exactness gate - the
   manager's environment.

## 8. Open questions

1. **TTM limit and the QFN complement** (section 4): should `FileExpertSource`'s complement get the GLM
   engine's registered-path treatment on AMD (`eec44daf5`), to keep a large auto tier resident on a low-RAM
   AMD box? It is a speed matter the plan's audit explicitly did not find owed (no accounting gap), so it is
   left as a disclosed candidate, not done here.
2. **The memory note `amd-host-memory-rocm`** is not in the worktree (it lives in the manager's memory
   system); the audit relied on `docs/SETTINGS.md:2142` and `src/mm3/mm3_model.cu:442-447`, which carry the
   same TTM fact. If the note carries more (a specific TTM-limit value, a different AMD allocation path, or
   a QFN-specific caveat), the audit should be re-read against it.
3. **`ple-locked-double-count`** (the locked-table double-count fix, `465709543`, +6 checks) is **not** in
   this branch - `release/1.3.5`'s baseline is the 50 standing checks. This task's block is additive and
   sits beside it without conflict when that merges into 1.3.6; the check count here (54) assumes the 50.
4. **CHANGELOG:** this task changes no code (only a test), so no CHANGELOG line was added. If the manager
   wants the audit recorded under 1.3.6, it is a one-line addition (the plan targets 1.3.6; this tree's
   unreleased section is 1.3.5's, and the int-136 convention moves a branch's lines at the merge).