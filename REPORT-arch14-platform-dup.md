# REPORT - arch14-platform-dup

Task: inventory the duplicated OS/platform layers (maya::platform, the strata platform twin, mm3_os.hpp,
ling_sys.hpp, hy4/ik2's own helpers) - list each function (pinned alloc, mmap, direct I/O, threads/affinity,
VMM) and where the copies diverge, as input for one shared platform layer. INVENTORY ONLY.

Base: `saguaro/dev` (ec20e9978). Branch: `saguaro/q1-arch14-platform-dup`.

## What changed

One new file, committed:

- `docs/design/arch14/arch14-platform-dup.md` (new, 171 lines) - the inventory. Organised as:
  - an engine-to-layer map (which binary uses which platform layer today);
  - six category tables (A pinned/resident host memory, B host address space mmap/reserve/commit/discard,
    C direct/unbuffered I/O, D threads/affinity/NUMA, E GPU virtual memory, F supporting services), each a
    `file:line | what | engines | divergence / 1.4 handling` table;
  - a 12-item "drift list" - the places the copies have actually diverged;
  - a suggested 1.4 handling: one `platform/` library split into memory / arena / direct_file / threads /
    vmm / host / misc, all runtime-detected (no per-engine CMake HIP probes, no build-time platform switches).

No source files were touched. No builds. No GPU runs.

## Files

- Added: `docs/design/arch14/arch14-platform-dup.md`
- Nothing else. `git status` is clean apart from this report.

## Tests run and results

None. The plan is inventory-only ("No code changes, no builds, no GPU runs"), so there is no code to test and
no test module is named by the plan. I ran only read-only searches (grep/find/diff/wc) and `git` to assemble
the inventory. The large majority of file:line citations were checked against the tree before committing, but
the self-verification was partial, not exhaustive: a follow-up review found a handful of inaccurate counts and
line numbers, all since fixed (see FIX-REPORT.md).

## GPU tests left to the manager

None. No GPU code was built or changed, so there is nothing GPU-side to run. (For the record: the inventory
notes that five engines gate HIP virtual memory behind configure-time CMake probes - GLM/DS4/hy4/ik2/ling,
`CMakeLists.txt:873-902, 1048-1077, 1238-1267, 1498-1528, 1672-1701` - while QFN detects it at runtime
(`engines/qfn/src/core/vmm.cpp:246,323,341`). Reconciling those is a 1.4 code change, not part of this task.)

## Open questions

1. **Which copy wins for the shared layer.** The strata twin (`engines/qfn/.../strata/platform`) is a strict
   superset of maya's `include/maya/platform` (it adds `lock_resident_ranges`, the DXGI shared-budget reading,
   `total_physical_memory`, read-ahead, `proc_io_sample`, the file-cache policy rules, better mlock notes,
   DirectFile worker pinning, a macOS branch). I assumed strata's behaviour is the target; confirm nothing in
   maya's smaller copy is deliberately load-bearing for the main-tree engines.
2. **maya's `DirectFile` is dead in the main tree.** Only `tests/platform/direct_file_async.cpp` builds it; the
   PLE reader that motivated it is QFN-only. Should 1.4 delete the maya copy outright, or keep it as the seed
   for the merged `platform::direct_file`? (I listed it as "dead weight as-is".)
3. **VMM wrapper count.** I counted seven wrappers of the same driver API (glm_multi.cu, mm3_vmm, ling_vmm,
   ik2_vmm, ds4_elastic, ds4_peer_vmm, strata vmm). `ds4_peer_vmm` does a different job (per-allocation peer
   access, the BAR1 fix) - I suggested keeping it separate but sharing the entry lookup. Confirm that split.
4. **The two CPU pools.** `src/kernels/cpu/pool.cpp` (576 lines) and `engines/qfn/src/kernels/cpu/pool.cpp`
   (1502) have drifted into different engines with different threading APIs. Merging them is a large change;
   the doc flags it but does not scope it. Decide whether 1.4 merges the pools or just the platform layer
   beneath them.
5. **Granule-arena vs address_range.** `include/maya/core/granule_arena.hpp` and
   `engines/qfn/include/strata/platform/address_range.hpp` expose the same four primitives under different
   names. I suggested one `platform::arena`; confirm the granule wrapper (register/give-back per granule)
   stays engine-side as pure arithmetic (the vmm_grow.hpp shape) rather than folding into the shared layer.

## Notes for the next step (1.4 rework)

- The drift list (doc section "Where the copies have actually diverged") is the work queue: items 4 (VMM) and
  6 (pin-alloc, 306 comment-stripped cudaHost* occurrences across five engines) are the largest.
- "Nothing machine-specific at build time" concretely means: delete the five `SAGUARO_*_HIP_VMM` CMake probes
  and the `gfx12_platform_defaults.hpp` build-time switch, and move both to runtime detection (QFN already
  proves the runtime path works).

The report is force-added past the shared info/exclude that names REPORT-*.md - the house way, per the
branch's history. The PLAN file is left uncommitted; scratch/ was not needed for the original task (the
follow-up review fixes used it); no attribution lines.