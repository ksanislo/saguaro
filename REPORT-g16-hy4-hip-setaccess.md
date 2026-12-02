# G16 (1.2.6) - Hy4 on AMD: the elastic K/V grow's hipMemSetAccess refusal - report

Branch `saguaro/q1-g16-hy4-hip-setaccess`, base dev 742cc689a (g15 merged). Commits:
`2b962a796` (the fix + the pure grant helper), `082b67667` (the CPU test), `08e6e03f1` (docs), this report.
No GPU ran here: builds only (sm_75 CUDA compile), and the CPU-only `hy4_elastic_test`. No ROCm on this host
(`tools/hip_syntax_check.py` un-runnable, as g15 recorded); the changed HIP block was instead compiled verbatim
against stub declarations (section 3).

## 1. Why the second grow's hipMemSetAccess refused (step 1)

The card line: `hipMemSetAccess refused: hip 1 (invalid argument), 4096 KiB at 4.000 MiB` - the second grow of
layer 0's rows: `hipMemCreate(4 MiB)` and `hipMemMap(base+4 MiB, 4 MiB, propOffset 0)` succeeded; the grant over
`(base+4 MiB, 4 MiB)` did not. The plan's check ("what kv_vmm_back passes as (ptr, size) on the SECOND grow"):
the pair is arithmetically right for the grow's own mapping - `vram_backed`/`vram_map_bytes` replay the card's
own sequence exactly (test section 3: the run is 2 MiB@0, 2 MiB@2 MiB, 4 MiB@4 MiB at position 8191) - so
`off`, `bytes` and the reservation arithmetic are NOT the fault. What the comparison with the two card-tested
AMD users shows is that this call shape is the one form no proven user and no accepted call on the card family
has ever used:

- **The range form.** hy4 granted exactly the freshly mapped span: a range that *starts mid-reservation, flush
  against an allocation made from a different handle, at a granule boundary of a second allocation*. The plan
  cites ROCm's rule (the range must cover whole mapped allocations and start at a mapping's start; mid-mapping
  and multi-handle starts are refused on some ROCm versions) - hy4's range obeys it read narrowly, but it is
  the abutting-second-allocation start that is without precedent, while:
  - **QFN** (`engines/qfn/src/core/vmm.cpp:397-415` driven by `include/strata/core/vmm.hpp:95-118`) grants
    ONE `hipMemSetAccess` over a *run* of freshly mapped chunks, each its own `hipMemCreate` allocation - a
    range covering several whole allocations - and this ran on gfx1201 (the `vmm.cpp:319` 4 KiB-minimum card
    note is from that card; `--kv-grow` grew to full contexts there).
  - **hy4's own first grow of every reservation** - ~85 reservations per load, every sweep since G12 - grants
    `[0, bytes)` *starting at the reservation's own base* and this ROCm has never refused that call. The
    ik2 batch-6 card row (`src/ik2/ik2_vmm.hpp:386-392`) says the same thing from the other side: on this
    ROCm the offset-0 step is the step that lands.
- **The descriptor** (`hipMemLocationTypeDevice`, the reservation's device id, `ProtReadWrite`) and **the
  alignment** (reservation at alignment 0, like QFN and ik2-after-retry) match both siblings - nothing to fix
  there.
- **The handle lifetime is the other deviation.** hy4's HIP branch did `hipMemRelease` between the map and the
  grant, so the grant resolved a range whose allocation the app had already let go. QFN keeps every handle
  until the unmap; hy4's OWN CUDA branch pushes the handle into `r.handles` and releases at the give-back
  (`kv_vmm_back`/`kv_vmm_free` at 4336/4465) - the HIP branch releasing at the map was the divergence from
  both. (ik2 releases right after the map too, but its card check grew 64 MiB units; the size class that grew
  at every offset on this card with a held handle is QFN's 2 MiB one.)

The driver's exact internal predicate is not knowable from this fence; the fleet's answer to that (batch 6,
again) is to move to the form the card has never refused. Both accepted forms - base-started, and multi-
allocation-whole - are what the fix's range is.

## 2. The fix (HIP blocks only; NVIDIA byte-for-byte)

`src/hy4/hy4_model.cu`, HIP `kv_vmm_back` (inside `#elif defined(SAGUARO_HY4_HIP_VMM)`):

- The grant is now the reservation's **whole backed prefix** `[base, off + bytes)`, one `hipMemSetAccess` from
  the reservation's base - covers every mapping of the reservation whole, starts at the first mapping's start,
  re-grants the older mappings (documented as allowed on CUDA and HIP). For the first grow (`off == 0`) it is
  byte-identical to the call G12 shipped, so the ~85 grants per load that already work are unchanged.
- The pre-G16 grow-span grant stays as a **retry** (prefix-first, span-second; if a driver of the other half
  of the plan's rule refuses the multi-allocation range, it grows exactly as before). Which form the driver
  took is remembered per process (`g_form`, relaxed atomics - a grow is O(log) a conversation) and said once
  on stderr (`hipMemSetAccess took the ... grant`). A grant refused in both forms names both ranges, both
  codes and both strings in the grow's line, then unmaps the span and releases the handle as before.
- `hipMemRelease` moved **after** the accepted grant - QFN's lifetime at the moment that matters, and parity
  with hy4's own CUDA branch (the mapping still holds the memory afterwards, so the give-back stays the
  per-span `hipMemUnmap` of `kv_vmm_free`, untouched; no new bookkeeping).
- The blocking grow-memset, the doubling rule, the granule floor (g15) and the message's free-memory figure
  are unchanged.
- `src/hy4/hy4_elastic.hpp`: pure additive `el::vram_grant_bytes(off, bytes) = off + bytes` (the prefix
  arithmetic the CPU test pins). The CUDA branch's functions and messages: untouched (the three diff hunks of
  hy4_model.cu all sit past the `#elif defined(SAGUARO_HY4_HIP_VMM)` at 4477).

## 3. Checks run here (no GPU, no ROCm)

- `hy4_elastic_test`: **ok** - standalone (`g++ -std=c++17 -Wall -Wextra`, the one sign-compare warning is the
  base's own line 116) and from the build (`scratch/build-g16/hy4_elastic_test`). Run once, alone - the only
  test module this plan names. New assertions: the grant range's algebra; the card run's replay (three grows,
  2/4/8 MiB, the refused 4 MiB-at-4 MiB pinned with its position); every grant == the region line == the
  cumulative mapped bytes (so both ends of every grant are mapping boundaries by construction), granule
  whole, never past the cap; the same invariants on the F16 walk at granules 2 and 8 MiB.
- `saguaro-hy4` (target `maya-hy4`) **built clean for CUDA sm_75**: `cmake -DMAYA_ENABLE_CUDA=ON
  -DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`
  (CUDA 13.1) into `scratch/build-g16/`, rc 0, linked; only the standing warnings - hy4_model.cu:8764
  return-type and :8836 unused `ffe` are g15's pair shifted by this diff's +53 lines, the mm3_os.hpp /
  hy4_vision.cu / hy4_kernels.cu ones sit in files this diff does not touch. Nothing was executed on a GPU;
  `saguaro-hy4` was built, never run.
- **HIP syntax of the changed block: no ROCm here** (`hip_syntax_check.py` needs a ROCm install;
  `SAGUARO_HIP_SYNTAX_ROCM` unset). Substitute: `scratch/g16_hipstub_check.cpp` compiles `KvVmm` + `hip_why` +
  `kv_vmm_back` EXTRACTED VERBATIM from the file against a stub of the ROCm VMM declarations - `g++ -Wall
  -Wextra -fsyntax-only` clean (the ik2 merge reviews' stub approach). A real gfx1201 `-fsyntax-only` pass of
  `src/hy4/hy4_model.cu` still belongs to the next ROCm box (listed below).
- NVIDIA byte-for-byte: `git diff` shows the only shared-file hunks are at 4479+ / inside the HIP branch plus
  the additive pure header helper; `serve/qfn_engine.py` untouched (no extraction owed).

## 4. For the manager - the card check (nothing here ran a GPU binary)

On the RX 9070 XT (16 GB, gfx1201, ROCm 7.1) with the rebuilt saguaro-hy4 (HIP build; rebuild the HIP tree
first - and the optional `python tools/hip_syntax_check.py --rocm <rocm> --arch gfx1201 src/hy4/hy4_model.cu`
on that box):

1. `HY4_KV_VRAM_ELASTIC=1`, the card's `saguaro-hy4-hip.json` (Maya-S IQ2_S), `--bench`: the 2K read followed
   by the 8K read must complete with no "cannot back" line - the refusal's old address is the rows' second
   grow at position 8191 (its grant is now `[base, 8 MiB)` from the reservation's base). If a stderr line
   `hipMemSetAccess took the grow's span grant ...` appears, the prefix form was refused there and the card's
   driver wants the old shape after all - send the line, it is the answer to this branch's whole hypothesis.
2. `tools/mem_vs_ctx.py <saguaro-hy4-hip.json> --contexts 32768,131072`: the start's memory must not move
   with the ceiling (g15's rule; unchanged by this fix).
3. A deeper read to cross the later row grows (a ~40K-token prompt), since the sweep's reads reached 8191.
4. If a grow is refused now, the line names both grant forms with both driver codes and the card's free
   figure. **If it says the free figure is at a few hundred MB** (the 12-02 refusal printed `0.79 GB free of
   17.10 GB` - real pressure, and ik2's card history shows `hipMemSetAccess` as the call where AMD starts
   bite first): that is the ROOM story, not the shape story - the next step then is giving the expert tier a
   way to give way for a grow (ik2's `kv_take`), not more range arithmetic. The shape fix stands either way:
   the refused form has no precedent among the proven users.
5. When 1-3 pass: flip the default back to on for AMD - one line in `kv_elastic_wanted()`
   (src/hy4/hy4_model.cu:2073: the `MAYA_USE_HIP` branch returns on unless `HY4_KV_VRAM_ELASTIC=0`, like the
   CUDA branch) and docs/HY4-FLASH.md's "stay off by default ... until the card check ... passes" sentence.

## Open questions

- The driver's exact predicate for the refusal is inferred (abutting second-allocation start / released-
  handle-at-grant), not proven from source - this fence has no ROCm and the card is one log line. The fix is
  the form the card has always accepted (base-started, multi-whole-allocation, live handle), with the old
  form kept as the retry, so the card check answers the hypothesis either way, loudly and in one line.
- The card's `0.79 GB free` at the refusal is consistent with the shape story only accidentally; if the
  re-check still refuses, read the free figure FIRST (item 4).
- The refused grow's exact geometry (rb=672 vs 576-byte rows, the bench's chunk lines) was reconstructed from
  the message's `4096 KiB at 4.000 MiB` and `position 8191` - the test pins the reconstruction; a different
  rb only scales the numbers, the abutting-start shape is geometry-independent.
- `g_form` is per-process, not per-device: two AMD cards in one run whose drivers disagree would pay one
  refused extra grant per grow (bounded, the retry is complete). Left simple on purpose.
