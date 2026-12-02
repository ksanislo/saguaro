# G15 (1.2.6) - Hy4 on AMD: the elastic K/V rows must grow during a long prompt - report

Branch `saguaro/q1-g15-hy4-hip-elastic-grow`, base dev 9bb29554a. Commits:
`2cc3c758d` (step 2: the fix + driver codes), `5e054d7e7` (step 3: the CPU test), `9d9f080ec` (step 4: docs).
No GPU ran here: builds only (sm_75 CUDA compile), and the CPU-only `hy4_elastic_test`.

## 1. Why `kv_grow_vmm -> kv_vmm_back` failed on HIP at position 6144

**The refused grow was under 1 MiB, and it was under 1 MiB because the reservation's granule on that card was
4 KiB, not 2 MiB.**

- The message's `0 MiB` is `len >> 20 == 0`, and `len = el::vram_map_bytes(backed, to)` is always a whole number
  of the reservation's `gran` (both operands are granule multiples, `vram_backed` rounds everything: see the test's
  replay). So `gran < 1 MiB` on the RX 9070 XT - the record's granule was the driver's *reported minimum*, not the
  recommended 2 MiB.
- `vmm_granule()`'s HIP branch (G12, nit 16292d0e6) takes the MINIMUM as support test and fallback and lets the
  RECOMMENDED join only when it is a power of two and not below the minimum. On gfx1201 / ROCm 7.1 that guard is
  evidently not satisfied by the recommended query, and the fallback `min` is **4 KiB** - exactly what QFN's card
  note says: `engines/qfn/src/core/vmm.cpp:319-321`, "gfx1201 reports a 4 KiB minimum granularity; the elastic
  range works in 2 MiB chunks like CUDA's (any multiple of the minimum)". QFN never allocates below 2 MiB;
  `ik2::vmm` rounds its commit units to the recommended granule and its card row (ik2_vmm.hpp:368-371) warns that
  "commits rounded to the minimum split on a driver that prefers the coarser backing". hy4 was the only engine
  that grew at the bare reported minimum.
- At a 4 KiB step the small-scale reservations produce tiny grows. The sweep's shape replays exactly (added to
  `tests/hy4_elastic_test.cpp`): Maya-S's indexer pool - one `ix_dim x pool_b` = 256-byte row per completed group
  of `ix_kpool` positions - grows from 8 KiB at the 2K read to a 24 KiB grow at position 6144
  (`vram_backed(24576, 24832, cap, 4096) = 49152`, so `49152 - 24576` = 24576 bytes, `>> 20 == 0`): the literal
  "cannot back 0 MiB more of layer 0's cache at position 6144". (The exact `ix_kpool` / `pool_b` of the pack do
  not matter - any sub-2 MiB grow is the same shape; the card's answer to it is what was wrong.)
- **Not "the VRAM is full", and not the expert cache.** The HIP plan charges the same one elastic step as CUDA
  (`vram_lazy()` true -> `kv_charge_cells()` -> `ix_rows_bytes()` charges `32768 x row_bytes` per layer, not
  `131072 x`), so the expert residency left several GiB of physical VRAM that a 131072 ceiling can reach, while
  the 8K prompt needed ~9 MiB per layer at position 8192 - an eighth of what the start already charged. And the
  same run's MiB-scale row grow at position 4096 (a 2.25 MiB create mapped at a nonzero offset) passed - a
  refusal of the reservation shape would have said "2 MiB ... at position 4096" instead. So neither OOM nor the
  alignment-0 reservation issue (hy4 already reserves at alignment 0, ik2's batch-6 rule).
- What only the tiny grows hit is the **allocation step**: RDNA 4's driver backs VMM memory at pages coarser than
  the 4 KiB minimum it reports, and every AMD pattern that ever ran this API in the fleet asks in >= 2 MiB steps.

## 2. The fix (not a margin) + the driver's answer on a failed grow

- `src/hy4/hy4_elastic.hpp`: new pure helper `hip_alloc_step(min_gran)` - 2 MiB at least, rounded up to a whole
  number of the reported minimum (QFN's chunk rule).
- `src/hy4/hy4_model.cu`, HIP `vmm_granule()`: the answer is now `max(usable recommended, hip_alloc_step(min))`.
  Cards reporting a usable recommended >= 2 MiB answer exactly as before; a card reporting a minimum >= 2 MiB
  keeps it; the gfx1201 case (recommended rejected by the nit-5 guard) now answers 2 MiB instead of 4 KiB.
  With a step >= 1 MiB a grow that maps anything maps at least one whole granule - the "0 MiB" message cannot
  recur by construction.
- HIP `kv_vmm_back()` takes a `why` and names the refusing call with `hipGetErrorString` (code + words + bytes +
  offset): `hipMemCreate`, `hipMemMap`, `hipMemSetAccess`, and the grow's `cudaMemset` (ik2's card-row rule "the
  driver codes ride every err" - a VMM refusal leaves the runtime's last error clean, which is why the sweep log
  named nothing). HIP `kv_grow_vmm()` rides the answer plus `cudaMemGetInfo`'s free/total of that GPU in the
  request error (and one stderr line), so the next card run says whether it was the shape or the memory.
- **NVIDIA byte-for-byte**: all changes sit in the `MAYA_USE_HIP` / `SAGUARO_HY4_HIP_VMM` blocks and a new
  additive inline; the CUDA branch's `vmm_granule`, `kv_vmm_back`, `kv_grow_vmm` and their message are untouched
  (checked in `git diff`: the only shared-file edits outside HIP blocks are comments).
- The default stays off on AMD for now (`kv_elastic_wanted()`, hy4_model.cu:2073): the flip to on is step 4's
  card-gated one-liner, below.

## 3. CPU test (tests/hy4_elastic_test.cpp, extended; no GPU)

- `hip_alloc_step`: 0/4 KiB/64 KiB/1 MiB -> 2 MiB; 1.5 MiB -> 3 MiB (first whole number of it at or past 2 MiB);
  2 MiB and 8 MiB kept; and for every minimum 1..256 KiB the step is a whole number of it and >= 2 MiB.
- The sweep's pool replay on the old 4 KiB step: the first grow 12 KiB, the doubled grow 24 KiB, the position-6144
  grow exactly 24576 bytes with `>> 20 == 0` - pins the symptom's arithmetic.
- The same conversation on the fixed step: the whole 512 KiB pool is one 2 MiB first grow and every later chunk
  line is covered (`pool_grows == 1`).
- The message's honesty, generally: Maya-S F16 rows over a 131072 context, 256-position steps, granules 2 and
  8 MiB - every grow maps whole granules of >= 1 MiB, never past the cap, ceiling reached whole.
- The plan's room question: the one charged step (32768 rows) covers what a position-8192 conversation backs.

## 4. Checks run here

- `hy4_elastic_test`: **ok** (scratch/build-g15, CPU-only target, run directly). The only test module this plan
  names; run once, alone.
- `saguaro-hy4` (target `maya-hy4`) **built clean for CUDA sm_75**:
  `cmake -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc` (CUDA 13.1; nvcc is not on this PATH, hence the explicit
  compiler) into `scratch/build-g15/`, linked, only the standing warnings (hy4_model.cu:8711 return-type, 8783
  unused `ffe` - both pre-existing, far from the edits). Nothing was executed on a GPU.
- `tools/hip_syntax_check.py`: **not run - this host has no ROCm** (no hipcc on PATH, `SAGUARO_HIP_SYNTAX_ROCM`
  unset), as the plan expected. The new HIP-only calls use names the fleet already proves:
  `hipGetErrorString` as in `src/ik2/ik2_vmm.hpp:384` / `engines/qfn/src/core/vmm.cpp:271`, `cudaMemGetInfo` as
  already used in this same file at 1341/2498 (both backends). A gfx1201 `-fsyntax-only` pass of
  `src/hy4/hy4_model.cu` belongs to the next ROCm box; listed below.

## 5. For the manager - the card check (nothing here ran a GPU binary)

On the RX 9070 XT (16 GB, gfx1201, ROCm 7.1) with the rebuilt saguaro-hy4:

1. `HY4_KV_VRAM_ELASTIC=1`, the card's `saguaro-hy4-hip.json` (Maya-S IQ2_S), `--bench`: the 2K read followed by
   the 8K read must complete - no "cannot back" line; the load's INFO/NOTE lines as in batch 16. (The refusal's
   old address: the pool grows at positions 4096/6144 during the 8K prompt; with the fix each pool reservation
   backs its whole <= 2 MiB cap at first touch.)
2. `tools/mem_vs_ctx.py <saguaro-hy4-hip.json> --contexts 32768,131072`: the start's memory must not move with
   the ceiling (G12's original 0.4 GB delta rule; the 2 MiB granule costs at most one granule of physical VRAM
   per touched reservation, not a context).
3. A deeper read to cross the first 2 MiB *row* grows: e.g. a ~40K-token read (past the 32768-row charge the
   conversation pays from the free VRAM), since the sweep's reads only reached 8K.
4. If any grow is refused now, the line names the call, the HIP code and string, the bytes/offset and the card's
   free figure - send the line; it distinguishes driver-shape from real exhaustion.
5. **When 1 and 2 pass: flip the default back to on for AMD** - one line in `kv_elastic_wanted()`
   (src/hy4/hy4_model.cu:2073): make the `MAYA_USE_HIP` branch return on unless `HY4_KV_VRAM_ELASTIC=0`, like the
   CUDA branch, and update docs/HY4-FLASH.md's "stay off by default ... until the card check ... passes" sentence.
6. Optional on the same box: `python tools/hip_syntax_check.py --rocm <rocm> --arch gfx1201 src/hy4/hy4_model.cu`
   (no ROCm on the dev host here).

## Open questions

- Which HIP call exactly refused (create/map/set-access) and with which code is not knowable without the card -
  the new logging answers it on the check's first refused grow; the 2 MiB step is the shape all proven AMD users
  share, so the fix stands whichever it was.
- `vmm_granule` still takes RECOMMENDED only through the nit-5 power-of-two guard; if gfx1201's recommended turns
  out usable-but-odd (say 6 MiB), the new floor still gives a >= 2 MiB, minimum-multiple step, but the card row
  should note the two reported figures (a load-time print was not added - kept minimal per the plan).
- The 12-01 sweep's exact `ix_kpool` / `pool_b` / `--kv` of `saguaro-hy4-hip.json` (pack-side, not in this
  worktree) only scale the test's example numbers; the symptom's shape ("a grow under 1 MiB refused after MiB-scale
  grows passed") is geometry-independent.
