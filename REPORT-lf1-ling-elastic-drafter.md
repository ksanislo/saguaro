# REPORT - LF1: the Ling elastic K/V drafter span (1.2.6 blocker)

Branch `saguaro/q1-lf1-ling-elastic-drafter` on the M126 tip (59262d554). No GPU was touched: nvcc compiled,
no engine, no test binary of the CUDA build ran, no nvidia-smi. Nothing outside the worktree was read or
written; scratch lives in `scratch/`.

## 1. The bug, from ref/ling-t4-smoke-engine.log

```
ling elastic: CUDA3 state/KV reserved as address space (0.30 GiB at 131072 ctx), 0.01 GiB backed now ...
ling elastic: CUDA3 could not map a context-cache granule at +301989888
saguaro ling: saguaro ling: could not back the drafter's context-cache start span
```

The elastic K/V makes ONE address-space reservation per GPU at the load (`Model::kv_reserve_gpu`,
src/ling/ling_model.cu) sized for the trunk's MLA layers only - one granule-rounded (lat + k_pe) pair per
layer - and backs it granule by granule as conversations grow. The MTP block, loaded afterwards, registered
the drafter's own lat/k_pe pair in `glast.kv_reg` at `align_up(glast.kv_va, gran)` - i.e. at the trunk span's
end - and grew `kv_va` past the reserved bytes. `cuMemMap` maps nothing outside a reservation, so the first
drafter granule could never be backed. The numbers agree: +301989888 = exactly 288 MiB = 2 MLA layers x
131072 ctx x (1024 B fp16 lat + 128 B fp16 k_pe) = the smoke's GPU3 trunk span (the printed "0.30 GiB" is
`kv_gib`, which also counts the KDA layers' bytes; the reserved VA is the smaller 288 MiB). A card hosting no
MLA trunk layer reserves a smaller span and fails at its own trunk end; the drafter always loses.

## 2. What changed

**src/ling/ling_elastic.hpp (new)** - the pair arithmetic as the one truth both sides run:
`ling::elastic::mla_pair(va, ctx, lat_row, kpe_row, gran, out[2], &va_end)` places a granule-aligned
(lat, k_pe) pair after a span and reports the extended end. Pure arithmetic, no CUDA - CPU-testable, HIP-safe.

**src/ling/ling_model.cu / ling_model.hpp**

- `kv_reserve_gpu(gp, lat_row_b, kpe_row_b, bool with_drafter)`: the trunk layout now runs through
  `elastic::mla_pair` (same offsets/caps as before), and when `with_drafter` the span is extended through the
  drafter's pair BEFORE `vmm::reserve` - address space only, costing nothing until rows are backed.
- The elastic load site passes `with_drafter = mtp_here && gi == mtp_gi`, where `mtp_here` is the exact
  predicate the MTP block uses further down (`o_.load_mtp && c.n_nextn >= 1 && !mtp_want.empty()`, all 21
  tensors verified present before this point) and `mtp_gi` the exact card choice it makes (`o_.tp && ngpu > 1`
  ? gpu 0 : last GPU).
- The MTP block lays its two regions with the same `elastic::mla_pair`, so its offsets equal the ones the
  reservation was sized for; its start backing (`kv_back_gpu(glast, had<128?128:had)`) now lands inside the
  reservation. Elastic behaviour is unchanged: regions back from 0 and grow with the conversation, the pool
  gives way as before; only the reserved byte count of one card per model grew.
- Side benefit: `gp.kv_va` (what the destructor hands to `vmm::addr_free`) now always equals the reserved
  size; before this it grew past it whenever a drafter loaded.

**tests/ling_unit_test.cpp** - `test_elastic_kv_reservation_covers_drafter` (runs in the existing tests.yml
ling step; no CI line changed): re-lays the smoke's GPU3 through `mla_pair` (2 MiB granules, 131072 ctx, fp16
rows, two MLA layers), pins the trunk span at the failure's 288 MiB, and pins the LF1 invariant itself -
`off + gran <= reservation` fails for the drafter's first granule against a trunk-sized reservation and
passes for the pair's last granule against the drafter-sized one (432 MiB). Plus the grid properties the
backing loops rely on: granule bounds, gap-free pairs (also from a non-aligned trunk end), a one-token ctx
still reserving one granule per region, and `rows*row` rounded never past the cap.

**CHANGELOG.md** - one item in the 1.2.6 unreleased section (never 1.2.5, per the M126 review's nit); it also
gives the Ling elastic K/V its first CHANGELOG sentence, the feature being what this blocker stopped.

## 3. Files and commits

| file | commit |
| --- | --- |
| src/ling/ling_elastic.hpp (new), src/ling/ling_model.cu, src/ling/ling_model.hpp | d8ffbad26 |
| tests/ling_unit_test.cpp | 45525df01 |
| CHANGELOG.md | 28021774c + 0ec7f15f0 (indent fixup) |

## 4. Runs (all CPU, one module at a time; no GPU)

- **ling_unit_test**, the verbatim tests.yml line
  (`c++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -pthread -Isrc/ling -Isrc/ds4 tests/ling_unit_test.cpp`):
  **ALL ling_unit_test PASSED** - every existing suite plus the new
  `test_elastic_kv_reservation_covers_drafter` (ran it twice: at the test commit and at the tree tip).
- **Build saguaro-ling (CUDA sm_75)**: `cmake -G Ninja -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DMAYA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -S . -B scratch/build-lf1` -
  configure rc=0 (ggml fetched at the pinned 3cf03257f, nvcc 13.1);
  `ninja -C scratch/build-lf1 saguaro-ling` - **104/104, rc=0, linked 27,024,392 bytes, never run**. No
  compiler warning in ling_model.cu or the new header (the tree's pre-existing warnings are in
  exl3/glm_fast/weights/...).
- **tools/hip_syntax_check.py: NOT run - not available on this PC** (no ROCm install, no hipcc/rocm-clang;
  "if available"). The new header is CUDA/HIP-neutral arithmetic, but the HIP compile of the touched
  ling_model.cu stays a card-box check (see §5).

## 5. For the manager (GPU tests, none run here)

1. **The rerun this plan asks for**: 4x Tesla T4, Ling-3.2-air Maya-S IQ2_XXS, `--max-context 131072`,
   `--kv fp16`, `--gpus 0,1,2,3`, `--drafting auto` - expect every card's `state/KV reserved as address
   space` line and a clean load past `could not back the drafter's context-cache start span`; GPU3's line may
   now be worth a second look (see OQ1).
2. Elastic + drafter growth on the drafter's card: a conversation past the start span (and past 262144 where
   the elastic list is owed anyway) must back the drafter's rows too - watch `ling elastic: CUDA3 layer ...
   gives ... expert slots` under pressure, and answer correctness with drafting on (wrong drafter rows would
   show as draft-accept breakage).
3. Elastic + drafter with `--tp` (the drafter pair then joins GPU0's reservation).
4. `SAGUARO_LING_ELASTIC_KV=0` start with `--drafting auto` (the static-cache path was not touched - a cheap
   regression look).
5. The elastic restore/snapshot path with the drafter loaded (kv_conv_advance/roll-back over the drafter's
   regions).
6. The HIP compile of src/ling (tools/hip_syntax_check.py with --rocm, gfx1100/gfx1201) - owed since L1, and
   it now also covers ling_elastic.hpp.

## 6. Open questions

1. The startup line prints `kv_gib` (trunk bytes incl. KDA layers) as the "reserved as address space" size;
   on the drafter's card that now understates the reservation by the drafter's pair (~144 MiB at 131072
   fp16). No test pins the wording - worth switching the print to `gp.kv_va`? Left alone here to keep the
   diff to the bug.
2. The drafter's START backing (up to 4096 tokens ~ a few MiB, more with a big start span) now physically
   lands on the drafter's card during load, inside the MTP section's 0.75 GiB headroom - the smoke will show
   whether it ever competes with the expert-pool start or CUDA-graph capture; the pool give-way should cover
   it, as it does the grow path.
3. The elastic K/V still has no feature announcement in its own right (the CHANGELOG item here announces it
   only through the fix). If L1-L4 stay blocked, 1.2.6's notes may want a fuller entry when they merge.
4. d8ffbad26's message quotes the second error line with a typo ("could not not back") - cosmetic, history
   left as committed.
