# REPORT-bl21-ds4-elastic-exl3 - DeepSeek elastic K/V with EXL3 packs (step 2 of 3)

PLAN-bl21-ds4-elastic-exl3, role coder.  Branch `saguaro/q1-bl21-ds4-elastic-exl3`, base `22172e69d`.  Three code
commits (step 2 `fa72c36ca`, step 3 `cdc12c32a`, step 4 `f905489d0`) plus this report.  No GPU was run: the CUDA
target was built and linked for sm_75 and the CPU-only tests were run one at a time on mangonel; the GPU items are
listed below for the manager's batch.

## What this does

A DeepSeek EXL3 pack (the trellis-layout quants, `x3::ExpertLayout::fmt != gg::kFmtMXFP4`) never got the elastic
K/V pool: `el_layers_ok()` wanted `lay.fmt == gg::kFmtMXFP4`, `el_take_refusal()` refused any `x3_lend` lender and
any non-MXFP4 layer, and the granule-source gate skipped `x3_lend` chunks, so the whole context was carved at the
load.  The take now reaches an EXL3 pack through the mechanism `DS4_EXL3_LEND` already runs for the prompt path: an
EXL3 lender's tail is the expert cache's recent slots, whose experts are copies of CPU-lane experts that compute from
their RAM copy `hh` while the VRAM slot is lent.  The elastic take gives those same slots' granules to the pool the
same way, and the experts under them stay on the CPU lane from `hh` until the room comes back.

## Step 1 - the analysis the plan asked for

**What a taken EXL3 slot's RAM copy is, and where it comes from.**  An EXL3 expert's bytes are the trellis layout:
per matrix (`gate`/`up`/`down`, `r` = 0..2) a `trellis[r]`, `suh[r]`, `svh[r]` offset inside the expert's blob
(`x3::ExpertLayout`, carried as `l.hl`).  The CPU lane reads them from `l.hh[e][X]` - the per-NUMA-node host copy -
in `cpu_experts`' `part` lambda (`ds4_model.cu`): `b = l.hh[e][X]`, `p.trellis = b + l.hl.trellis[r]`, and so on.
Where `hh` comes from depends on the load mode:

- copy mode (the `x3_lend` target, `DS4_EXL3_LEND=1`, which requires `!file_experts`): `hh[e][X]` is a host part
  filled at load from the expert's VRAM blob through the tile-aware `blob_to_part` / `parts_to_blob` conversion
  (`repack_part`), one part per node `X`.  So a taken slot's RAM copy is that pinned/host `hh` part - and it is
  already there: a recent-slot expert is a CPU-lane expert at load, so the take copies nothing.
- `file_experts` mode (`--mmap-experts`): `hh[e][0] = file_part(l, e)`, the mapped file region for the expert (NH=1),
  so the "RAM copy" is the file mapping in place.

  So `el_take`'s EXL3 branch does not copy: it unmaps the VRAM slot (`l.slot[e] = -1`), marks it (`el_mark`), drops
  its table entry (`tab_entry` -> 0, which routes the expert to the CPU lane), clears the recent-slot bookkeeping
  (`rc_exp` / `rc_fill` / `rc_land` for that slot), and records it with `ram = -1` (no copy tier).  The CPU lane then
  computes the expert from `hh[e][0]` - exactly `DS4_EXL3_LEND`'s copy-back, reused.  This is the contrast with
  MXFP4, where `el_to_ram` copies the VRAM blob into a copy-tier RAM slot (`blob_to_ram`) and `host[e] = mx_mat`
  (the file mapping); EXL3 has no copy tier (`l.ram` empty) and no `mx_mat` (GGUF-only, `mx_file[] == -1`), so it
  reads `hh` directly.

**Whether the CPU lane can run EXL3 rows for it.**  Yes on any x86, including mangonel's AVX1.  The CPU lane's EXL3
kernels (`include/maya/kernels/cpu/exl3_cpu.hpp`, `src/kernels/cpu/exl3_cpu.cpp`) are x86-only: `exl3_cpu_available()`
returns `true` on x86 and `false` on the portable build (non-x86, `src/kernels/cpu/portable.cpp`).  The tiers
(`exl3_cpu_tier()` / `detect_tier()`) are 3 AVX-512 VNNI, 2 AVX-512 F/BW, 1 AVX2+FMA+F16C, 0 scalar; a CPU with none
of the vector levels runs `band_scalar`, which is the reference and bit-for-bit what the vector tiers give
(`exl3_cpu.cpp`'s tier comment).  So mangonel (AVX1, tier 0) computes EXL3 rows through the scalar loop - slower, but
correct and identical - which is what `ds4_cpu_flow_test` confirmed here (below).  The plan's "AVX2/AVX-512 only" is
not quite the boundary: the real boundary is x86 vs not.  `ds4`'s EXL3 path refuses ARM at setup anyway
(`saguaro.py`, "need the x86 expert kernels (AVX2/AVX-512), which this ARM CPU does not have"), so an EXL3 pack never
reaches the engine on ARM through the setup; and if one did, `exl3_cpu_available()` is `false`, the new gates refuse
the take, and the whole context is carved at the load with one NOTE line saying why.

## What changed

- `src/ds4/ds4_take_fmt.hpp` (new): the pure decision, `el_take_fmt_ok(fmt, cpu_exl3)` - a GGUF's MXFP4 always takes
  (its CPU reader is the file or the RAM tier wherever the engine runs); a native EXL3 layer takes only where the CPU
  lane's x86 kernels exist.  `kElFmtMXFP4` mirrors `gg::kFmtMXFP4` so the header pulls in no CUDA; `ds4_model.cu`
  `static_assert`s the two agree.
- `tests/ds4_take_fmt_test.cpp` (new) + `CMakeLists.txt`: the host-only unit test for the decision (both formats, with
  and without the CPU lane), registered beside `ds4_ep_test` (the house pattern: pure header, no GPU, no CUDA).
- `src/ds4/ds4_model.cu`:
  - `el_layers_ok()` asks the decision function instead of testing `lay.fmt == kFmtMXFP4`.
  - `el_open()` prints one NOTE when the default mode is refused because an EXL3 layer has no CPU-lane reader (a TP or
    mixed layer's refusal, and `DS4_ELASTIC_TAKE=0`, stay silent as they were).
  - `el_take_refusal()` no longer refuses an `x3_lend` lender outright, no longer refuses `DS4_RECENT`'s slots for one,
    and uses the decision function for the layer format check (a tensor-parallel lender is still refused; an EXL3 TP
    group, `nm > 1`, is still refused by the one-GPU layer clause).
  - the granule-source gate (`can_take`) no longer skips an `x3_lend` chunk, and the whole-context NOTE drops "or EXL3".
  - `el_take()` grows an EXL3 branch (compute from `hh`, clear the recent-slot bookkeeping, no `el_to_ram` / `mx_mat` /
    file readahead) and calls `rc_drain(true)` first, so no recent-slot fill is in flight or starts while a granule is
    given.  A new `el_slot_given()` says whether a recent slot lies in a given granule.
  - `rc_tick()`'s fill pick skips a slot `el_slot_given()` reports as given.
  - `el_give_back()` restores a returned EXL3 recent slot's `rc_exp` with the expert and leaves an EXL3 expert's host
    (its `hh`) as the take found it.
- `docs/SETTINGS.md` (a sentence on the `SAGUARO_DS4_EXL3_LEND` row) and `CHANGELOG.md` (a line under 1.3.3 unreleased).

A taken EXL3 expert counts as "from RAM" in the take's stderr line (`hh` is its RAM copy); in `file_experts` mode `hh`
is the mapped file, a cosmetic nuance in that line only - and `x3_lend` requires `!file_experts`, so the target case
is copy mode.

## Build

`maya-ds4` (target `saguaro-ds4`), CUDA, `CMAKE_CUDA_ARCHITECTURES=75`, Release, a new dir `scratch/bl21-build`,
`nice -n 19`, CUDA 13.1.  The full target compiles and links.  `ds4_model.cu` was also compiled on its own after each
step.  The HIP syntax check the plan mentions was skipped: there is no HIP toolchain or HIP build dir on this host
(`MAYA_ENABLE_HIP` off, no ROCm), and the plan says not to configure one.

## Tests run (CPU only, one at a time, on mangonel)

- `ds4_take_fmt_test` (new): all checks passed.
- `ds4_cpu_flow_test` (the CPU lane's EXL3 experts, flow against steps bit for bit): `parity: 0 of 16 windows differ`.
  Run as `--cases 16 --iters 16`; the default 200/200 did not finish inside ten minutes on mangonel's AVX1 scalar
  tier (each call is 0.26-1.7 s there), so the count was reduced - the parity check itself is unchanged.
- `exl3_mma_rows_test` (the experts' tensor-core switch by chunk length, CPU only): all passed.
- `exl3_hip_scalar_policy_test`: passed.
- `tools/test_settings_doc.py`: 5 tests OK (the SETTINGS.md edit is well-formed).

## GPU items left for the manager (none run here)

- `exl3_test` (`tests/exl3_test.cu`, incl. `--exllamav3` against `data/exl3-exllamav3`) and `mm3_exl3_test`
  (`tests/mm3_exl3_test.cu`): need a CUDA / HIP device.
- The plan's card step: an EXL3 DeepSeek pack on a 2-GPU NVIDIA box with `DS4_CHECK_ELASTIC=1`, memory at 262K vs 1M
  equal, 2 chats, a 60K read - this is the runtime check of the `x3_lend` elastic take and its recent-slot
  bookkeeping, which no CPU test covers.
- A runtime A/B of `DS4_EXL3_LEND=1` with the elastic take on vs off (the take's granules given and given back across
  turns, the recent slots refilled after), and `DS4_CHECK_SWAPS=1` beside it.

## Open questions and residual risks

- **bl20 is not in this tree.**  The plan's base line says "saguaro/dev with bl20 merged (or on bl20's branch)" and
  cites `../bl20-ds4-elastic-tp/PLAN.md` and its `REPORT-bl20.md`.  No such work exists here: the branch
  `saguaro/q1-bl20-ds4-elastic-tp` points at this same base commit `22172e69d`, and no commit in `git log --all`
  mentions bl20, elastic-tp or a REPORT-bl20.  Step 3's "the same take as bl20's" could therefore only mean the
  `el_take` machinery already in the tree, which is what this implements.  The sibling refs are outside the worktree
  (off-limits); `ref/REPORT-a2-parity-127.md` exists only in git history, not in this HEAD.
- **`DS4_CHECK_SWAPS`** reads a recent slot's `rc_pin` back (D2H) to compare it against the model file.  It is kept
  off given slots by the same `rc_drain` and fill-skip that protect the take, but it is not explicitly guarded
  against a given slot; it is a debug-only path and the card step uses `DS4_CHECK_ELASTIC` (which hashes the host
  stash, not VRAM).  Worth a guard if that flag is ever run beside an elastic EXL3 take.
- **The recent-slot race.**  A fill selected into a slot before a take is waited out by `rc_drain(true)`; a fill
  selected after skips a given slot; `el_give_back` restores `rc_exp` only if the slot is still empty.  This is
  reasoned, not run (no GPU here) - the card step's `DS4_CHECK_ELASTIC` run is what would confirm it.
- **EXL3 tensor-parallel groups** (`nm > 1`, `x3_lend`) stay refused by the one-GPU layer clause; bl20's TP take is
  not in this tree, so this is out of scope.
- **`file_experts` + EXL3 take.**  `x3_lend` requires `!file_experts`, so the two do not combine in the target case;
  if an EXL3 pack ever ran `file_experts` with a lendable tail, its `hh` is the file mapping and the take's "from
  RAM" count would be the file's bytes.