# REPORT-burst-b2

Task: `PLAN-burst-b2.md` - burst editing step B, piece 2 (design: `docs/design/burst-b.md`, on the merged
`q1-burst-b1`): the wide verify window's ceiling to 64 (T=32 and 64 behind `SAGUARO_BURST_WIDE`, default 0 =
byte-identical), the DraftPolicy to 64 with the AIMD bet (`SAGUARO_BURST_BET`, the DankAttn arm's shape), and
the multi-query exact attention kernel **if** burst-b-attn found decode attention reads K/V per row. It did
(`REPORT-burst-b-attn`, `6f5f37497`) - but the kernel is **not implemented**: the design's §3.7 exactness
argument is unsound as written (the finding below, and `docs/design/burst-b2.md` §4). Built into NEW dirs
under `nice -n 19` (CUDA sm_75; sm_61 and HIP are impossible on this machine - the build section says why);
no GPU code run - the manager runs the card A/B (`scratch/burst-b2/run.sh`).

## What changed

Base: `saguaro/dev`, merged with `saguaro/q1-burst-b1` (`7d2ad2651`, no conflicts - b1's T=16 wide window,
its CPU expert path, its solo wiring and its report). Four commits on top, named-path, no attribution lines:

1. **`cfdd9e5a1` - step 1, the ceiling to 64 rows.** `verify_kernels.hpp`: `kVerifyWideMaxT` 16 -> 64,
   `kResidentPlanEntries` 128 -> 512 (Qwen4's 64 x 8 fits exactly; a 10-expert geometry's 640 is refused at
   `Verifier::init` as before), `kVerifyGraphSlots` follows (65). `verify_kernels.cu`:
   `resident_plan_kernel`'s warp scan generalized from the fixed 4 warps to `kResidentPlanWarps =
   kResidentPlanMax / 32` (16 at 512: `s_wsum` sized by it, both prefix loops and the block total walk it,
   static_asserts `<= 512, at most 16 warps`) - the kernel's per-entry integer arithmetic is unchanged, only
   its thread count grows (one block, 512 threads, ~4.6 KB shared). `expert_source.cpp`: `kMaxWindowEntries`
   256 -> 640. `pool.hpp`: `kMaxSplitMulti` 128 -> 512, and the pool's `split_multi_` buffers grow on demand
   in `run_split_multi` / `run_split_multi_native` instead of being resized to the cap in `prepare()` - a run
   that never goes wide allocates only the experts it routes (the fixed pre-allocation would have been
   ~360 MB per pool: the per-entry `SplitBufMulti` carries MAXT rows). `draft_policy.cpp`: `kShape[]`
   extended to exactly 65 entries, 0.0..26.0 continuing the per-token slope (a prior, replaced by each
   width's first measured round); `kMaxT` follows the cap, so the cost tables reach 64 with it. No
   engine-side chunking changed: b1's caller-side groups of 8 already walk any n; the split-K paths,
   `s2_expert_grouped`'s GMAX and the batch/pipeline windows stay at their 8-row caps (a wide window is
   refused on a non-native layout, the split paths stay gated to n <= kVerifyMaxT).
2. **`35889996c` - step 2, the AIMD bet.** `draft_policy.hpp/cpp`: `set_bet()` (defined in the .cpp; arms
   and resets), `bet()`, `bet_width()`, private `bet_update()`/`bet_reset()` and the three members. The bet
   (constants in draft_policy.cpp: `kBetStep` 8, `kBetSlack` 0.25, `kBetHold` 4, `kBetFloor`
   `kVerifyMaxT`): the width starts at the ordinary cap; only a **full-width lookup round** (t at the bet's
   width - `observe`'s streak "full" is the bet's width, so the bet only rises on rounds that fill it) that
   is **profitable** moves it - the committed tokens (`accepted + 1`) at or above the round's expectation
   `1 + q + ... + q^(t-1)` from the match bucket's lookup rate, AND the round within its priced cost plus
   25% (`priced` captured before the round updates the cost EMA) - adding a step of 8 toward the cap; a miss
   halves the width (floor `kBetFloor`) and holds it 4 rounds; `!burst_active()` (streak ended, or
   `SAGUARO_BURST_EDIT` off) resets it. `choose()` and `chain()` work within `min(max_t_, t_bet_)`; the MTP
   window is its own (the engine keeps it at or below the floor). `observe_chain()` resets it with the
   streak. `generate.cpp`: both solo loops read `SAGUARO_BURST_BET` next to `SAGUARO_BURST_EDIT` and arm the
   bet only with it (no streak, no bet). `tools/test_repeatable_switches.py`: NEUTRAL.
3. **`906a6ee46` - step 3, `docs/design/burst-b2.md`.** The run's record: step 1's raise and why each piece
   is safe, the bet's semantics and exactness, and the piece-8 finding (§4 below).
4. **This report** - force-added past the ambient exclude, the house way (cf. `d2fc8cef8`); `PLAN-burst-b2.md`
   stays uncommitted per the plan's own rule.

## The finding: piece 8 is not implemented, and cannot be exact as §3.7 sketches it

The plan's condition held - burst-b-attn found the per-row reads (`qsa_decode_attn_batch`'s grid
`(n_chunks, n_head_kv, n_q)` with `blockIdx.z` the query row, `qsa_decode_attn.cu:1034`, per-row offsets
`:162-168`, own-cell K via `load8` `:247` and V `:291-317`; 2.5 GiB of K/V at T=64 over the 10 QSA layers,
linear in T). But §3.7's sketch - a block owns a chunk of the **union** of the rows' selections, reads each
union cell's K/V once, folds every selecting row's contribution - cannot meet the bitwise parity contract
the harnesses pin (`verify_parity.cpp`, `qsa_merge_daily_parity.cpp`, `spec_verify_parity.cpp`):

- The per-row partials are per (row, the row's **own** 64-cell chunk): `part_m`/`part_l` a `warp_max`/
  `warp_sum` tree over that chunk's cells (`:279-290`), `part_acc` a sequential ascending `fmaf` chain over
  them (`:291-317`, the 4-cell variant `:731-770`), and the merge (`:774-877`) a grouping-dependent `fmaf`
  chain over the chunks - `fmaf` is not associative, so regrouping changes the bits.
- A row's chunk cells straddle several union chunks, so the (row, chunk) partial splits across blocks;
  recombining two partial partials is the merge operation applied an extra time (different bits), and
  atomics are nondeterministic. §3.7's "each row's value fold still adds its cells in ascending order, so
  the per-row partials are unchanged" conflates ascending order with grouping.
- Union-chunking equals per-row chunking only for identical, 64-aligned selections; the rows' selections
  are independent per-row indexer top-k's (`verify.cpp:2171-2196`, width 2051 `qsa.hpp:127-136`) - arbitrary
  overlapping subsets, never aligned. The doc's shared-selection variant changes what rows attend to and the
  plan rejects it (exact). A kernel preserving the per-row groupings shares no K/V across rows.

It was not written blind anyway: no GPU verification under the run rules, and an L-sized kernel matrix
(4 KV modes x default/pre-75 bodies x lane-cell/gfx906/v3 variants, `:1043-1110`) whose acceptance is
bitwise parity on hardware. `docs/design/burst-b.md` is a reviewed artifact and is not edited here; the
correction is recorded in `docs/design/burst-b2.md` §4 for whoever attempts piece 8 next. What burst-b2
delivers instead: T=32/64 windows are legal and the bet keeps them to profitable bursts; the per-row read
cost remains (the `SAGUARO_BATCH_ATTN_ROWS` one-launch path removes launch overhead, not reads).

## The build

**CUDA sm_75** - into a NEW dir, `scratch/build-burst-b2-sm75`, under `nice -n 19`:
`CUDACXX=/usr/local/cuda/bin/nvcc cmake -S engines/qfn -B scratch/build-burst-b2-sm75 -DCMAKE_BUILD_TYPE=Release
-DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_BUILD_TESTS=ON`, then
`cmake --build ... --target strata draft_policy_test expert_multi_test resident_plan_parity -j 40`.
Configure fetched the pinned llama.cpp (ggml `3cf03257f`, the same pin burst-a/b1 used, matching
`third_party/ggml/VERSION.txt`) via FetchContent into the build dir (network; inside the worktree) and turned
the trellis MMQ overlay on. The build is **0 errors** and produced `saguaro-qfn` (the engine binary -
step 2's `generate.cpp` wiring compiles), `draft_policy_test`, `expert_multi_test`,
`resident_plan_parity`. The only warnings are pre-existing: `moe_fused_iq.cu`'s #177-D unused-function set,
`native_bf16.cu`'s #128-D, and `generate.cpp`'s unused `w` at the batch timing line (burst-a counted it at
the parent's line number). No GPU code was RUN: no CUDA/HIP test binary, no engine, no nvidia-smi - build
only.

**sm_61 is impossible on this machine** (re-probed this run): CUDA 13.1 dropped sm_60/61
(`nvcc fatal: Unsupported gpu architecture 'compute_61'`; `engines/qfn/CMakeLists.txt` documents Pascal/
Volta needing CUDA 12.x). The changed code carries no pre-75-specific gate (`SAGUARO_PRE75_BUILD` /
`STRATA_ATTN_PRE75` appear in none of the touched files), so the sm_75 compile covers the change; the
arch-list coverage is left to a machine with a CUDA 12.x toolkit.

**HIP is impossible on this machine** (re-probed): no hipcc/rocminfo, no `/dev/kfd`. Left to the manager's
AMD machine.

## Files

- `engines/qfn/include/strata/kernels/verify_kernels.hpp` - the ceiling's constants (step 1).
- `engines/qfn/src/kernels/cuda/verify_kernels.cu` - `resident_plan_kernel`'s generalized warp scan (step 1).
- `engines/qfn/src/core/verify.cpp` - the init refusal's comment (step 1);
  `engines/qfn/src/core/expert_source.cpp` - `kMaxWindowEntries` (step 1).
- `engines/qfn/include/strata/kernels/cpu/pool.hpp`, `engines/qfn/src/kernels/cpu/pool.cpp` - `kMaxSplitMulti`,
  on-demand growth (step 1).
- `engines/qfn/include/strata/kernels/cpu/expert.hpp`, `engines/qfn/src/kernels/cpu/expert_multi_test.cpp` -
  the MAXT docs/asserts (step 1).
- `engines/qfn/src/spec/draft_policy.hpp`, `engines/qfn/src/spec/draft_policy.cpp` - `kShape[]` to 64 (step
  1), the bet (step 2).
- `engines/qfn/src/program/generate.cpp` - `SAGUARO_BURST_BET` armed in both solo loops (step 2).
- `engines/qfn/src/spec/draft_policy_test.cpp` - the wide block at the cap, the bet block, the bet-armed
  identity sim (steps 1-2).
- `engines/qfn/src/kernels/resident_plan_parity.cpp` - n = 1..512, `capx = kVerifyWideMaxT x K` (step 1;
  a GPU test, compiled only here).
- `tools/test_repeatable_switches.py` - `SAGUARO_BURST_BET` NEUTRAL (step 2).
- `docs/design/burst-b2.md` - the run's record and the piece-8 finding (step 3).
- `scratch/` (gitignored, not committed): the sm_75 build tree and its logs, the standalone test binaries,
  the card script `scratch/burst-b2/run.sh`, `scratch/burst-b2/expert_multi_test.log`.

## Tests run and their results

Run one at a time, CPU-only, under `nice -n 19`; the plan names the policy/sizing unit tests and the
switch classifier, and nothing else:

- **`draft_policy_test`** (standalone g++ build AND the cmake target in `scratch/build-burst-b2-sm75`, the
  final-state run): **PASS** - every check, including the bet block (floor with no streak; the streak's
  full window is the bet's width; a profitable full-width round raises by a step; the width climbs to the
  cap and stops; a miss halves and holds 4 rounds then raises again; an ended streak and a chained window
  reset; the chain stays within the bet's ceiling while an unbet policy chains deep) and the bet-armed
  copy-corpus identity: the bet arm commits the same `T <id>` stream as the reference arm, and the bet
  carried the window to 48 rows (> the floor 8), so the identity test is not vacuous. The b1 corpora are
  unchanged (copy corpus still arms 13 of 24).
- **`tools.test_repeatable_switches`** (`/opt/llm/saguaro/.venv/bin/python -m unittest`): **5 tests OK**
  (`SAGUARO_BURST_BET` classified NEUTRAL alongside `SAGUARO_BURST_EDIT`).
- **`expert_multi_test`** (cmake target): **compiles, links, SKIPS (exit 77)** - this machine's CPU lacks
  AVX512F/BW/VL/VNNI/VBMI; the 9..64 rounds (the chunking's bitwise proof at the wide widths) wait on an
  AVX-512 host. What is proven off-card: it compiles and its sizing asserts hold (`MAXT == kVerifyWideMaxT`,
  `kMaxSplitMulti == 512`).
- **`resident_plan_parity`** (cmake target): **compiles and links only** - a GPU test (the resident plan's
  n = 1..512 entries against the host's), left to the manager.

## GPU tests left to the manager

None were run (no card was touched). The card work the plan leaves to the manager:

1. **`scratch/burst-b2/run.sh`** - the A/B: four arms over the burst-replay corpus, greedy -
   A `WIDE=0 EDIT=0 BET=0` (baseline), B `WIDE=1 EDIT=1 BET=0` (the wide cap at the policy's own rule),
   C `WIDE=1 EDIT=1 BET=1` (wide + bet), D `WIDE=0 EDIT=1 BET=1` (sanity: the bet armed with no wide window
   must be token- AND round-identical to A - the floor is the ordinary cap). It checks the three things the
   switches promise: the `T <id>` streams of B/C/D identical to A token for token (verification is exact at
   any width; a diff is a contract break), C's trace widths rise past 8 during copy bursts and deeper than
   B's at the same turns (a run where C never traces T > 8 proves nothing - the script says so and stops),
   and tok/s per arm plus the run's own per-width cost table from `SAGUARO_SPEC_TRACE` (the T32/T64 measured
   ms/round vs T8's - what `kShape[]`'s prior was guessed against). Everything machine-specific is a
   variable (`BIN`, `CORPUS`, `PACK`, `NATIVE`, `MTP`, `SPEC`, `MAX_NEW`, `OUT`, `PRODUCTION_ARGS` - the
   script's header names each; the burst-replay corpus is not in this worktree, and `--spec` needs the
   production config's residency/kv args). House card rules apply (CLAIM /tmp/gpu-status, windows <= 15 min
   with production between; never touch /opt/llm/saguaro or the server on port 5812).
2. **The binary to reuse or rebuild:** `scratch/build-burst-b2-sm75/saguaro-qfn` (sm_75, this branch's HEAD).
3. **`expert_multi_test` on an AVX-512 host** (the 9..64 rounds) and **`resident_plan_parity` on a card**
   (n = 1..512 at `capx = 64 x K`).
4. **The sm_61 + HIP compiles** on machines with the toolchains (CUDA 12.x for sm_61, ROCm for HIP) - the
   plan's arch-list coverage, compile-only.

## Open questions

1. **The wide window's economics at T=32/64 are unmeasured.** The bet starts at 8 and climbs 8 per profitable
   full-width round, so a burst must sustain ~7 full rounds to reach 64 - the copy corpus sim shows the
   policy's own expectation rule can take the window back before then (the sim's widest was 48). Whether the
   climb pays on a real model (a 64-row window costs about 7x an 8-row one per `kShape[]`) is the card A/B's
   question; both switches ship default-off until it answers.
2. **Piece 8 stays open.** The per-row reads are the wide window's real cost (2.5 GiB at T=64), and no
   exact shared-read kernel exists for arbitrary selections (§4 above / the design doc). A future attempt
   must first answer the grouping question - e.g. aligning selections to a global 64-grid changes what rows
   attend to (rejected), or a two-level partial scheme that reproduces the per-chunk reductions exactly
   (unproven) - and pin any candidate bitwise against `qsa_decode_attn_batch` before acceptance.
3. **`docs/design/burst-b.md` §3.7's exactness argument is unsound as written** (recorded, not edited - the
   doc is a reviewed artifact). Anyone implementing from it should read `docs/design/burst-b2.md` §4 first.
4. **Flash-Next (k=10) still refuses the wide window** (64 x 10 = 640 > `kResidentPlanEntries` = 512):
   lifting the resident plan or chunking it are design pieces for a later step. Qwen4 (k=8, 64 x 8 = 512
   exactly) is the wide window's geometry today.
5. **The batch/pipeline paths are untouched** - a batched deployment sees no wide window and no bet even
   with the switches on (the same batch gap burst-a/b1 record; the cap is the solo path's by the design).
6. **`expert_multi_test`'s AVX-512 rounds are unrun here** (no AVX-512 CPU): the chunking's bitwise proof for
   n = 9..64 waits on an AVX-512 host.
7. **MTP-less wide rounds** (burst-b1's open question 2) still stand: at T > 8 a round offers no MTP drafts
   and the next restarts at one row (`wide_skip`); a wide-MTP interleaving is a later step's policy question.

## Boundary disclosure

The build's FetchContent clone landed inside `scratch/build-burst-b2-sm75/_deps` (network; inside the
worktree); the system toolchain the build invokes (`/usr/local/cuda/bin/nvcc` 13.1 and its headers) and the
venv python the tools suite runs under (`/opt/llm/saguaro/.venv/bin/python`, the brief's own exception);
`scratch/burst-b2/` holds the card script and the skip log (gitignored, not committed); this report is
force-added past the ambient exclude, the house way per the run brief (cf. `d2fc8cef8`), and
`PLAN-burst-b2.md` is left uncommitted per the plan's own rule ("never commit REPORT/PLAN files" - the
report is the one exception the brief's house way makes, and later dev merges drop it). No outside-repo
paths read or secrets in the diff; `serve/qfn_engine.py` untouched (the generated-file rule not engaged).