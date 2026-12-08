# REPORT-burst-b1

Task: `PLAN-burst-b1.md` - burst editing step B, piece 1 (design: `docs/design/burst-b.md`, copied in per the
plan): the exact wide verify window T=16 on the SOLO path behind `SAGUARO_BURST_WIDE` (default 0 =
byte-identical) - MMVQ with more columns in groups of 8 keeping per-column order, T-sized GDN/commit storage,
DraftPolicy cap 16 when the switch is on - with caller-side chunking so every group's arithmetic is the exact
per-token/per-column kernel's (the design's exactness invariant, section 5). CPU-side unit tests for the
policy/sizing; the card script `scratch/burst-b1/run.sh` (on/off greedy-identical + decode tok/s on
burst-replay's edit turns). Built into NEW dirs under `nice -n 19` (CUDA sm_75; sm_61 and HIP are impossible
on this machine - the build section says why); no GPU code run - the manager runs the card A/B.

## What changed

Base: `saguaro/q1-burst-a` merged, its task files dropped (`13240d261`), the design doc in
(`14afa7096` + the geometry correction `51e82322b`). Five commits on top, named-path, no attribution lines:

1. **`dfd91b870` - the engine side (design pieces 1, 2, 5, 6 and the GPU half of 3).**
   `verify_kernels.hpp`: `kVerifyWideMaxT = 16`, `kVerifyGraphSlots = kVerifyWideMaxT + 1`,
   `kResidentPlanEntries = 128`, `burst_wide_on()` (the switch's one read, :43). `verify.hpp`: the per-window
   graph arrays `exec_`/`exec_nr_`/`launched_`/`launched_nr_` go `[2][kVerifyGraphSlots]` (piece 5: graphs per
   (T, layout), the +1 slot the wide window's), `h_nf_`/`d_spec_`/`h_spec_` sized for the wide cap.
   `verify.cpp` (the solo window path): `init` refuses the wide window when `max_t * ss.k` would exceed the
   device plan's `kResidentPlanEntries` (:843-848 - Qwen4 k=8: 16x8 = 128 fits exactly; Flash-Next k=10: 160,
   refused) or when the expert layout is non-native (`s2_expert_grouped.cu` keeps GMAX = 8: its Flash-Next
   twin's `gu_grouped_t_kernel` needs 50 KB of static shared at GMAX = 16, past the 48 KB limit; the native
   iq kernels walk a group's entries at runtime, `e += GRP_NC`, any `e1 - e0`). The <=8-row and <=8-column
   pieces run in caller-side chunks of 8 through two file-static helpers (`mmvq_columns` for the native MMVQ
   column groups - column-contiguous offsets, so a chunk's offsets are pointer offsets into the per-token
   `native_q8_1_bytes` image; `fused_gr_read_rows` at `kFusedGrMaxT = 8`): nm/mm (piece 2), the PLE batch_kv
   site, qbr/idx_key/idx_query, the router multi, quant_in, the head's mix/fuse sites and quantize,
   `shared_expert_multi`, `gdn_ab`, `gr_read_group`. The split-K paths (router/gdn/norm) and piece 4's slots
   stay gated to <=8 - the design's split-K is not lifted. `verify_kernels.cu`: `kResidentPlanMax` follows the
   constant, the GDN multi guards widen, the norm kernel's split path stays gated. `draft_policy.hpp/cpp`
   (piece 6, to 16 not 64): `kMaxT = kVerifyWideMaxT`, `kShape[]` extended 4.0..6.8 continuing the measured
   per-token slope as a prior (draft_policy.cpp:15).
2. **`d20b5ac15` - the CPU expert path (piece 3's CPU half, design 3.2: chunk into <=8-row groups or raise
   MAXT - this does both).** `cpu::MAXT = kVerifyWideMaxT` (expert.hpp - the scratch/job/split storage and
   the pool's thread-local buffers size with it); every multi-token ENTRY POINT chunks a wide window into
   groups of 8 at its top: `s2_expert_vnni_multi`, `s2_expert_gu_rows_multi`, `s2_expert_down_rows_multi`,
   `q2_0_gguf_rows_multi` (the avx2/avx1 and kq variants already chunk internally in groups of 4 - untouched)
   and `native_gu_rows`/`native_down_rows` (the chunk at the dispatcher top covers every tier and format
   below it - the iq512/iq256/iq128 switches, kq256/tq/nvfp4/kq128/ggml-fallback, the #152 mt_min rules and
   `exact_one` all see only their existing <=8 shapes; the recursion stops at m <= 8 and costs a weight
   re-decode per group - the wide window's trade). `expert_source.cpp`: `kMaxWindowEntries` 128 -> 256 (the
   static_assert demands MAXT * 10 = 160). `pool.hpp`: `kMaxSplitMulti` 96 -> 128 (the wide worst case; past
   any cap the existing fallback/batching keeps correctness, degrades in speed only). The native GPU kernels
   need no change (they walk a group's entries at runtime). The top-level `src/` legacy tree is untouched.
3. **`f3fc3eda2` - the solo paths wired (generate.cpp).** `wide_window_cap(o)` (:2965) is the one gate:
   `burst_wide_on() && o.batch == 0 && o.pipeline_windows == 0 && o.spec >= 2` - off, batched, pipelined or
   `--spec` 0/1, every path runs exactly as before. The solo `Verifier::init` sites (:11144, :11167, :11261,
   :27350) pass the cap (the `batch_mtp`/`ver_b`/pipeline sites keep `--spec`'s or `kVerifyMaxT` - the gate
   gives 0 there anyway); both loops size their window state with it (the serial loop's `SW` :14605, the CLI
   loop's :27334: policy, suffix propose, chain, DS/WS/sbuf/cbuf, drafts/dprob/histograms follow; `S_mtp`
   clamps to `kVerifyMaxT` so MTP keeps its own window - `mtp.load` refuses more - which also makes `--spec`
   past 8 a wide-window config instead of a load refusal). The MTP drafter stages at most `max_t_` rows
   (`mtp.cpp:321` refuses more), so a window wider than that leaves nothing to draft from: the round after a
   wide window takes the zeroed-drafts path a refused race takes (`draft_cap` :25943/:27993 - no `mtp.draft`
   call, drafts/dprob zeroed), and `wide_skip` (:24813) starts the next round at one row with the lookup's
   agreement check skipped (:25601) - the lookup carries the burst, which is burst-a's streak's shape
   (back-to-back full lookup windows). Verification is exact for any window size, so this changes speed,
   never the greedy tokens; switch off, `T <= kVerifyMaxT <= max_t_`, so none of it fires.
4. **`6b8de2e3f` - the CPU-side unit tests (the plan's "policy/sizing").** `draft_policy_test`: a wide-cap
   block - the sizing static_asserts (`DraftPolicy::kMaxT == kVerifyWideMaxT`, `kVerifyGraphSlots ==
   kVerifyWideMaxT + 1`, `kResidentPlanEntries == 128`) and five behavioural checks at cap 16 (no pick passes
   the cap; the unmeasured 16-row window probes for a confident lookup - the `kShape[16]` prior's path
   through `cost_ms`; after three expensive probes the measured cost decides; the streak trigger's "full" is
   the wide cap; one row below it ends the streak). `expert_multi_test`: the header comment now says
   n = 1..MAXT and that the 9..16 rounds are the chunking's bitwise check (the loop already walks MAXT, which
   step 2 raised to 16 - every token still compared bitwise against `s2_expert_vnni_q`), plus the sizing
   static_asserts (`cpu::MAXT == kVerifyWideMaxT`, `ExpertPool::kMaxSplitMulti == 128`).
5. **`4ecede487` - the build fix.** The first sm_75 build caught two qualification slips in step 1's files
   (steps 1-3 had only been syntax-checked on the CPU TUs; `verify.cpp`/`generate.cpp` compile for the first
   time here): `kVerifyGraphSlots` unqualified inside `strata::core` in verify.hpp (it lives in
   `strata::kernels` - the member declarations failed and every use cascaded, 36 of the 38 errors) and
   `FusedGrArgs` unqualified in verify.cpp's file-scope `fused_gr_read_rows` helper (outside the functions'
   `using namespace strata::kernels`). generate.cpp needed no fix. Rebuild: 0 errors.

**The tools-suite guard needs no new classification.** `tools/test_repeatable_switches.py` passes unchanged
(5 tests OK): its scanner reads `engines/qfn/src` only, and `SAGUARO_BURST_WIDE`'s one read is
`burst_wide_on()`'s `std::getenv` in `engines/qfn/include/strata/kernels/verify_kernels.hpp` - header-only,
outside the scanner's scope. Adding it to NEUTRAL would fail the guard's stale-entry check instead.

**Design pieces not lifted (by the design's own scoping).** Piece 4's split-K slots stay at the 8-row cap
(the router/gdn/norm split paths keep their `<= kVerifyMaxT` gates); the batch/pipeline paths are untouched
(the wide cap is solo-only, `wide_window_cap`'s gate); the multi-query EXACT attention kernel (the design's
piece 7/L, the critical path for T=32/64) is a later step - T=16 needs no new attention kernel because the
per-row reads are exact as they are.

## The build

**CUDA sm_75** - into a NEW dir, `scratch/build-burst-b1-sm75`, under `nice -n 19`:
`CUDACXX=/usr/local/cuda/bin/nvcc cmake -S engines/qfn -B scratch/build-burst-b1-sm75 -DCMAKE_BUILD_TYPE=Release
-DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_BUILD_TESTS=ON`, then
`cmake --build ... --target strata draft_policy_test expert_multi_test -j 40`. Configure fetched the pinned
llama.cpp (ggml `3cf03257f`, the same pin burst-a used, matching `third_party/ggml/VERSION.txt`) via
FetchContent into the build dir (network; inside the worktree) and turned the trellis MMQ overlay on. The
first build failed with 38 errors - all in step 1's two files, the qualification slips fixed in `4ecede487`;
the rebuild is **0 errors** and produced `saguaro-qfn` (the engine binary), `draft_policy_test`,
`expert_multi_test`. The only warnings from the touched files are two that predate the branch (`verify.cpp`'s
unused `f` in `raise_flag` - present at the parent commit; `generate.cpp`'s unused `w` at the batch timing
line - same); `verify_kernels.cu`'s #20199-D/#177-D pair is the pre-existing nvcc class (burst-a counted 270;
`resident_plan_par_kernel`'s #177-D is dead at the parent commit too). No GPU code was RUN: no CUDA/HIP test
binary, no engine, no nvidia-smi - build only.

**sm_61 is impossible on this machine.** The plan's sm_61 (q8_sm60) coverage needs a CUDA 12.x toolkit: this
machine has CUDA 13.1, which dropped sm_60/61 (`nvcc fatal: Unsupported gpu architecture 'sm_61'`;
`engines/qfn/CMakeLists.txt:274` itself documents that Pascal/Volta need CUDA 12.x). The changed code carries
no pre-75-specific gate (`SAGUARO_PRE75_BUILD` appears in none of the touched files; the q8sm60 MMVQ path is
runtime-selected per card and the column chunking calls it per group), so the sm_75 compile covers the code
change - the arch-list compile coverage is left to a machine with a CUDA 12.x toolkit.

**HIP is impossible on this machine.** No hipcc/ROCm toolchain (only the runtime libraries
`libamdhip64.so.5`/`libhsa-runtime`; no `/dev/kfd`). The HIP build is left to the manager's AMD machine
(the gfx1201 setup `docs/AMD_SAGUARO.md` documents, or the design's gfx906 variant).

## Files

- `engines/qfn/include/strata/kernels/verify_kernels.hpp` - the wide constants + `burst_wide_on()` (step 1).
- `engines/qfn/include/strata/core/verify.hpp`, `engines/qfn/src/core/verify.cpp` - the engine's wide window
  (step 1 + the build fix).
- `engines/qfn/src/kernels/cuda/verify_kernels.cu`, `engines/qfn/src/kernels/cuda/s2_expert_grouped.cu` -
  the GPU guards + GMAX's recorded reason (step 1).
- `engines/qfn/include/strata/spec/draft_policy.hpp`, `engines/qfn/src/spec/draft_policy.cpp` - `kMaxT` 16,
  `kShape[]` to 6.8 (step 1).
- `engines/qfn/include/strata/kernels/cpu/expert.hpp`, `pool.hpp`, `engines/qfn/src/kernels/cpu/expert.cpp`,
  `native_expert.cpp`, `engines/qfn/src/core/expert_source.cpp` - the CPU expert path (step 2).
- `engines/qfn/src/program/generate.cpp` - `wide_window_cap`, the init sites, both solo loops (step 3).
- `engines/qfn/src/spec/draft_policy_test.cpp`, `engines/qfn/src/kernels/cpu/expert_multi_test.cpp` - the
  tests (step 4).
- `docs/design/burst-b.md` - the design (copied in per the plan; `14afa7096` + `51e82322b`).
- `scratch/` (gitignored, not committed): the sm_75 build tree and its logs, the standalone test binaries,
  the card script `scratch/burst-b1/run.sh`.

## Tests run and their results

Run one at a time, CPU-only, under `nice -n 19`; the plan names the policy/sizing unit tests and nothing
else was run (the tools guard was run because step 1 added a switch read - see above).

- `draft_policy_test` (standalone g++ build AND the cmake target in `scratch/build-burst-b1-sm75`):
  **PASS** - all 35 checks ok, the five new wide-cap ones among them; burst-a's corpus arms unchanged (the
  copy corpus still arms the re-lock on 13 of 24 rounds, the identity simulations still commit identical
  streams on vs off).
- `expert_multi_test` (cmake target): **compiles, links, SKIPS (exit 77)** - this machine's CPU has no
  AVX-512 (`/proc/cpuinfo` carries no avx512 flags), which is the test's own skip path. The 9..16 rounds -
  the chunking's bitwise check against `s2_expert_vnni_q` - need an AVX-512 host: the manager's CPU lane or
  the card machine (open question 5).
- `python -m unittest tools.test_repeatable_switches`: **OK (5 tests)** - no classification needed, for the
  reason above.
- Syntax checks (compiled, not run): `expert.cpp` under its AVX-512 flags, `pool.cpp`, `expert_multi_test.cpp`
  clean; `native_expert.cpp`/`expert_source.cpp` need the build's FetchContent'd ggml.h / engine includes and
  are covered by the cmake build (both compiled clean in it).
- The cmake-built `draft_policy_test` in the sm_75 build dir was the final-state run (HEAD, after the build
  fix); the spec sources did not change after step 4.

## GPU tests left to the manager

None were run (no card was touched). The card work the plan leaves to the manager:

1. **`scratch/burst-b1/run.sh`** - the A/B: `SAGUARO_BURST_WIDE` 0 vs 1 per corpus turn, greedy. It checks
   the two things the switch promises: the `T <id>` streams identical token for token (verification is exact
   at any window width - the unit tests prove it off-card, this proves it on a real model) and tok/s per arm
   (from `SAGUARO_SPEC_TRACE`'s per-round rows), plus the run's own per-width cost table (T16's measured
   ms/round vs T8's) and a note when the wide arm never traced a window wider than 8 (the policy never picked
   it - the run would prove nothing). Everything machine-specific is a variable (`BIN`, `CORPUS`, `PACK`,
   `NATIVE`, `MTP`, `SPEC`, `MAX_NEW`, `OUT`, `PRODUCTION_ARGS` - the script's header names each; the
   burst-replay corpus is not in this worktree, and `--spec` needs the production config's residency/kv args).
   House card rules apply (CLAIM /tmp/gpu-status, windows <= 15 min with production between; never touch
   /opt/llm/saguaro or the server on port 5812).
2. **The binary to reuse or rebuild:** `scratch/build-burst-b1-sm75/saguaro-qfn` (sm_75, this branch's HEAD).
3. **`expert_multi_test` on an AVX-512 host** (the 9..16 rounds above).
4. **The sm_61 + HIP compiles** on machines with the toolchains (CUDA 12.x for sm_61, ROCm for HIP) - the
   plan's arch-list coverage, compile-only.

## Open questions

1. **The wide window's economics are unmeasured.** The policy must first probe T=16 (the `kShape[16] = 6.8`
   prior, three probes before the measured cost decides) and a 16-row window costs about twice an 8-row
   one, so it pays only when the lookup actually fills it - edit turns with long unchanged stretches, exactly
   burst-a's re-lock territory. The two switches compose (burst-a re-locks onto the unchanged text, burst-b1
   widens the window that carries it); the A/B's traces price the combination, and `SAGUARO_BURST_WIDE` ships
   default-off until they do.
2. **MTP-less wide rounds.** At T > 8 a round offers no MTP drafts (`draft_cap` zeroes them - the MTP
   drafter stages at most `max_t_` rows) and the next round restarts at one row (`wide_skip`). Whether a
   wide-MTP interleaving (a wide round, then a normal MTP round) beats the lookup-only wide round is a later
   step's policy question; the current shape is the safe one (it is exactly the refused race's `no_drafts`
   path).
3. **Flash-Next (k=10) refuses the wide window** (16 x 10 = 160 > `kResidentPlanEntries` = 128): lifting the
   resident plan or chunking it are design pieces for a later step. Qwen4 (k=8, 16 x 8 = 128 exactly) is the
   wide window's geometry today; a 10-expert geometry's wide window is refused at `init` before it can reach
   any table.
4. **The batch/pipeline paths are untouched** - a batched deployment sees no wide window even with the
   switch on (the same batch gap burst-a records; the wide cap is the solo path's by the design).
5. **`expert_multi_test`'s AVX-512 rounds are unrun here** (no AVX-512 CPU on this machine): the chunking's
   bitwise proof for n = 9..16 waits on an AVX-512 host. What is proven off-card today: the test compiles and
   its sizing asserts hold, and the s2 path's existing 1..8 rounds (the chunked kernels' single-group shapes)
   are the code that runs.
6. **Boundary disclosure:** the build's FetchContent clone landed inside `scratch/build-burst-b1-sm75/_deps`
   (network; inside the worktree); the system toolchain the build invokes (`/usr/local/cuda/bin/nvcc` and its
   headers) and the venv python the tools suite runs under (`/opt/llm/saguaro/.venv/bin/python`, the brief's
   own exception); and a handful of system probes while establishing the sm_61/HIP feasibility facts (`ls
   /opt`, `ls /dev/kfd /dev/dri`, `dpkg -l | grep rocm/hip`, `find /usr /opt -name hipcc*`, `nvcc
   --version`) - directory listings and package metadata only; no file outside the worktree was opened, no
   GPU touched, nothing outside written.