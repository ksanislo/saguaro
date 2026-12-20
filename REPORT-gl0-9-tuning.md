# REPORT-gl0-9-tuning.md — job GL0.9 (Muse Glimmer 1.5 30B, the gfx1201 + Pascal tuning pass, off-card part)

Branch saguaro/q1-gl0-9-tuning, base saguaro/q1-gl0-8-cpu-slice (the plan's base step), with
saguaro/q1-gl0-3b-attn-prefill merged twice (7382689d9, then ad3d9a352 — see Deviations 1-2).
Commits: 7382689d9 (the merge), 1aaea7c37 (step 2: tuning/glimmer.toml), f58a14cde (step 3: the
slice share model), eb3897207 (step 4: the card batch), ad3d9a352 (the re-merge of gl0-3b's
FIX-FIRST follow-ups), 33bc5b30b (the gemv_tile rename), this REPORT. CPU only: no GPU runs, no card
time, no engine runs, no nvidia-smi — the CUDA and HIP sides are compile-only, per the plan's rule
that card checks are the manager's, and the card batch is written, dry-run on the fake backend and
NOT run, per the plan's "do NOT run it". The only out-of-worktree paths are the two toolchains the
plan names (/usr/local/cuda-13.1/bin/nvcc, /data/llm/toolchains/rocm-7.1-syntax +
llama.cpp-3cf03257). No SAGUARO_* env knob (CFG-2) — the rows carry no off switch. D-043: nothing
was lifted; the llama.cpp PRs and the PolyStrata #897 notes were read for design only (no notice
owed), and Project Maya was never read, cloned, copied or ported.

## What was built

**Step 2 — tuning/glimmer.toml, the plan's "tuning rows in tuning/*.toml through the capability
classes, never an exact-cc match":**
- The eighth family file: the same 25-class CFG-5 tree as the other seven (pinned identical across
  all eight) plus three rows, one per host, keyed by class, every value citing the tree line or the
  PR it comes from (the citations pinned by the tests):
  - gfx1201 / amd.rdna4 (mortar): gemv_il_rows = 0 (the rows-a-warp tables are per CUDA cc — the
    one-column table covers cc 61/75/86 and no entry names gfx12, mmvq_il_table.hpp:165-169, so the
    v_dot4 GEMV keeps native_mmvq's kernels until the batch's IL measurement), gemv_rows_per_block =
    1 (today's ncols=1 dispatch runs ROWS=1 for every Glimmer shape — n_in >= 4096 against the
    SmallK gate's 2048, native_mmvq.cu:2936-2945; llama.cpp #35228's rows_per_block=4 is the
    candidate), gemv_tile = 0 (the kernel's default until the batch sweeps the tile the bench
    exposes), wmma_chunk = 64 (the conservative bound of the #35129 gfx1201 hazard class — FA falls
    off past ubatch 64 — which gl0-3b's per-tile key loop, glimmer_prefill.cu:15-18, handles; the
    batch confirms the bits at 128/256 and lifts the bound on a pass).
  - sm_61 / nv.c61 (Paul's P40): mmvq_rows_per_block = 1 (#35228's 4 the candidate),
    mmvq_header_coalesce = 0 (#35227's uint4 header-load candidate, behind an effective-bandwidth
    measurement), attn_fp32_splits = 0 and attn_fp32_chunk = 64 (the FP32 attention's split-K policy
    default and prefill warp chunk — the plan's "FP32 attention tile sizes"; the batch sweeps both).
  - x86_64 / x86.avx512vnni (the 9800X3D): cpu_slice_share = 0.10 (Q8a's initial; the share model's
    crossover sits near 12.6% from the plan's own figures, so 10% hides with margin — Q8b's 0.25 is
    the same-round candidate).
- tools/tuning_schema.py gains glimmer (schema clean: 25 classes, 3 rows); the pins move with it —
  test_tuning_tomls pins the eight files, the identical tree, the glimmer rows (class-keyed, no off
  switch, citations existing, the plan's three areas covered, the names new to the migration) and the
  no-behaviour-change needle; test_migrate_live_config's name pins move 42 -> 51.

**Step 3 — tools/glimmer/slice_share.py, the plan's "the slice's share-vs-overlap model for the
9800X3D":** the share is [j0, j1) of the n_ff dimension; the share's MACs are 3 * share * n_ff *
n_embd a token a layer, cpu_ms(share) = share_macs / macs_per_ms (macs_per_ms measured from
CpuSliceStats, cpu_slice.hpp:56-59 — the same stats glimmer_cpu_slice_test pins), and a step costs
max(card_ms, cpu_ms(share)) because the CPU slice is a concurrent TP member (the overlap). The
crossover s* is where cpu_ms = card_ms; the plan's own calibration (ref/PLAN-glimmer.md:291-292,
"GPU ~24 ms, the CPU share ~19 ms beside it" at 10%) puts s* at 24/19 * 10% ~= 12.6%: Q8a's 10%
HIDES with margin, Q8b's 25% is past the crossover (cpu_ms(25%) ~= 47.5 ms -> ~21 tok/s, the plan's
~20 CPU-bound figure). One measured point calibrates the whole line (the share's work is linear);
the model refuses a non-positive measurement rather than guessing. The card batch replaces the
plan's figures with mortar's measurements; 9 tests pin the model.

**Step 4 — the card batch, the plan's "one short script per host (mortar ~1 h, Paul ~1 h idle-only,
Q11), what each row measures and the pass bar; do NOT run it":**
- tools/glimmer/card_batch.py — the shared machinery: rows carrying what they measure, their seam
  (named exactly where the tree has it — the ctest modules, mmvq_il_parity; the owed benches say so),
  their pass bar and their budget; bar kinds rel / chunk / identical / delta_rel / regs / crossover /
  report; the result table. A row whose seam is not built is SKIP, never an abort (D-005). The batch
  measures, it does not decide — winners join tuning/glimmer.toml's row under the house admission
  rule, and the batch's candidates and the table's values cover each other exactly (pinned both
  ways).
- card_batch_mortar.py (~60 min, 5 rows, on the 9070 XT / gfx1201): the standing on-card parity at
  the manifest's 1e-5 bar with C1 fixed first; the v_dot4 GEMV's rows-a-warp via mmvq_il_parity
  --bench --emit-table under the 3% rule + the bitwise gate (every IL entry is bitwise native_mmvq's
  output, so the table is speed alone); the Q4_K GEMV's rows-per-block {1,2,4,8} + tile with #35228's
  identity gate (greedy output verbatim); the WMMA chunk > 64 confirmation at {64,128,256} against
  the CPU twin (#35129's hazard class, gl0-3b's per-tile loop); and the 9800X3D's slice
  share-vs-overlap measurement feeding slice_share.py.
- card_batch_paul.py (~55 min, 5 rows, on the P40 / sm_61, ALL idle-only per Q11): the sm_61
  register check from #35224's lesson (<= 65,536 regs x threads, no spill); the on-card parity on the
  FP32 paths; the dp4a MMVQ's rows-per-block with #35228's candidate + the effective GB/s against
  the 317 GB/s ceiling; #35227's header-load question behind a bandwidth measurement; and the FP32
  attention's split-K / prefill-tile sweep against the CPU twin.
- FakeBackend — src/gpu/fake's contract (fixed-seed scripted stand-ins, every result marked fake —
  the glm_fake_host_test pattern) applied to the batch's measurements in Python; both scripts dry-run
  end to end on it. 9 tests: both scripts dry-run, the coverage pin both ways, the ~1 h budgets,
  Q11's idle-only, every bar kind graded both sides (the fake parity_sm61 figure is the fail case),
  the result table round-trips.

**The base merges (the plan's "merge saguaro/q1-gl0-8-cpu-slice and saguaro/q1-gl0-3b-attn-prefill
first"):**
- 7382689d9 merged gl0-3b (gl0-8-cpu-slice was already the base — the branch tip was it). The
  models/glimmer/CMakeLists.txt conflicts resolved keeping both jobs' libraries and tests: gl0-3a's
  glimmer_kernels keeps GLIMMER_KERNELS_SRC, gl0-4's glimmer_linear renames its source variable to
  GLIMMER_LINEAR_SRC (the gl0-6-tp 49059a080 resolution's pattern), gl0-8's glimmer_cpu_slice and
  every test of both sides register. The ruled review papers (BLOCKED.md, REVIEW-RESULT.md) were
  dropped per the manager's 12-20 ruling (GL0.3a accepted + gl0-3a-slice-parity, GL0.4 accepted +
  gl0-4-shared — the same drop gl0-6-tp's 793bd7e88 and gl0-4-shared's 9c2780230 made).
- ad3d9a352 re-merged gl0-3b after the branch moved with its FIX-FIRST follow-ups: the review
  (036f847df) found F1, a correctness bug in gl0-3b's new device code (the prefill TC kernel's CUDA
  wmma operands — glimmer_prefill_body.cuh loads QK's col_major b without the +kk*16 dim offset a
  carries and P x V's b col_major where row_major is needed: scores wrong for every head_dim >= 32
  and O scrambled, inherited by gl0-3a's decode body at the same three sites), fixed first-hand
  (f65cbf065 + 5666ff87d), with F2's launch dims (ad7993fa7 — the decode TC launches get
  <<<dim3(units, splits), 32>>>, gl0-3a's glimmer_attn.cu:188 finding verified accurate) and F3's
  CPU twin calling the shared glm_prefill_klo helper (b408ed3d2). The re-merge is necessary because
  the card batch's parity rows name these kernels — the batch must sit on the corrected device code.
  The gl0-3b branch's new unruled review papers (REVIEW-RESULT.md + FIX-REPORT.md) come with the
  re-merge, kept for the manager (see Deviations 2-3).
- 33bc5b30b renamed the gfx1201 row's tile value gemm_wmma_tile -> gemv_tile: the committed row and
  its test pin named one value while the committed card batch listed the other as a candidate
  (card_batch.py:89) — the rename makes the row, the pin and the batch agree on one name for one
  value (the GEMV's tile; the WMMA prefill's chunk is wmma_chunk's job).

**The Pascal / llama.cpp ideas checked against our dp4a MMVQ (the plan's job bullet 2 — the checks
are the analysis below, recorded in the rows' notes and the batch's rows; the card confirms):**
- #35224 (sm_61 register pressure / launch bounds): every MMVQ kernel already carries
  __launch_bounds__(WARPS*WARP, 1) (native_mmvq.cu:162..1190) and the family's norms are 32-thread
  blocks — the lesson is met in the tree; the register count can only be verified on-card, so the
  batch carries the check (<= 65,536 regs x threads, no spill).
- #35227 (uint4 coalesced Q4_K header load, +5.6% tg128 on the P40): our q4_q8_dot reads the header
  as separate scales/dm loads (native_mmvq.cu:571-604) — the candidate is recorded
  (mmvq_header_coalesce) behind an effective-bandwidth measurement against the 317 GB/s ceiling.
- #35228 (rows_per_block=4 for Q4_K ncols=1, +6.4%, 277.5 GB/s = 87.5% of the ceiling): our ROWS=4
  path is gated to n_in < 2048 (the SmallK gate, native_mmvq.cu:2936-2945) and excludes every
  Glimmer shape (n_in >= 4096) — the candidate is recorded (mmvq_rows_per_block /
  gemv_rows_per_block 1 -> 4) with #35228's identity gate (greedy output verbatim).
- #35129 (gfx1201 FA falls off past ubatch 64): handled by gl0-3b's per-tile key loop; initial
  wmma_chunk = 64 is the conservative bound; the batch confirms the WMMA path's bits at 128/256
  against the CPU twin and lifts the bound on a pass.
- PolyStrata #897 (read for notes only, D-043 — never copied): their wide Q4_K MMA path flipped one
  greedy token, so their verify uses MMVQ, behind an E1 identity gate. The same lesson is applied:
  every batch row that could change bits carries the identity gate (greedy verbatim) or the bitwise
  gate (the IL table).

## Tests run, with results (all green, CPU only, on the final merged tree)

- The plan's named suites: tools/test_tuning_tomls 33 OK; tools/test_kernel_registry 24 OK;
  tools/tuning_schema all 8 families clean (glimmer: 25 classes, 3 rows); gen_kernel_registry
  --check and gen_tuning_table --check exit 0.
- The new / touched suites: tools/glimmer/test_slice_share 9 OK; tools/glimmer/test_card_batch 9 OK;
  tools/test_migrate_live_config 25 OK (skipped=4); tools/test_check_production_configs 13 OK;
  tools/test_gen_tuning_table 27 OK.
- The CPU references still match after the chosen variants (the plan's test line) — all 14 glimmer
  ctest modules, one at a time: glimmer_fixtures, glimmer_ref_test (246 checks), glimmer_linear_test
  (1247), glimmer_linear_fixture_test (94), glm_kv_fmt_test (7717), glm_ring_test (1049114),
  glm_rows_test (2137), glm_fake_host_test (226), glm_prefill_decode_test (20992),
  glimmer_cpu_slice_test (31), glm_attn_ref_test (23, worst rel 4.41e-07 vs the 1e-5 bar),
  glm_prefill_ref_test (15, worst rel 2.23e-07), glimmer_attn_parity (19716), glimmer_prefill_parity
  (86) — 0 failed each. (The counts are identical before and after the re-merge: F3 was a refactor
  of the CPU twin onto the shared helper.)
- The card batch dry run (the plan's "the card-batch scripts dry-run on the fake backend"): both
  scripts run end to end on card_batch.FakeBackend — no card, no real measurement, every result
  marked fake; the dry run proves the row iteration, the budgets, the grading and the result table,
  nothing about real hardware.

## The plan's two required build checks (run first-hand on the final merged tree, both pass)

- CUDA sm_75: cmake -G Ninja -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON -DMAYA_NATIVE_EXPERTS=OFF — maya_kernels
  (glimmer_attn.cu, glimmer_prefill.cu), glimmer_kernels (glm_attn.cu), glimmer_linear (linear.cu)
  and the two linear test targets compile clean for compute_75; the rebuilt objects carry the sm_75
  SASS (the F1/F2 merge changes); no warning names a glimmer source (only the pre-existing glm_ffn /
  weights ones, both predate the merge).
- HIP syntax check: python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16 — 93/93 over the default src
  glob and 2/2 for the family kernels (glm_attn.cu, linear.cu) passed explicitly, all clean for
  gfx1201.

## Deliberate deviations / scope notes, for the manager

1. No C++ kernel code was changed by this job — the plan's job is the tuning rows, the share model
   and the batch scripts. The F1/F2/F3 device fixes arrived via the re-merge (ad3d9a352), authored
   by gl0-3b.
2. The plan anticipated one merge of gl0-3b; the branch moved after the first merge (7382689d9)
   with its FIX-FIRST follow-ups, so a second merge (ad3d9a352) was needed — the batch's parity rows
   name the F1-fixed kernels, and building GL0.9 on the broken TC device code would have put the
   whole card pass on a false footing.
3. The first merge dropped REVIEW-RESULT.md / BLOCKED.md per the 12-20 ruling (the ruled gl0-3a /
   gl0-4 papers); the re-merge keeps the gl0-3b branch's new unruled REVIEW-RESULT.md +
   FIX-REPORT.md — they are that job's review papers, the ruling does not cover them, and dropping
   them here would hand the manager a modify/delete conflict at integration.
4. The card batch's fake backend is card_batch.FakeBackend — src/gpu/fake's contract applied to the
   batch's measurements in Python — not the C++ maya::gpu::fake, because the batch is a Python tool.
5. The glimmer family is not yet in gen_tuning_table.py's FAMILIES (the compiled table) — GL1 adds
   it; tuning/glimmer.toml's rows are the input that table will consume, and the rows carry the
   house admission rule's wording (the batch's winners replace the initial values).
6. The sm_75 mma.sync optimisation gl0-3b flagged as GL0.9's (REPORT-gl0-3b's deviation 1) is NOT
   delivered here: this plan scopes the pass to gfx1201 + Pascal (mortar + Paul), and mangonel's
   (sm_75 T4) card time is GL1's G3. The rewrite (hand-written mma.sync PTX replacing the
   nvcuda::wmma API on the T4 read path) is a kernel change outside this plan's named job bullets
   and outside both card batches — see Findings 1.

## What the card checks must prove later (the manager's)

1. Run card_batch_mortar.py on the 9070 XT (gfx1201, ~1 h) — with C1 (the GPU sandwich null-weight
   guard, fixed on gl0-4-shared / gl0-6-tp, not on this branch) in the tree first; the batch's
   parity row says so.
2. Run card_batch_paul.py on the P40 (sm_61, ~55 min, idle-only per Q11).
3. The on-card parity on sm_75 (mangonel's T4 — gl0-3b's TC path routes there; the F1 fix is
   compile-only-verified here) and gfx1201 — the warp and TC paths against the CPU twin / the
   goldens at the manifest's 1e-5 bar.
4. The gfx1201 chunk > 64 confirmation at the real sizes (#35129's hazard class) and the real
   geometry + 2,048 window at production sizes.
5. The real slice's G2 KL (still owed from gl0-3a — needs the Q4_K dequantizer in gguf.py + the
   slice goldens) and the long-position RoPE (the cosf/sinf per-backend reduction gl0-3a deferred).
6. The winners' admission: the batch's winning values replace tuning/glimmer.toml's initial rows
   under the house admission rule, then GL1's gen_tuning_table consumes the family.

## Findings for the manager (not fixed here)

1. The sm_75 mma.sync optimisation (gl0-3b's REPORT deviation 1, handed to GL0.9): out of this
   plan's named scope (gfx1201 + Pascal), undelivered — Deviations 6. Needs a ruling: GL1's G3 /
   mangonel round, or a follow-up job.
2. The gl0-3b review papers (REVIEW-RESULT.md + FIX-REPORT.md) are on this branch via the re-merge,
   unruled — the manager should rule; if the ruling drops them per the 12-20 pattern, they come off
   at integration.
3. The 2.72x 2^-24 quantise scale floor (glm_kv_fmt.hpp:64,105; glimmer_attn.hpp:97 — gl0-3a's
   inherited finding, gl0-3b's Findings 2) is fixed on gl0-6-tp (84b02a314) but not on this branch;
   it arrives when gl0-6-tp merges. Noted so nobody re-fixes it here.
4. The F1 bug class is worth a standing check: the TC device bodies are compile-only on CPU (the
   plan's design), so a wrong wmma operand order cannot be caught by any CPU test — the on-card
   parity is the only gate. Both the prefill (gl0-3b) and the decode (gl0-3a) bodies carried the
   same mistake in parallel files; a tiny on-card smoke (or a host-side wmma emulator in the parity
   tests) would catch the class cheaply. A note, not a deliverable.