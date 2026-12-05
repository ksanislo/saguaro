# REPORT-qe7-router-split.md - inner-dimension splits for the router and DeltaNet a/b (the survey's idea 10)

Branch `saguaro/q1-qe7-router-split` off `saguaro/dev`. Plan: `PLAN-qe7-router-split.md`; the survey is
`SURVEY.md` (step 0 below). No GPU was run anywhere in this task (no CUDA/HIP binary, no engine, no
nvidia-smi): the cards serve other work. Everything below was built and tested on the CPU; the GPU A/B and
the parity/KL harnesses are the manager's card batch and are listed at the end.

## What changed, step by step

### Step 0 - the survey into the tree (commit 26ef486ce)

The plan's source path (`/data/llm/logs/opencode-dev/plans/q1/k5-qengine-survey/`) is outside the worktree
and the run rules refuse it, so `SURVEY.md` is `REPORT-k5-qengine-survey.md` read back out of this
repository's own history (commit 68d33f147, the survey's own commit), byte for byte (sha256
60f79f7a...5dd00 on both sides). Idea 10 is this task's: QEngine splits the router's K and the DeltaNet
a/b projections' inner dimension over 2/4 blocks per output tile in batched decode steps of 17-32 rows
(`scratch/qengine/src/flash/flash.cu:6385-6401`, `[qfn-bdec-rks]`), 8 concurrent sequences 24.3 -> 23.6
ms/step (~3%), next-token KL flat (0.113 vs 0.114). The survey's own reading of QFN: the router is the
llama.cpp topk-moe adaptation with no inner split, and QFN's batched-decode expert path has no
single-block job builder to parallelize - so this task is the split mechanism, the settings and the
parity path, not a port of QEngine's job builder (which the survey records as QFN-not-having).

### Step 1 - the policy header and its CPU test (commit 96b575443)

`engines/qfn/include/strata/kernels/splitk.hpp`, host-only and header-only:

- `splits_for` - the clamp: 2 and 4 are the split counts, everything else (0, 1, 3, 8, ...) is 1 (off).
- `unit_range(total, splits, s)` - the reduction axis cut into the splits' ranges, bounds
  `floor(s * total / splits)`: the ranges tile `[0, total)` exactly, in order, disjointly, and the tail
  splits take the remainder. Units are weight PAIRS for the router's BF16 MMVF (2 floats) and 8-element
  chunks for a/b's `uint4` walk. A split whose range is empty contributes a 0 partial.
- `combine_strided(p, stride, splits)` - the one place the split changes the bits: the partials added
  SEQUENTIALLY in split order from 0.0f. The reduce kernels and the CPU reference both go through it, so
  the order is one definition, not two.
- `kMaxSplits` (4) and `kPartK` (8, the window's row ceiling `kVerifyMaxT`): the partials buffer is laid
  out `[split][row][slot]`.
- The CPU reference: `ref_mmvf_partial` / `ref_mmvf` (the router: the multi kernel's pair walk with its
  two ordered FMAs, the warp butterfly as a snapshot update, the block's zero-padded tree) and
  `ref_gdn_ab_partial` (a/b: the body's eight-FMA-per-chunk walk and its warp butterfly), plus
  `ref_beta` / `ref_gate` (the epilogues on the library's transcendentals - the kernels' `__expf` /
  `log1pf` differ in the last ulps, so the epilogue is checked by tolerance, the accumulator bitwise).
  `fmaf` is correctly rounded like the kernels' `__fmaf_rn`, so the router reference is an oracle the
  manager's GPU parity harness can memcmp `bf16_gemv_fp32_mmvf_splitk` against.

`engines/qfn/src/kernels/splitk_test.cpp` (registered beside the other CPU tests in
`engines/qfn/CMakeLists.txt`, `SAGUARO_BUILD_TESTS`): 47 checks - the clamp; the tiling's contiguity,
order and exact cover over 12 totals x 4 split counts plus the named shapes (the router's 1280 pairs at
4 splits, Qwen4's 1024); the combine's sequential order and stride; the butterfly against 1..32's exact
sum, a far lane's value, and an independently spelled recursive-halving tree on random values; the router
reference on INTEGER weights and activations (every order gives the same exact sum, so a missed or
double-counted pair cannot hide) at n_in 64/512/2560, blocks 32/64/256, splits 1/2/4 - and 1 vs 4 splits
bit-identical there; on random BF16 values: within 32 ulps of the float64 sum's terms, deterministic
across runs, and 1 vs 4 splits DIFFER on at least one output (the near-tie risk is real, which is why the
setting is off by default); the a/b reference's partials combine to the exact sum at splits 1/2/4 over 8
tokens; the epilogues against independently spelled forms (sigmoid via tanh, softplus via the stable
spelling) over 1000 draws.

### Step 2 - the kernels (commit 7d45c6c27)

`engines/qfn/src/kernels/cuda/splitk.cu`, added to the `strata_kernels` list (so the HIP build takes it
too - the HIP backend compiles every `src/*.cu`):

- `bf16_gemv_fp32_mmvf_splitk` + `bf16_f32_mmvf_splitk_kernel<BLOCK, NT>` + a reduce kernel: the router
  projection's BF16 MMVF (`native_bf16.cu`'s multi kernel) restricted to one split's pair range - the same
  two ordered FMAs per pair, the same warp butterfly, the same zero-padded block tree - with one
  `(output, split)` block each (`blockIdx.x = output * splits + split`, the splits of one output adjacent
  so the second one's activation reads hit L2). The partials go to the caller's buffer; the reduce walks
  them with `combine_strided` into `y[k * ldy + o]`. The block size is the MMVF family's own
  (`splitk_block_size`, native_bf16.cu's rule); NT is the window's row count 1..8.
- `gdn_ab_splitk` / `gdn_ab_splitk_q8` + `gdn_ab_splitk_kernel` / `gdn_ab_splitk_q8_kernel` + a shared
  reduce kernel: `gdn_ab_body` / `gdn_ab_multi_q8_kernel` (`verify_kernels.cu`) restricted to one split's
  chunk range, one warp per `(row, split)` (the unsplit kernel runs 2 * ssm_v_heads rows in
  `(2*h_v+1)/2` blocks of two warps - 48 blocks on Flash-Next, 32 on Qwen4, which is the underfill this
  splits). The epilogue (beta's sigmoid, the gate's softplus times `ssm_a`) moves to the reduce, which
  combines the partials first - it must, the body applies the epilogue to the whole row's sum. The q8 form
  is Qwen4's `ssm_beta_alpha` as the GGUF stores it (34-byte blocks, `w = d * q` exactly in fp32).
- Each entry throws `std::invalid_argument` / `std::runtime_error` on bad arguments or a failed launch
  (both call sites in verify.cpp are inside catches that name the layer). At `splits = 1` the bits are the
  unsplit kernels'; above it only the combine reorders.

### Step 3 - the wiring and the settings (commit 9dcc4b925)

`engines/qfn/src/core/verify.cpp` + `engines/qfn/include/strata/core/verify.hpp`:

- `SAGUARO_ROUTER_SPLITK` / `SAGUARO_GDNAB_SPLITK`, read once each as the other kernel switches here are
  (`g_router_splitk()` / `g_gdnab_splitk()` beside `g_mmvq_il()`): 2 or 4 split, anything else (unset
  included) off.
- The dec_batch router projection (verify.cpp's `dec_batch && n > 1 && nat` arm) takes
  `bf16_gemv_fp32_mmvf_splitk` in place of the `bf16_gemv_fp32_mmvf_multi[_aux]` launches. The SAGUARO_LFUSE
  aux fusion (the shared expert's gate riding the projection) does not ride the split: `sg_ready` stays
  false and `shared_expert_multi` takes its own gate path - the existing no-aux behaviour, unchanged code.
- The GDN a/b lambda (every window's a/b call goes through it) takes `gdn_ab_splitk` / `gdn_ab_splitk_q8`
  for windows of 2 or more rows; a one-row window keeps the single launch (the split's gain scales with
  the rows and its extra reduce launch would cost more than it gives there).
- The partials' buffer `splitk_` is carved from the device arena beside `logits_`, sized
  `splitk::splitk_scratch_floats(max(n_expert, 2 * ssm_v_heads))` = 4 * 512 * 8 floats = 64 KiB at the
  larger shape, and is `nullptr` while both settings are off (no arena growth in the default build).
- The `splitk.hpp` kernel entries moved to `strata::kernels` (where the `.cu` defines them); the policy
  and the reference stay in `strata::kernels::splitk`.

`docs/SETTINGS.md`: the two rows in the Qwen3.8-Flash-Next table (which the Qwen4 section inherits), off
by default, saying what the split does, that the combine reorders the sum so a near-tie can move, and that
the card A/B with the KL harness is what turns a card on.

NOT wired, deliberately: the single-token decode path (the plan's scope is the wide batched steps, and a
solo decode's router is one row - the unsplit kernel's grid already fills), `moe_route_window` (the
gfx906 / non-native-router batch path - the survey's QFN counterpart note says the native router is what
runs), and the prefill path (prompts are chunk GEMMs, not the small-matrix decode shapes).

## Files

- `SURVEY.md` (new, step 0)
- `engines/qfn/include/strata/kernels/splitk.hpp` (new)
- `engines/qfn/src/kernels/splitk_test.cpp` (new)
- `engines/qfn/src/kernels/cuda/splitk.cu` (new)
- `engines/qfn/CMakeLists.txt` (splitk.cu in strata_kernels; splitk_test registered)
- `engines/qfn/src/core/verify.cpp`, `engines/qfn/include/strata/core/verify.hpp` (the wiring)
- `docs/SETTINGS.md` (the two rows)

## Tests run and their results (all CPU; no GPU anywhere)

- `splitk_test`: **47 checks passed** - run twice (after step 1 and after the step 3 header restructure),
  both times with `g++ -std=c++20 -Wall -Wextra -Werror` clean, and once through ctest in a configured
  tree (`ctest -R ^splitk_test$` -> 1/1 Passed).
- `nvcc -std=c++20 -arch=sm_75 -Xcompiler "-Wall -Wextra"` on `splitk.cu` (nice -n 19): clean. CUDA 13.1's
  floor is sm_75 (the toolkit refuses sm_60 and older), so sm_75 is the only arch to build - the plan's.
- Full CMake configure with `SAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75` and a build of
  `strata_kernels` (nice -n 19): **60/60 objects, `libstrata_kernels.a` archived with `splitk.cu.o`
  warning-free** (the warnings in the log are the pre-existing ones in `iq_kernels.cu`, `gr.cu`,
  `shared_expert.cu`, `s2_gemv_quads.cu`, `gdn.cu` - untouched by this task). One nvcc process was killed
  mid-build by the shared host's memory pressure and the build was rerun to completion; the archive's
  member list matches the CMake source list exactly.
- `strata_engine` (the library holding `verify.cpp`) through the same CMake tree: **Built target
  strata_engine**, no errors, no new warnings.
- The full `strata` binary (saguaro-qfn): its build pulls in the vendored `strata_mmq` template instances
  (~100 files, unrelated to this change) and was still running on the shared host when this report was
  written; it is a link of code already compiled above. Left to finish on the manager's build (or CI);
  nothing in it is specific to this task.

## The GPU tests left to the manager (the card batch - mortar/Paul, NOT run here)

The measurement note the plan asks for: **both settings ship OFF**; "on where measured to win" is the
card batch's call. The survey's expectation for our hardware: the gain scales with the rows (QEngine's ~3%
was at 8 sequences on a 3090); on T4 the step is weight-streaming-bound and these are small slices -
expect <= 1% at n2-n4, more on the 9070 XT where compute is relatively cheaper. Mangonel runs 8-16
conversations, which is where the split should pay if anywhere.

1. **Router bitwise parity against the CPU reference** (the oracle exists): a synthetic harness launching
   `bf16_gemv_fp32_mmvf_splitk` at the two compiled shapes (n_in 2560 / n_out 512 and n_in 2048 / n_out
   256), n_tok 1..8, splits 2 and 4, and memcmp-ing the logits against `splitk::ref_mmvf` run on the host
   with the same inputs (the reference mirrors the kernel's order exactly; `fmaf`/`__fmaf_rn` are both
   correctly rounded). Any mismatch is a kernel bug, not a near-tie.
2. **Router tolerance + pick rate against the unsplit kernel**: `bf16_gemv_fp32_mmvf_splitk` vs
   `bf16_gemv_fp32_mmvf_multi` on random and on real-window activations - the logits within a few ulps of
   the terms' sum, and the top-k ids' disagreement rate (the near-tie rate; QEngine's KL stayed flat,
   0.113 vs 0.114, on their model - ours must be measured).
3. **a/b parity**: `gdn_ab_splitk` / `gdn_ab_splitk_q8` vs `gdn_ab_multi` / `gdn_ab_multi_q8` at T 1..8 -
   gate/beta within tolerance (the epilogue's `__expf` is the same function in both, only the accumulator
   reorders), and the a/b outputs' effect on the recurrence's state within tolerance.
4. **Decode A/B, the measurement that decides the default**: T4 and 9070 XT, `--batch 8` (and n2/n4 per
   the survey's scaling note), `SAGUARO_ROUTER_SPLITK=2` / `=4`, `SAGUARO_GDNAB_SPLITK=2` / `=4`, each
   alone and together, against off - ms/step and tok/s over the batched decode windows. Interleave on/off
   pairs as `tools/card_tests/p40_sweep.sh` does.
5. **The KL harness on the 8-pack set** with each setting on: the near-tie flips must stay at QEngine's
   level (KL flat) or the setting does not go on for a card.
6. **End-to-end greedy identity gate**: the fraction of the 8-pack set's conversations whose tokens change
   with the splits on (a near-tie flip changes a conversation's tail); record, do not necessarily fail.
7. **The LFUSE interaction**: with `SAGUARO_ROUTER_SPLITK` on and `SAGUARO_LFUSE`/`SAGUARO_LFUSE_GATE` at
   their defaults, one end-to-end run - the shared expert's gate takes the no-aux path (sg_ready false);
   confirm the tokens and the speed (the aux fusion's saving is given up while the split is on).
8. **Graph capture**: if any captured path covers these launches (the batch window's record/replay), one
   run with the splits on under capture to confirm the two-launch form (partials + reduce) captures and
   replays.

## Open questions

1. **One-row windows**: the a/b split is gated to 2+ rows; if the A/B shows the router split paying at
   n=1 (it should not - the reduce launch dominates), the gate moves.
2. **`moe_route_window` (gfx906 / non-native router)**: not wired. If the Coder's 256-expert router path
   matters on a card, the same split applies (`bf16_gemv_fp32_mmvf_cols`'s inner form) - left out because
   the survey's QFN counterpart note says the native router is what runs on our cards.
3. **LFUSE + split**: with the router split on, the shared-expert gate fusion is lost. If both are wanted
   on a winning card, an aux variant of the split kernel (the gate row split too) is the follow-up.
4. **splits = 3**: refused (QEngine used 2/4; the tiling and the reference handle any count, the setting
   clamps to the two).
5. **The reduce launch's overhead** (~5-10 us a window: 2 * h_v * T threads, one block) is inside the
   A/B's noise floor at n2 - question 1's measurement answers whether the a/b split should also require
   more rows.
6. **The full `strata` binary link** (vendored `strata_mmq` instances) was still running when this report
   was committed; it links code already built above and is the manager's/CI's to finish.

## Attribution

No QEngine code was copied - the policy is re-stated from the survey's description (as the earlier qe
steps did), so no MIT notice travels. The split kernels are transcriptions of QFN's own kernels
(`native_bf16.cu`'s MMVF, `verify_kernels.cu`'s a/b body), which carry their own llama.cpp-derived
notices in their files. No attribution lines were added to any commit.