# REPORT bl47 - Inkling 2 on AMD: the prompt's experts in AMD tiles + prompt attention bias-first

Branch `saguaro/q1-bl47-ik2-amd-prompt-kernels`, five commits on `saguaro/dev` at 52b91c6c8 (the plan's base
reference 787351163 is stale - the branch carries 292 later dev commits; every anchor the plan names was found
where it said). No GPU run, no engine run, nothing outside the worktree; the card batch below is the manager's.

## What changed, per commit

1. **7aff491fb - prerequisite: the IQ expert-kernel half of upstream f5ced7d03** (HIP only). The plan's step 1
   builds on it and the tree lacked it: `src/ik2/ik2_rdna.inc`'s `experts_rdna_kernel` now takes IQ2_XXS / IQ2_XS /
   IQ1_S / IQ1_M beside NVFP4 / Q8_0 (the block's bytes read once into shared memory, the grid entry's 8 values as
   `decode_f16` gives them: `rm_iq1_group` / `rm_iq2_group` on `rm_lut3`'s three products), `kRdnaF16Rows`
   (`ik2_kernels.cuh`) as the tests' FP16-rows type, the launches through `rm_launch` / `rm_row_bytes`,
   `experts_rdna_available` for gate and up of one type and down of its own with an IQ type among them
   (`SAGUARO_IK2_RDNA_IQ=0`: the decode-to-FP16 path). `ik2_kernels.cu` gains `ld4u` / `ld2u` (any-address block
   reads, one load under HIP) and `iq2xxs_grid_at` / `iq2xs_grid_at`. Upstream's other f5ced7d03 halves (the model's
   IQ1_S / IQ1_M support, the drafter, the tests' 302 lines) are NOT ported - bl47 needs neither; the tree already
   decodes those types through its own IqFast path.
2. **810660de0 - prerequisite (bl46, upstream d5f94bc20 + 376556acc's guard).** The plan says "Do after bl46 (shared
   dispatch edits)"; bl46's branch `saguaro/q1-bl46-ik2-amd-decode-rows` exists but carries no commits, so its
   upstream commit is ported here: `src/ik2/ik2_rdna_iq.inc` (a token's and a verify window's IQ1_S / IQ2_XXS experts
   on AMD's own kernels, the generic rows to the bit), the four dispatch hooks (`launch_experts_down`,
   `launch_experts_gate_up_swiglu`, `experts_gate_up_swiglu_mem`, `experts_down_mem`) standing under MAYA_USE_HIP -
   upstream's 376556acc guard form, adapted: our launch guards are MAYA_USE_HIP's, not MAYA_GPU_PORTABLE's, so the
   Intel build takes the generic ones with no further fix. `SAGUARO_IK2_RDNA_IQ_ROWS=0`: the generic kernels;
   `experts_rdna_iq_set` for the tests. `tests/ik2_rdna_iq_test.cu` + its CMake target under `if(_ik2_hip)`.
3. **800c4dc8f - step 1 (upstream 1f6789d82 + 06b3a0a81 + 8e4b419ed): pf tiles + pf test.**
   `src/ik2/ik2_rdna_pf.inc` (new; `ik2_rdna.inc` includes it before its launchers): tiles of up to 64 rows, a wave
   multiplying with two groups of 16 of the tile's rows (each product's weights read from shared memory once for
   both), empty groups skipped, a 16-row tile's one group shared by all four waves; IQ1_S / IQ2_XXS's grid in the
   block's shared memory, a 256-value block's bytes loaded once for its four steps. `src/ik2/ik2_rdna_rg.inc` (new;
   `ik2_rdna_iq.inc` includes it at its end): a short prompt's IQ1_S / IQ2_XXS expert groups on AMD's own kernels,
   the generic group kernels' sums to the bit. `ik2_main.cu`'s `run_prefill_moe` picks the tile rows per layer
   (`k::experts_rdna_tile_rows`: 64 when n64 tiles are at most three quarters of n32's - both the batched and the
   resident path). The group dispatch hooks (`experts_gate_up_swiglu_g` / `experts_down_g`) under MAYA_USE_HIP.
   `SAGUARO_IK2_RDNA_PF` (0: the old kernel, 1: 32-row tiles always, 2 the default: the rule),
   `SAGUARO_IK2_RDNA_RG=0` / `SAGUARO_IK2_RDNA_IQ_ROWS=0`: the generic kernels.
   `tests/ik2_rdna_pf_test.cu` (new) + target; `ik2_rdna_iq_test` grows the short prompt's groups against the
   generic group kernels. **Note:** upstream's pf test file carried a literal newline inside one printf string (it
   was never compiled upstream - u92b's report records it stayed out of trees); fixed here exactly as upstream's
   4e8ad1025 fixed it (single line with `\n`).
4. **cd834df12 - step 2 (upstream 03657457a): prompt attention bias-first + at test.**
   `src/ik2/ik2_rdna_at.inc` (new; `ik2_rdna.inc` includes it after its kernels): `attn_flash_rdna_kernel`'s job
   with the tile's relative bias read before its Q K^T products (the reads in flight while the matrix cores work);
   the arithmetic line for line the one-head kernel's, the bias onto a logit as that kernel's compiler puts it
   there (written out, since the line's shape changed) - the partials the same bits. A block can take RB heads of
   one K / V head (a measurement; the default is one head a block, as upstream measured it not paying on an RDNA
   3.5 integrated GPU). `SAGUARO_IK2_RDNA_AT=0`: the one-head kernel again; 12 / 13 / 16: 2 / 3 / 6 heads a block;
   default 1 - **on**, as the plan names. `attn_flash_rdna_set` for the tests. `tests/ik2_rdna_at_test.cu` (new)
   + target.
5. **124fb3063 - step 3 (upstream 4e8ad1025, the WIN_PROF knob folded in from a0a5d83f5): measurement modes.**
   `SAGUARO_IK2_RDNA_PF_Q` (the tile rule in twelfths, default 9) and `SAGUARO_IK2_RDNA_PF=3` (64-row tiles
   always), the default unchanged. `SAGUARO_IK2_WIN_PROF` runs a verify window outside a recorded graph and times
   its parts apart by its width, each waited for (default off): `g_wprof` / `wp_lap` and the fast_block condition
   from 4e8ad1025's ik2_main.cu hunk, the laps at the same boundaries our `fast_block_launches` has (it has neither
   a0a5d83f5's `off_fetch_copy` loop nor our tree has a `two_mail_check` tail - the summary block sits where
   upstream's does, after the sync). The pf test times a layer at chosen chunk lengths
   (`SAGUARO_IK2_RP_T`), at Inkling 2 Mini's shape (`SAGUARO_IK2_RP_SHAPE=1`), kernel 3 in the alternation, the
   n32 / n64 counts said, and the planar Q8_0 products (`mv_q8p`) beside the `mv_blocks` ones.
   `docs/SETTINGS.md` rows: `SAGUARO_IK2_RDNA_PF` (2, on under HIP), `SAGUARO_IK2_RDNA_PF_Q` (9),
   `SAGUARO_IK2_RDNA_AT` (1, on under HIP), `SAGUARO_IK2_RDNA_IQ_ROWS`, `SAGUARO_IK2_RDNA_RG` (the two
   prerequisites' switches, documented here as this run lands them), `SAGUARO_IK2_WIN_PROF` (off).

All env switches carry this tree's `SAGUARO_IK2_*` names (the plan's rule); the test-only knobs follow the same
rule (`SAGUARO_IK2_RP_*`, `SAGUARO_IK2_RQ_*`, `SAGUARO_IK2_RA_*`), matching `ik2_kernels_test`'s existing
`SAGUARO_IK2_TEST_*` style. Internal macro names (IK2_RQ_GU, IK2_RG_GU) keep upstream's, as the tree's
IK2_LAUNCH_QF / IK2_WIN_LAUNCH do. `serve/qfn_engine.py` untouched (not needed).

## Files

- `src/ik2/ik2_rdna.inc` (IQ expert kernels, rm_launch / rm_row_bytes, pf / at includes + hooks)
- `src/ik2/ik2_rdna_iq.inc`, `src/ik2/ik2_rdna_pf.inc`, `src/ik2/ik2_rdna_rg.inc`, `src/ik2/ik2_rdna_at.inc` (new)
- `src/ik2/ik2_kernels.cu` (ld4u / ld2u, iq2xxs_grid_at / iq2xs_grid_at, the six dispatch hooks)
- `src/ik2/ik2_kernels.cuh` (kRdnaF16Rows, experts_rdna_tile_rows / _pf_set / _iq_set, attn_flash_rdna_set)
- `src/ik2/ik2_main.cu` (run_prefill_moe's tile rows, the WIN_PROF knob)
- `tests/ik2_rdna_iq_test.cu`, `tests/ik2_rdna_pf_test.cu`, `tests/ik2_rdna_at_test.cu` (new)
- `CMakeLists.txt` (the three test targets under `if(_ik2_hip)`, with add_test + TIMEOUT 900)
- `docs/SETTINGS.md` (the six rows above)

## Tests run here, and their results (CPU-only, one at a time)

This host (mangonel) has nvcc 13.1 but **no ROCm / hipcc**, so the plan's "HIP build of saguaro-ik2 + both tests
compile" and the card runs cannot happen here - they are the manager's batch below. What ran:

- **CUDA sm_75 build (the plan's gate), fresh build dir, nice -n 19:**
  `cmake -B scratch/build-cuda-sm75 -S . -GNinja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75` then
  `nice -n 19 ninja -C scratch/build-cuda-sm75 -j 8 ik2_kernels saguaro-ik2` - **rc 0, 0 errors**; `libik2_kernels.a`
  and the `saguaro-ik2` binary link (the HIP-only test targets are not in a CUDA build, as intended). Warnings: the
  file's pre-existing unused-symbol set plus **four new #177-D unused-function warnings** for `ld4u` / `ld2u` /
  `iq2xxs_grid_at` / `iq2xs_grid_at` (their only users are the HIP-only .inc files; the same kind as the file's
  pre-existing `q2_dot4` / `fp4_dot4` / `kFaRawQ4`; MAYA_WERROR is off). One build resumption after an external
  interrupt at 55/61 (ninja incremental; finished clean).
- **nvcc single-file checks of `src/ik2/ik2_kernels.cu`** (which pulls in all four .inc files through its
  MAYA_USE_HIP include): plain CUDA - clean (the warnings above). With `-DMAYA_USE_HIP` (the guards' smoke pass,
  the house substitute for a HIP syntax check on a ROCm-less host) - **the same 5 pre-existing errors at the
  baseline (HEAD) and at every step's tree, none new**: the float16 `__builtin_bit_cast` arithmetic at
  ik2_kernels.cu:209/212 and `cudaDeviceProp::gcnArchName` in `rdna_wmma_gpu` - both ROCm-clang-only code that
  nvcc cannot compile, in regions this run does not touch. The smoke pass parses past them into the .inc files
  (the baseline's error sits inside ik2_rdna.inc), so the new code's HIP-side syntax is covered as far as nvcc can
  see it.
- **The three new test files compiled standalone** with `nvcc -std=c++20 -arch=sm_75 -DMAYA_USE_HIP` (the
  declarations they need are the .cuh's MAYA_USE_HIP ones): all three **rc 0, no warnings** - after the pf test's
  inherited broken string literal was fixed (see step 1 above).
- **House static gates:** `python tools/check_hip_compat.py` rc 0 (every CUDA name the HIP build compiles mapped,
  no void* arithmetic); `python tools/check_pre75.py` rc 0 (176 sources); `python tools/saguaro/rename_upstream.py
  --check` rc 0 (the rename layer applied - the SAGUARO_* naming holds).
- No pytest module was run: the plan names none ("Tests: HIP build of saguaro-ik2 + both tests compile; CUDA sm_75
  build unchanged"), and the rule is to run only the plan's named modules. `tools/test_settings_doc.py` is the
  house check for a SETTINGS.md edit if the manager wants it (the rows were matched to the table's format by eye).

## The manager's card batch (mortar; the plan's "both tests; 8K / 32K read tok/s on vs =0; greedy 256 identical
## (else KL)", est 5-6 h)

Nothing here touches a GPU from this worktree; every command below runs on mortar with its AMD card
(the RX 9070 XT / gfx1201 the tree's AMD docs name; arch flags adjusted to the card actually there).

1. **The HIP build + the tests compiling** (the plan's named test, impossible on this ROCm-less host):
   ```
   cmake -B scratch/build-hip -S . -GNinja -DCMAKE_BUILD_TYPE=Release \
       -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON \
       -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/bin/hipcc \
       -DCMAKE_PREFIX_PATH=/opt/rocm -DMAYA_GGML_DIR=<the setup's llama.cpp dir>
   nice -n 19 ninja -C scratch/build-hip -j 4 ik2_kernels saguaro-ik2 \
       ik2_rdna_iq_test ik2_rdna_pf_test ik2_rdna_at_test
   ```
   (the setup's own HIP recipe - saguaro.py's `compile_engine_hip` - writes the same configure lines; this lists
   them explicitly so the three test targets are named. With `-DMAYA_BUILD_TESTS=OFF`, as the setup passes, the
   ik2 test targets still build: they sit outside that guard.)
2. **The three tests on the card** (each exits non-zero on any differing bit):
   ```
   ./scratch/build-hip/ik2_rdna_iq_test    # expect: "ik2_rdna_iq_test: every row the generic kernels' bits"
   ./scratch/build-hip/ik2_rdna_pf_test    # expect: "N of N cases the same bits" (types not this GPU's skip)
   ./scratch/build-hip/ik2_rdna_at_test    # expect: "N comparisons, 0 bad"
   ```
   Optional timings (the measurements the switches exist for):
   ```
   SAGUARO_IK2_RQ_TIME=1 ./scratch/build-hip/ik2_rdna_iq_test
   SAGUARO_IK2_RP_TIME=1 ./scratch/build-hip/ik2_rdna_pf_test
   SAGUARO_IK2_RP_TIME=1 SAGUARO_IK2_RP_SHAPE=1 ./scratch/build-hip/ik2_rdna_pf_test
   SAGUARO_IK2_RP_TIME=1 SAGUARO_IK2_RP_DENSE=1 ./scratch/build-hip/ik2_rdna_pf_test
   SAGUARO_IK2_RA_TIME=1 ./scratch/build-hip/ik2_rdna_at_test
   ```
3. **The engine A/B - 8K / 32K read tok/s on vs =0, greedy 256 identical (else KL)** (Inkling 2 Mini, the tree's
   default model `models/Inkling-2-Mini-UD-Q4_K_XL/...`; `<gpu>` = mortar's AMD card):
   ```
   tools/ik2/bench.py --gpus <gpu> --ctx 32768 --depths 0,8000,30000 --gen 256 --label rdna-on \
       --env SAGUARO_IK2_RDNA_PF=2 --env SAGUARO_IK2_RDNA_AT=1
   tools/ik2/bench.py --gpus <gpu> --ctx 32768 --depths 0,8000,30000 --gen 256 --label rdna-off \
       --env SAGUARO_IK2_RDNA_PF=0 --env SAGUARO_IK2_RDNA_AT=0 --env SAGUARO_IK2_RDNA_IQ_ROWS=0
   ```
   The reads at the 8K / 30K depths are the "8K / 32K read tok/s" figure (rdna-on against rdna-off; rdna-off is
   the pre-bl47 AMD behaviour: the old 32-row-tile kernel or none for IQ types, the one-head attention). The
   `--gen 256` greedy answers must be token-identical between the arms (upstream: pf "same sums to the bit", at
   "partials to the bit", iq / rg likewise - the plan says the card step verifies). If any token differs, the KL:
   ```
   tools/ik2/kl.py --gpus <gpu> --n 2000 --arm base: \
       --arm pf-off:SAGUARO_IK2_RDNA_PF=0 --arm at-off:SAGUARO_IK2_RDNA_AT=0 \
       --arm iq-rows-off:SAGUARO_IK2_RDNA_IQ_ROWS=0
   ```
   A `SAGUARO_IK2_WIN_PROF=1` short run may ride along: stderr gains a "window profile, width ..." line every 25
   windows (a measurement; the graph is not recorded for those windows).
4. **The real HIP syntax check** (ROCm host; this host has no ROCm):
   ```
   python tools/hip_syntax_check.py --rocm /opt/rocm --arch gfx1201
   ```
   (or narrowed: `... src/ik2/ik2_kernels.cu`; the tool's ik2 variants mirror the CMake HIP flags. The three test
   files are not in its list - step 1's build compiles them.)

## Open questions

1. **The bit-exactness is unverified here** - no GPU and no ROCm on mangonel. The pf / iq / rg "same sums to the
   bit" and at "partials to the bit" claims are upstream's measurements on a Radeon 8065S / an RDNA 3.5 integrated
   GPU; the card batch (above) is the first real compile-and-run of all four .inc files and the three tests in
   this tree. The pf test's inherited broken string literal (fixed as 4e8ad1025 fixed it) means upstream never
   compiled that file either.
2. **bl46's branch is empty** (`saguaro/q1-bl46-ik2-amd-decode-rows` sits at the base with no commits). Its
   upstream commit (d5f94bc20 + 376556acc's guard) is ported here as a named prerequisite of the plan. If bl46
   runs separately later, the two ports are the same content modulo the SAGUARO_* renames - drop one, or the merge
   is trivially resolvable.
3. **SAGUARO_IK2_RDNA_AT defaults ON (1)**, as the plan names and upstream ships. The separate unmerged u92b
   branch had flipped it OFF pending the RX 9070 XT A/B; if mortar's step-3 A/B shows the bias-first kernel
   regressing there, `SAGUARO_IK2_RDNA_AT=0` is the fallback (the SETTINGS.md row says the switch).
4. **On AMD, IQ-type prompt layers now take the RDNA expert path** (prerequisite A's `experts_rdna_available`
   returns true for IQ1_S / IQ2_XXS / ... with C, F % 256 == 0, where before it refused them and the engine used
   the generic path). That is upstream's intent (f5ced7d03's "faster prompt and block reads on AMD") and the tests
   hold the sums; it is an AMD-only behaviour change and the engine A/B covers it. `SAGUARO_IK2_RDNA_IQ=0` refuses
   the IQ types again.
5. **Four new unused-function warnings in the CUDA build** (the HIP-only helpers `ld4u` / `ld2u` /
   `iq2xxs_grid_at` / `iq2xs_grid_at`); left as upstream wrote them (wrapping them in a HIP guard would diverge
   from upstream and blind the smoke pass), the file already carries the same kind.
6. **The CHANGELOG line for 1.4 is not written** - the plan does not ask for one and the house puts it at merge.
7. **WIN_PROF's lap boundaries are adapted** to our `fast_block_launches` (no `two_mail_check` tail, no
   `off_fetch_copy` loop of a0a5d83f5's): lap 3 (the "router" figure) ends after our group_route calls, where
   upstream's ends after its fetch loop; the summary's labels are unchanged.
8. The plan's base reference (787351163) is stale against the branch point (52b91c6c8, saguaro/dev tip); every
   anchor it names was found as described, so nothing hinged on it.