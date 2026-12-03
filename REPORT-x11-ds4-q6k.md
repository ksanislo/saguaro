# REPORT-x11-ds4-q6k - tuned sm_75 Q6_K mat-vec + the Q6_K-dense requant recipe

Branch `saguaro/q1-x11-ds4-q6k`, base dev `63c8b66cc`. Eight commits, one per plan step (plus two follow-ups the
debugging found). No GPU was touched: nothing was run that loads a card, and this sandbox has no CUDA/ROCm toolchain
(`which nvcc` / `hipcc` find nothing), so the `.cu` files are off-card-verified as far as a host compiler allows and
every GPU build/run is on the manager's list below. No serve / engine-bridge file changed, so no
`tools/saguaro/extract_qfn_engine.py` re-extraction is owed (ds4 engine, not qfn).

## What changed

**1. `src/ds4/ds4_q6k_mmv.hpp` (new, c036000ed + 3c5aa0914).** The tuned mat-vec's arithmetic as one host+device
header (the ds4_q6k.cuh pattern: the device kernel and the CPU test read the same definitions). The insight that
makes the tuning free of any bit change: in the generic GEMV a lane owns the 32-value sub-blocks
`kb = lane + 32t`, and for Q6_K that pins `kb & 7`, the quarter, the funnel shift (four superblocks step 840 bytes,
a multiple of 4) and the scale pair - every one of them re-computed per sub-block by `decode<kQ6_K>` today (its
18 window loads are fine, but the two align-and-shift address setups and the `(kb >> 3) * 210` multiply per
iteration are the loop-variant ALU that binds the T4's unpack). `q6k_sub_generic` keeps the generic body as the
reference; `Q6kLane` + `q6k_sub_tuned` walk the invariant state; `q6k_sub_dot` is `sub_dot`'s Q6_K case verbatim
(`__dp4a` chain, the explicit `d * (s0 lo + s1 hi)` multiply - `__fmul_rn` on device, `*` with
`-ffp-contract=off` on host - the `fmaf` step); `q6k_row` runs a whole warp's row - lane walk, xor butterfly
16/8/4/2/1, alpha and bias - for both bodies. The reads' envelope is unchanged (windows end at the block's own
scales; the only out-of-block word is the window's first, the generic kernel's documented read).

**2. `tests/ds4_q6k_mmv_test.cpp` (new, e54ae45ec).** The CPU pin (no GPU, no model, no ggml): codes/scales/block
scale bit-identical between the two bodies over random-bit and edge blocks (zero `d`, subnormal `d`, the
±127/−128 scales, all-0/all-63 codes) at every row misalignment; the sub-block codes decoded per value against
ggml's `dequantize_row_q6_K` order as `q6k_values` computes it; whole rows tuned-vs-generic bit for bit and
against the engine's own host rule (`ds4_model.cu`'s `shared_host`: int8 input against the ggml-decoded values,
doubles) within the accumulation's rounding; the lane invariants.

**3. `src/ds4/ds4_iq.cu` + `ds4_iq.cuh` (720aa0826, a404a7ade).** `q6k_mmv_kernel<NC, R, PK>`: mv_kernel's shape
(same lanes/accumulators/reduction/write, so bit-identical by construction and by the test's pin) with the
`Q6kLane` decode, no codebook barrier, no dispatch. `mv_nc`'s `MVL_` takes it for `kQ6_K` jobs at `R <= 2` when
`SAGUARO_DS4_Q6K_MMV=1` (alias `DS4_Q6K_MMV`, read once like every knob here; default off, and off means one env
bool test and no other added instruction). INFO: a first-launch stderr line naming the switch, a launch/job summary
every 8192 launches, and public `iq::q6k_mmv_enabled()` / `iq::q6k_mmv_taken()` - `taken() > 0` proves the kernel
ran. `iq::set_q6k_mmv(1/0/-1)` is the bench's override over the environment (the `set_persist` pattern).

**4. `tests/ds4_q6k_mmv_bench.cu` (new, a404a7ade) + CMake.** The card bench (needs a GPU, no model, built by
name): dense Q6_K GEMVs of k x n through `iq::mv` both arms - whole output bit-for-bit between the arms, then
us-a-column and GiB/s at 1 and 2 activations, interleaved and order-rotated, plus the counter's proof. CMake:
`ds4_q6k_mmv_test` as a ctest (host-only, `-ffp-contract=off`, MSVC `/fp:strict`) and the bench
`EXCLUDE_FROM_ALL` (links `maya_mmq` on HIP, as `ds4_gguf_test`).

**5. `tools/ds4/requant_q6k.py` (new, c35a45d91 + e6708b1e7).** The requant recipe as a script: a GGUF's dense
matrices (default `blk.N.attn_*`, `blk.N.ffn.shared_experts.*`, `output(.weight)`; `--match` to choose) in Q8_0 /
BF16 / F16 / F32 rewritten as ggml Q6_K (6.5625 bits a value: two thirds of BF16's bytes, the resolution carried
by the per-16 int8 sub-scales). Recipe: `d = F16(amax/63)`, `s = clamp(ceil(group_absmax / (31 d)), 0, 127)`
(the ceil never clips a group), `q = clamp(round(x/(d s)) + 32, 0, 63)`; `--imatrix` (llama.cpp `.imatrix`, one
importance per input value) sweeps `amax * 0.80..1.05` and keeps the least importance-weighted squared error.
Unchosen tensors and the metadata KVs are copied byte-identically (raw KV slice), alignment honoured, offsets
recomputed; the output is a normal GGUF the engine reads without any switch. It is the engine's own recipe, not a
llama-quantize bit-match - quality is the KL loop's call; numpy-only, vectorized per tensor.

**6. Docs (0a0f0582c).** `docs/SETTINGS.md` gets the `SAGUARO_DS4_Q6K_MMV` row in the dense-GEMV block; the 1.2.9
CHANGELOG draft gets its bullet.

## Files

    src/ds4/ds4_q6k_mmv.hpp          new
    src/ds4/ds4_iq.cu                kernel, switch, counters, MVL_ dispatch, includes
    src/ds4/ds4_iq.cuh               set_q6k_mmv / q6k_mmv_enabled / q6k_mmv_taken declarations
    tests/ds4_q6k_mmv_test.cpp       new (CPU bit-exactness)
    tests/ds4_q6k_mmv_bench.cu       new (GPU bench, built by name)
    CMakeLists.txt                   the two targets (+ ctest)
    tools/ds4/requant_q6k.py         new (recipe + self-test)
    docs/SETTINGS.md                 the switch row
    CHANGELOG.md                     the 1.2.9 draft bullet

## Tests run here (all CPU, one module at a time)

- `tests/ds4_q6k_mmv_test.cpp` built `g++ -std=c++17` and `-std=c++20`, `-O2 -ffp-contract=off -Wall -Wextra`
  (clean): **OK** - 1024 sub-blocks bit-identical (shifts 0/8/16/24 all exercised), 2304 ggml-order values,
  48 rows both bodies bit-identical and within tolerance of the double reference, invariants.
  `--bench`: generic 21.6 us vs tuned 19.1 us a row (CPU emulation, informational only).
- Stub harness (scratch, uncommitted): the inserted ds4_iq.cu block extracted verbatim compiles under g++ with
  CUDA stubs and the kernel templates instantiate; the counter/log path runs.
- `tools/ds4/requant_q6k.py --self-test`: **SELF-TEST PASS** (rms 2.84% plain / 2.48% imatrix, max 2.4% of absmax;
  Q6_K block sizes, copied-tensor and metadata byte-equality). `py_compile` clean.
- `tools/check_hip_compat.py .`: **exit 0** (its `<string>` SyntaxWarning predates this work: it prints with the
  new header moved aside). Device branches sit behind `__CUDA_ARCH__` / `__HIP_DEVICE_COMPILE__` like f16_bits'.
- `tools/check_pre75.py .`: **exit 0**, 167 Pascal-tier sources - the kernel adds only `__dp4a` /
  `__funnelshift_r` / `__fmul_rn` / `fmaf`, all sm_61-legal, so the P40 build gets the feature too.

## For the manager (GPU - not run here)

1. CUDA builds: sm_75 (T4) **and** sm_61 (P40) of `saguaro-ds4` (and any target compiling `ds4_iq.cu`);
   HIP build + `tools/hip_syntax_check.py` / `tools/test_hip_compat.py` (need the ROCm install).
2. ctest `ds4_q6k_mmv_test` under the real build (already passes standalone).
3. `build/ds4_q6k_mmv_bench 7168 2048` and `2048 7168` (shared w1/w3, w2) plus the attention shapes
   (`7168 7168`, `1536 7168` for kv), on the **T4** and the **P40**: require both arms bit-identical
   ("0 outputs differ"), `mmv launches taken: > 0`; record the us and GiB/s rows for SETTINGS.md.
4. With a Q6_K-dense pack (next step): run maya-ds4 on it, `SAGUARO_DS4_Q6K_MMV=1` vs unset - the two runs must
   give identical answers (the first-run INFO line and `q6k_mmv_taken()` prove the arm ran); then the usual
   card checks (pause/save_restore/elastic per the house list).
5. The 280 GB copy + `tools/ds4/requant_q6k.py` over the UD-IQ2_XXS GGUF's dense set (start with `--dry-run`),
   optionally with an imatrix from the calibration set; then the pack and a KL/needle eval of Q6_K-dense against
   the Q8_0-dense original (a model-content change, expected to cost quality slightly - the ledger's call), and
   tok/s A/B on the T4.
6. If the T4 shows no win but the P40 or another card does, the plan's rule applies: exact result, documented,
   default stays off, the row goes to FUTURE-IMPROVEMENTS' "may win on other cards".

## Design notes / off-card numbers

- Load count per sub-block is unchanged (18 words is near the floor for one 32-value quarter of a 2-aligned
  210-byte block); what the mmv removes is the per-iteration address arithmetic (one IMAD chain + two
  align/shift setups + the shift-amount computation), the codebook load/`__syncthreads`, and the dispatch
  branches - the loop-variant ALU the "unpack-bound" label points at. A whole-superblock staging (54 loads per
  8 sub-blocks instead of 144) cannot keep the bit-exact per-lane accumulator ownership without a cross-lane
  fp reshape, which is exactly what the plan forbids off the table; the shuffle/shared forms measured neutral
  to negative expectations on T4's pipes, so they were not built blind.
- Next lever if the bench shows the kernel still load-bound: the IQ1 `kAhead` early-load pattern applied to the
  9+9 window words (prefetch iteration t+1 before the dot of t) - kept out until numbers exist.
- CPU emulation of the two bodies runs at roughly the same speed here (the host compiler pipelines both alike);
  it is not evidence about the GPU, hence the bench tool.

## Open questions

- `docs/PERF-LEDGER.md` and `logs/strata/FUTURE-IMPROVEMENTS.md` do not exist in this worktree or its branch
  history (the plan points at them; `logs/` is gitignored and empty here). Nothing was read or updated there -
  the manager should carry the X11 rows into the main tree's copies (the same gap the n3/W1/X6 reports noted).
- Default flip policy: the SETTINGS row says "off (until the card test)"; who flips it if the T4 wins - bench
  numbers in, then a dev commit, or a release-note decision?
- Should `q6k_mmv_kernel` honour the build-time `DS4_IQ_Q6_LD2` knob (it hard-codes the funnel-shift window form,
  the CUDA default and the one the V100 fix chose)? Assumed fine for sm_61/sm_75.
- Imatrix source for the 280 GB run: reuse the existing DS4 calibration imatrix if one ships beside the model,
  or calibrate fresh? The sweep candidates (0.80..1.05) are hand-set; a KL eval across them is cheap to add if
  wanted.
- The bench times one job a launch; a real decode batches the layer's GEMVs (`mv` groups jobs), where R/PK
  choices differ - worth an `--arm njobs` pass before the flip decision.
