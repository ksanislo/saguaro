# REPORT-qe5-deltanet-conv-fuse

The task (PLAN-qe5-deltanet-conv-fuse.md, from the k5 QEngine survey's idea 6): fuse the DeltaNet causal
conv into the in-projection kernel in QFN decode - fewer launches (~70-100 us a step on T4 per the survey),
exact (same sums) or a shown bitwise check, CUDA + HIP, behind a `SAGUARO_*` setting with a SETTINGS.md row
and CPU unit tests, built at CUDA sm_75 at `nice -n 19`, no GPU runs anywhere.

Done in five commits on `saguaro/q1-qe5-deltanet-conv-fuse` (base `ee4a813bb`):

| commit | what |
|---|---|
| `bc5e631b4` | step 1: `SURVEY.md` - the survey read back out of this repo's own history (`68d33f147`), the plan's source path being outside the worktree, byte for byte as qe1/qe3 did |
| `3013b9ce2` | step 2: the fused kernel + the shared expressions + the CPU test |
| `5b33ed4a9` | step 3: the `gdn_layer` wiring + the `fusions_parity` GPU checks and bench |
| `fa1c23184` | step 4: the `docs/SETTINGS.md` row |
| (this one) | step 5: the report |

## What was built

**The fusion.** The legacy decode path ran the GDN conv in three launches after the qkv GEMV:
`gdn_conv_kernel` read `b.qkv` back and wrote `b.conv_out`, a DtoD copy moved it to `b.h`, and
`silu_kernel` passed over `b.h` (`engines/qfn/src/core/layer.cpp`, steps 2-3 of `gdn_layer`). None of
`b.qkv`, `b.conv_out` or the copy is visible outside that sequence - `b.h` is the only thing the next
stage reads. Now one kernel does the GEMV and the conv:

- `engines/qfn/src/kernels/cuda/gdn_conv_fuse.cu` - `qkv_conv_kernel`: one warp per output channel
  accumulates the qkv row with the SAME warp-collective row function its standalone GEMV uses
  (`row_s_q8` / `row_s2_q8` from `strata/kernels/s_rowdev.cuh`, the `s_gemv_pair.cu` arrangement), and
  lane 0 applies the causal conv step and the SiLU to the register value before the one store into
  `b.h`. The conv is per-channel and touches only this row's value and this row's state, so it rides
  along for free. The entry `gdn_qkv_conv_silu` validates the form and shapes and returns false -
  never fails - when anything is outside the warp-per-row contract, so the caller keeps its unfused
  sequence; a launch failure is fatal, as every launcher here treats it. One start-up line
  (`saguaro gdn-conv-fuse: ...`) when it took effect, the `attn-v3`/`pattn` pattern.
- `engines/qfn/include/strata/kernels/gdn_conv_dev.cuh` - the conv step (`gdn_conv_tap`) and the SiLU
  (`silu_f32`), ONE copy each of the standalone kernels' expressions, host-portable (the
  `bf16_bits.hpp` `STRATA_GDN_CONV_HD` macro) so the CPU test runs them.
- `engines/qfn/include/strata/kernels/gdn_conv_fuse.hpp` - the `SAGUARO_GDN_CONV_FUSE` reader (opt-in,
  the `fuse_decode.hpp` pattern) and the entry's declaration.
- `engines/qfn/src/core/layer.cpp` - the wiring: `fused_pre` is computed first (it only reads globals),
  then the fusion is tried when and only when the setting is on, the path is legacy (no `fused_pre`, no
  `native_gdn`, no `native_data` weight). On decline or off, the old sequence runs unchanged.
- `engines/qfn/bench/micro/fusions_parity.cu` - `check_gdn_conv_fuse` (four side kinds, three steps,
  output AND slid conv state, memcmp) and a bench block at the decode shapes.
- `engines/qfn/src/kernels/gdn_conv_fuse_test.cpp` - the CPU unit test (registered beside
  `bf16_bits_test`).
- `docs/SETTINGS.md` - the row in the Qwen3.8-Flash-Next table (the Qwen4 section carries every row of
  it as it is), off by default, placed where qe7's kernel-switch rows go.

## Exactness - why it is bitwise, and the checks that pin it

The claim rests on four legs, each pinned by a test:

1. **The rows.** Each output row is accumulated by the same row function the standalone GEMV kernel
   uses - `s_rowdev.cuh`'s `row_s_q8<CB, Q8K>` / `row_s2_q8`, verbatim copies that `fusions_parity`'s
   existing `check_dual_gemv` already pins for S4 (and, new here, the S2 side pins `row_s2_q8` against
   `s2_gemv_q8` for the first time: `gemv_dispatch` refuses code_bits 2, so nothing else in the file
   exercised the S2 row copy).
2. **The conv.** `gdn_conv_tap` is `gdn_conv_kernel`'s body verbatim - same accumulation order
   (`acc += st[i]*w[i]` over the history, then `x*w[dc-1]`), same slide, same channel-major state and
   GGML-native weight layouts. The pinned CPU test additionally checks the tap order and the slide
   direction WITHOUT the transcription (a two-step hand-computed case), so a wrong direction fails even
   if the transcription and the copy drifted together.
3. **The SiLU.** `silu_f32` is `silu_kernel`'s expression verbatim - DOUBLE then cast (`v / (1 + exp(-v))`
   in double), because the reference's `np.exp` on an f32 array is computed to f32 precision by a
   different algorithm than `expf` and the reference is the oracle. The test proves the double form is
   not vacuously equal to the float form: 230,313 of 1,000,000 deterministic samples differ in the last
   bits, so any drift to a float expression fails the test.
4. **Store/load.** A float store/load is lossless, so computing the conv from the register value is
   what the three-kernel pipeline computed from memory (the `s_gemv_pair.cu` argument, unchanged).

Compile-flag identity is part of the argument: `gdn.cu`, `s_gemv.cu`, `s2_gemv_q8.cu`, `elementwise.cu`
and the new `gdn_conv_fuse.cu` all build with the same flags (no `--use_fast_math` on any of them - only
the `native_*` files carry it), and the two expressions have no contractible mul+add pair that could
differ under `-ffp-contract` (HIP gives `elementwise.cu` `-ffp-contract=off`; the silu expression is
`exp`, an add and a divide, and the conv's `acc += st[i]*w[i]` contracts identically in both files
because both compile with the same default). `check_hip_compat` passes over the new files.

The GPU-side check (`fusions_parity`, the manager's to run) compares fused vs unfused with **memcmp** -
not `==`: the silu of a small negative value can be -0.0, and a sign-of-zero difference is exactly what
"bitwise" has to mean here. It runs three steps against the same weights (the conv state slides, so a
wrong slide direction or a state-layout mismatch fails on step 2), at the decode shapes (n_in 2560,
n_out C 10240, d_conv 4), on all four side kinds the pack's `attn_qkv` uses: Q8_K+S4+offset (Q4_K-ish),
Q8_K+S4+IQ4NL (IQ4_XS-ish), Q8_0+S8+offset, and S2. The unfused side is the standalone sequence
dispatched the way `gemv_quantized` dispatches it (`s2_gemv_q8` / `s_gemv_q8k_split` /
`s_gemv_q8_0_split`, then `gdn_conv_step`, then `silu_inplace`; the engine's DtoD copy is lossless and
omitted, as the check's comment says).

## Scope - what the fusion covers and what it deliberately does not

- **Covered:** the legacy (non-native) decode path's `gdn_layer` - the one-token step solo sessions and
  batch slot steps take through `block_layer_pre`. Per GDN layer per step: one launch where there were
  three (GEMV+conv+silu fused; the DtoD copy gone with the conv), one read of the activation where
  there were two, and `b.qkv` / `b.conv_out` never materialised.
- **Not covered, by design:** the native/BF16 projections and the `fused_pre` / `native_gdn` paths
  (they already fuse conv+SiLU+norms into one launch - fusing conv alone there would COST a launch);
  the batch/verify window path (`verify.cpp`'s `record_window` has its own conv - `gdn_conv_l2_multi`,
  `gdn_conv_ab_multi`, `gdn_conv_commit` - and its own fusion, `SAGUARO_FUSE_CONVAB`, measured -0.3% on
  gfx1201). With `--spec` on (the setups' default), draft verification steps run through the window
  path, so an n4 A/B reads with that split in mind: the fusion's share there is the one-token step
  portion. A window-path conv fusion is a follow-up candidate if the A/B shows the window dominates.
- **Untouched references:** the standalone kernels (`gdn.cu`, `elementwise.cu`, `s_gemv.cu`,
  `s2_gemv_q8.cu`) are not modified - they remain the reference the fused copies are checked against,
  the house pattern. `gdn_parity` and the per-kernel parity tests therefore still test what they always
  did.
- The Metal engine (`engines/qfn/metal/`) is untouched: the plan's scope is "QFN CUDA + HIP"; the survey
  listed Metal as a place the idea would help more, which is a note for later, not work done here.

## What was run here (CPU only, per the run rules)

- **`gdn_conv_fuse_test`** (the plan's named CPU module): OK - dc 2/3/4/5, 8 steps x 512 channels,
  output AND slid conv state bitwise identical to the transcribed standalone sequence; tap order and
  slide direction pinned without the transcription; silu sensitivity 230313/1e6. Run twice: standalone
  `g++ -std=c++20 -O2 -Wall -Wextra` and the CMake-registered binary
  (`scratch/build-qe5/gdn_conv_fuse_test`), both exit 0.
- **`test_settings_doc`**: 5 OK (the new row's shape; the setting is engine-read, and the checked
  `ENGINE_CHECKED` list is the R3 audit's curated one - qe7's two split-K settings are not on it either,
  precedent followed).
- **`tools/check_hip_compat.py`**: rc 0 - every CUDA name the HIP build compiles has a mapping, no
  inline PTX, no `void*` arithmetic (the new files use only names existing kernels already use).
- **`tools/check_pre75.py`**: rc 0 over 178 CUDA sources - the new kernel is pure SIMT FP32 with
  shuffles and shared memory, nothing sm_70+, so the P40 (sm_61) tier is covered by the scan; the real
  sm_61 build stays the manager's.
- **`g++ -fsyntax-only -std=c++20`** on the changed `layer.cpp`: clean.
- **Standalone nvcc compiles** at sm_75 (nvcc 13.1, `/usr/local/cuda/bin/nvcc`, `-O2 -Wall`, and
  `-Wextra` for the test): zero warnings from `gdn_conv_fuse.cu`, `fusions_parity.cu`,
  `gdn_conv_fuse_test.cpp`.
- **The full sm_75 build** at `nice -n 19`, qe1's recipe: the pinned ggml shallow-fetched into
  `scratch/llama.cpp` (`3cf03257f...`, `third_party/ggml/VERSION.txt`'s pin), then
  `cmake -S engines/qfn -B scratch/build-qe5 -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
  -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_GGML_DIR=$PWD/scratch/llama.cpp -DSAGUARO_ISA_FLOOR=avx` and
  `ninja -k 0`. Result: **`saguaro-qfn` linked (112 MB ELF)**, `libstrata_kernels.a` (54.7 MB),
  `libstrata_engine.a`, `fusions_parity` and `gdn_conv_fuse_test` all built; 285 warnings in the log,
  all pre-existing (the changed files contribute none - the `layer.cpp` warnings at 608/3270/3341/3633/
  3783 are the base's own dense-line code, e.g. `moe_layer`'s, present at the base commit too; qe1's
  build reported the same class, 270).

**The seven failed link targets are pre-existing and not this task's.** `prefill_fused_moe_test`,
`prefill_fused_iq_test`, `prefill_mmq_scatter_test`, `prefill_mmq_kquant_test`, `mmq_expert_bench`,
`mmq_qwen4_parity`, `mmq_nvfp4_parity` all fail with `undefined reference to cublasGetStatusString`
from members of the VENDORED `libstrata_mmq.a` (`moe_mmq.cu.o`, `ggml_cuda_host.cu.o`, `quantize.cu.o`,
`mmq-instance-*.cu.o`): their link lines (`engines/qfn/CMakeLists.txt:2122` and friends) carry
`strata_mmq ggml-base cudart` and no cublas, while the vendored lib's ggml-cuda error-string code
references `cublasGetStatusString`. Nothing in this diff touches `strata_mmq`, its sources, its link
libraries or anything cublas-related; qe1's 186-step build did not include these targets, and qe7's
report documents the same vendored-strata_mmq link situation on this shared host, left to the manager's
build. The first ninja run (without `-k 0`) stopped scheduling after them, before archiving
`libstrata_kernels.a`; the `-k 0` resume completed everything else, which is how the engine link above
was obtained. A one-line fix (add `CUDA::cublas` to those test link lines, or guard the error string)
would be its own ticket.

## The manager's GPU list (not run here - no GPU runs anywhere)

1. **`fusions_parity`** on T4 (sm_75), P40 (sm_61, pre-75 build) and the RX 9070 XT (HIP build): the
   four new `gdn_qkv_conv_silu (...)` lines and every existing line must print "bitwise identical",
   exit 0.
2. **`fusions_parity --bench`**: the new `gdn qkv in-proj + conv + silu  (C=10240)` line - the
   fused-vs-legacy timing (four launches vs one) at the decode shapes, for the on/off decision.
3. **Engine A/B, solo, T4 + P40**: step time with `SAGUARO_GDN_CONV_FUSE=0` vs `=1`; the greedy-token
   identity gate (bitwise construction predicts identical tokens - that is the point of the setting);
   the engine log must carry `saguaro gdn-conv-fuse:` when `=1` and nothing when `=0`.
4. **Engine A/B, n4**: same, read with the window-path split above (`--spec 3` routes draft
   verification through the unfused window conv; the fusion covers the one-token steps).
5. **RX 9070 XT**: `tools/hip_syntax_check.py`, then the build, `fusions_parity` and the A/B. The HIP
   compile of the new kernel is expected to be clean by construction (only mapped names, only
   expressions existing HIP-compiled kernels already use), but the card is the proof.
6. **The untouched references** (`gdn_parity`, `elementwise_parity`, `s_gemv_parity`,
   `s_gemv_q8k_parity`, `s2_gemv_q8_parity`) should stay green - they test the standalone kernels the
   fusion was checked against, and nothing here modified them.

## Open questions / follow-ups

- Whether the window path's conv (`gdn_conv_l2_multi` et al.) is worth the same fusion - only the n4 A/B
  can say how much of an n4 step the window path owns.
- The standalone `gdn_conv_kernel`'s latent `d_conv == 1` bug (it reads `st[-1]`): documented in the
  fused kernel's comment, NOT reproduced there (the entry declines `d_conv < 2`) and not fixed here -
  no artifact this repo knows uses `d_conv != 4`, and fixing the standalone kernel would move the
  reference the parity tests pin.
- The pre-existing mmq test link failure (cublas) - its own ticket, as above.
- The setting ships OFF with the measurement note the plan asked for: the survey's estimate is ~70-100
  us a step on T4 (36 GDN layers x ~2-3 us a launch), relatively more on P40 and HIP where launch cost
  weighs more; the card A/B is what turns a card on, and the row says so.

## License and attribution

No QEngine code was copied: the fusion is re-stated from this tree's own kernels (`s_rowdev.cuh`,
`gdn.cu`, `elementwise.cu`) following the survey's description, so no MIT notice travels (the survey's
own note, carried in the step-1 commit). No attribution lines in any commit or file. Build and test
artifacts live in `scratch/` (gitignored): `scratch/llama.cpp` (the pinned ggml), `scratch/build-qe5`,
the two build logs and the standalone test binary.