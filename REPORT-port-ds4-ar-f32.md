# REPORT-port-ds4-ar-f32

**Task:** port-ds4-ar-f32 - DeepSeek's chunked prompt all-reduce silently FP16 (Maya #1609 + #1610 grid cap; up-maya-1209 #8).

**Verdict:** PORTED. #1609 (the correctness fix) and #1610 (the opt-in grid cap) are re-implemented in `src/ds4/ds4_kernels.cu`, credited in NOTICE.md and in the commit bodies, with one row in docs/SETTINGS.md and one line in CHANGELOG.md (1.3.6). The default configuration is bit-identical; only `SAGUARO_DS4_AR_F16=0` changes, and it changes toward more exactness - the exact FP32 the setting always promised. Verified CPU-only: the two GPU-less source gates pass and an sm_75 compile of the changed file is clean with zero new warnings. No GPU was run; the builds and the card runs are the manager's (section 5).

## 1. What changed

### #1609 - the exact-FP32 prompt-chunk all-reduce (the correctness fix)

A tensor-parallel group's (three members or more) prompt-chunk all-reduce goes through `allreduce_dma` (`src/ds4/ds4_kernels.cu:5566`), which reduced the chunk's rows over the copy engines. It always put the wire in FP16: `ar_to16_kernel` rounded every member's partial to FP16 (clamped to FP16's range) and the zero-copy sums (`ar_sum16_zc_kernel`) summed the FP16 partials - whatever `SAGUARO_DS4_AR_F16` said. The decode path did honour the setting: `allreduce`'s three-member-or-more reduce-scatter reads `SAGUARO_DS4_AR_F16` (`ds4_kernels.cu:5449-5457`) and picks `ar_rs_kernel` (exact FP32) when it is `0`. So the setting's exactness reached the decode but not the prompt - the "silently FP16" bug.

The fix, following #1609: `allreduce_dma` now reads `SAGUARO_DS4_AR_F16` (`ds4_kernels.cu:5588`), and when it is `0` routes to a new `allreduce_dma_f32` (`ds4_kernels.cu:5514`) - the same `kArPieces` schedule (this member's rows out on the D2H engine `aux->s2`; the sums and the gather read host memory by the SMs) with the partials and the sums as they are, in FP32 and in member order (`ar_rs_kernel`'s arithmetic):

- `ar_sum_zc_kernel` (`ds4_kernels.cu:3600`, new): sums a piece's slice - this member's own partial from `x`, the others' read in place from the host rows - in member order with `__fadd_rn`, and writes the sum to `x`.
- `ar_from_zc_kernel` (`ds4_kernels.cu:3620`, new): gathers the other slices' sums from `hsum` back into `x`.
- Past `SAGUARO_DS4_AR_ZC`'s members, or with no aux stream, it falls back to `allreduce` - the decode's kernel path, which under `=0` is `ar_rs_kernel` (FP32). So every member count gets the exact FP32 `=0` promises.

The FP32 wire needs no new buffers: `G.arb.data` / `G.arb.sums` are F32-sized already (`ds4_model.cu:5273` sets `stride = chunk * dim` floats a row; `:5294`/`:5296` map `nm*slots*stride` / `slots*stride` floats - the comment at `:5291` says "the members' F32 rows and the sums"). The FP16 path used half of each row; the FP32 path uses the whole row. A chunk's all-reduce is `n = T*dim` values (T at most chunk tokens), so `n <= chunk*dim = stride` and the FP32 wire fits. The cost is twice the bytes over PCIe (the SETTINGS.md row carries the upstream trade-off figures).

### #1610 - the opt-in grid cap (`SAGUARO_DS4_AR_ZC_BLOCKS`)

The zero-copy all-reduce kernels (the sums and the gather, which read host memory over PCIe) spend their time waiting on those loads; a full grid (1024 blocks) holds every SM and the compute it should overlap waits. #1610 adds `ar_zc_blocks()` (`ds4_kernels.cu:5502`), reading `SAGUARO_DS4_AR_ZC_BLOCKS` (1024 unless set - today's hardcoded value) and capping those kernels' grid. Each sum is its element's alone, so the bits are the same at any grid. Applied to:

- `allreduce_dma_f32`'s `ar_sum_zc_kernel` / `ar_from_zc_kernel` (the new FP32 path);
- `allreduce_dma`'s FP16 zero-copy kernels - `ar_sum16_zc_kernel` and `ar_from16_zc_kernel` in the pieces path, and `ar_sum16_zc_kernel` (via `nb`) and `ar_from16_zc_kernel` in the non-pieces path;
- `allreduce_host`'s gather (`ar_from16_zc_kernel`, in the stream-wait fallback and in the final loop).

The device-memory kernels (`ar_to16_kernel`, `ar_sum16_kernel`, `ar_from16_kernel` - device scratch, not PCIe) keep their grids; #1610 does not cap them.

## 2. Files changed

- `src/ds4/ds4_kernels.cu` - the code (+113/-7): the two new kernels, `ar_zc_blocks()`, `allreduce_dma_f32()`, the `SAGUARO_DS4_AR_F16=0` routing in `allreduce_dma` (the `ar_to16_kernel` launch moved below the new check), and the six grid-cap replacements.
- `docs/SETTINGS.md` - two rows (`SAGUARO_DS4_AR_F16`, `SAGUARO_DS4_AR_ZC_BLOCKS`) in the DeepSeek tensor-parallel table, beside `SAGUARO_DS4_AR2`/`AR2_DECODE`.
- `NOTICE.md` - a credit paragraph (Project Maya PR #1609 + #1610, TheOfficialAmos, MIT).
- `CHANGELOG.md` - one line under 1.3.6.

Commits on the base `39e2655b4f`: `4069c50467` (code), `1b7b5910c7` (SETTINGS.md), `1a5bedf5d6` (NOTICE.md), `825208a67c` (CHANGELOG). This report is force-added past the shared exclude that names it (the house way).

## 3. Exact results - does the output change?

- **Default (`SAGUARO_DS4_AR_F16` unset or on): bit-identical.** The FP16 wire is untouched - `ar_to16_kernel` still launches with the same arguments and is still the first kernel of `allreduce_dma`'s default path (the new `f32` check is a static lambda that reads the environment once and launches nothing when false; the grid caps default to 1024, the previous hardcoded value). The sums are the same FP16-rounded sums.
- **`SAGUARO_DS4_AR_F16=0`: the prompt chunk's sums change and become more exact.** They are now exact FP32 in member order instead of being silently rounded to FP16 - the exactness the setting promised, which the decode already did under `=0`; the prompt path now matches. Every member sums the same partials in the same order, so the members' copies of the stream stay equal. The host-summed path (`SAGUARO_DS4_AR_HOST`, five members or more) stays FP16, as before.
- **`SAGUARO_DS4_AR_ZC_BLOCKS` (any value): bit-identical** - a grid cap only.
- **The flow path is unaffected by the `=0` change:** `SAGUARO_DS4_FLOW_AR_DMA`'s `flow_ar_dma` is gated on `SAGUARO_DS4_AR_F16` being on (`ds4_model.cu:21573-21577`), so under `=0` the flow uses the kernel `allreduce` (`ar_rs_kernel`, FP32) and never reaches `allreduce_dma`. The FLOW_AR_DMA row's "Two members and `SAGUARO_DS4_AR_F16=0` are unchanged" stays accurate.

So, to the plan's question "report whether our current output changes (it should become more exact)": **the engine's default output does not change** (the FP16 wire is the documented, intended default for speed); **a `SAGUARO_DS4_AR_F16=0` deployment's output changes and becomes more exact** - the exact FP32 the setting promised. That is #1609's intended effect, and the only configuration whose bits move.

## 4. Tests run (CPU-only) and their results

The plan names no test module, and the change is GPU-only (kernels + the DMA path + grid caps; no CPU-side logic change - the `HostReducer`/`ar_host_sum` CPU path is untouched), so no CPU test module exercises it. What was run, all CPU-only, no GPU, no engine:

- `python3 tools/check_hip_compat.py` - **rc=0**: "every CUDA name and header the HIP build compiles has a mapping, no inline PTX, and no void* arithmetic". The new code adds no CUDA name the existing `allreduce_dma` does not already use (`cudaMemcpyAsync`, `cudaEventRecord`, `cudaStreamWaitEvent`, `cudaMemcpyDefault`).
- `python3 tools/check_pre75.py` - **rc=0**: 181 CUDA sources of the Pascal-tier engines read as the sm_61 pass sees them (saguaro-ds4 included); "every sm_70+ intrinsic sits in a guard the sm_61 pass does not compile". The new kernels add no sm_70+ intrinsic (`__fadd_rn`, plain loads, and `pdl_wait`/`pdl_trigger`, which compile to nothing below sm_90 and on HIP).
- **Compile check** - `nvcc -c src/ds4/ds4_kernels.cu -std=c++20 -arch=sm_75 -Iinclude -Isrc/ds4` (object only; no link, no run, no device): **rc=0**. Zero new warnings - the six `#177-D` "declared but never referenced" remarks (`mma_ldsm_x4`, `mma_ldsm_x4_t`, `mma_bf16`, `split_bf16x2`, `NW` twice) are pre-existing in the untouched WMMA/mma helpers, confirmed by compiling the base file (`git show HEAD^:src/ds4/ds4_kernels.cu`) and getting an identical warned-symbol set. The object carries `ar_sum_zc_kernel`, `ar_from_zc_kernel`, `ar_zc_blocks` and `allreduce_dma_f32` (checked with `nm`). CUDA 13.1 dropped offline Pascal (sm_61) support, so the sm_61 compile is the manager's (CUDA 12.x); `check_pre75.py` covers the Pascal tier at source level.
- `tools/test_settings_doc.py` was **not** run (the plan names no test module). Its scope was checked statically and does not cover these rows: it verifies (a) settings serve/ and saguaro.py read are documented, and (b) its hand-curated `ENGINE_CHECKED` list is read and documented - and `ENGINE_CHECKED` carries no DS4 AR setting (AR2, AR_F16, AR_ZC, AR_DMA, AR_HOST are all absent). `SAGUARO_DS4_AR_F16`/`_ZC_BLOCKS` are engine (C++) settings, so the two added rows are neutral to it.

## 5. GPU tests left to the manager (none run here)

No GPU, no engine, no nvidia-smi was used. The manager's list:

- **Builds:** maya-ds4 (saguaro-ds4) for CUDA (sm_75 T4, sm_70 Volta, and sm_61 Pascal - CUDA 12.x, since 13.1 dropped offline Pascal) and HIP (gfx1201). The changed file's sm_75 compile is green here; the full multi-arch and HIP builds are the manager's.
- **The fix on a TP3+ group:** a prompt run with `SAGUARO_DS4_AR_F16=0` (the FP32 prompt path) - confirm the sums and the prompt-read rate (twice the wire bytes against FP16); and the default (`AR_F16` on) before vs after this change - the output should be **bit-identical** (the regression gate).
- **The grid cap:** `SAGUARO_DS4_AR_ZC_BLOCKS` at a few values (e.g. 4, 64, 1024) with `AR_F16=0` - bit-identical output, and the prompt-read rate on our links (the upstream figures are CMP 170HX / PCIe Gen2; a T4 is Gen3).
- **The all-reduce test programs** (per docs/design/arch14/gpuless-ci.md section 2.7 these are orphaned GPU tests run by hand on card boxes): `tests/ds4_allreduce_dma.cu`, `tests/ds4_ar_latency.cu`, `tests/ds4_gguf_test.cu --ar <GPU> <GPU>` (checks the all-reduces against the host's sums on two GPUs), and `tests/ds4_peer_allreduce_test.cu` (the peer all-reduce, `DS4_CUDA_PEER_AR`).

## 6. Open questions

1. PR #1609/#1610 are **OPEN** upstream (mw00/project-maya). This port is from the fetched diffs (`scratch/pr1609.diff`, `scratch/pr1610.diff`); if they merge or rebase, re-diff to confirm the port still matches.
2. The SETTINGS.md performance figures are the upstream reference measurements (4x CMP 170HX, PCIe Gen2), kept and attributed as such; our hardware (T4 PCIe Gen3, RX 9070 XT, P40) is unmeasured for this change - the manager's card runs give our numbers.
3. `CHANGELOG.md` carries a pre-existing duplicate empty `### Saguaro 1.3.6 (unreleased)` heading (line 27, from the base commit `39e2655b4f`). Left untouched (out of scope - the plan asked for one line, not a CHANGELOG cleanup); the manager may want to drop it.
4. Whether to add `SAGUARO_DS4_AR_F16` / `SAGUARO_DS4_AR_ZC_BLOCKS` to `tools/test_settings_doc.py`'s `ENGINE_CHECKED` list. Left out, consistent with the other DS4 AR settings (none are in the list).

## 7. Boundaries and hygiene

- **No GPU:** nothing ran on a card; no engine, no nvidia-smi, no CUDA/HIP test binary. `nvcc -c` compiles to an object (no device use); the source gates read sources only.
- **Source fetching:** the two PR diffs were fetched with `gh pr diff -R mw00/project-maya` (the plan's own instruction; a public GitHub PR read, the one network operation), written to gitignored `scratch/`. `REPORT-up-maya-1209.md` (#8) was recovered from this repo's git history (`git show 4a6abef91c:REPORT-up-maya-1209.md`), **not** from `/data/llm/saguaro-dev-merge` (the plan named it as the source, but it is outside the worktree and off-limits under the run rules). No path outside the worktree was read, listed or written as user data; the compilers and interpreters used (`nvcc` under /usr/local/cuda, `python3`, `g++`) are system tools, as the plan's "build GPU code" and the run's Python exception contemplate. The shared `info/exclude` was queried through `git check-ignore`, not read.
- **serve/qfn_engine.py:** untouched (the change is in src/ds4/, not engines/qfn/ or serve/); the generated-file rule and `tools/saguaro/extract_qfn_engine.py` are moot here.
- **Commits:** four named-path commits plus this report, each a `git add` of the one file it changes (no `git add -A`); the report is force-added (`git add -f`) past the shared exclude that names it, the house way. No Co-Authored-By / Claude-Session / Assisted-by lines. No sub-agents, no git stash, no pkill/pgrep -f. Temp files and command output stayed under gitignored `scratch/` (the large `.o` files were removed after the compile check).