VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - nc-n0-7 (NemoChonk N0.7: the MoE library), tenth pass, at 9f86a67fb + reports

This is a self-review: the same agent wrote this run's fix (9f86a67fb). It covers the whole branch,
`git diff 16db01c3af..HEAD` (34 files +6036/-199, 37 commits, all by Ken Sanislo, 0 attribution trailers), against
PLAN-nc-n0-7.md including the MANAGER AMENDMENT (12-19), ref/PLAN-nemochonk.md's N0.7 row and
/data/llm/logs/opencode-dev/plans/q1/nc-n0-7/PLAN.md. It does not replace an independent review.

## Verdict

F1 is resolved. The amendment's Q2_K expert variant is implemented, and the CPU core now matches llama.cpp's
rows bit for bit: the decode, the Q8_K activation codes, and the generic vec_dot row, on weights quantised by
ggml. It is within 3e-8 of the runtime SIMD vec_dot. The per-layer mixed MXFP4 / Q2_K expert tensors take
their types per tensor from the GGUF, and a GGUF written in-test with mixed layers round-trips. The CUDA sm_75
build and the HIP gfx1201 syntax check are clean.

This pass found two real defects in the branch as it stood at 3d8c96ca9, and both are fixed in 9f86a67fb:

- **D1 (would have been FIX-FIRST): Q2_K and IQ3_S used the wrong activation rule.** They used Q8_0 per 32 values
  where llama.cpp uses Q8_K per 256. d57060b5b's tests compared the library only with itself, so they could not
  see this. ref.py carried the same error, so a real-weight Q2_K golden would have agreed with the wrong
  library. Fixed in the library (CPU and device) and in ref.py / gguf.py. The new ggml-linked ctest locks it.
- **D2 (would have been FIX-FIRST under the plan's "CUDA/HIP sources must compile"): the library's GPU target
  could not compile through CMake.** Its include path was wrong; every earlier nvcc check passed `-I models` by
  hand. Fixed, and verified by a real `-DMAYA_ENABLE_CUDA=ON` sm_75 CMake build. hip_syntax_check.py had the same
  gap: moe_buffers.cpp was "clean" because it compiled to an empty file. Fixed.

The rest is mergeable. The nits below are small and none blocks the merge.

## Nits

- **N4 (nit).** models/nemochonk/ref/ matches a .gitignore rule. The files already there are tracked, but a new
  file there needs `git add -f` (this run hit it for fixture.hpp). Re-include it next to `!/models/nemochonk/`
  when convenient.
- **N5 (nit).** The x86-only bit-exact leg of nemochonk_moe_ggml_test declares ggml-cpu's internal
  `ggml_vec_dot_*_generic` symbols. They exist on x86 in the pinned ggml (arch-fallback.h renames none of these
  four there), but a ggml bump could rename them, and the test would then fail at link time, loudly. On other
  arches the test uses only the public runtime vec_dot, with the bar.
- **N6 (info).** Dense Q2_K / IQ3_S (gate, latent, shexp) work on the CPU core, but the device's launch_dense
  refuses them with a loud throw. No published file has them dense: the Q2_K header lists attention / other
  tensors as Q8_0 / BF16 / F32.
- **N7 (info).** IQ3_S changed behaviour in this run: it now uses Q8_K activations, which is llama.cpp's rule.
  Its rows are bit-exact against ggml's generic row. There is still no real-weight golden (no published file
  carries IQ3_S experts).

## Plan conformance

| plan item | state |
|---|---|
| Licence D-043: llama.cpp MIT + our own DS4/QFN only | ok. The new code ports ggml-quants.c / ggml-cpu quants.c rows, and the tests link the pinned ggml. No Maya / peasantsmith source was read (grep clean). |
| Published GGUFs as offered, no requantizing (amendment: Q2_K replaces IQ2_M) | done: MXFP4 + Q8_0 / BF16 / F32 / F16 dense, Q2_K experts mixed per layer with MXFP4; IQ3_S kept |
| N0: CPU parity tests + fake backend, no runtime dependency, no GPU | done: parity 11514/0, ggml 325/0, fake 73/0. No GPU was used (CPU-only runs; the CUDA build was build-only). |
| CUDA compiles (nvcc sm_75) | done: CMake CUDA build rc 0 / 0 warnings; nvcc -Wall -Wextra 0/0 |
| HIP -fsyntax-only gfx1201 | done: 2 of 2 clean (moe_gpu.cu, moe_buffers.cpp with the GPU half on) |
| Library location, one CMake target, tests in ctest | done: models/nemochonk, nemochonk_moe; 5 nemochonk ctests |
| No SAGUARO_* knobs (CFG-2), minimal comments | ok (check_env_ban.py clean); the comments are on the long side but carry facts |
| REPORT-nc-n0-7.md + the card checks owed | REPORT (historical) + FIX-REPORT.md (current) |
| Feature OFF / no engine change | ok: no diff under src/ include/ serve/ engines/ |
| Amendment scope: IQ2_XXS / IQ3_XXS are a follow-up | respected: not implemented. Both are Q8_K types, so they slot into act_q8_K / wblock256. |

## Tests re-run by this review (logs scratch/n0-7-fixrun10/)

- nemochonk ctest label 5/5. Whole tree ctest, CPU build: 111/111.
- qfn ctest (engines/qfn standalone CPU build, scratch/build-qfn-cpu-n0-7): 132/134 pass; pool_tasks_test times out at its own 180 s limit (twice, once alone, with host load average 27-48 from other agents) and pool_cores_test fails its "workers on the topology's cores in order" check on this host. Both are CPU-pool tests in engines/qfn, which this branch does not touch (0-line diff under engines/, include/, src/ over the whole range), so the binaries are the base tree's. Not caused by this job; flagged for the manager (qfn-ctest.log, qfn-ctest-rerun.log).
- Tiny-golden seams before and after the fix: byte-identical (the Q8_0 / MXFP4 paths are unchanged).
- gguf.py's q2_k_decode and q8_K_act vs ggml's own: bit-exact. Python unit tests 19 OK.

## Owed to the manager (needs a card, the real files, or a decision)

1. Real-weight goldens for the ggml-org Q2_K file, from the fixed ref.py, then the NC BAR run.
2. Device vs CPU parity on card (sm_75), now including q8k_block_d and wblock256_d. The same on gfx1201
   hardware.
3. The follow-up job (UD-IQ2_XXS / UD-IQ3_XXS). A header read before UD-Q2_K_XL goes into any scope.
4. The community GGUF header read before N0.2.
