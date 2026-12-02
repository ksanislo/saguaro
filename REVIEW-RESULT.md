# Review result - G15 (1.2.6) Hy4 on AMD: elastic K/V rows grow during a long prompt

Verdict: **MERGE-WITH-NITS**

Reviewed: `git diff 9bb29554aeb43b071baa4e7051003123dd648e40..HEAD` (commits `2cc3c758d`, `5e054d7e7`,
`9d9f080ec`, `29bc927f1`) against PLAN-g15-hy4-hip-elastic-grow.md /
REPORT-g15-hy4-hip-elastic-grow.md. Files: `src/hy4/hy4_elastic.hpp`, `src/hy4/hy4_model.cu`,
`tests/hy4_elastic_test.cpp`, `docs/HY4-FLASH.md`, the report.

## Verified (the brief's checklist)

- **NVIDIA byte-for-byte**: every `hy4_model.cu` edit sits inside `#if defined(MAYA_USE_HIP) && defined(SAGUARO_HY4_HIP_VMM)`
  (hy4_model.cu:402-440) or `#elif defined(SAGUARO_HY4_HIP_VMM)` (hy4_model.cu:4477-4687). The CUDA
  `vmm_granule` (hy4_model.cu:360-400), the CUDA `kv_vmm_back(r, off, len)` (4336) and the CUDA grow-refusal
  message (4440-4442) are untouched; the only edits outside HIP blocks are inside those HIP blocks' own comments.
  `hy4_elastic.hpp:108-112` adds one pure inline. Confirmed in the diff, not just claimed.
- **Feature OFF unchanged**: `kv_elastic_wanted()` (hy4_model.cu:2071-2079) not in the diff - AMD still off unless
  `HY4_KV_VRAM_ELASTIC=1`. Off, `vmm_granule` is never consulted (4563-4564, 4597-4598) and `kv_grow_vmm` is a
  no-op on null handles (4630). `vmm_granule`'s new floor (435-440) changes no answer for a supported/unsupported
  card (the 0 paths are 407-409, 418-421, untouched) and no answer for a card whose pow2 recommended >= 2 MiB won
  before (`rec > step ? rec : step` returns `rec`); only the gfx1201 class (min < 2 MiB, recommended rejected)
  changes - from 4 KiB to 2 MiB.
- **Locks**: `kv_grow_vmm` takes `r.mu` once (4634); `kv_vmm_back`/`hip_why` take no locks - no nested acquire of
  the non-reentrant `std::mutex`. The new `cudaSetDevice`+`cudaMemGetInfo` (4644-4645) run under `r.mu` but touch
  no mutex; the same device-switch pattern is pre-existing in `kv_vmm_back` (4549).
- **stdout interleaving**: the new line is one complete `fprintf(stderr, ... "...\n")` + `fflush`
  (hy4_model.cu:4653-4654) - single call, whole line, stderr only; matches the standing
  `fprintf(stderr, "saguaro hy4: ...")` convention (e.g. 4680, 2591). stdout (the protocol channel) untouched.
- **Generated file**: `serve/qfn_engine.py` and `engines/` have zero diff lines; no regeneration was needed or faked.
- **Tests exercise the change**: `tests/hy4_elastic_test.cpp:157-168` tests the new `hip_alloc_step` directly
  (including the 1.5 MiB -> 3 MiB whole-number case and the sweep card's 4 KiB -> 2 MiB); 170-197 replay the sweep
  on both steps; 199-211 prove the "never 0 MiB" message claim; 213-218 the charge. I re-derived the replay numbers
  independently: `pool_bytes=524544`, `cap_old=round_up(524544,4096)=528384`, the position-6144 grow =
  `49152-24576 = 24576` bytes with `>>20 == 0` - the literal "0 MiB" of the sweep line; on the 2 MiB step one grow
  covers the pool. `charged_rows(131072,true,0) == 32768` matches `host_step_cells` (hy4_elastic.hpp:31-45).
- **Runs here** (the plan's named module only, one at a time, no GPU): `hy4_elastic_test` built and run from a
  fresh `scratch/build-review` configure - **ok**; `maya-hy4` built clean for CUDA sm_75 (CUDA 13.1, explicit
  nvcc) - links, warnings only at `hy4_model.cu:8711`/`8783`, both pre-existing and at lines the diff does not
  touch. No CUDA/HIP binary was executed; no nvidia-smi.
- **ROCm absent here**: no `hipcc` on PATH, no `/opt/rocm`, `SAGUARO_HIP_SYNTAX_ROCM` unset -
  `tools/hip_syntax_check.py` could not run, exactly as the report says (§4, §5.6).
- **Claimed cross-references check out**: the QFN card note is at engines/qfn/src/core/vmm.cpp:319 ("gfx1201
  reports a 4 KiB minimum granularity; the elastic range works in 2 MiB chunks"), and its own step is
  `g >= 2MiB ? g : round_up(2MiB, g)` (vmm.cpp:320-321) - `hip_alloc_step` (hy4_elastic.hpp:108-112) is the same
  rule. `hipGetErrorString((hipError_t) rc)` matches src/ik2/ik2_vmm.hpp:384; `cudaMemGetInfo` on both backends
  pre-dates this change (hy4_model.cu:1349, 2506).
- No secrets; no repo-external paths in any changed code (the report's `/usr/local/cuda/bin/nvcc` is a documented
  host toolchain path in prose, not a code path). Docs (docs/HY4-FLASH.md:173-179) match the code state: AMD stays
  opt-in until the card check passes. Commit messages carry no Co-Authored-By / Claude-Session / Assisted-by lines.

## Findings

**Blockers** - none.

**Minor**

1. *First-touch pool overshoot is uncharged*: with the 2 MiB floor, `vram_backed` backs at least one whole granule
   on first touch (hy4_elastic.hpp:120), while the start charges the pools only `pool_charge_rows` rows
   (hy4_model.cu:4612-4615, ~131 KiB/layer at a 256-byte pool row). A run that touches every indexer layer's pool
   physically maps ~2 MiB per layer while the plan charged a fraction of that - a tens-of-MiB overshoot against the
   expert residency on a 16 GB card. This is the granule quantum the fix cannot avoid, the report owns the cost
   (REPORT §5.2 "at most one granule of physical VRAM per touched reservation"), and manager check 2
   (`tools/mem_vs_ctx.py`, REPORT §5.2) verifies the *start* figure; it does not cover the first 8K read's pool
   touches. Worth watching in card check 1/3 on the fullest card, not a code change.

**Nits**

2. Comment wording inverted: "2 MiB: the coarsest thing both sibling engines never go under"
   (hy4_elastic.hpp:109) - 2 MiB is the *finest* chunk either engine uses; the step is a floor, so "the finest
   chunk both proven AMD users ever ask for" would say it. Comment only.
3. Double reporting by design: a refused grow both returns the line in `err` (hy4_model.cu:4652) and prints it to
   stderr (4653), so wherever a caller also surfaces `err`, the text appears twice in one log. Deliberate (REPORT
   §2 "and one stderr line") and single-line-safe; note only. The `why.empty() ? "no driver answer"` fallback
   (4651) is dead code - every `kv_vmm_back` false path sets `why` (4519, 4525, 4537, 4552) - a harmless belt.
4. The GPU-side composition `return rec > step ? rec : step` (hy4_model.cu:436-438) is not covered by the CPU test
   (the helper and every one of its invariants are, and the GPU queries cannot run here); the plan asked only for a
   CPU test of the changed arithmetic, so this is within scope. The buffer sizes are safe: `why` fits `wb[200]`
   (~80 chars worst case) and the full line fits `eb[512]` (~320 worst case), with `snprintf` truncating anyway.

**Info**

5. The root cause (4 KiB minimum -> sub-1-MiB grows the RDNA 4 driver refuses) is the best reading the repo
   supports - the arithmetic replays exactly and every proven AMD user (qfn vmm.cpp:319-321, ik2_vmm.hpp:368-371)
   stays at >= 2 MiB - but which call refused is unknowable without the card; the report says so (Open questions)
   and the new logging (4503-4509, 4640-4654) answers it on the next refusal. The fix stands whichever call it was.
6. `%.2f GB` divides by 1e9, so a 16 GiB card prints 17.18 - cosmetic on a diagnostic line.

## Left for the manager (GPU - nothing here ran one; per plan step 4 / REPORT §5)

1. gfx1201 box: `python tools/hip_syntax_check.py --rocm <rocm> --arch gfx1201 src/hy4/hy4_model.cu`.
2. `HY4_KV_VRAM_ELASTIC=1` + `saguaro-hy4-hip.json` + `--bench`: the 2K then 8K read must complete with no
   "cannot back" line.
3. `tools/mem_vs_ctx.py <saguaro-hy4-hip.json> --contexts 32768,131072`: the start must not move with the ceiling.
4. A ~40K-token read to cross the first 2 MiB *row* grows (past the 32768-row charge).
5. Any refusal now names the call, HIP code+string, bytes/offset and the card's free figure - send the line.
6. **Only when 2 and 3 pass**: flip the AMD default back to on in `kv_elastic_wanted()` (hy4_model.cu:2073-2075)
   and update docs/HY4-FLASH.md:177-179 - the one-liner the plan gates on the card check.
