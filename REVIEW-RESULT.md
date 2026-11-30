# Code review (local agent) - A2: DeepSeek-V4.1 + MiniMax-M3.1 on AMD landed on dev

MERGE-WITH-NITS

Reviewed `git diff b1c13472d2f74acf20697742d5434cf2d1da5496..HEAD` (13 commits: the five plan
cherry-picks `f36918cd1`..`88db3c0bd` plus the two declared extras, `f5e45c66a` the FIX-FIRST
fixes, `c55dbb18b` the test fix, `14a08ac1a` the rerun script, `2dcfed74b` the report) against
`PLAN-a2-amd-ds4-mm3-land.md`, `REPORT-a2-amd-ds4-mm3-land.md` and the original
`ref/REVIEW-amd-ds4mm3.md` / `ref/REPORT-amd-ds4-mm3.md`. No correctness bug that blocks the merge
was found; the two prior FIX-FIRST findings are correctly resolved and NVIDIA's behaviour is held by
inspection. The "with nits" is for the verification that could not run inside this worktree (the only
static gate over the new Linux/HIP code, and any AMD GPU run) plus a handful of low-severity items.

## How I checked (file:line for each finding below)

- Diff scope: the only device translation unit touched in all of `src/` is `src/mm3/mm3_model.cu`
  (git diff --stat). No `__global__`/`__device__`/launch (`<<<`) line is added (grep of the `+` lines
  is empty), so every new function is host code in `Model::Impl` - consistent with the report's claim
  that the `compute_75` PTX of that TU is unchanged.
- Generated file: `serve/qfn_engine.py` is **not in the diff at all** (`git log ... -- serve/qfn_engine.py`
  empty). So the generator rule is satisfied trivially - it was neither hand-edited nor needed
  regenerating. (Nothing here touches `engines/qfn/serve/server.py`.)
- Cherry-picks are faithful: each carries its `-x` reference and it matches the report's table
  (e.g. `f36918cd1` -> `7e998686d`, `dc8a6ab24` -> `8188f5c95`, `88db3c0bd` -> `6c2ddef07`).
- Tests (the plan-named modules, run one at a time with `/opt/llm/saguaro/.venv/bin/python -m ...`):
  `tools.test_setup_ds4` 83 OK, `tools.test_setup_mm3` 31 OK, `tools.test_setup_amd` 35 OK,
  `tools.test_docs_new_engines` 7 OK (this module's `test_links_resolve` covers the new
  `#deepseek-v41-flash-on-amd` / `#minimax-m31-flash-on-amd` anchors), `tools.test_hip_compat` 5 OK
  (the ROCm syntax check skipped - its toolchain is outside this worktree). `test_hip_ram_store`
  (`tools/test_setup_ds4.py:413`) really exercises the setup change on all five arms (AMD-Linux GGUF,
  Windows, EXL3, a user's own `--ssd-cache`, NVIDIA). The rerun script was checked with `bash -n` only.
- NVIDIA byte-identical behaviour, verified by inspection: every new switch's non-HIP default is the
  old code - `pool_register()` returns false off `__linux__` and off HIP unless the env says otherwise
  (`mm3_model.cu:447-460`); `file_evict()`/`direct_wanted()` are false off HIP unless the env sets them
  (`:1434`, `:1456`); `file_readers()` is 0 off HIP (`:1598`), so `d.fring` is never allocated and the
  `stage_files` block at `:4114` is dead; `lane_direct()` returns early on `!direct()` (`:1558`); the
  lane's evict loop walks `from_files`, populated only under `file_evict()` (`:3449`, `:3862`);
  `ram_headroom()`'s `#else` is the original tenth-of-RAM formula (`:1817`); teardown uses
  `cudaFreeHost` while `pool_reg == 0` (`:1244`); `saguaro.py:7041` gates `--ssd-cache auto` on
  `hip and not WIN`. No device code changed, so PTX/SASS of that TU is unchanged - matches the report.

## The two FIX-FIRST findings, re-checked as fixed

1. **Windows pinned pool** (`mm3_model.cu:447`): `pool_register()` is `#if !defined(__linux__) -> false`,
   so Windows HIP takes the `cudaHostAlloc` arm of the alloc loop at `:2897-2899`; `reg_map()` is a
   Linux-only `mmap`+`cudaHostRegister` (`:458`) and is now unreachable on Windows, so the loop can no
   longer read a null `reg_map` as OOM and shrink to "pinned pool: none". Correct. Teardown at
   `:1244-1251` is symmetric (unregister+munmap when `pool_reg`, else `cudaFreeHost`).
2. **CPU-lane O_DIRECT fallback** (`mm3_model.cu:1467-1486`, `:1551-1575`, `:3497-3502`, `:3920-3923`):
   `direct()` now only pushes a `DFile` for files whose `O_DIRECT` `open` actually succeeded, and
   `lane_direct` returns per-expert `ok` so the lane evicts only the experts the *mapping* served
   (unbuffered reads never enter the page cache, so `!lane_ok[i]` gates `evict_src`). `willneed_src` is
   skipped per expert only under `direct_covers`. Staging does the same per expert (`:1616-1622`).
   The old `!direct()`-gated global evict/prefetch (the finding) is gone. Correct, and it leaves the
   well-behaved 9070 XT case (every file opens unbuffered -> nothing evicted) exactly as the report
   measured, so the documented numbers still hold.
   Findings 3-6 are addressed (docs say RDNA 4 / "measured on the RX 9070 XT; gfx1100 has the compiler
   check only"; SETTINGS `FILE_READERS`/`FILE_EVICT` rows match `file_readers()`'s `file_evict()` gate;
   `lane_direct` is capped at `file_readers()` threads at `:1560`; the 118-210 table row and the
   VmPin / tenth-of-RAM comments are corrected).

## Locks, threads, stdout

No `std::mutex` is acquired by any new code - only `std::call_once(dfiles_once)` (`:1470`), whose
callable does not itself re-enter `direct()`, so there is no nested acquire of a non-reentrant lock and
no deadlock even if a forward already holds a serialization lock. The threads spawned in `lane_direct`
(`:1565`) and `stage_files` (`:1616`) only read mapped memory, `madvise`, and `pread` into per-thread
`thread_local` / per-index buffers, write distinct `ok[i]` bytes, and **never print** - so no stdout
line interleaving and no shared-buffer race. They rely on the same "one forward at a time" invariant
the pre-existing `d.pin` / `d.stg` staging already requires; `lane_blobs`/`d.fring` are `Impl`/`Dev`
members mutated the same way. `dread`'s bounce (`:1518`) is freed with its (short-lived) thread.

## Nits (low severity; none block)

- **Medium - verification gap (plan-acknowledged).** `tools/hip_syntax_check.py` did not run and no AMD
  GPU self-test / smoke ran in this environment (the ROCm toolchain lives outside this worktree; the
  report says so and the plan forbids touching it). `src/mm3/mm3_model.cu` gained HIP-guarded
  `mmap`/`madvise`/`O_DIRECT` code (`:458`, `:1505`, `:1578`) that only that check or a HIP build vets.
  It is also compiled by the CUDA-Linux build (same `#if defined(__linux__) && defined(O_DIRECT)`
  guards, builds sm_75 clean per the report), so the residual risk is bounded, but the manager should
  run the syntax check (and `mm3_lane`/`mm3_kernels` + one 9070 XT smoke) before shipping the AMD
  build. Not a code defect - a required step the plan deferred.
- **Low - O_DIRECT partial read** (`mm3_model.cu:1528-1533`): a short `pread` that is not a multiple of
  the device block size would leave the follow-up request's buffer/length misaligned -> `EINVAL` ->
  `dread` returns false -> the expert falls back to the mapping. Correct and graceful (matches GLM's
  fast path), but it silently gives up the unbuffered read for that expert; the loop never loops
  forever (`r <= 0` returns false, `EINTR` retried).
- **Low - EXL3 CPU lane on AMD** (`mm3_model.cu:1467` vs `:1558`): `direct()` is not gated on `gguf`, so
  for an EXL3 pack whose files open `O_DIRECT` it reports true, the lane build skips `willneed_src`
  (`:3452`, `:3866`), yet `lane_direct` early-returns on `!gguf` and reads those experts through the
  mapping - so they lose the `MADV_WILLNEED` prefetch. Perf-only; the eviction still fires (the
  `!lane_ok[i]` path), and the EXL3 quant is not the shipped AMD MiniMax path.
- **Low - `stage_files` always `return true`** (`:1603`, `:1634`): the `bool` and its `false` are only
  reachable through a `CK(...)` failure (the report's note is right); the signature is intentional, not
  a bug. `err` is the `CK` sink.
- **Low - docs, two EXL3-on-AMD claims** (open question 2): `docs/SETUP.md:43` keeps "the whole model
  has had a smoke test only" for the DeepSeek EXL3 quants while the new `docs/AMD_SAGUARO.md` rows and
  the new GGUF facts say the GGUFs run; the claims coexist. Ken to pick the wording to keep.
- **Low - `lane_blobs` growth** (`:1554`): its high water is held for the process (report open
  question 6). In practice bounded by the CPU-lane file experts of one window (`<= kWin*k_exp`) or one
  token, not by a prompt's thousands of staged experts (those go through `stage_files`, not
  `lane_blobs`), so it is not a practical leak.
- **Low - `--ssd-cache` form** (`saguaro.py:7041`): the guard recognises only the two-token
  `--ssd-cache <v>` form (matching `keep_args` at `:4352`); a hypothetical `--ssd-cache=auto` single
  token would be missed. Consistent with the rest of the file.

## No outside paths, no secrets

The code/Script touch nothing outside the repo: `tools/card_tests/amd_ds4mm3_rerun.sh` reads the
install's `saguaro-*.json` under `$ROOT`, writes only under `--out` (default `scratch/...`), reads
`/proc` and `rocm-smi`, and curls `127.0.0.1`; it stops stray port holders via `ss`/`lsof` + `kill`
(not `pkill -f`/`pgrep -f`). The only `/opt/llm` / `/data/llm` strings in the diff are prose in the
report, not code. The rerun script drops the copied config's `api_key` (`amd_ds4mm3_rerun.sh:232`) - no
secret is written. No HF token / password anywhere.

## Plan-conformance

Steps 1-5 of the plan are met: the five branch commits landed with the `STRATA_USE_HIP`->`MAYA_USE_HIP`
and the `#1156`/`--reserve-mib` and config-rename conflict resolutions; the three skipped commits are
justified (dev has them another way: `09b833e2b` T8b, the rewritten `test_exl3_on_amd`, the
`MAYA_*` merge); both FIX-FIRST findings and the cheap nits fixed; NVIDIA held unchanged (method above);
the four plan modules run green here; the rerun script exists and is not run (no AMD card, as the plan
says). The two undeclared extras (`0c4b108f5`, `6c2ddef07`) are flagged as such in the report.
