# REVIEW-RESULT - G16 (1.2.6) Hy4 on AMD: the elastic grow's hipMemSetAccess refusal
Verdict: MERGE-WITH-NITS

Reviewed `git diff 742cc689a8b6d45e98821e62b931f36ecf915ea8..HEAD` (4 commits: 2b962a796 fix, 082b67667 test,
08e6e03f1 docs, 04f4ec1a0 report) against PLAN-g16-hy4-hip-setaccess.md and REPORT-g16-hy4-hip-setaccess.md.
Nothing edited; runs: `hy4_elastic_test` (the plan's only module) standalone and from a fresh cmake build, the
stub syntax check, and the CUDA sm_75 build of `maya-hy4` -> `saguaro-hy4` (built, never run; no GPU touched).

## Checks run here (all inside the worktree, output under scratch/)

- `g++ -std=c++17 -Wall -Wextra tests/hy4_elastic_test.cpp` + run: **ok**; the single warning is the base's own
  sign-compare at tests/hy4_elastic_test.cpp:116 - exactly as the report claims.
- Same test from the build (`scratch/build-review-g16/hy4_elastic_test`): **ok**, run once, alone.
- `scratch/g16_hipstub_check.cpp` re-run (`g++ -std=c++17 -Wall -Wextra -I. -fsyntax-only`): **clean**; and its
  extraction (KvVmm struct + `hip_why` + `kv_vmm_back`) diffed **byte-identical against the current HEAD**
  (src/hy4/hy4_model.cu:4491-4498, 4504-4612 vs scratch/g16_hipstub_check.cpp:32-39, 44-152) - the stub really
  checks the shipped code, not a drifted copy.
- Fresh CUDA configure + `ninja maya-hy4` (`-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, nvcc 13.1,
  `-gencode arch=compute_75` confirmed in the ninja command): **rc 0**, `saguaro-hy4` linked. Warnings are
  exactly the standing set the report lists: hy4_model.cu:8764 (return-type) and :8836 (unused `ffe`) - the
  g15 pair at the shifted lines this diff's +53 net lines predict - plus mm3_os.hpp / hy4_vision.cu /
  hy4_kernels.cu ones in files this diff does not touch. No GPU binary was executed.
- `kv_elastic_wanted()` (src/hy4/hy4_model.cu:2073-2079) unchanged: AMD still off unless `HY4_KV_VRAM_ELASTIC=1`
  - correct, since plan step 3.5's default flip is gated on the card check that has not run.

## Findings

### Medium - none.

### Low

1. **The retry-success path leaves the HIP last error set** (src/hy4/hy4_model.cu:4570-4578). When the first
   grant form is refused and the second is accepted (`granted && rc1 != hipSuccess`), the failed
   `hipMemSetAccess`'s code is never cleared; every other refusal site in this file clears it right away
   (4537, 4543, 4589-4591). Impact is nil as the tree stands - CUDA/HIP last-error is per-thread, nothing in
   hy4 *inspects* a `cudaGetLastError()` value (every call site in src/hy4/ discards it after an already-
   detected failure; hy4_spill.hpp:46 is a Win32 file error, not the runtime's) - and the case only exists on
   a driver that refuses form 0. But a later `(void) cudaGetLastError()` clear on the grow thread will swallow
   this old code instead of its own, so the next ROCm pass should add `hipGetLastError();` after the fprintf
   at 4577 to match the file's convention. Not blocking: the fix and its retry behave correctly with or without.

### Info (accepted as designed / manager's side)

2. **Form memory is per-process, not per-device** (src/hy4/hy4_model.cu:4552, 4573; `g_form`, `said`). Two AMD
   cards whose drivers prefer different forms thrash the form flag and pay one refused call per grow, and only
   the first learning is ever announced on stderr. Bounded and complete (every grow tries both forms); the
   report's Open questions name it. Fine to leave simple.
3. **The CPU test pins the arithmetic, not the grant selection** (tests/hy4_elastic_test.cpp:222-281). It calls
   the live `el::vram_backed` / `el::vram_map_bytes` / `el::vram_grant_bytes` - the same functions the runtime
   grow calls (src/hy4/hy4_model.cu:4553, 4688-4689), so no copy drift - and replays the card's exact run (2 MiB
   @0, 2 MiB @2 MiB, 4 MiB @4 MiB at position 8191, tests/hy4_elastic_test.cpp:236-259), pinning the refused
   grow's geometry and every grant ending at a mapping boundary. The prefix-first/retry/`g_form` logic itself is
   device-call code and is exercised only by the card check; that is what plan step 2 asked for (a CPU test of
   the changed range arithmetic) and the report says so.
4. **The driver-predicate story is inferred, and the fix is hypothesis-proof** - the report's Open questions
   are accurate: the refusal could equally be room (0.79 GB free) rather than shape. The design answers either
   way on the card (line at 4575 says which form the driver took; the refusal line at 4579-4588 names both
   forms with both codes), so no further code is owed before the card check. ik2's contrary shape (released
   handle + mid-reservation start, src/ik2/ik2_vmm.hpp:517/527) is honestly addressed in the report (report
   section 1) - and its batch-6 card row (src/ik2/ik2_vmm.hpp:386-392) supports the base-start reading; QFN's
   live handles at the grant (engines/qfn/src/core/vmm.cpp:404, released only via `vmm_chunk_free(unmap(...))`)
   and multi-allocation run grant confirmed at engines/qfn/src/core/vmm.cpp:397-415 and
   engines/qfn/include/strata/core/vmm.hpp:95-118 as cited.

## Brief's checklist

- **Correctness bugs**: none found in the grant/retry/release rework (src/hy4/hy4_model.cu:4547-4594). Form
  selection is exhaustive (off==0 forces the single identical call; tried2 is always set when the first form
  fails at off!=0, so a refusal names both ranges/codes; `grant = off + bytes <= cap` since `to = min(need,
  cap)` and `len = to - off`); a granted grow covers the new span in both orders; `hipMemRelease(h)` moved
  after the accepted grant (4594) matches QFN's lifetime and hy4's own CUDA branch (4336+ / handles released at
  give-back 4472), and the failure path releases too (4591); the give-back (`kv_vmm_free`, 4727-4740) is the
  untouched per-span unmap, still correct with held-then-released handles.
- **Feature OFF / NVIDIA byte-for-byte**: all 3 hy4_model.cu hunks are inside the `#elif defined(SAGUARO_HY4_HIP_VMM)`
  branch that starts at 4477 (hunks at 4479/4507/4527); the CUDA `kv_vmm_back` (4336) and `kv_grow_vmm` are
  untouched; the shared header gains only the unused-on-CUDA `el::vram_grant_bytes` (src/hy4/hy4_elastic.hpp:138,
  sole caller 4553 - verified by tree grep); `kv_elastic_wanted` unchanged, and with elastic off the HIP grow
  code is unreachable (null `kvv`/`poolv`, 4683).
- **Locks / threads / stdout**: `kv_vmm_back` runs under the reservation's own `r.mu` (4687) and takes no lock
  itself - no nested acquire of a non-reentrant mutex; `g_form`/`said` are function-local static atomics
  (thread-safe init, relaxed loads, no lock-order surface); the one new stderr write (4575-4577) is a single
  line-buffered `fprintf` ending in \n, said-once, the same pattern as the existing grow-failure line (4706)
  that already prints under `r.mu`.
- **Generated file**: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` have 0 diff lines in the range -
  no extraction owed, extraction not run (and the review edited nothing).
- **Tests exercise the change**: yes for the arithmetic (shared live helpers + card-run replay, run green twice);
  the grant-order logic is card check by design (section 3 above).
- **Paths / secrets**: diff touches only repo files; no absolute paths outside the repo, no secrets in any hunk;
  commit messages carry no Co-Authored-By / Claude-Session / Assisted-by trailers; working tree clean apart
  from gitignored scratch/ (mine included).

## Card checks left to the manager (nothing GPU ran or runnable here - no ROCm host)

From REPORT section 4, unchanged and still the gate for the default flip: (1) RX 9070 XT (gfx1201, ROCm 7.1),
rebuilt HIP tree, `HY4_KV_VRAM_ELASTIC=1` + `saguaro-hy4-hip.json` + `--bench`: the 2K then 8K read must pass
the old refusal at position 8191 (watch for the "took the grow's span grant" stderr line - it would falsify the
prefix hypothesis); (2) `tools/mem_vs_ctx.py ... --contexts 32768,131072` (start memory must not move with the
ceiling); (3) a ~40K-token prompt to cross the later row grows; (4) on a refusal, read the free figure first
(room vs shape); (5) only after 1-3 pass, the one-line AMD default flip in `kv_elastic_wanted()`
(src/hy4/hy4_model.cu:2073-2079) + the HY4-FLASH.md sentence; plus the optional real-ROCm
`tools/hip_syntax_check.py ... src/hy4/hy4_model.cu` / gfx1201 `-fsyntax-only` pass on that box.
