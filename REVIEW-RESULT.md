# REVIEW-RESULT — metal-slot-draft-null

**Verdict: MERGE-WITH-NITS** — the fix is correct, minimal and Metal-only; CUDA/HIP is
byte-for-byte unchanged; every claim in REPORT-metal-slot-draft-null.md was re-verified
against the code (file:line below). The only findings are stale line numbers inside the
report itself (its own +10-line fix shifted them) and one documented deviation from the
plan's quoting instruction. Nothing blocks the merge; the Mac gate remains the real test.

Range reviewed: `git diff 86f158c7ba6c48a931ba69477de896add3f8c0d3..HEAD` (2 commits:
`9d95b75ca3` the fix, `2cb29584b0` the report). Files touched: `engines/qfn/src/program/
generate.cpp` (+10), `REPORT-metal-slot-draft-null.md` (new).

## Findings by severity

### Blocking
None.

### Low (report hygiene, no code impact)

1. **Stale line numbers in REPORT-metal-slot-draft-null.md.** The report's own fix added
   10 lines at generate.cpp:18743-18770, shifting every citation below it; the report
   still quotes pre-fix numbers:
   - "the two `draft_first` call sites ... (generate.cpp:19453, 28522)" → actually
     engines/qfn/src/program/generate.cpp:19463 and :28532 (both verified: they pass
     `ver.final_R_all()`, which Metal's `draft_first` ignores — engines/qfn/src/core/
     mtp.cpp:2466-2472).
   - "`generate.cpp:30206` (the solo decode `--hashes` test path)" → actually
     engines/qfn/src/program/generate.cpp:30216 (verified: `cudaMemcpy(hash_rows.data(),
     ver.final_R_all(), ..., cudaMemcpyDeviceToHost)`; would read null on Metal if that
     test path ever ran there — correctly noted as out of scope for this blocker).
   - "`final_R_all()` (`verify.hpp:389`)" → the file is engines/qfn/include/strata/core/
     verify.hpp:389 (line correct, path abbreviated).
   Cosmetic; the manager can read past them, but a follow-up commit correcting the three
   numbers would keep the report exact.

2. **Plan DO #1 asked to quote the 1.3.6 Metal code from `v1.3.6:engines/qfn/src/program/
   generate.cpp`; the report quotes `v1.3.6:engines/qfn/src/core/mtp.cpp:1759-1764`
   instead** and says why. Verified the excuse is true: the 1.3.6 slot copy exists at
   v1.3.6 generate.cpp:18547 with **no** Metal branch (1.3.6's Metal slots did not draft),
   and the quoted v1.3.6 mtp.cpp `MtpDrafter::prefill` Metal branch is character-exact
   (modulo the current 5-arg `mtp_prefill(&st_, ...)` signature). Reasonable, documented
   deviation — noted, not a defect.

## What was verified (independent re-check, file:line)

- **The null copy and the crash chain — real.** generate.cpp:18764 (copy, now Metal-
  guarded) reads `vk.final_R_all() + L.first[t]*stride`; on Metal `Verifier::init` returns
  at the Metal window (engines/qfn/src/core/verify.cpp:848-852) **before** the arena
  `carve` that sets `R_` (verify.cpp:1068) and `cudaMalloc(&arena_)` (verify.cpp:1124),
  so `final_R_all()` (include/strata/core/verify.hpp:389, `next_ ? ... : R_`) is null and
  src == 0x0 on the first window. The Metal runtime then takes `encode_copy`'s host
  branch: `find(0x0)` fails → `sp = src` → `std::memcpy(d, 0x0, n)` (engines/qfn/metal/
  src/gpu/runtime.cpp:197, 215-217), reached from `strata::gpu::memcpy_async`
  (runtime.cpp:496) via the `cudaMemcpyAsync` compat shim (engines/qfn/metal/include/
  metal_compat/cuda_runtime.h:122). Matches the gate's backtrace exactly.
- **dst is a real Metal buffer, not the null.** `slot_mtp_rows` is `cudaMalloc`'d at
  generate.cpp:12404 → `new_alloc` returns a real `MTL::Buffer` (runtime.cpp:278-294).
  On Metal it is never bound (`MtpDrafter::bind` no-op, mtp.cpp:880-885) and never read:
  the only uses are the now-guarded copy (18764), `d.prefill(slot_mtp_rows[b].get(), ...)`
  (18772 — Metal `prefill` ignores `R_rows`, mtp.cpp:1768-1771), and the free path.
- **The in-place read the fix relies on exists.** `Window::mtp_draft` reads `R_` at the
  slot's `mtp_row0` (engines/qfn/metal/src/engine/window.cpp:2709, row0 at 2719-2721);
  `run_rows` sets `mtp_row0` per group (window.cpp:1934); the drafter's state maps to its
  slot via `mtp_slot_of` (window.cpp:187-192). Metal `draft_launch`/`draft_poll` run the
  synchronous round through `metal_engine::mtp_draft` with no copies (mtp.cpp:2127, 2145,
  draft's Metal branch 2159-2175).
- **No other unguarded CUDA copy on the scoped path.** Independent sweep of generate.cpp
  17800-19600 (window landing → draft launch → poll): the only CUDA calls left outside
  the guards are the `rows_ev` declaration (generate.cpp:18538 — now an unused local on
  Metal, harmless: it has a non-trivial constructor, no warning risk) and the guarded
  block itself (18747-18770). The report's "already Metal-safe" list checks out:
  - prefill R-row copies (mtp.cpp:1827, 1859) are after the Metal early return (1768).
  - `draft_first` copy (mtp.cpp:2477) is after the Metal early return (2466); its two
    call sites (generate.cpp:19463, 28532) pass the null harmlessly.
  - `stage_source_R` (mtp.cpp:2334) is unreachable on Metal: `stage_round`'s callers are
    the CUDA `draft_launch` (`#if !defined(SAGUARO_GPU_METAL)` at mtp.cpp:2041) and
    `draft()` (Metal branch returns at 2159-2175); `chain_launch` (mtp.cpp:2365) has no
    caller anywhere (grep: only its definition and the mtp.hpp:164 declaration).
  - `Verifier::commit_deferred` → `window_commit_rows` (verify.cpp:5053-5062);
    `Verifier::batch_launch_rows` → `window_run_rows` + `window_commit_rows`
    (verify.cpp:4895, calls at ~4908-4909); `fl_verdict` host-only (generate.cpp:18567+).
  - `d.idle()` (include/strata/core/mtp.hpp:201-204): `cs_` is never created on Metal
    (bind no-op) → returns true. Safe.
- **CUDA/HIP byte-for-byte unchanged.** The diff adds only three
  `#if !defined(SAGUARO_GPU_METAL)` / `#endif` pairs and 4 comment lines (+10 total,
  verified in the diff). `SAGUARO_GPU_METAL` is defined only by the Metal build
  (engines/qfn/metal/CMakeLists.txt:63), so the CUDA/HIP preprocessor output is identical
  by construction. `nvcc` is absent on this box (`which nvcc` empty), so the CUDA
  syntax check could not be run here — the report says so; the structural argument
  covers it.
- **Feature-OFF behaviour unchanged.** With the feature off (CUDA/HIP) the guards are
  transparent; on Metal without `--batch-mtp` the loop is not reached (`slot_mtp` is
  empty, `window_plan::drafting` gate at generate.cpp:18741). No lock, thread or stdout
  change in the diff (the removed-on-Metal code contained the only printfs in the block,
  on the failure path) — no interleaving or nested-lock concern.
- **Generated file untouched.** `serve/qfn_engine.py` is not in the diff.
- **No secrets, no paths outside the repo.** Diff and report reference repo-relative
  paths only; the coder's scratch dumps (scratch/v136_*.cpp) are under git-ignored
  scratch/. The report commit was force-added past the shared `info/exclude` (REPORT-*.md)
  — the same house way PLAN/BRIEF are excluded; noted, consistent with repo practice.
- **Commits**: exactly the two in range; `9d95b75ca3` touches only generate.cpp.

## Tests run here (CPU-only, per the plan's off-card list)

- `python3 tools/check_non_linux.py` → **30 of 31 PASS**, 1 skipped (`core/mtp.cpp`:
  needs a llama.cpp checkout; **not modified** by this change). Matches the report.
- Metal-world syntax check of the touched file, reproduced independently:
  `g++ -std=c++20 -fsyntax-only -x c++ -DSAGUARO_NATIVE_EXPERTS=1 -DSAGUARO_GPU_METAL=1
  -DSTRATA_VERSION='"0.1.48-metal"' -I engines/qfn/metal/include/metal_compat
  -I engines/qfn/metal/include -I engines/qfn/include -I engines/qfn/src/core
  -I engines/qfn/third_party/ggml engines/qfn/src/program/generate.cpp` → **exit 0, no
  diagnostics** (log: scratch/review_gen_metal_syntax.log).
- `nvcc -fsyntax-only` → **not possible**: no nvcc on this box (documented in the report).
- `scratch/metal-syntax/check.sh` → **not present** (checked).
- No test module exercises a Metal-only `#if` branch off-card; the plan states the Mac
  gate is the only real test. Accepted as scoped.

## GPU tests left to the manager (not run here — no GPU touched)

1. **The Mac gate (the ref to send):** build the Metal engine on macOS (the qfn-metal CI
   job), then with `--mtp --batch-mtp`: load, a lone chat at `--parallel 1`, and a
   `--parallel N` batch. Pass = no `signal 11 at 0x0` in `strata::gpu::memcpy_async`
   after the first window, and `drafts accepted` becomes non-zero (the fix unblocks the
   slot drafter's rounds).
2. **Optional diagnostics on the gate:** `SAGUARO_METAL_STUBS=log` lists stub entry
   points the path reaches without stopping; any unported entry point surfaces as
   `exit 86` naming it (engines/qfn/metal/src/engine/missing.cpp).
3. If the Mac ever enables the solo `--hashes` test path (generate.cpp:30216), that
   `final_R_all()` DeviceToHost copy would read null on Metal — separate follow-up, not
   this blocker (the report's open question, confirmed real).

## Non-blocking follow-ups (from the report, confirmed)

- `slot_mtp_rows` is still allocated per slot on Metal though never read there (bind
  no-op); a later commit could skip the allocation. Harmless today.
- The three stale line numbers in the report (finding 1) could be corrected in passing.