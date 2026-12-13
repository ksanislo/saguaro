# REPORT — metal-slot-draft-null (1.3.7-rc4 blocker, Mac only)

Base: `saguaro/q1-metal-prepare-rounds` (= v1.3.7-rc3 + the two Metal commits `2b749ab465`
prepare_rounds / `86f158c7ba` reserve_prefill). Work done code-only on the host mangonel; no GPU
touched. One commit: `9d95b75ca3`.

## The bug, in one line

Every `--mtp --batch-mtp` load is ready, but at REQUEST time the engine dies — even a lone chat at
`--parallel 1` — right after the first window, with `signal 11 at address 0x0` inside
`strata::gpu::memcpy_async`. The batch slot-drafter's residual-row copy reads the verifier's
`final_R_all()`, which is **null on Metal**.

## What each null copy was

There is exactly **one** null copy on the slot-drafting request path.

- **`engines/qfn/src/program/generate.cpp` — `pm_verdict`'s draft loop (was line ~18755, now
  18764).** After a slot's window lands, the loop started that slot's next draft round with the CUDA
  residual-row copy:

  ```cpp
  cudaMemcpyAsync(slot_mtp_rows[b].get(), vk.final_R_all() + (size_t) L.first[t] * stride,
                  (size_t) L.n[t] * stride * sizeof(float), cudaMemcpyDeviceToDevice, d.stream())
  ```

  plus its ordering event (`cudaEventCreateWithFlags` / `cudaEventRecord` / `cudaStreamWaitEvent`).

  - **dst = `slot_mtp_rows[b]`** — a *real* Metal buffer, not null (see DO #2 below).
  - **src = `vk.final_R_all() + L.first[t]*stride`** — `vk` is the last stage's `Verifier`. On Metal
    `Verifier::init` stops at the Metal window and never carves the device arena, so `R_` is null and
    `final_R_all()` returns null. In the first window `L.first[t] == 0`, so **src == 0x0**.
  - The Metal runtime's `encode_copy` (`engines/qfn/metal/src/gpu/runtime.cpp:197`) looks the source
    up, finds nothing for `0x0`, falls to its host-memcpy branch and does `std::memcpy(d, 0x0, n)` →
    **SIGSEGV at 0x0**. That matches the gate's backtrace (`memcpy_async` ← the bool-taking `pump`
    lambda with `pm_verdict` inlined ← ...).

No other copy on the path reads a pointer that is null on Metal (the rest are listed under "checked,
already Metal-safe").

## DO #2 — the two checks the plan asked for

- **`final_R_all()` on the Metal verifier — NULL.** `Verifier::init`
  (`engines/qfn/src/core/verify.cpp:848-852`) has a `SAGUARO_GPU_METAL` branch that creates the Metal
  window (`window_create` / `window_init`) and `return`s — before the `cudaMalloc(&arena_, ...)` and
  the `carve` that sets `R_` (verify.cpp:1068/1124). So `R_` stays `nullptr` and
  `final_R_all()` (`verify.hpp:389`) returns null. This is the null source.
- **`slot_mtp_rows` `cudaMalloc` on Metal — NOT a null stub.** `cudaMalloc` →
  `strata::gpu::malloc_device` → `malloc_device_raw` → `new_alloc`
  (`engines/qfn/metal/src/gpu/runtime.cpp:278`), a real `MTL::Buffer` registered in the runtime's
  allocation map. So the destination buffer is valid; the null was the **source**. (Load succeeding —
  "every --mtp load is now ready" — also proves the allocation at generate.cpp:12404 did not fail.)
  Note: on Metal `MtpDrafter::bind` is a no-op (`mtp.cpp:882-885`), so `slot_mtp_rows` is never bound
  to, or read by, the Metal drafter — it is allocated and then simply unused.

## The fix

`engines/qfn/src/program/generate.cpp`, `pm_verdict`'s draft loop: Metal now takes its own branch and
**skips the residual-row copy and its event** (and the `stride` / `ev` / `on_d` that exist only to
serve them), wrapped in `#if !defined(SAGUARO_GPU_METAL)`. Everything the Metal drafter needs is kept:
`d.idle()`, the fast-lane `d.prefill` catch-up, `d.draft_launch`, and the bookkeeping
(`G.round_kept` / `G.dpend` / `G.drafting`).

This is correct because the Mac slot drafter reads the window's **own** rows in place: `Window::mtp_draft`
(`engines/qfn/metal/src/engine/window.cpp:2709`) reads `R_` at the slot's `mtp_row0` (set per group by
`run_rows`, window.cpp:1934), so there is nothing to copy into `slot_mtp_rows`.

**The 1.3.6 Metal code mirrored** — the solo path's `MtpDrafter::prefill` Metal branch
(`git show v1.3.6:engines/qfn/src/core/mtp.cpp`, lines 1759-1764), the same approach `::draft` and
`::draft_first` take:

```cpp
bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                         bool sync) {
#if defined(SAGUARO_GPU_METAL)
    (void) R_rows; (void) sync;   // the rows are the decode window's own (the Metal drafter reads them in place)
    return strata::metal_engine::mtp_prefill(next_tokens, n, cell0, err);
#endif
```

(The plan pointed at `v1.3.6:engines/qfn/src/program/generate.cpp`; that file's *slot* path had no
Metal branch because Metal slots did not draft in 1.3.6. The Metal branch this mirrors lives in
`mtp.cpp` — the solo drafter's — and is present since v1.3.6. The PolyStrata slot-drafter port
`f1f534f448` / `0139d5816c` / `14829f6791` enabled `--batch-mtp` on the Mac, which exposed this
copy's missing Metal branch.)

**CUDA / HIP are byte-for-byte unchanged:** the guards are `#if !defined(SAGUARO_GPU_METAL)`, so the
CUDA/HIP preprocessor output is identical to before (only the Metal branch's code is removed).

## Slot request path — checked, already Metal-safe (no change needed)

- `MtpDrafter::prefill`'s R-row copies (`mtp.cpp:1827`, `1859`): inside `prefill`, which returns
  early on Metal (`mtp.cpp:1768`) → `metal_engine::mtp_prefill`. Guarded.
- `MtpDrafter::draft_first`'s copy (`mtp.cpp:2477`): `draft_first` returns early on Metal
  (`mtp.cpp:2466`), ignoring `R_row`. Guarded. The two `draft_first` call sites that pass
  `ver.final_R_all()` (generate.cpp:19453, 28522) are therefore safe — the null is ignored.
- `MtpDrafter::stage_source_R`'s copy (`mtp.cpp:2338`): its only callers are `stage_round` (whose
  callers `draft()` / `draft_launch()` are Metal-guarded) and `chain_launch` (never called anywhere in
  the engine). Unreachable on Metal. Left as-is.
- `MtpDrafter::draft_launch` / `draft_poll` (`mtp.cpp:2127` / `2145`): the Metal versions run the
  synchronous round (`metal_engine::mtp_draft`); no copies, no graphs.
- `Verifier::commit_deferred` (`verify.cpp:5053`): Metal branch → `metal_engine::window_commit_rows`.
- `Verifier::batch_launch_rows` (`verify.cpp:4893`): Metal branch → `metal_engine::window_run_rows` +
  `window_commit_rows` (the window that produced "1 generated").
- `fl_verdict` (fast-lane verdict, generate.cpp:18567): host-only, no CUDA calls.

## Files changed

- `engines/qfn/src/program/generate.cpp` — `pm_verdict` draft loop; +10 lines (three
  `#if !defined(SAGUARO_GPU_METAL)` guards + an explanatory comment). No other file touched.

## Tests run and their results (off-card, CPU-only)

- `python tools/check_non_linux.py` → **PASS**: 30 of 31 Metal host sources compile in both the Linux
  and the non-Linux (Metal) worlds and define the same `strata::` symbols; 1 skipped
  (`core/mtp.cpp` — includes `ggml.h`, no llama.cpp checkout on this box; **not modified** here).
- Metal-world syntax check of the touched file:
  `g++ -std=c++20 -fsyntax-only -x c++ -DSAGUARO_NATIVE_EXPERTS=1 -DSAGUARO_GPU_METAL=1 ...
  engines/qfn/src/program/generate.cpp` → **exit 0, no diagnostics** (log: `scratch/gen_metal_syntax.log`).
- `nvcc -fsyntax-only` → **not run**: no `nvcc` on this box. The CUDA/HIP path is unchanged by
  construction (Metal-only `#if` guards), so the CUDA preprocessor output is byte-for-byte the same.
- `scratch/metal-syntax/check.sh` → not present.
- No GPU test run here (the cards serve other work).

## GPU tests left to the manager (not run here)

- **The Mac gate is the only real test.** Build the Metal engine on the Mac and run the 1.3.7-rc4
  `--mtp --batch-mtp` load, then a lone chat at `--parallel 1` and a `--parallel N` batch: it must no
  longer crash at request time (`signal 11 at 0x0` in `strata::gpu::memcpy_async`) after the first
  window, and drafts must flow (`drafts accepted` should become non-zero). This is the ref the manager
  sends the Mac.
- If anything else on the path is unported on the Mac, it will surface as `exit 86` naming the entry
  point (`metal/src/engine/missing.cpp`); `SAGUARO_METAL_STUBS=log` lists the entry points a code path
  reaches without stopping.

## Remaining Metal stubs on the slot request path

- The slot-drafting path itself is now fully ported: `window_run_rows`, `window_commit_rows`,
  `mtp_prefill`, `mtp_draft` all resolve to real Metal implementations in
  `engines/qfn/metal/src/engine/window.cpp` — no stopping stub on it.
- `slot_rope` is stubbed off on Metal (`stubs_saguaro.cpp`: `slot_rope_enabled()` returns false). Its
  only drafter users (`stage_round` / `chain_launch`) are unreachable on Metal, so this is a benign
  no-op, not a stop.
- `cvec` is stubbed empty (`missing.cpp`): `--control-vector-scaled` is not ported. Not on the draft
  path.
- The generated stopping stubs (`stubs.cpp`) cover CUDA `strata::kernels::*` entry points the Metal
  window does not use (it runs its own MSL kernels), so none is on the active slot path. Any residual
  stub hit would be named by `exit 86` on the Mac gate (see above).

## Open questions

- None blocking. The fix is code-only and Metal-gated; the Mac gate is the confirmation.
- `generate.cpp:30206` (the **solo** decode `--hashes` test path) also copies `ver.final_R_all()`
  DeviceToHost, which would read null on Metal if that test path were ever enabled there. It is not
  the slot-drafting request path and is out of scope for this blocker — noted for a follow-up only if
  the Mac ever runs the hashes path.
- `slot_mtp_rows` is still allocated per slot on Metal even though the Metal drafter never reads it
  (`MtpDrafter::bind` is a Metal no-op). Harmless (load succeeds); left as-is to keep the change
  minimal and the CUDA path untouched. A follow-up could skip the allocation on Metal.