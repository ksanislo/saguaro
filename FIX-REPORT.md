# FIX-REPORT - the review (REVIEW-RESULT.md, diff fba6d7e02..79970cd38) + the manager's card batch 18 (CARD-RESULT-batch18.md)

Fix round on top of `79970cd38`; every numbered fix is its own commit (`git log fba6d7e02..HEAD`).
Nothing here changes an answer: the OFF paths stay untouched (the give-back's `any` return still precedes every
device call; `HY4_KV_VRAM_ELASTIC=0` still short-circuits before `hip_vmm_here`; `HY4_KV_HOST_ELASTIC=0` still
never probes), the CUDA VMM members stay byte-identical, and `serve/qfn_engine.py` was not touched.

## FIX-FIRST - the HIP build (card batch 18)

**Both asks fixed: `81ee9ccb1` (the casts) and `679170469` (the checks).**

* *The casts.* ROCm's clang refuses arithmetic on a `void*` where nvcc takes the GNU extension - and `hipDeviceptr_t`
  IS a `void*` there. The five sites the card's error log names plus the one the grep of the diff adds -
  `kv_vmm_back`'s `hipMemMap` (:4455), `hipMemSetAccess` and its refusal's `hipMemUnmap`, the memset refusal's
  `hipMemUnmap`, and `kv_vmm_free`'s per-span `hipMemUnmap` - walk the bytes as `(char*) base + off` and cast the
  sum, the shape the grow's own `cudaMemset` already used. The grep the card asked for: those five are all of the
  new `void*` arithmetic in the diff - the memset took a `char*` all along, `hipMemAddressFree` and the CMake
  configure snippet cast without arithmetic, and nothing else in the diff (`hy4_elastic.hpp`, `CMakeLists.txt`,
  `saguaro.py`, `tools/mem_vs_ctx.py`) touches a pointer.
* *The checks fail on this off the card.* `tools/check_hip_compat.py` gained a `void_arith` scan: every line the
  HIP build compiles (its existing `hip_lines`) with a cast to `(void*)` / `hipDeviceptr_t` followed by `+` / `-`
  (a `->`, an index, or a cast that closes around the sum - ik2's `(hipDeviceptr_t) (base + i * unit)` - does not
  match; `+=` / `-=` do). Proven both ways: run over `60e24b571`'s own `hy4_model.cu` it names exactly the card's
  five lines (4441, 4451, 4453, 4462, 4578), and the fixed tree reads clean. `tools/hip_syntax_check.py` adds
  `-Wpointer-arith -Werror=pointer-arith` after `-w` (:67); ROCm's clang makes the arithmetic a hard error in its
  C++ pass anyway - the card log shows a bare `error:` - and the fence proved on gcc that a plain `-Werror=` next
  to `-w` gets swallowed (rc 0 in both orders), so the static scan is the check that carries the promise where no
  ROCm clang exists; this fence has none, exactly as the review recorded.

## Review finding 1 (LOW) - the probe NOTE contradicted the eager fallback (nit 1, `e889181b4`)

Fixed as the review prescribed: `caches()` now prints `NOTE the host-pointer attribute is refused ...` on
`kv_host_proved && lazy` (:4660), so where the probe proved the world but `GranuleArena::open` then failed, the
log says only what is true - the eager INFO and its own `NOTE elastic pinned rows off`. Card-test item 3's
"appears exactly once ... where the arena opened by the probe" now holds on that edge too, and the report's open
question 2 reading ("no NOTE line at all = the eager path by refusal") reads right again.

## Review finding 2 (LOW) - `hip_vmm_here()` cached through a transient `0` (nit 2, `acbdb3a26`)

Fixed with both of the review's cheap options at once: the probe computes into a local and the member is written
once (no reader can catch an in-between `0`), and the member is a `mutable std::atomic<int>` (:2057-2071), which
closes the formal unsynchronized read/write too. The macro-off path keeps its single `hip_vmm = 0`. Behavior is
unchanged for today's single load thread; the enclosing class already held non-copyable members (`kv_arena`'s
`vector<unique_ptr<GranuleArena>>` since G3), so the atomic costs nothing structurally.

## Review finding 3 (NIT) - `kv_host_give_back()` left the last GPU current (nit 3, `07ff87076`)

Fixed: the every-GPU drain is wrapped in the `cudaGetDevice` / `cudaSetDevice` pair
`every_device_registers_at_own_address` uses (:4236+), restoring the caller's device before the `release()`s.
The `any` early-return still precedes every device call, so the eager / `arena == null` paths stay exactly as the
review verified them.

## Review finding 4 (NIT) - probe guard differed from GLM's (nit 4, `89c84919d`)

Fixed: `#if defined(_WIN32)` (:324), GLM's spelling, so a hypothetical non-Linux non-Windows port answers the
probe the same way in both engines. Nothing else on Linux changes.

## Review finding 5 (NIT) - HIP `vmm_granule` trusted RECOMMENDED (nit 5, `16292d0e6`, report line `02d26d66f`)

Fixed on the HIP branch: ik2's `granule_rounding` guard (`src/ik2/ik2_vmm.hpp:358-380`) - the MINIMUM is the
support test and the fallback, RECOMMENDED joins only when a power of two and not below the minimum. A driver
reporting a recommended under its minimum used to pass `hip_vmm_here`, reserve, and then refuse every grow's
`hipMemCreate` per request; now it starts eager, honestly. The consistency argument the review offered for
leaving it runs the other way for this branch: HIP's whole shape claims ik2's card-proven sibling, and ik2 is
guarded there. The CUDA branch keeps its card-proven RECOMMENDED shape untouched (the review's checklist charges
those members byte-identical). `REPORT-g12-hy4-hip-elastic.md` section 2b's line was updated to match.

## Review finding 6 (INFO) - alignment-0 reservation - not changed

Nothing to do: the review records the deviation as the documented card row and complete fallbacks. Section 2b of
the report says it, and QFN's always-0 shape is its provenance.

## Review finding 7 (INFO) - the grow's plain memset - comment added (`1d66ef81c`)

Code was "correct as written"; the review's ask was the comment, and it is in (the `kv_vmm_back` memset,
:4473): the blocking kind is the ordering - every engine stream here is `cudaStreamNonBlocking`, so ik2's
stream-memset shape could not be copied, and the wait (one per grow, O(log) per conversation) is what guarantees
the span is zero before a kernel names it. The zeroing value the review recounts needed no change.

## Review findings 8 and 9 (INFO) - not changed

8 records the intentional CUDA-visible probe gate (P125w's, as GLM/QFN do) and 9 the pre-existing mixed-rig
charge/allocation disagreement, already the report's open question 3. Both are observations; the report already
states each precisely.

## Verification in this round (one at a time, per the plan's set)

* `ninja -C scratch/build-g12-hy4 maya-hy4 hy4_elastic_test` -> clean; the only warning is the pre-existing
  :8524 control-reaches one in untouched code. (This CUDA build is the compile-check for the shared-path edits:
  the NOTE gate, the give-back restore, the probe guard; the HIP-only branch's first real compile is now the
  mortar rerun, which is the point of the card.)
* `./scratch/build-g12-hy4/hy4_elastic_test` -> **ok**.
* `python -m unittest tools.test_mem_vs_ctx` -> **Ran 44, OK**.
* `python -m unittest tools.test_setup_hy4` -> **Ran 35, OK**.
* `python tools/check_hip_compat.py` -> clean, now including "no void* arithmetic"; run against the card's
  pre-fix file it names exactly its five lines.
* `tools/hip_syntax_check.py` -> not runnable in this fence (no `/opt/rocm`, the state the review recorded);
  its two new flags ride for the machines that have it.
* The mortar rerun (CARD-RESULT-batch18.md's two memory pairs, report section 6's checklist) is the next evidence
  and stands unchanged.
