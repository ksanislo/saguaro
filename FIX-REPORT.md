# L0 FIX-REPORT - round 1 (the Ling-3.2-air engine port, `8ef6252c1..970e971f7`)

Finding -> what changed, which commit, how it was checked. `REVIEW-RESULT.md` round 1's verdict was
FIX-FIRST on one finding with five nits. The record this one replaces is `970e971f7:FIX-REPORT.md`
(the U84b round-2 report, superseded by `REPORT-u84b-ling.md` and by this branch's
`REPORT-l0-ling-build.md`, whose new "Review round 1" section carries the same account as part of the
L0 story); `FIX-REPORT-u84b.md` and `REVIEW-RESULT.md` are left exactly as they are - they are those
rounds' records, as round 3's review asked.

Nothing here ran on a card: no CUDA or HIP test binary, no engine start, no model. Every build was
through CMake in `scratch/l0-cfg` (CUDA sm_75, `MAYA_BUILD_TESTS=ON`) and its logs are under
`scratch/` (`r5-*`); every test module was run one at a time, and the GPU ones were only built. The
GPU runs this branch still owes are listed at the end.

## 1. The blocker - "`mv_heads` advances each head's `y` in bytes; the stride is float elements" - fixed (`fa69b2d32`)

The review is right and there is nothing to argue: the heads kernel moves the member
(`v1.1.84:src/ds4/ds4_iq.cu:1554`, whose copy in this tree is `src/hy4/ds4/ds4_iq.cu:1360`), hy4's own
hand-built jobs do it (`src/hy4/hy4_model.cu:5556`, two lines under the `mv_heads` call at `:5543`
that `hy4_experts_test` keeps bit-equal to it), and all four Ling call sites pass output-float counts
(`src/ling/ling_model.cu:2126-2127`, `:2140-2142`, `:4107-4108`, `:4129-4130`). Byte arithmetic on
`b.y` put head `h` at `h * y_stride / 4` floats, inside the buffer and on top of the heads before it.

- **What changed.** The offsets come from a new header, `src/ling/ling_mv_heads.hpp`:
  `mv_head_ptrs(w, xq, xd, y, h, w_stride, xq_stride, xd_stride, y_stride)` advances `w` and `xq` in
  bytes and `xd` and `y` in float elements, typed per member (`const uint8_t*`, `const int8_t*`,
  `const float*`, `float*`) so the units are the members' own, and `src/ling/ling_ds4_compat.cu`
  copies the four into the job member by member. The header says where the units come from (the
  kernel's per-member arithmetic, the callers' values) rather than asserting them.
- **The comments that hid it** are corrected: the `.cu`'s "the strides in bytes", `src/ling/ds4_iq.cuh`'s
  `mv_heads` doc (which now names the units per member and points at the header), and
  `REPORT-l0-ling-build.md`'s "the same kernels, the same bits", which is annotated as the intent the
  landed adapter did not keep until this round rather than quietly rewritten.
- **The test it should have landed with**, two halves:
  - `tests/ling_mv_heads_test.cpp` (new target `ling_mv_heads_test`, no card): the offsets for the
    engine's four call shapes plus two where the caller leaves slack - each member's byte distance per
    head (so a byte step on `y` fails the `float`-step check), head `h + 1`'s `y` exactly `y_stride`
    floats past head `h`'s, head `h` starting on the float after head `h - 1`'s last row where
    `y_stride == n`, and a marking pass over the kernel's write set (`y[c * ycs + row]`) that fails if
    two heads write a float, if a head writes outside the buffer the call sizes, or if output floats
    are never written. **`ALL ling_mv_heads_test PASSED`**, rc=0, directly and through
    `ctest -R ^ling_mv_heads_test$`. Proof it is a check and not a tautology: with the byte form pasted
    back into the header (`scratch/r5/badinc/`) the same binary reports **30,193 failures** and rc=1.
  - `tests/ling_mv_heads_parity_test.cu` (new target `ling_mv_heads_parity_test`, needs a card):
    `mv_heads` against the same H jobs built by hand the callers' way, 36 cases - Q8_0 / Q4_K / IQ4_XS,
    H 1, 2, 8, 9, 17, 65 (across `mv()`'s `kMaxJobs` and past the 64 jobs a call takes at most), ncol 1
    and 4, 0 and 3 floats of slack - compared bit for bit over a buffer poisoned with a NaN no GEMV can
    produce, so a wrong stride shows as heads piled on head 0 *and* a tail left poisoned, with the
    first differing float named by activation and head. **Built here (rc=0, linked); not run** - it is
    a card run (below).

## 2. Nit 2 - "no test exercises `mv_heads` at all" - fixed with the same two targets (`fa69b2d32`)

Grep-clean before; now `mv_heads` is the subject of `ling_mv_heads_test` (host arithmetic, every CI
box) and of `ling_mv_heads_parity_test` (the device side, a card).

## 3. Nit 3 - "`kHeadBatch` duplicates `kMaxJobs`; `mv()` batches internally anyway" - fixed (`b57e75b84`)

`kHeadBatch = 8` was a private copy of `src/ds4`'s `kMaxJobs` with nothing tying the two. Removing the
outer loop entirely is not safe - `mv()` refuses more than 64 jobs a call (`src/ds4/ds4_iq.cu:2572-2573`,
`bool done[64]`), so a 128-head k_b would return false - so the loop now chunks at that ceiling
(`kMvChunk = 64`), exactly as the hand-built reference does (`src/hy4/hy4_model.cu:5560`), and lets
`mv()` split by type into `kMaxJobs` a launch inside each call. One call for a 32-head k_b instead of
four; nothing left here to drift out of step with `src/ds4`. Rebuilt `saguaro-ling` and
`ling_mv_heads_parity_test` rc=0, `ling_mv_heads_test` still `ALL PASSED`.

## 4. Nit 1 - the report's reason for "a CPU-only `all` holds no ling target" - fixed in the report (`d4d0cbced`)

Checked rather than restated: `cmake -S . -B scratch/l0-cfg-default -DMAYA_BUILD_TESTS=ON` rc=0, then
`cmake --build scratch/l0-cfg-default --target help` lists `ling_gu_clamp_test` and `ctest -N` registers it -
that target (`CMakeLists.txt:1743`) sits under `MAYA_NATIVE_EXPERTS` (`:1615/1620`), `MAYA_BUILD_TESTS`
(`:1720`) and `MAYA_CPU_X86` (`:1728`), never under a GPU condition, and at the base it was
`EXCLUDE_FROM_ALL`, so it is step 2 dropping that which put it in a CPU-only plan. What the GPU
condition really keeps out is the rest: `saguaro-ling` / `ling_kernels_test` / `ling_mixed_gu_test`
behind the engine's gate (`:1150`) and `ling_unit_test` / `ling_mv_heads_test` inside
`if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)` (`:377`) - the last needing no card to run, only a
GPU-configured build to exist in, which is how it ran here. The step-2 paragraph now says this; the
scratch directory was configured back with `MAYA_BUILD_TESTS=OFF`, as it was found.

## 5. Nit 4 - "`tools/ling_fit.py`'s refusals still say `maya-ling`" - fixed (`beb83cd09`)

The six the review named (`:298`, `:310`, `:313`, `:315`, `:326`, `:333`) and that function's own doc
line (`:295`) now say `saguaro-ling`, the binary the setup builds and what `saguaro.py`'s
`LING_HIP_PENDING` prints through `LING_EXE.name`. The module header and its planner comments keep
`saguaro-ling`'s upstream name `maya-ling`, which is what the engine prints as - report open question 4
says which is which now. `tools.test_ling_fit` 12 OK; no test reads those sentences except for the
word `AVX2`, which is unchanged.

## 6. Nit 5 - the Models page lists the three Ling sizes on AMD PCs - not changed, deliberately

`serve/model_pull.py:44-53` reads no backend, and making it silent on AMD needs `catalog()` to know
which backend this PC is on: it reads NVIDIA cards through `this_pc()`, so the honest version needs the
same detection `machine_gpus("hip")` does - a ROCm probe added to the path every Models page load
takes - plus an AMD-row test that no catalog test exercises today. That is a design decision with a
cost, not a cheap nit, and it changes nothing a user can act on: `--setup --backend hip --model
ling-...` stops in step 1 through `family_unavailable` (`saguaro.py:8995-8996`) before a byte is
downloaded, which is what `docs/MODELS.md` and `docs/AMD_SAGUARO.md` say. Report open question 2 keeps
it as the manager's call, including the one-line revert the review mentions.

## Followed through from the same round: the count that went stale (`43f96b011`)

Two docs (`docs/AMD_SAGUARO.md:15`, `docs/MODELS.md:200`), `saguaro.py`'s AMD comment and the CMake
block said "five CMake targets"; with the two `mv_heads` tests they are seven, and the CMake note names
the two and which one needs a card. `tools.test_docs_new_engines` 7 OK, `tools.test_setup_ling` 33 OK
(1 skip), `saguaro.py` / `tools/ling_fit.py` `py_compile` clean.

## What was re-run here, and what a card still owes

One module at a time, at this HEAD, CUDA sm_75 configuration, no GPU used:

| what | result |
| --- | --- |
| `maya`, `maya-ds4`, `maya-mm3`, `maya-hy4`, `saguaro-ik2`, `saguaro-ling` (builds) | rc=0, no `error:` in any log |
| `ling_unit_test` | `ALL ling_unit_test PASSED` |
| `ling_gu_clamp_test` | `480 cases (0 types not run), 0 results differ from ggml-cpu's dot - OK` |
| `ling_mv_heads_test` | `ALL ling_mv_heads_test PASSED`; also green under `ctest -R` |
| `ds4_iq1_rows_test` | `36 cases, 0 results differ` under `DS4_IQ1_PDEP=0` and `=1` |
| `ds4_mx_rows_test` | `74392 values compared, 0 differ (18117 NaN = NaN)` |
| `tools.test_setup_ling` / `tools.test_docs_new_engines` / `tools.test_ling_fit` | 33 OK (1 skip) / 7 OK / 12 OK |
| `tools/saguaro/extract_qfn_engine.py` | `serve/qfn_engine.py` byte-identical, 153 definitions, tree clean after |
| `tools/check_hip_compat.py` | rc=0 over `src/`, new `src/ling/ling_mv_heads.hpp` included (`*.hpp` is in `SOURCES`) |

`scratch/l0-cfg/saguaro-ling` was run once **with no arguments**, which prints its env line and its usage and exits
(`src/ling/ling_main.cu:448` and `:1494`): the first `cudaSetDevice` in that file is in `print_mem` (`:204-206`, a
memory report this path never takes) and every other one is after a model load, so no device was touched - no model,
no serving, as round 1's review did to the same binary.
No other engine or test binary was executed here; the CUDA-linked ones the table does not name (`ling_kernels_test`,
`ling_mixed_gu_test`, `ling_mv_heads_parity_test`) were only built.

**Left for the manager, because they need a card** (all three build at sm_75 here, rc=0):
`ling_mv_heads_parity_test` (new - minutes, no GGUF; the run that would have caught the blocker at
speed), `ling_kernels_test`, `ling_mixed_gu_test`. And the two bigger owed runs: the end-to-end Ling
run with a GGUF (report OQ5) and `tools/hip_syntax_check.py` for `src/ling` - now also over the new
`ling_mv_heads.hpp` and the rewritten adapter - on a box with ROCm's clang (report's HIP section).
`saguaro.py` still refuses a Ling setup on AMD until that lands.
