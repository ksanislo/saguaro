# REVIEW-RESULT - L0 (Ling-3.2-air's engine builds in this tree), round 2

MERGE

The round-1 blocker is fixed and the fix is exactly what the kernel and every caller define: the head offsets now
live in `src/ling/ling_mv_heads.hpp`, where `w`/`xq` advance in bytes and `xd`/`y` in float elements - the units
`mv_heads_kernel`'s own typed-pointer arithmetic gives them - and the two tests round 1 asked for landed with it.
All four fixable nits landed; the fifth (Models page on AMD) stands as the manager's open question, unchanged and
documented. Nothing blocks the merge; what is still owed is card time, not code. My runs are in `scratch/r6-*`
(logs, `blockcheck.txt`, `badhdr/` + `badtest` for the tautology check).

Reviewed: `git diff 8ef6252c1c080a37963c6f09287c69c39261c5cd..HEAD` (16 commits, 19 files, +1211/-327; the code is
`59e31f6b3..beb83cd09` plus the two new test files, the rest being the round's records) against
`PLAN-l0-ling-build.md` and `REPORT-l0-ling-build.md` (whose "Review round 1" section is this round's subject).

## The blocker is fixed, and fixed with the test it should have landed with

- `src/ling/ling_mv_heads.hpp:32-33` advances each head with typed pointer arithmetic - `w + h*w_stride`
  (`const uint8_t*`), `xq + h*xq_stride` (`int8_t*`), `xd + h*xd_stride` and `y + h*y_stride` (both `float*`) - which
  is byte-for-byte the contract of the kernel it replaces: `b.w/xq += blockIdx.y * *_st` moves bytes,
  `b.xd/y += blockIdx.y * *_st` moves float elements
  (`v1.1.84:src/ds4/ds4_iq.cu:1551-1554`, same lines of this tree's `src/hy4/ds4/ds4_iq.cu:1357-1360`). It also
  matches the tree's hand-built reference, `src/hy4/hy4_model.cu:5545-5556` (`j.y = y + (size_t) h * ldyh` on a
  `float*`, kept bit-equal to the `mv_heads` call at `:5543`), and all four Ling call sites, which pass `y_stride`
  as the head's own output in elements: `src/ling/ling_model.cu:2127` (`KL`), `:2142` (`v_head`), `:4108`, `:4130`
  (window forms, with `ycs = H * KL` / `H * v_head` so the activations stride all heads - mirrored exactly by the
  test's `k_b window` / `v_b window` shapes).
- `src/ling/ling_ds4_compat.cu:29-39` chunks only at what `mv()` takes a call (64: `src/ds4/ds4_iq.cu:2572`
  `if (n > 64) return false`), the way the hand-built form does (`src/hy4/hy4_model.cu:5560`); round 1's
  `kHeadBatch = 8` duplicate of `kMaxJobs` is gone (nit 3 done), and a whole `MvJob` copy keeps `ld`/`ycs`/`bias`/
  `alpha` shared exactly as the reference jobs do.
- The tests are real, not tautologies. `tests/ling_mv_heads_test.cpp` (CPU, new target at `CMakeLists.txt:1226-1228`)
  holds the offsets to the engine's four call shapes plus two padded ones and to the buffer a call sizes; I re-ran
  it - `ALL ling_mv_heads_test PASSED`, rc=0 - and independently poisoned the header the sanctioned way (a
  scratch copy with round 1's byte-form `y` re-inserted, tree untouched): **30,193 failures**, rc=1, matching the
  report's number exactly (`scratch/r6-mv-heads.log`, `scratch/r6-badtest.log`).
  `tests/ling_mv_heads_parity_test.cu` (36 cases, poison buffer `0x7fc00001`, bit-compares `mv_heads` against the
  hand-built jobs, H across `mv()`'s 8-jobs-a-launch and 64-jobs-a-call boundaries) **builds** rc=0 at this HEAD
  and was **not run** - it needs a card.

## Behaviour with the feature OFF is unchanged - checked, not trusted

- `git diff 8ef6252c1..HEAD -- src/ds4 engines` is empty; the only shared source that changed is
  `src/hy4/ds4/ds4_iq_cpu.cpp` (+53, nothing removed), and its four added blocks are **contiguous, byte-equal
  slices of `v1.1.84:src/ds4/ds4_iq_cpu.cpp`** at its lines 1828, 1879, 1894 and 1980 - the exact positions the
  report names (`scratch/r6/blockcheck.txt`; all 53 lines also byte-equal line-for-line, `scratch/r6/added_lines.txt`).
- `MAYA_LING_SWIGLU` is defined for the four Ling-feature targets only (`CMakeLists.txt:1174` saguaro-ling,
  `:1196` ling_mixed_gu_test, `:1210` ling_mv_heads_parity_test, `:1745` ling_gu_clamp_test); a scan of
  `scratch/l0-cfg/build.ninja` finds it in no other target's DEFINES.
- I ran the report's preprocess check rather than verify it structurally: with each engine's **recorded** command
  (`ninja -t commands`) over the current file and the base blob, `maya-hy4` and `saguaro-ik2` both preprocess to
  the **same 136,807 non-blank lines, identical sha256** at base and HEAD; with saguaro-ling's flags the file
  becomes 136,847 lines, so the define demonstrably adds only the hooks. Those two engines' objects are the same
  code with the feature off.
- `ling_gu_clamp_test` compiles the very CPU lane the engine links: the two defines the engine passes besides
  `MAYA_LING_SWIGLU` (`MAYA_DS4_IQ_ONLY`, `DS4_IQ_MIN_FORMS`) appear nowhere in `src/hy4/ds4/ds4_iq_cpu.cpp` or
  any header it reaches (only in `src/hy4/ds4/ds4_iq.cu`, the GPU file), so the test's flag set compiles exactly
  the engine's CPU-lane code. It is green at this HEAD.

## Routing, gate, generator, hygiene

- Header routing holds: `src/ling/ling_parity.cpp:4`'s quoted include lands on `src/ling/ds4_gguf_cpu.hpp` (the
  file's own folder), which is one `#include "../hy4/ds4/ds4_gguf_cpu.hpp"` - the same file
  `src/hy4/hy4_lane.hpp:15` reaches through its folder - so one TU reads the entities once; `src/hy4/ds4/
  ds4_gguf_cpu.cpp:2` takes its own. The engine's `-I` puts `src/ling` first (`CMakeLists.txt:1167`) and
  `src/ds4/ds4_iq.cu` keeps finding its own header by the same rule.
- The gate: `family_unavailable("ling", …)` verified live at this HEAD - `None`/`None` for None/cuda,
  `LING_HIP_PENDING` for hip, the NO_ENGINE Metal line for metal (`saguaro.py:8995-8996`); `check_pc`'s arm kept
  (`saguaro.py:1834-1839`); no stale `LING_PORT_PENDING` in live code (the only hit is the comment recording its
  removal, `serve/model_pull.py:49`). All five old targets plus the two new tests are in the CUDA `all` - the one
  remaining `EXCLUDE_FROM_ALL` in the ling block is the comment saying none is excluded (`CMakeLists.txt:1111`).
  A plain CPU-only configure's `all` holds no ling target because tests are off there; with tests on it holds
  exactly `ling_gu_clamp_test`, CPU-only and green - the report's step-2 paragraph now says this correctly (nit 1's
  wrong reason fixed).
- Generated file: `serve/qfn_engine.py` is absent from the branch diff, and `tools/saguaro/extract_qfn_engine.py`
  regenerates it byte-identical (153 definitions) with the tree clean afterwards - no hand edit.
- No new locks, threads or stdout in any added line (scan clean; the only `thread_local` is inside the byte-equal
  upstream hook copy); no path outside the repo and no secret in the added lines; `FIX-REPORT.md`/`REVIEW-RESULT.md`
  replacement follows the tree's convention and cites the superseded record by hash.

## Rebuilt and re-run here, one module at a time, nothing on a card (scratch/r6-*)

`ninja` rebuilt `maya`, `maya-ds4`, `maya-mm3`, `maya-hy4`, `saguaro-ik2`, `saguaro-ling`,
`ling_mv_heads{,_parity}_test`, `ling_unit_test`, `ling_gu_clamp_test`, `ds4_iq1_rows_test`,
`ds4_mx_rows_test` rc=0, no `error:` (`scratch/r6-build.log`); `ling_kernels_test` / `ling_mixed_gu_test`
up to date. CPU tests: `ling_mv_heads_test` ALL PASSED; `ling_unit_test` ALL PASSED; `ling_gu_clamp_test`
480 cases, 0 differ; `ds4_iq1_rows_test` 36 cases, 0 differ under `DS4_IQ1_PDEP=0` **and** `=1`;
`ds4_mx_rows_test` 74,392 values, 0 differ. Python: `tools.test_setup_ling` 33 OK (1 skip),
`tools.test_ling_fit` 12 OK, `tools.test_docs_new_engines` 7 OK. Every number matches the report.

## Owed to a card (built here, not run - the cards serve other work)

`ling_mv_heads_parity_test` (the small run, minutes, no GGUF - it decides the "same bits" question open question 1
kept asserting), then `ling_kernels_test`, `ling_mixed_gu_test`, and the first end-to-end `saguaro-ling` run
(open question 5). Note for the manager's ctest picks: like the tree's existing GPU tests
(`tests/ling_kernels_test.cu`'s `CHECK_CUDA`), the new parity test fails loudly rather than skipping when no device
exists. The HIP syntax check of `src/ling` is owed exactly as the report's section says; `LING_HIP_PENDING` holds
the AMD offer until it lands.

## Notes (no action required)

1. OQ2 unchanged by design: the Models page still lists the three Ling sizes on an AMD PC (`serve/model_pull.py`'s
   `catalog()` has no backend notion); the setup still refuses in step 1 before anything downloads, and the report
   says plainly why silencing it is a decision rather than a nit-sized edit. The manager's call.
2. `CMakeLists.txt:1106` says the build "gets through 14 of 15 objects" - the target has 15 sources and the link
   proves all 15 compile; one word off in a comment.
3. OQ1 (the adapter's one-launch-per-8-heads vs upstream's heads-kernel family) and OQ3 (HIP path never compiled)
   stay open as the report records them - both now have a concrete, testable next step rather than an assertion.
