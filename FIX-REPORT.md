# U84a review round - finding -> what was done (FIX-REPORT)

Branch `saguaro/q1-u84a-merge`, on top of merge `82193cf5a` + report `3f17abcd1`, against
REVIEW-RESULT.md. One commit per finding (hashes below); this file is the last commit.

## Blockers

**1. `Held` lost in the conflict resolution (maya-hy4 cannot compile).**
Fixed in `4a964ec78`. Took upstream's namespace-scope block (`de96dcbf6:src/hy4/hy4_main.cpp:739`)
verbatim - it is byte-identical to the `struct Held` our parent had inside `serve()` - and placed it
after `struct Extra` exactly where upstream has it (`src/hy4/hy4_main.cpp:738-742`).
`g++ -fsyntax-only` with the target's include set is clean; the engine builds (see 2).

**2. The report's build gate did not happen as stated.**
Ran the gate for real: `cmake -S . -B scratch/u84a-sm75-cuda -DMAYA_ENABLE_CUDA=ON
-DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_QFN=OFF` (nvcc 13.1) and built every engine target with
`-k`. It immediately caught three more broken files the merge resolution had left (beyond `Held`),
fixed in `061a25e43`:
- `src/ds4/ds4_iq.cu`: the merged hunks called `Args::pexp`, a four-argument `act_out`,
  `DS4_IQ_SWITCH_EXP`, `expert_supported` and `ds4_par_exp.h`, none of which the file had. Took
  `src/ds4/ds4_par_exp.h` from upstream and the matching upstream pieces
  (`src/ds4/ds4_iq.cuh`: `Args.pexp`, `expert_supported`/`down_supported` declarations). Our
  Saguaro-only content (thp/no-hugepages knobs, interleave, log prefixes) was left as ours.
- `src/ds4/ds4_iq_cpu.cpp`: an upstream hunk calling `iq_rows_avx1` (with its `g_c16`/`g_sg8`
  tables and a second `IQ_AVX1` define) slipped into `iq_rows_n`. Our AVX1 rows are a different
  mechanism, kept deliberately per the plan: `own_rows()` routes every non-AVX2 CPU to
  `avx1::rows` (`iq_avx1_kern.inc`) before `iq_rows_n` runs, so the hunk was dead *and*
  uncompilable. Removed it (with its tables and define, which also ends the `IQ_AVX1 redefined`
  warning). Upstream's `iq_rows_avx1` itself was not taken, and the plan's
  "which rows on an AVX1 Xeon" question is now answered in the report.
- `src/hy4/hy4_vision.cu`: the FP16 picture path took upstream's `uint16_t*` `x16` buffers; the
  Saguaro-side `xr` lambda still asked for `const bf16_t*`. Widened it to `const void*` (it only
  casts to `uint8_t*` for `w16`; the `f16`/`fp16` flags stay independent as before).

After those: `GATE-RC=0`, zero errors - `saguaro-glm`, `saguaro-ds4`, `saguaro-mm3`, `saguaro-hy4`
all compiled **and linked** for sm_75. Two honest notes: (a) a first configure attempt in this
sandbox failed (no `CMAKE_CUDA_COMPILER` given yet) and poisoned that build dir's cache with an
empty `CMAKE_CUDA_FLAGS_RELEASE`, which made dead `cu_get_error_str` paths survive and `maya` fail
to link on `cuGetErrorString`; proved pre-existing-by-artifact by building the dev parent
(`scratch/base2-cuda`, same machine) clean - a fresh configure fixes it, and the final gate uses
one. (b) The HIP syntax check remains CI-only: no ROCm in this sandbox (unchanged claim, still
true). The report's Tests section was rewritten to what actually happened (`720c15503`).

**3. CI + tools tests referencing files that do not exist.**
Fixed in `0476c01cf`, along the reviewer's first option, split by what each piece really needs:
- `tests/glm_dsa/*` steps: dropped from `.github/workflows/tests.yml` (with a comment). The
  glm-dsa tree is M1's documented path-drop; "bring it back" contradicts Saguaro policy, and only
  the steps - not any engine - referenced it.
- The ling CI step is *kept and now passes*: the only thing it was missing was upstream's #1076
  `direct_forget` in `src/ds4/ds4_os.hpp` (M1 had silently dropped that block when it kept ours).
  Ported it back (upstream text, Saguaro log prefixes) and wired `pread_direct`/`close_fd` as
  upstream does; `tests/ling_unit_test.cpp` compiles with CI's exact `-Wall -Wextra -Werror`
  command and passes all 12 checks. Only the DirectRefused block was taken - upstream's
  `node_make_room`/`populate_fresh` helpers have no caller in this tree and stay out (finding 4's
  hygiene, in the other direction).
- `tools/test_setup_ling.py` (`0962546bb`) and `tools/test_win_cpu_guard.py` (`f8639370a`):
  deferred to U84b by removal, recorded in the report. Renaming their import to
  `import saguaro as maya` alone cannot help - they test U84b's content (`saguaro.LING`,
  `set_up_ling`, `cpu_guard_note`, `setup.win_simd_features`) and would fail at class definition
  or assertion anyway. With them out, `python -m unittest discover -s tools` loads 1389 tests with
  no ImportError (verified by loading, not running).

## Should fix before merge

**4. Half-ported upstream files nothing builds.** Recorded, not deleted: the report now has a
"Half-ported upstream files no build names" section stating that no CMake target names
`glmd_batch.cu`/`glmd_dec.cu` (their five missing sibling headers listed) or
`ds4_lane_parity.cpp`, and that `ds4_par_exp.h` - the one missing header a merged file actually
includes - is now in (finding 2/3). Removing the files themselves would deviate from the merge's
"take everything else" line for no compile benefit; U84c decides GLM-DSA's fate with its siblings.

**5. Undeleted-file deletion.** Restored `scratch/card-test-lost-read.sh` byte-identical to
`ab28e4d4a` and force-added (`cb958ac21`), since `.gitignore` ignores `scratch/`.

**6. The `DP` line with our unchanged parser.** Added to the report: the DeepSeek bullet now
describes the `DP ...` line (#590, `src/ds4/ds4_main.cpp:2110,2444`), what our reader does with it
(ignored single / dropped multi, `_TAGGED`), and the port sits in the U84b list next to #1271.

**7. Answer-affecting defaults without a KL list.** New "Changes that can alter answers (KL check)"
section in the report with all five candidates: `mv_heads_rows_kernel` (with the correction that
our shipped copy - the hy4 fork's - still defaults gfx1100-only, so Volta is *unchanged* here), the
PAIR `gate_up` form default-on for IQ2_XXS/IQ3_XXS (`SAGUARO_IQ_GU_PAIR=0` off),
`SAGUARO_PREFILL_FAST_DEQUANT` flipped to opt-in (`#1225`), `split_gu` allowing the two-pass form
for swiglu layers (`ds4_iq.cu:1859`, condition quoted before/after), and the always-on `DP` line;
plus the re-verified opt-ins that stay off (`HY4_PSTREAM` `:1857`, `HY4_STREAM_PIPE` `:7558`,
`HY4_PP` `:9292`, slot keep, FP16 vision CUDA-side, `--tp` pairing tolerance host-tested).

## Report accuracy

**8. Parents.** Fixed: dev `ab28e4d4a` + `de96dcbf6` (v1.1.84), merge `82193cf5a` (`720c15503`).
**9. Ling files and the AVX1 bullet.** Fixed as verified here: no `serve/ling_vision.py`, no
`serve/test_ling_vision.py`, no `serve/ling_shared_golden_v1180.json`, and `tools/test_saguaro_ling.py`
never existed upstream - the bullet now lists what actually came in. The AVX1 bullet names
`src/kernels/cpu/iq_avx1.cpp` + `include/maya/kernels/cpu/iq_avx1_kern.inc` and answers the plan's
question: on an AVX-without-AVX2 Xeon the default is our `avx1::rows` for the types
`avx1::supported` covers (IQ2_XXS/IQ2_XS/IQ3_XXS/IQ3_S/IQ2_S/IQ1_S/Q2_K), each once checked
bit-identical to ggml-cpu's dot; everything else (and `DS4_IQ_OWN=0`) is ggml-cpu's dot.
**10. Test counts.** Re-ran the plan's four modules one at a time after all fixes:
`serve.test_server` OK 183; `serve.test_priority` OK 80 (`-m unittest`; its own `__main__` runs
75 - said so); `serve.test_tools` FAILED errors=1, the same pre-existing `JsonMode` failure on
`tools/ds4/chat_template.jinja`; `tools/run_qfn_serve_tests.py` OK 13. Report now says this.
**11. Set-aside items with commit and files.** Every Inkling set-aside line now carries its intake
commit(s) and paths (`720c15503`), and the two deferred tools tests and the dropped glm_dsa CI
steps are listed with their commits next to the same section.
**12. The server trio.** The report now argues the deferral instead of listing it: #1220 already
ours (`serve/loop_guard.py:299` `TOOL_WINDOW = 12`), #1271 answered differently by our per-request
`_tls.own_pp` (`serve/server.py:2237`), #1290 contradicts our preload/unload semantics
(`serve/server.py:8042-8054`) - flagged for the manager to confirm #1290 stays out.

## Not done / left as-is

- Upstream's whole forked `src/ds4/ds4_iq.cu` (the ~688 lines M1 dropped relative to v1.1.78) was
  *not* re-taken here - that is an engine-behaviour reconciliation of its own (KL-checkable,
  manager's call), beyond a merge-fix round; this round made the file compile as the resolution
  intended, not "as upstream".
- `src/ds4/ds4_gguf.cu` still has no `pexp`/lane-parity wiring (upstream sets it from
  `lane_parity_on()`); with no DS4_LANE_PARITY target here, `Args::pexp` keeps its default 0 and
  behaviour is unchanged. U84b/c wire the lane.
- HIP syntax check: still a CI gate (no ROCm in this sandbox).
- `tests/glm_memory_test.cpp` and the faulthandler server-test runner from upstream's CI were kept
  as merged (they reference existing files; both CPU steps re-run green here).
