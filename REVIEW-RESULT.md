VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - p40-nonfinite-136: SAGUARO_SM61_Q8IL default-OFF on sm_61 (git diff 39e2655..HEAD, HEAD = 485fc8be10)

Reviewed 2026-12-10, read-only per REVIEW-BRIEF.md; this file is the only artifact written. Scope note first: the
brief's `39e2655b4f..HEAD` range carries 708 already-reviewed commits (the q1-int-136b integration reviewed at
c1e1319a40, int-136-buildfix at ba533a4964, int-136-buildfix2 at 302bb64971); the task's work is `07edddee24..HEAD`
- three commits (1204c62d5f, 44ea0246d6, 485fc8be10), five files: engines/qfn/src/kernels/cuda/native_mmvq.cu,
engines/qfn/include/strata/kernels/native_mmvq.hpp, engines/qfn/src/kernels/mmvq_il_parity.cpp, CHANGELOG.md,
docs/SETTINGS.md. The report's fast-forward disclosure is accurate: 39e2655b4f is an ancestor of 07edddee24
(`git merge-base --is-ancestor` ok) and the Q8_0 IL feature does not exist at 39e2655b4f (`git show` of
native_mmvq.cu there: 0 occurrences of `sm61_q8il_on`), so the three commits sit directly on the plan's base.

The change is the plan's second branch and it is the right one: the manager's bisect isolated the batched Q8_0
interleaved dp4a kernel (`SAGUARO_SM61_Q8IL=0` -> greedy bitwise 1.3.5's, non-finite gone), the arithmetic is
pinned correct on the CPU and cannot produce a non-finite from finite inputs (verified below), and the cause -
sm_61 execution under CUDA 12.0 - is neither reproducible nor fixable on this cardless box. Defaulting the kernel
OFF ships the bisect's PASS configuration while the `=1` switch stays for the on-card investigation. The single
functional edit is one gate; everything else is comments, one INFO string, one `setenv` in the parity tool, and
docs. No code defect found. Two INFO nits and one pre-existing red-gate observation, none owing a code change.

## What the diff does (verified)

- **The gate** - `sm61_q8il_on()` (engines/qfn/src/kernels/cuda/native_mmvq.cu:3559-3562) was
  `il_env_on("SAGUARO_SM61_Q8IL")` (default ON, `=0` opts out; base 07edddee24:3548) and is now the opt-in idiom
  `v != nullptr && v[0] == '1'` (default OFF, `=1` opts in) - the same form as `sm61_q8rows1_env()`
  (native_mmvq.cu:1285-1292) and dp4a_mmq's `active()` (engines/qfn/src/kernels/cuda/dp4a_mmq.cu:256-259,
  confirmed opt-in there, as the report claims). The gate is the only type-8 decision: `native_mmvq_il_rows_for`'s
  5..8-column branch (:3615) and 2..4-column branch (:3633) both `return 0` for type 8 when it is false, and the
  engine-view accessor `native_mmvq_sm61_q8il_enabled()` (:3756) reports false. `<cstdlib>` is already included
  (:46).
- **Feature-OFF is byte-identical to 1.3.5** - with the gate false, `native_mmvq_il_rows_for` returns 0 for type 8,
  `native_mmvq_il_supported` is false (native_mmvq.cu:3722-3727, `g_tune_rows` aside), and `native_mmvq_il` falls
  back to `native_mmvq` (:3731-3734) - the per-row kernels 1.3.5 ran and the bisect's PASS configuration. The
  kernel never launches, `q8il_note()` never fires, `g_q8il` stays 0.
- **Other cards cannot change** - type-8 rows exist only in `kIlRows_61` (:3447) and `kIlRows58_61` (:3508);
  `kIlRowsShared` (:3402), `kIlRows_70` (:3417), `kIlRows_60` (:3426), `kIlRows_75`/`_qwen4`, `kIlRows_86` (:3452),
  `kIlRows_120`, `kIlRows58_120` hold no type-8 entry (read all), so under the old default-ON those cards already
  answered 0 for type 8 - the earlier gate changes nothing for them. The `SAGUARO_MMVQ_IL_ROWS` env-row override
  (:3622-3623) still precedes the 2..4 gate, so a test forcing type-8 rows still works - pre-existing order,
  unchanged, and documented ("unless a test names rows for type 8"). The type-8 table rows are kept as speed data
  for the `=1` opt-in and the retune, as the report says.
- **The INFO string** - `q8il_note()`'s "why" (:3711) now reads "(SAGUARO_SM61_Q8IL=1 opts it in; 1.3.6 ships it
  off on sm_61)"; the first-take line (:3713-3715) and the every-8192 counter (:3716-3717) are untouched, so the
  line's presence still proves the kernel ran and (under the new default) its absence on the P40 is the manager's
  list-item-1 proof. A tree-wide grep finds no consumer of the old "(SAGUARO_SM61_Q8IL=0 turns it off)" string.
- **The parity tool** - mmvq_il_parity.cpp:326 `setenv("SAGUARO_SM61_Q8IL", "1", 1)` at the top of `main`, before
  `cudaStreamCreate` (:328) and `check_tables()` (:330). Ordering is sound: `sm61_q8il_on()` is a function-local
  static initialized on first call, and the first type-8 `native_mmvq_il_rows_for` call is check_tables's :308 -
  the earlier :277-304 calls are types 23/12/13/14/11, where `type == 8` short-circuits before the gate. With
  `=1` forced, all six type-8 assertions in check_tables (:308-310) hold by hand: (61,8,2,2560)=2,
  (61,8,5,10240)=2 (kIlRows58_61 r[0][3]), (86,8,2,10240)=0 (kIlRows_86 has no type 8), (120,8,5,10240)=0
  (kIlRows58_120 has no type 8), (61,8,2,512)=0 (cls 0), (61,8,8,512)=0 (r[3][0]=0). The rows 1/2/4 `run_case`
  cases drive the kernel through `native_mmvq_il_tune` (independent of the switch) and assert
  `diff == 0 && nonfinite == 0` (:156); the r=0 case takes the table. No assertion was changed.
- **Docs** - docs/SETTINGS.md:2484 (default column "off on sm_61 (1.3.6)" + the blocker/bisect/opt-in prose) and
  CHANGELOG.md:54-67 (inside "### Saguaro 1.3.6 (unreleased)", :22) match the code. The native_mmvq.hpp doc
  comments (:186, :198) are comment-only. The report's line citations all check out: :3559, :3615, :3633, :3756,
  :3711, :3447, :3507-3508, hpp :186/:198, parity :326, `sm61_q8rows1_env` :1285; `int-engine-excerpt.log` is
  indeed absent from the worktree (the report says so).
- **No setup/default writes the switch** - engines/qfn/src/core/nv_defaults.cpp's sm_61 table (mj==6 && mn==1,
  :69-80) holds only `SAGUARO_PATTN_SM60`, and `apply_nv_defaults` never lists `SAGUARO_SM61_Q8IL`; a tree-wide
  grep finds no config/setup/tooling writer, so the shipped default is purely the C++ decision. No tools/ or
  tests/ script references mmvq_il_parity, so nothing depends on its old default-sensitive behaviour.

## The math claim (spot-checked, holds)

`q8il_dot` (engines/qfn/include/strata/kernels/q8il.hpp:64-68) is two chained `STRATA_Q8IL_DP4A`s into an int32
plus `d0 * d1 * (float)sumi` - the same expression and order as the per-row `small_q8_dot(const Q80Block*)`
(native_mmvq.cu:757-769). A bounded int32 accumulator (the report's ~+-131072 for 32-value blocks) with two finite
fp16 block scales cannot yield a non-finite from finite inputs, and the diff touches no kernel body, no launch, no
geometry - only the gate, comments, one string and the tool's `setenv`. The "math is not the bug, execution is"
conclusion is sound, and defaulting OFF is the safe branch of the plan.

## Tests run (this box, CPU-only, one at a time) and results

- **`q8il_rows_test`** (the plan's CPU reference test; CMake target engines/qfn/CMakeLists.txt:1899-1902):
  rebuilt with the report's exact command (`g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra
  -Iengines/qfn/include engines/qfn/src/kernels/q8il_rows_test.cpp`) -> rc 0, no warnings; ran -> **OK** (rc 0):
  all 70 IL-walk cases (columns 2..8 x 10 block counts) "bitwise" against the exact per-row walk, and
  `q8il_dot == byte-wise scalar reference (1e6 pairs)` "bitwise". The test includes only q8il.hpp (:13), so the
  diff cannot affect it - it stands as the math gate, as the report says.
- **`tools/test_repeatable_switches.py`** (unittest): **5/5 OK** - the switch is still read (the classifier's READ
  regex matches `std::getenv("SAGUARO_SM61_Q8IL")` - "getenv" contains "env"), still classified (NEUTRAL, :639),
  not stale in either list.
- **The env-flip idiom, re-checked independently** (my own scratch/gate_check.cpp, host g++ -std=c++17
  -Wall -Wextra -O2, rc 0): the new gate body copied verbatim -> unset OFF, `=1` ON, `=0` OFF, `=10` ON, `=true`
  OFF, `=2` OFF, empty OFF - matching the documented "=1 opts in" semantics and the Q8ROWS1 idiom. (Note the
  deliberate semantic tightening: under the old `il_env_on`, any non-"0" value read ON; no shipped config writes
  the switch, so nothing in the field is affected.)
- **Hygiene**: the three commits each name only their own files (1204c62d5f: the three code files; 44ea0246d6: the
  two docs; 485fc8be10: native_mmvq.cu, comment-only - verified the comment-only claim by reading the diff), no
  attribution trailer lines in any message; `serve/qfn_engine.py` untouched by the task (the only change in the
  brief's wider range is eb4fd4e2e9 via aa58c228a1, reviewed and merged earlier); this tree has no
  `tools/saguaro/extract_qfn_engine.py` / `engines/qfn/serve/server.py` generator pair (verified absent), so the
  generated-file check is moot, consistent with the two prior reviews; no locks, no threads, no stdout added (the
  stderr `q8il_note` write and its atomic counter pre-exist); no paths outside the repo, no secrets in any added
  line.

## Findings

### LOW-1 (pre-existing, not this task's) - tools/test_repo_tidy is red at HEAD, and stays red with this review's commit

- tools/test_repo_tidy.py:12,22 flags any tracked path matching `(REPORT-|REVIEW-|PLAN-|FIX-REPORT|CARD-)*.md` or
  `scratch/`. At HEAD two tracked paths match: `REPORT-int-136b.md` and `REVIEW-RESULT.md` (this file, committed
  per the house convention - c1e1319a40 and 302bb64971 each committed it the same way). Both are tracked at the
  task's base 07edddee24 too, so the task's three commits add no red; the plan's own
  PLAN-/REPORT-p40-nonfinite-136.md are untracked worktree files. The prior review (c1e1319a40 MEDIUM-1) already
  prescribed the fix - `git rm --cached` both at the merge - and this review cannot apply it (REVIEW-BRIEF.md:
  this file is the only artifact). Noted so the manager is not surprised; the fix is two index commands at the
  merge, no code touched.

### INFO-1 - the shipped default-OFF policy is not pinned by any in-tree CPU test (disclosed; acceptable)

- The report's Limitations section says this and I confirm it: mmvq_il_parity now forces `=1` (:326), so it
  verifies the opt-in path but cannot verify the shipped OFF state, and `native_mmvq.cu` cannot compile without
  nvcc/hipcc, so no pure-CPU table test of the gate exists on this box. The OFF state is nevertheless verified
  three ways: the manager's on-card bisect (`=0` -> bitwise 1.3.5 PASS), my standalone env-idiom re-check above,
  and the code path (gate false -> rows 0 -> `native_mmvq` fallback at native_mmvq.cu:3731-3734, the 1.3.5 path).
  Optional marginal follow-up: a one-off on-card run of the parity tool's check_tables without the forced
  `setenv` would pin the table answer 0 under the default; not worth a change on its own.

### INFO-2 - the docs' "unset or `=0` keeps ..." phrasing is one word short of exact

- CHANGELOG.md:65-66 and docs/SETTINGS.md:2484 say "`=1` opts it back in ..., unset or `=0` keeps Q8_0 on
  native_mmvq's per-row kernels". Under the new `v[0] == '1'` idiom, ANY value other than a leading "1" (e.g.
  `=true`, `=2`) keeps it off - the phrasing matches the established Q8ROWS1/DP4A idiom wording and the primary
  "=1 opts in" statement is correct, so this is cosmetic only. No change owed.

One design note, not a finding: `native_mmvq_il_tune` / `SAGUARO_MMVQ_IL_ROWS` bypass the gate by design (a test
must be able to force type-8 rows on any card - native_mmvq.cu:3622-3623, :3724-3726), pre-existing and unchanged
by this diff; the report's parity comment acknowledges it.

## GPU tests owed to the manager (none run here; the report's on-card list, endorsed as written)

1. **Engine run, 1.3.6 defaults (no env)** on the P40 - confirm the fix: greedy output bitwise 1.3.5's, no
   non-finite, and no `saguaro q8 rows sm61:` line (the kernel never ran; `native_mmvq_sm61_q8il_taken() == 0`).
2. **`mmvq_il_parity` on the P40** (forces `=1`) - the decisive kernel-isolation test: FAIL (non-finite / bit
   diff) -> the batched kernel is wrong in isolation -> sm_61/CUDA 12.0 codegen; PASS -> look at the engine's
   invocation or an interaction.
3. **Engine run with `SAGUARO_SM61_Q8IL=1`** - reproduce the non-finite, confirming the switch still gates the bug.
4. **Column-range split** with `=1`: `SAGUARO_MMVQ_IL_WIDE=0` vs `SAGUARO_SM61_TABLE=0` - 2..4- vs 5..8-column
   (CP=8, Q8_0-only on sm_61) Q8_0 path.
5. **Forced-rows sweep**: `SAGUARO_MMVQ_IL_ROWS=8:<ncols>:<r>` at rows 1/2/4 on the head/projection shapes.
6. **Codegen diff**: `cuobjdump`/`nvdisasm` the sm_61 `IlQ8_0` kernel built with CUDA 12.0 (Paul's path) vs a
   newer ptxas; a CUDA 12.0-vs-newer whole-engine build comparison.
7. **Retune + re-enable** for 1.3.7 if (2) passes: `mmvq_il_parity --bench --emit-table` on the P40, re-measure
   the kernel's win (the bisect's solo 67.3->65.0, n2 41.5->42.4, 32K read 939->930 are the manager's), then flip
   the default back ON.
8. **Paul's sm_61 CUDA 12.0 build of engines/qfn** - the real compile gate for the one functional `.cu` change
   (the gate lambda; the rest is comments and one string literal, but the whole file must still build).

## Conclusion

The fix is correct, minimal, conservative and well-evidenced: one gate flip that makes the shipped engine run the
bisect's PASS configuration, the switch and the tables kept for the on-card investigation, docs and CHANGELOG
matching, commits clean, and every CPU-checkable claim reproduced by this reviewer (q8il_rows_test OK,
test_repeatable_switches 5/5, the env idiom re-checked, the math spot-checked against `small_q8_dot`, the
check_tables assertions hand-verified under the forced `=1`). MERGE; drop the two tracked task files from the
index at the merge per tools/test_repo_tidy's own message (LOW-1, pre-existing).