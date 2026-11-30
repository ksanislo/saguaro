# U84b FIX-REPORT - round 1 (review of the Ling-3.2-air wiring, bccf5698f..2b7c191cd)

Fixes for `REVIEW-RESULT.md` round 1 (verdict FIX-FIRST). Each finding: what changed, which commit,
and how it was checked. Steps ran one at a time; the engine build gates ran in a fresh
`scratch/u84b-sm75b` (Release, `CMAKE_CUDA_ARCHITECTURES=75`, CUDA on, HIP off, nvcc 13.1).

## 1. "The plan is not implemented at HEAD" - fixed

The wiring landed in three commits on top of `2b7c191cd`:

- `f9b953f24` (2b-1): the CMake `saguaro-ling` target and the six upstream headers it compiles
  (`glm_env.hpp`, `glmd_{f16_guard,route}.hpp`, `glmd_{arch,had,rope}.cuh`) - U84a's recorded
  trap, taken with the target that needs them.
- `88708b366` (2b-2): `saguaro.py` - the `LING_*` constants, the setup section (`set_up_ling`
  steps 1-8, the fit planner call, the config writer), the family registry, the `--setup` /
  `--model` / `--ling` CLI, the calibration reset, and the two tools-test modules
  (`tools/test_maya_quants.py` ling rows, `tools/test_setup_ling.py` new).
- `8f4fa5b3a` (2c): `serve/models.py` (ling family, contexts, the Model card fields),
  `serve/server.py` (`engine_kind`, the ling engine's command handling), `docs/MODELS.md`
  (the Ling-3.2-air section), and `tools/test_maya_refresh_targets.py` (ling target hunk).

## 2. "`--model ling*` silently set up MiniMax" - fixed (same commits)

`model_option` got its ling branch (v1.1.84 maya.py:12655-12662, the `ling_listed` guard plus
`a.ling_quant`): a `ling*` id that the download table does not list now fails the way v1.1.84
fails it (with the "not available yet / your own GGUF" line), and a listed one sets
`a.model = LING` and `a.ling_quant` instead of falling through to the MiniMax default. Covered by
`tools/test_setup_ling.py` (the picker/model-option group) and the `test_maya_quants.py` ling rows.

## 3. "CI's tools step fails" - fixed (`88708b366`)

`tools/test_maya_quants.py` `IDS` grew the three ling sizes (+ the `setup_command` ling row);
the module passes again (`python -m unittest tools.test_maya_quants` - one run, as the plan
names it), and the re-taken `tools/test_setup_ling.py` and the `test_maya_refresh_targets.py`
ling hunk pass (`tools/test_maya_refresh_targets.py` - one run).

## 4. "The one hard conflict has never been compiled" - gate results

The sm_75 gate ran in the fresh dir on the branch HEAD (merge `f3608f747` included):

- **saguaro-hy4**: builds and links clean (`Building CUDA object .../hy4_model.cu.o`,
  `Linking CXX executable saguaro-hy4`, rc=0) - the `~Impl` StageHost/G3 resolution compiles.
- **saguaro-ling**: does NOT compile against this tree's `src/ds4`, and this round does not
  pretend otherwise. (Round 2 corrected this list: its first two items were wrong - `ds4_iq::mma_run` is
  called nowhere in `src/ling`, and `ds4_iq.cuh` is on this target's include path (`CMakeLists.txt:1155`,
  `src/ds4` in `target_include_directories`, the same list `v1.1.84:CMakeLists.txt:1248` gives) - and it
  missed the error the build actually stops on first. The file `CMakeLists.txt` points its reader at is
  this one, so the corrected list is here and in `REPORT-u84b-ling.md` step 3; what follows is the list a
  port engineer should follow. Rebuilt at round 2's HEAD in `scratch/u84b-review-cfg`
  (`ninja -k 0 saguaro-ling`, `scratch/r2-ling-target2.log`): 12 of the 14 objects compile - among them
  `glmd_dec.cu.o` and `glmd_batch.cu.o`, once the seventh intake header arrived (`9254cdda0`) - and two
  fail:)
  1. `src/ling/ling_model.cu`: `namespace "maya::ds4::gguf::iq" has no member "mv_heads"` at :2127,
     :2142, :4108, :4130. Its `#include "ds4_iq.cuh"` resolves to the flat `src/ds4/ds4_iq.cuh`, which
     declares `mv` (:165) and no `mv_heads`; this tree carries `mv_heads` only in the nested
     `src/hy4/ds4/ds4_iq.cuh:168` (used by `hy4_model.cu:5543`), where upstream has it in the flat header
     (`v1.1.84:src/ds4/ds4_iq.cuh:168`). The port owes the heads GEMV in the flat `src/ds4` lane.
  2. `src/ling/ling_parity.cpp`: the flat-vs-nested `ds4_gguf_cpu.hpp` cluster - its own include takes the
     flat `src/ds4/ds4_gguf_cpu.hpp` and `ling_parity.hpp:5` → `src/hy4/hy4_lane.hpp:15` the nested
     `src/hy4/ds4/ds4_gguf_cpu.hpp`, and one TU then defines `maya::ds4::gguf`'s `kMxCpuMaxN`, `IqCpu`,
     `MxTier`, `mx_act_bytes`, `mx_quant` twice and gives `mx_rows_tier`'s parameter 10 a default argument
     twice. The nested copy has the `iq_cpu_q4x_*` lane (`:86`) the flat one lacks; reconciling the two
     into one header is the port item round 1 meant to say here.
  This is exactly the U84a-recorded "half-ported upstream files no build names" trap, now named
  by a build and - per the round-1 verdict - it cannot be papered over: `cmake --build .` now
  builds everything else and the gate keeps failing until the engine port lands. Until then the
  five `saguaro-ling` targets are `EXCLUDE_FROM_ALL` (documented in `CMakeLists.txt`), so the
  default build - the thing the branch broke for everyone else - is green, and the engine still
  builds on demand with `cmake --build . --target saguaro-ling`, failing loudly. Round 2 also took the
  offer away until then (`LING_PORT_PENDING`: README, `docs/MODELS.md`, `docs/AMD_SAGUARO.md`, the picker,
  the Models-page catalog and `--model`'s help, and `check_pc`'s step-1 refusal), so no user follows the
  docs into a build that cannot finish. Round 1's own "final" attempt did not finish a pass either:
  `scratch/ling-final.rc` is `RC=124`.
  The port itself (the flat lane's `mv_heads`, one `ds4_gguf_cpu.hpp` for both engines) is left as the next
  task: it is engine work on `src/ds4`/`src/ling` naming that decision 2 ("keep upstream's engine") says
  not to invent here. This report records it rather than silently deferring it.
- **HIP syntax check**: unchanged from every earlier round - this box has no ROCm
  (`/opt/rocm/llvm/bin/clang++` not found), so the AMD gate is still owed - and now doubly, since the CUDA
  side does not compile either.

## 5. "Report fact wrong on docs/MEMORY.md" - fixed (`0953fc94e` follow-up, report-only)

`REPORT-u84b-ling.md` decision 4 now states the real history: v1.1.84 does have
`docs/MEMORY.md` (and the intake carried it), the step-0 merge dropped it, and `git log
--follow` hides merge-side drops - which is why the first draft's check came up empty. The
keep-it-out decision stands unchanged.

## 6. "serve.test_server's main block" - fixed (`0953fc94e`)

The `if __name__ == "__main__": unittest.main()` block moved to the end of the file, after the
two dev-added classes. Both invocation paths now run all 197 tests (`python -m serve.test_server`
- `Ran 197 tests ... OK` - and the plan's `python -m unittest serve.test_server`, same result).

## 7. "Report anchor drift" - fixed (report-only, same commit as nit 5)

`REPORT-u84b-ling.md` anchors corrected against v1.1.84: `model_option`'s ling branch is
:12655-12662 (not :12619-12627; `def model_option` is at :12624); the section it lists ends at
:12616 (`main`'s header comment is at :12619); the `tier_of` :380-381 entry is `config_key`'s
ling hunk (`tier_of` itself is at :148 and carries no Ling code).

## Verification (one module at a time, as the plan names them)

The counts are the ones this HEAD prints (round 1's `FIX-REPORT.md` line "tools.test_maya_quants (32)" was the
coder's own count of its list of modules, not of this module: it has 26 tests, one of them skipped here - the
round-2 review's nit 2, folded in here as that record is superseded by `FIX-REPORT.md`).

- `python -m unittest tools.test_maya_quants` - Ran 26, OK (1 env skip; the three ling rows).
- `python -m unittest tools.test_setup_ling` - OK (re-taken from upstream 0962546bb, adapted to
  `import saguaro as maya`): 32 tests in round 1, 33 since round 2's gate added the pick refusal (1 skip,
  Windows-only).
- `python -m unittest tools.test_maya_refresh_targets` - Ran 3, OK (ling hunk).
- `python -m serve.test_server` and `python -m unittest serve.test_server` - 197 OK each (nit 6).
- `python -m unittest tools.test_docs_new_engines` - Ran 7, OK (the new README row / MODELS section
  pass the doc gates too; round 2's "not installable yet" wording included).
- `python -m unittest tools.test_ling_fit` - Ran 12, OK (6 planner + the 6 `serve/models.py` parity tests
  round 2 restored; round 1 ran the planner half only).
- sm_75 build, fresh dir `scratch/u84b-sm75b` (round 1) and `scratch/u84b-review-cfg` (round 2):
  `saguaro-hy4` links clean (the merge gate); `saguaro-ling` fails as item 4 records, now on two objects of
  fourteen (excluded from the default build, loud on demand); HIP syntax check - no ROCm on this box.
