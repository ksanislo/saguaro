# FIX-REPORT.md - disposition of the tenth review (REVIEW-RESULT.md at 6efa43cea's successor tip)

Scope of this pass: fix every FIX-FIRST finding and the cheap nits of the tenth review, re-run
the plan-named checks first-hand at this tip, and list the GPU/HIP work owed to the manager.
No code was changed: the review found no bugs, no new nits, and states of its only FIX-FIRST
ground that "There is no code fix for this ground on this branch" - so this disposition is the
pass's deliverable. Outputs of this pass under scratch/fix10/ (gitignored).

## B1 - the plan-named HIP syntax check (the verdict's only FIX-FIRST ground, tenth round)

Finding: PLAN-p4-unit-13.md:7 names the HIP syntax check among the behaviour-identity checks;
the coder deferred it (REPORT §3/§5); the brief's rule makes a deferred required item FIX-FIRST
whatever the reason; the review itself states there is no code fix for this ground on this
branch and that the manager runs the command.

Disposition - verified unrunnable in this worktree first-hand a tenth time, left manager-owed
with its exact command. Every gate re-checked this pass, not cited:

- the tool drives ROCm's clang at `<rocm>/llvm/bin/clang++` (tools/hip_syntax_check.py:94,
  gate FileNotFoundError at :96-97 - lines read in full this pass);
- `--rocm` defaults to `/opt/rocm` at :118 and `SAGUARO_HIP_SYNTAX_ROCM` and `ROCM_PATH` are
  both unset (printenv this pass, both rc 1);
- the second prerequisite `--ggml` (default third_party/llama.cpp, :95, gate at :98-99) is
  absent - third_party/ carries only beellama.cpp, exllamav3, ggml, wheels (listed this pass);
- no ROCm tree is in-tree (this pass: glob `**/llvm/bin/clang++` over the whole worktree,
  no files found);
- the default glob is `src/*.cu` only (:66-70), so engines/qfn needs the explicit files;
- an in-worktree demo (TMPDIR=scratch/fix10, `--rocm scratch/fix10/rocm-absent`, the two named
  files) fails at the tool's own first gate, hip_syntax_check.py:97, rc 1, log
  scratch/fix10/hip_syntax_check_demo.log - /opt/rocm never touched, the tool's tempdir (:100)
  never reached.

The manager runs (from REPORT §5, the review's G2):

    tools/hip_syntax_check.py --rocm /opt/rocm
      engines/qfn/src/exec/split_search.cpp engines/qfn/src/program/generate.cpp

No code fix exists for this ground: fabricating a ROCm tree or stubbing the tool's gates would
not be the plan-named check, and the review's own disposition ("the manager runs the report
§5's command") is followed. The nine prior fix dispositions (fix2-fix8 and earlier FIX-REPORTs)
agree.

## The nits

None new. The review states: "No new nits - the first review's N1-N3 stand as fixed in
f96a4e8d1 and were spot-checked again against the tree this pass." Spot-checked again this pass
against the tree: the header at engines/qfn/include/strata/exec/split_search.hpp is 121 lines
(grep -c ''), split_search.cpp 688, generate.cpp 32,842, 13 `strata::exec::` references in
generate.cpp, 0 `<<<` in split_search.cpp. Nothing to fix.

## Informational items (I1-I5) - manager/integration facts, no unit action

- I1 - the seam vs the map's Q1's two roads for the manager to ratify: map row 116 assigns R30
  to exec/ alone; the "must split" note is caveat (b)'s about R17 GpuStage (another unit's
  region); the carried seam is the one int field Q1 names (stage_dev + stage_count). Recorded.
- I2 - the CPU suite's GPU-gated blind spot: the moved TUs are not in the CPU-only build; the
  CUDA sm_75 build is their compile evidence. Recorded.
- I3 - the branch now carries ten review records + ten fix dispositions; the REVIEW-RESULT.md
  add/add at integration. Integration fact, not a unit defect. Recorded.
- I4 - all active branch tips unchanged since the prior surveys; this review's merge
  simulations were re-run at them. Recorded.
- I5 - report §1's three-getenv-readers wording of SAGUARO_PREFILL_LEND_PCT verified first-hand
  by the review (generate.cpp:9685/:10758 + split_search.cpp:214); the ledger correct either
  way (check_env_ban rc 0 re-run this pass: 3144 reads, 2289 pairs). Recorded.

## The plan-named checks, re-run first-hand at this tip, one at a time (CPU-only + build-only)

- code diff since the move: `git diff c876574dc..HEAD -- engines/ config/ tools/` empty this
  pass (no code touched since the move, as the review found);
- CPU build: scratch/build-p4u13-base, cache verified CPU-only (Release,
  SAGUARO_BUILD_TESTS=ON, CUDA/HIP OFF), "ninja: no work to do" rc 0;
- ctest: 141/143 (99%) - the known host-env pair #113 pool_tasks_test (Timeout) / #130
  pool_cores_test (Failed) one for one with the documented baseline, the 4 GPU skips
  #124/#126/#127/#128 (log scratch/fix10/ctest.log);
- CUDA sm_75 build (build-only, the binary never run): scratch/build-p4u13-cuda, cache
  verified (nvcc /usr/local/cuda-13.1/bin/nvcc, arch 75, SAGUARO_ENABLE_CUDA=ON, tests OFF),
  rc 0 this pass (it linked the one pending non-saguaro target qsa_parity); split_search.cpp.o
  73,184 bytes, saguaro-qfn 117,539,040 bytes, both never run;
- check_env_ban rc 0 (3144 reads, 2289 pairs);
- gen_env_switch_table --check rc 0;
- gen_region_map --check rc 0 + tools/test_gen_region_map.py OK;
- check_hip_compat rc 0 + tools/test_hip_compat.py OK;
- HIP syntax check: cannot run here - B1 above.

## GPU/HIP owed to the manager (listed, none run)

- G1 - the on-card split-plan identity after R30's move (the map's section 9 G1 for this unit:
  stage_room's cudaMemGetInfo read decides placement; the CUDA sm_75 build here is build-only).
- G2 - the HIP syntax check: `tools/hip_syntax_check.py --rocm /opt/rocm
  engines/qfn/src/exec/split_search.cpp engines/qfn/src/program/generate.cpp` (explicit files -
  the tool's default glob is src/*.cu only; needs ROCm's clang and third_party/llama.cpp).
- G3 - the Metal/macOS and Windows builds with the new sources (the Metal executable's list
  edited; no macOS/clang-cl here) and the SAGUARO_QFN=ON parent build.
- G4 - G0 on the CUDA/HIP arms: the engine build/link itself (CB1).

This pass: FIX-REPORT.md the only file written and committed (named-path); no code edited; no
GPU binary run, no engine, no nvidia-smi (the CUDA build build-only); no path outside the
worktree read, listed or written; relative paths only; no cd, no git stash, no pkill -f/pgrep -f;
the plan-named checks and the house lints one at a time; scratch/fix10/ for this pass's outputs;
no git add -A; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session /
Assisted-by lines.
## B1 closed by the manager (12-19 11:08 PST)
The plan-named HIP syntax check ran on mangonel: `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` at ac32ada18d: rc 0, 91 of 91 HIP compiles clean for gfx1201 (scratch/mgr-hip.log). The eleventh review's sole ground is met. Review passed (manager, MERGE).
