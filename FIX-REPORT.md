# FIX-REPORT-qfn-drafts-145 - the review's findings (REVIEW-RESULT.md, eff5c06eb0, FIX-FIRST) and what each fix changed

One commit per fix, in the review's finding order. Every gate below ran in this worktree, CPU-only, no GPU of any
kind (no CUDA/HIP test binary, no engine, no nvidia-smi/rocm-smi load); the card runs are the manager's (last
section). Logs under scratch/fix/. Relative paths only; scratch/ for every log; `git add` per fix, never
`git add -A`; no sub-agents; nothing pushed. This file replaces the previous round's FIX-REPORT (qfn-probes-145,
commits 9566991039 / 08a7a60376), which stands as history in the log.

| Finding | Verdict here | Commit |
|---|---|---|
| F1 - HIGH, the blocker (four targets unlinkable after the ngram/ple_reader move) | fixed, all four link | 433a323afa |
| N1 - DraftPolicy swap unmeasured by the step-5 test | not changed - the review rules it a manager awareness item, not a defect | - |
| N2 - per-seat copied-draft index pre-allocated floor | not changed - the review rules it not a defect; the shared drafter's existing design | - |

No BLOCKED.md: the one FIX-FIRST ground was coder-fixable here and is fixed; nothing was deferred.

## F1 - fixed in 433a323afa (engines/qfn/CMakeLists.txt, the only file touched)

The review's finding: step 2 moved `engines/qfn/src/kernels/ngram.cpp` and `engines/qfn/src/ngram/ple_reader.cpp`
out of `strata_kernels` to `models/qfn/qfn_ngram.cpp` / `models/qfn/qfn_ple_reader.cpp`, taking `PleTable` AND
`PleReader` out of the library that provided both at the base; `PleTable`'s methods call into `PleReader`
(`models/qfn/qfn_ngram.cpp:359` `impl_->reader.open(...)`, plus issue/collect/is_open/close/cache_*/set_keepalive/
set_injected_delay_us/~PleReader), and `PleReader` is defined only in `models/qfn/qfn_ple_reader.cpp`. Four targets
that read through `PleTable` were left unlinkable: the three parity targets were re-pointed with `qfn_ngram.cpp` but
missing `qfn_ple_reader.cpp`, and `native_expert_parity` was not re-pointed at all.

The fix, exactly the review's verified direction (the `ple_reader_test` shape, `engines/qfn/CMakeLists.txt:2456`
and `:2464`), one `add_executable` per target plus the comment at each site updated to say why both moved TUs are
compiled:

- `ple_parity` (`engines/qfn/CMakeLists.txt:2328`): added `../../models/qfn/qfn_ple_reader.cpp` next to the
  existing `../../models/qfn/qfn_ngram.cpp`. It calls `table.open` / `table.read_row` / `table.gather`
  (`src/kernels/ple_parity.cpp:283/457/486/555`), all of which need `PleReader`.
- `ple_q5_parity` (`:3925`): same addition (`src/kernels/ple_q5_parity.cpp:26/36` call `table.open`/`table.read_row`).
- `ple_fp8_parity` (`:3932`): same addition (`src/kernels/ple_fp8_parity.cpp:42/44/48` call `t.open`/`t.read_row`/
  `t.gather_batch`).
- `native_expert_parity` (`:3848`): added **both** `../../models/qfn/qfn_ngram.cpp` and
  `../../models/qfn/qfn_ple_reader.cpp` (it was not re-pointed at all; `check_gguf_ple` `src/kernels/
  native_expert_parity.cpp:799`/`ple.open :820` and `check_load :840`/`ple.open :889`, called from `main :925/:929`,
  reference `PleTable` unconditionally). This is the target the top-level build shadows with its own same-named
  target, so the fix is exercised by the standalone `engines/qfn` build - `tools/qfn/build_hip.sh:15-20`'s recipe
  and the manual `qfn-hip-compile` CI job.

Each target still links `strata_kernels`, which carries `direct_file.cpp`'s `DirectFile` - the reader's other
dependency (`engines/qfn/cmake/qfn_host_sources.cmake:102`).

Verification - all four now link, CPU-only compiles, no GPU of any kind:

- **Top-level CUDA build** (`scratch/build-cuda`, reconfigured rc 0, `scratch/fix/cuda-reconfigure.log`; nvcc
  13.1, arch 75, `-j6`): `ninja ple_parity ple_q5_parity ple_fp8_parity ple_reader_test ple_reader_stress_test`
  **rc 0** (`scratch/fix/build-ple-targets-fixed.log`) - each parity target compiled its new
  `qfn_ple_reader.cpp` object and linked; zero warnings; the two reader tests' graphs are untouched by the fix
  ("no work to do"). `nm -C` on the fresh `qfn/ple_parity`: `strata::ngram::PleReader::open` and
  `strata::kernels::PleTable::open` are defined `T` symbols. This closes the two link failures the review
  reproduced (`scratch/rv/build-ple-targets.log`, `build-ple-q5-fp8.log`).
- **Standalone `engines/qfn` CUDA build** (`scratch/build-ep-cuda` - the only build that defines this
  `native_expert_parity`; the configure is the CUDA analogue of `tools/qfn/build_hip.sh`'s standalone recipe:
  nvcc 13.1, `CMAKE_CUDA_ARCHITECTURES=75`, `SAGUARO_ENABLE_CUDA=ON`, `SAGUARO_BUILD_TESTS=ON`,
  `SAGUARO_GGML_DIR` = the pinned llama.cpp-3cf03257 checkout the top build uses): configure **rc 0**
  (`scratch/fix/ep-configure.log`); the target carries all three TUs (`scratch/fix/ep-targets.txt`:
  `native_expert_parity.cpp` + `qfn_ngram.cpp` + `qfn_ple_reader.cpp`); `ninja native_expert_parity -j6`
  **rc 0**, 170 steps, binary linked (`scratch/fix/build-native-expert-parity.log`; a re-run says "no work to
  do", rc 0). Zero warnings in the target's three sources - every warning line is in an unchanged file
  (`dflash2.cu`, `gdn.cu`, `conversation_file.cpp`, ... pre-existing). `nm -C`: `PleReader::open` and
  `PleTable::open` defined `T`. This closes the review's symbol-analysis finding on the target the documented
  HIP-engine build and the `qfn-hip-compile` CI job would have failed to link.
- The fix adds no compiled code anywhere - it points four targets at TUs that already compile identically in
  `ple_reader_test` / `SAGUARO_QFN_SRC_PROGRAM` - so it adds no behaviour and no card run of its own.
- REPORT-qfn-drafts-145.md section 8's "ple_parity builds" claim was false when written (the review's reproduced
  link failure); it is **true now** - the build is verified above. The old report is left as written; this report
  supersedes the claim's status. `ple_parity`'s **run** is still owed (its fixtures `engines/qfn/bench/micro/
  ple_in.bin` / `ple_out.bin` are external artifacts absent here) - and its link precondition is now fixed.

## N1 - not changed: the review rules it an awareness item for the manager, not a defect

The `TextDrafts` swap to `maya::spec::DraftPolicy` (`models/qfn/qfn_lookup.hpp:14,97`) carries the cost-aware
window (`trust()`/`observe_cost()`/`set_context()`, `kMaxT = 16`) instead of the engine's `chain()`/
`observe_chain()` (`kMaxT = 64`), and `qfn_draft_parity_test` compares the two `SuffixDrafter`s only, so the
policy's window-selection change on the `--suffix-draft` path is unmeasured in the branch. The review's own
grounds for no action: speed-only by the verify invariant (both headers: "It only chooses which drafts to verify:
the output is unchanged"), the signatures `TextDrafts` uses are identical in both headers, and `qfn_lookup_test`
exercises `pick()` through the maya policy and passes. The owed host G1 / acceptance / tok-s card runs cover it.
A code change here now would itself be an unmeasured behaviour change on the shared policy - the one thing the
review did not ask for.

## N2 - not changed: the review rules it not a defect; it is the shared drafter's existing design

Each seat's copied-draft index now has a pre-allocated floor (`models/qfn/qfn_draft.cpp:216` sizes the index to
the load's `max_context`; the shared `maya::spec::SuffixDrafter` ctor pre-allocates `min(cap_, 1<<16)` slots x
**two** tables - ~512 KB at 4K context, ~4 MB at >=32K per seat - vs the engine `SlotText`'s single 1024-slot
~32 KB table that grew on demand, `engines/qfn/include/saguaro_qfn/program/window_plan.hpp:114`), so
`seats x` the floor of host RAM when `--suffix-draft` is ON. The review's grounds: it is the shared drafter's
existing design (mm3/ds4/ik2/glm each pay it), the OFF path is unchanged, and the ask is "a glance against the
host's RAM budget at the owed card runs" - a manager check, not a code fix. Changing the shared ctor's allocation
would change four other families' behaviour on a branch whose ground is a link fix.

## Gates run for this delta (all CPU-only, no GPU of any kind)

- **CUDA - the targets the change touches, all four, never deferred** (nvcc 13.1, arch 75, `-j6`): the two builds
  above, both rc 0 with zero warnings in any source of a touched target.
- **HIP**: the fix's delta is CMake-only - `engines/qfn/CMakeLists.txt` is not a C-family file and has **no HIP
  part** (per the brief: a file with no HIP part needs no HIP check; said here). The branch's changed C++ files
  were re-verified regardless: `-fsyntax-only` gfx1201 through the review's helper (which reproduces
  `tools/hip_syntax_check.py`'s `entry_command`) on the review's once-configured database
  (`scratch/rv/hip-cfg/configure/compile_commands.json`, 771 entries - the configure was already run once in this
  worktree with `--rocm` rocm-7.1-syntax, `--ggml` llama.cpp-3cf03257, `--arch` gfx1201; this CMake-only delta
  changes no database entry's compile command): **16/16 clean, 0 failed** (`scratch/fix/hip-changed-rerun.log`) -
  `draft_glue.cpp` 1, `qfn_draft.cpp` 1, `qfn_draft_glue.cpp` 2, `qfn_engine.cpp` 2, `qfn_ngram.cpp` 5,
  `qfn_ple_reader.cpp` 4, `suffix_drafter.cpp` 1, matching the review exactly. The three changed test files have
  0 entries (tests off in that configure, as disclosed); the 668-file full sweep is left to integration, which
  runs it once.
- **CPU**: top-level reconfigure rc 0 with `MAYA_ENABLE_CUDA=OFF` (`scratch/build-cpu`, `scratch/fix/
  cpu-reconfigure.log`; that build has `SAGUARO_QFN=OFF`, so `engines/qfn` is not in its graph - the edit adds
  nothing to the CPU build, whose ctest target set is unchanged). **No test binary was run**: the delta compiles
  no new code anywhere, and the four touched targets are not in the CPU ctest's target set (three are CUDA test
  programs needing the GPU runtime plus, for `ple_parity`, external fixtures; `native_expert_parity`'s own tests
  need a GPU). The review's module runs at HEAD-1 - `qfn_draft_parity_test`, `suffix_drafter_test`,
  `qfn_lookup_test`, `draft_glue_test`, `ple_reader_test --selftest`, `ple_reader_stress_test`,
  `host_pressure_test` (92 checks), all rc 0 - stand over a diff with no compiled-code change.
- **check_env_ban / docs gates**: not re-run - the delta reads no env, moves no file, and changes no settings or
  region-map data (a CMake source-list edit only); the review's results (rc 1 only the pre-existing base site at
  `tools/gate/small_ram.py:677`; `gen_settings_doc`/`gen_env_switch_table`/`gen_region_map --check` all rc 0)
  stand.

## Card runs owed (the manager's - none run here, no GPU of any kind)

Unchanged from the review's last section; the F1 fix adds no behaviour, so it adds no card run of its own:

1. The host's **G1** (greedy text correctness) on the RULES targets.
2. **Acceptance rate and tok/s, host (`saguaro-model`) against the old program (`saguaro-qfn`)** - the measured
   payoff of the shared drafter's `LONG_ORDER` table and of the N1 policy swap.
3. The old program's **G1 + the engine's parity gates**.
4. The **668-file HIP sweep** at integration (only the changed entries were run here).
5. The **Mac build via Mac CI** (step 2's Metal host link gained `maya_spec`).
6. **`ple_parity`'s run** - its fixtures `engines/qfn/bench/micro/ple_in.bin`/`ple_out.bin` are external artifacts
   absent here; its link precondition (F1) is now fixed, so the run no longer presupposes a further build fix.

---
FIX-REPORT.md written and committed over the previous round's (the fix commit 433a323afa precedes it); scratch/fix/
for every log (`cuda-reconfigure.log`, `build-ple-targets-fixed.log`, `ep-configure.log`, `ep-targets.txt`,
`build-native-expert-parity.log`, `hip-changed-rerun.log`, `cpu-reconfigure.log`); the review's HIP database and
helper (`scratch/rv/`) reused, not modified; relative paths only; no `cd` out, no `git stash`, no `pkill -f`/
`pgrep -f`; no sub-agents; no GPU test binary, no engine, no nvidia-smi/rocm-smi load; no Co-Authored-By/
Claude-Session/Assisted-by lines; no `git add -A`; nothing pushed (the manager's job).