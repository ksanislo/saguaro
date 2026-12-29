# FIX-REPORT-mm3-index-elastic-145

The review (`REVIEW-RESULT.md`, verdict FIX-FIRST) read the branch (`9a6f584693..65752224c0`) against
`PLAN-mm3-index-elastic-145.md` and `REPORT-mm3-index-elastic-145.md`; `ref/RULES.md` binds. This report maps
each finding to what was changed here, or why not. No `BLOCKED.md`: every finding was carryable out in this
worktree. The code itself owed no change (the review found no correctness bug; the off path is byte-identical)
- the fixes are the record, the two builds the plan's scope line owes, and the test's one-value addition.

Fix commits, in order: `103aafb44d` (F1), `23a54951a3` (F2), `b142e95d54` (N1), this report (named-path `-f`
past the shared git-dir exclude, the branch's way).

## F1 - the plan's item 1 QFN/Inkling reference record (FIX-FIRST) - fixed

`REPORT-mm3-index-elastic-145.md` gains "QFN and Inkling on the host (the plan's item 1 references)" between
the old-engine and model-host sections, and the trade-off mention (then REPORT:137, "the one QFN's and Ling's
elastic K/V make") now quotes file:line for both. The record, every citation re-verified in the tree before
writing:

- **QFN - the state's growth**: the elastic K/V, `models/qfn/qfn_kv_room.cpp` driven from the engine's serve
  program (`engines/qfn/src/program/generate.cpp:993-1000`): the K/V pools "hold physical memory only for the
  cells the requests reach" where before they were "Allocated for the whole --max-context up front"
  (`qfn_kv_room.cpp:15-17`); `KvRoom::ensure` grows to the cells a request reaches (`:50-174`, the `kvg.grows`
  counter at `:163`), `KvRoom::trim` gives them back (`:178-264`).
- **QFN - the experts' give-way**: slots just below the prompt path's loan give up their experts and their
  whole chunks are mapped into the K/V; a later short request hands them back and the slots refill with the
  profile's hottest experts (`qfn_kv_room.cpp:17-19`); the give loop and the hotter-into-colder move (`:66-69`,
  `:89-132`), the trim's remap and refill (`:226-244`). The host's give-way is QFN's shape: `give_way_rank`
  (`app/model_host/host_plan.hpp:549-553`) is the host's copy of QFN's
  (`engines/qfn/src/program/evict_conversations.hpp:58-62`), `CardBudget` is "QFN's give-way against its
  resident budget" (`host_plan.hpp:555-561`, `:562+`) - the give-way this unit's index growth rides
  (`models/mm3/mm3_runtime.cpp:445-460`, wired at `app/model_host/host_main.cpp:1240`).
- **QFN - what the plan books at the load**: the conversations' state at the load's cells, booked as used
  (`load_state_bytes`, `host_plan.hpp:374-387`); the growth's transient and the allocator's rounding in the
  must (`host_plan.hpp:179-182`); the K/V window at the window's cells - "QFN's `--kv-resident` planning"
  (`host_plan.hpp:107-109`).
- **Inkling - said so** (ref/RULES.md:5): no elastic K/V on the host - `models/ik2`'s only "elastic" is the
  vision tower's `idle_s` (`models/ik2/ik2_tower.hpp:42`, "elastic_idle_s", the picture reader leaving the
  card; nothing to do with the K/V). Its state parts are fixed at the describe (`models/ik2/ik2_spec.hpp:418-428`,
  none grows); what it has is the give-way (`SAGUARO_IK2_HOST_GIVE`: `ik2_model.cpp:48-51`,
  `Ik2Model::give_way`/`take_back` over the engine's thread, `:306-323`), and its plan books the full context
  (`host_keep`, `ik2_spec.hpp:342-357`).
- **What this unit took**: nothing invented - the growing index part is the old mm3 engine's elastic index,
  the give-way the host's QFN-shaped `CardBudget` (the record says both, per RULES.md:5).

## F2 - the plan's CUDA build + HIP syntax (FIX-FIRST) - fixed; both checks run here

The branch's "No CUDA, no HIP" section (REPORT:142-156) rested on two claims false from this worktree (the
review's F2 (i)/(ii): a direct-include-only grep, and a PATH probe for the toolchains). The section is
replaced by "The CUDA build and the HIP syntax pass (the plan's scope line - no card)", and both checks were
carried out here - builds and syntax passes only: no GPU test binary, no engine, no `nvidia-smi`/`rocm-smi`
load.

- **The true exposure, traced** (`scratch/hip_exposure.py` -> `scratch/hip_exposure.log`, over every entry of
  the HIP database's `compile_commands.json`; `scratch/trace_includes.py` -> `scratch/trace_includes_fix.log`,
  over all 340 `.cu`/`.cuh`): `models/ling/ling_host.cu` is the only CUDA/HIP translation unit reaching a
  changed header (`model/model.hpp` via `ling_spec.hpp:31`, also `ling_host.hpp:4`, `ling_draft.hpp:18`,
  `ling_vision_host.hpp:19`; it is compiled by nvcc into `ling_model` and as LANGUAGE HIP in the HIP build,
  `models/ling/CMakeLists.txt:8,12-17`). No `.cu` reaches `mm3_spec.hpp` or `host_plan.hpp`. In the database's
  `.cpp` entries: `host_plan.hpp` rides `app/model_host/host_main.cpp` alone, `mm3_spec.hpp` rides
  `models/mm3/mm3_runtime.cpp` and `models/mm3/register.cpp` alone, and `model.hpp` rides some 45 further
  `.cpp` TUs - the pre-existing surface, the branch's one added field carrying no HIP-conditional, the same
  sources the CPU build compiles, and the integration's one-time full sweep covers the rest.
- **HIP** - through the one-time configure the brief names (`tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`; its
  758-entry database at `scratch/hip-syntax/configure/compile_commands.json`, configured once in this
  worktree - its full sweep stopped at the database write, the integration runs the sweep once; the
  configure's own log verified complete before reuse), `-fsyntax-only` through the database's recorded
  commands (the tool's `entry_command`: the entry's flags, `-o`/`-c` dropped, `-fsyntax-only` appended) for
  the changed headers' translation units:
  - `models/ling/ling_host.cu`: **rc 0, clean for gfx1201** (`scratch/hip_fix_models_ling_ling_host.cu.log`);
    4 warnings, every one pre-existing and outside the diff - `ling_host.cu:682`'s `cudaSetDevice` nodiscard
    (disclosed in the prior review `eb1b4b0141`) and the ROCm headers `amd_hip_runtime.h:206`,
    `amd_device_functions.h:82,149`.
  - `app/model_host/host_main.cpp`, `models/mm3/mm3_runtime.cpp`, `models/mm3/register.cpp` (the only `.cpp`
    TUs directly including the branch's new headers): **rc 0, no warning** each
    (`scratch/hip_fix_*.log`).
  - **No HIP part, no check owed, said so**: `models/mm3/tests/mm3_spec_test.cpp` is a CPU-only test, not in
    the database (the configure's tests are off); the changed headers are not compiled directly - they ride
    the TUs above.
- **CUDA** - the one target the change touches, `ling_model` (the target that compiles `ling_host.cu`): the
  build dir `scratch/build-cuda` verified configured with exactly the brief's flags (`-DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75` - the repo's default
  arch, `tools/build.py:45` - `-DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`, tests off), the
  target's objects removed so `ling_host.cu` and `register.cpp` compile fresh, built with nvcc 13.1.115, -j6,
  `nice -n 10` (`scratch/cuda_build_fix.log`): **"Built target ling_model"**, `ling_host.cu.o` compiled,
  `libling_model.a` linked, rc 0 - no warning in a changed file or in `ling_host.cu` (the target's log
  carries none at all).

## N1 - "the model's full context" read as the trained 65536 (nit) - fixed

The plan's item 3 names "131072 and the model's full context"; the test's loop was {131072, kTrained=65536}.
The menu reaches 1048576 - "the model's own reach" (`docs/models/minimax-m3.1-flash.md:55`). Since the
figures scale linearly in the context (rows x ctx x ix, pinned by the test), the manager's two readings are
covered by one value: the test's loop is now {131072, 65536, 1048576}
(`models/mm3/tests/mm3_spec_test.cpp:867`). Re-run (the plan's test module, CPU only): **392 checks, 0
failed** - the 360 the review re-ran plus 32 (2 cards x 2 chats x the 8 figure checks; additive, no
assertion weakened, no production code touched). The report's figures, the test's line range and the context
wording follow (`b142e95d54`).

## N2 - `kIndexElasticCells` matches the default load cells, not a `--cells` override (nit) - not fixed

Not changed, for these reasons (the review itself grades it "heuristic drift under an advanced flag, not a
correctness bug"):

- The split (`stages_of`, `models/mm3/mm3_spec.hpp:161-177`) is a placement heuristic - layer-to-card
  placement only; plan validity is `card_demand`/the planner's, and the growth's booking and the guarantee are
  unaffected by the split's price. The default path (no `--cells`) prices the split exactly at the load's
  cells (`kIndexElasticCells` = the host's default `initial_cells`, `min(ctx, 4096)`,
  `app/model_host/host_main.cpp:1157`); only `--cells` + the switch on drifts, and only the heuristic's price.
- The fix is not cheap where it matters: `--cells` is a host argument (`host_main.cpp:221`) that never reaches
  the family spec - `ModelConfig` (`include/saguaro/model/model.hpp:712+`) carries no cells channel - so the
  fix means a new `ModelConfig` field, the host's argument path set into it (`host_main.cpp`, a file the
  branch does not otherwise touch), and `stages_of`' on-path arithmetic changed under a case no test pins.
  That reopens production code the review verified term for term (the off path byte-identical, the on path's
  expression coherent) and re-opens the whole F2 check battery (model.hpp rides `ling_host.cu` in the
  CUDA/HIP builds) for a heuristic under an advanced flag - the wrong trade against a non-blocking nit, and
  against a review whose verdict rests on the code being sound as it stands.

## O1 - the coverage seam (observation) - no action owed

The review states the seam so the manager sees it: the Store's growth is switch-independent (`ensure_cells`
reads no `StatePart::grows`), the test's growth block exercises it with the switch off and the give/take-back
block exercises `CardBudget` over the family's CacheFit with the switch on; the end-to-end host growth under
the switch is the manager's card test 1 below. Nothing to change; the seam is recorded in the report's
verification section as before.

## The card tests left to the manager (none run here - the plan's "no card")

No GPU test binary, no engine, no `nvidia-smi`/`rocm-smi` load was run here; the builds and syntax passes
above touch no card. The report's two card commands (`REPORT-mm3-index-elastic-145.md`, "The card commands"),
quoted for the manager:

1. **The elastic index on / off, and the plan's figure** (the switch's gate; room audit open question 4 - one
   card, a long-context chat beside experts): `SAGUARO_MM3_INDEX_GROWS=1` vs the reference (off),
   `build-host/saguaro-model --family mm3 --pack $P --devices 0 --parallel 1 --max-context 131072 --chunk
   1024 --serve` (and `--plan` with the same flags for each), `SAGUARO_MM3_PROFILE` as the report names. Pass:
   the elastic run's load line and the placement's note name `SAGUARO_MM3_INDEX_GROWS=1`; `--plan` shows the
   card figure lower by the index's whole-context share (1.875 GiB at 1 chat / 131072) and the experts' room
   higher by it; a chat grown toward the context never meets a full card (the give-way lines, then the
   take-back at a quiet point); the grown chat's greedy tokens match the reference within its spread; no CUDA
   error on stderr.
2. **The full context beside the experts at the floor** (room audit open question 4 - the card that decides
   it): the elastic run with `--parallel 2` (two chats, so the experts have a floor to give down to). Pass:
   the plan is valid with the index out of the guarantee; both chats answer correctly as they grow; where the
   card cannot hold the whole-context index beside the experts at their floor, the growth fails by name rather
   than hanging or corrupting. The old engine's behaviour being matched is `SAGUARO_MM3_ELASTIC`, on from
   32768 by default (`docs/SETTINGS.md:2306`).

Hold the cards first (`tools/card_hold.py`); the engine is not bit-repeatable - run the reference twice where
a step compares.

## What was run here (no GPU load)

- CPU, one module at a time, the plan's: `mm3_spec_test` rebuilt (`scratch/mm3_spec_test_rebuild_fix.log`)
  and run - 392 checks, 0 failed (`scratch/mm3_spec_test_fix.log`; the give/take-back lines in its log). No
  other test module run (the fix touched no production code; `store_test`/`host_place_test` were the review's
  StatePart-layout checks and the layout is unchanged).
- Builds/syntax (no card): the CUDA build of `ling_model` and the HIP `-fsyntax-only` passes above.
- Tools: none re-run (no setting, generated file or doc changed - the diff is the report, the test and this
  file; the review re-ran `check_env_ban`, `gen_env_switch_table --check`, `test_settings_doc` green).

## Process

Worktree-contained (the brief's toolchain paths for the HIP configure/ggml and nvcc, and the sanctioned venv
python, excepted); relative paths only; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents;
`scratch/` for every log and the build dirs; no GPU test binary run, no engine, no `nvidia-smi`/`rocm-smi`
load; a commit per fix (named-path add, `git add -A` never); no Co-Authored-By / Claude-Session /
Assisted-by lines; nothing pushed (the manager's job).