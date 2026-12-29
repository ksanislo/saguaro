# REVIEW-RESULT-mm3-index-elastic-145 (re-review after the FIX-FIRST round)

**Verdict: MERGE-WITH-NITS**

Re-review of `git diff 9a6f58469333b447facad4c64a84668aa4c6f450..HEAD` (branch
`saguaro/q1-mm3-index-elastic-145`) against `PLAN-mm3-index-elastic-145.md`,
`REPORT-mm3-index-elastic-145.md` and `FIX-REPORT.md`; `ref/RULES.md` binds. The prior review
(`a1f47a969c`, FIX-FIRST) found F1 (the plan's item 1 QFN/Inkling reference record missing) and F2 (the
plan's scope line's CUDA build + HIP syntax skipped on two claims false from this worktree), plus nits N1
(the plan's "the model's full context" read as only the trained 65536) and N2 (`kIndexElasticCells` drifts
under a `--cells` override) and observation O1 (the coverage seam). The coder's fix round is
`103aafb44d` (F1), `23a54951a3` (F2), `b142e95d54` (N1), `d9b9996722` (FIX-REPORT). Every fix is verified
below; both F1 and F2 are fixed, N1 is fixed, N2 is recorded with reasons I accept (it is a heuristic
under an advanced flag, not a correctness bug - the prior review graded it so, and the fix would reopen
verified production code and the whole build battery for a non-blocking nit), O1 is recorded. No new
correctness bug found; the off path is byte-identical; the verdict is MERGE-WITH-NITS on N2's recorded
residue alone.

## What I re-ran myself (this review, no GPU load)

The brief requires the reviewer to run the CUDA build of the changed targets and the HIP check of the
changed files when the change touches such code. The change touches `include/saguaro/model/model.hpp`,
which reaches a CUDA/HIP translation unit by inclusion (`models/ling/ling_host.cu` via
`models/ling/ling_spec.hpp:31` - the only `.cu` in the tree that directly includes any changed header;
my direct-include grep over `models src engines runtime` confirms exactly one match, the coder's
transitive trace agreeing), so both checks were owed and are run here:

- **CUDA build** - the one target the change touches, `ling_model` (the target that compiles
  `ling_host.cu`, `models/ling/CMakeLists.txt`). The existing configure
  (`scratch/build-cuda`) verified to carry exactly the brief's flags: `-DMAYA_ENABLE_CUDA=ON`,
  `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` (nvcc 13.1.115 present),
  `-DCMAKE_CUDA_ARCHITECTURES=75` (the repo's default arch, `tools/build.py:45`),
  `-DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`, tests off. The target's objects removed so
  `ling_host.cu.o` and `register.cpp.o` compile fresh, built `-j6` `nice -n 10`
  (`scratch/review_cuda_build.log`): **rc 0, "Built target ling_model"**, `ling_host.cu.o` compiled,
  `libling_model.a` linked, and **zero warnings in the whole log** - none in a changed file, none in
  `ling_host.cu`.
- **HIP syntax** - through the one-time configure the brief names (its 758-entry database at
  `scratch/hip-syntax/configure/compile_commands.json`; the full sweep is the integration's, stopped at
  the database write as the record says), `-fsyntax-only` through each entry's own recorded command (the
  tool's `entry_command` shape: `-o`/`-c` dropped, `-fsyntax-only` appended; my runner
  `scratch/review_hip_run.py`) for every translation unit that reaches the branch's changed headers:
  - `models/ling/ling_host.cu` (the only CUDA/HIP TU reaching a changed header): **rc 0, no error**,
    4 unique warnings, every one pre-existing and outside the diff - `ling_host.cu:682`'s
    `cudaSetDevice` nodiscard (disclosed in the prior review `eb1b4b0141`) and the ROCm headers
    `amd_hip_runtime.h:206`, `amd_device_functions.h:82,149` (each warning printed twice, host + device
    pass; log `scratch/review_hip_models_ling_ling_host.cu.log`).
  - `app/model_host/host_main.cpp`, `models/mm3/mm3_runtime.cpp`, `models/mm3/register.cpp` (the `.cpp`
    TUs that directly include the branch's new headers): **rc 0, no warning, no error** each
    (`scratch/review_hip_app_model_host_host_main.cpp.log`, `scratch/review_hip_models_mm3_mm3_runtime.cpp.log`,
    `scratch/review_hip_models_mm3_register.cpp.log`).
  - `models/mm3/tests/mm3_spec_test.cpp` - a CPU-only test, not in the database (the configure's tests
    are off); no HIP part, no check owed, said so (the report says the same).
- **The plan's test module** - `mm3_spec_test` rebuilt fresh against the current tree and run
  (`scratch/review_mm3_spec_test_build.log`, `scratch/review_mm3_spec_test.log`): **392 checks, 0
  failed**, rc 0 - the report's figure, including the give/take-back lines (`mem.give owner=expert cache
  ...` / `mem.take_back ...` in the log). The only test change since the prior review is the additive
  `{131072, kTrained, 1048576}` context loop (`models/mm3/tests/mm3_spec_test.cpp:867`, commit
  `b142e95d54`): no assertion weakened, no production code touched - verified by diffing
  `a1f47a969c..HEAD` (the sole code-file delta is that one loop value plus its comment).
- **Tools** - `tools/check_env_ban.py` rc 0, "3204 reads, all in the allowlist (2350 pairs)" (the
  report's exact figure; the new switch is read in `models/mm3/`, which the check does not scan, as the
  family's existing dev switches are not); `tools/gen_env_switch_table.py --check` rc 0 (the generated
  `serve/env_switches.py` unchanged - no generated file and nothing under `serve/` is in the diff,
  verified by `git diff --name-only`); `tools/test_settings_doc.py` rc 0 (the switch is a family
  development switch, no `docs/SETTINGS.md` row owed, as the report states).

## The fixes verified (the prior review's findings)

- **F1 - fixed.** The report's "QFN and Inkling on the host (the plan's item 1 references)" section
  (`REPORT-mm3-index-elastic-145.md:37-82`) now carries the record the plan's item 1 asks, every
  citation re-verified in the tree by me: QFN's elastic K/V (`models/qfn/qfn_kv_room.cpp:15-19` - the
  "Allocated for the whole --max-context up front" / "hold physical memory only for the cells the
  requests reach" contrast, the give-way description; `:163` the `kvg.grows` counter; `:226-244` the
  trim's remap/refill), driven from the engine (`engines/qfn/src/program/generate.cpp:993-1000`); the
  host's give-way as QFN's shape (`app/model_host/host_plan.hpp:549-553` `give_way_rank` over
  `engines/qfn/src/program/evict_conversations.hpp:58-62`, `CardBudget` at `:555-561`, the struct at
  `:562+`, wired `models/mm3/mm3_runtime.cpp:445-460` -> `app/model_host/host_main.cpp:1240`); what the
  plan books at the load (`load_state_bytes` `host_plan.hpp:374-387`, the transient/rounding
  `:179-182`, the K/V window `:107-109`). Inkling: no elastic K/V on the host, said so per
  `ref/RULES.md:5` - its only "elastic" is the vision tower's `idle_s`
  (`models/ik2/ik2_tower.hpp:42`), its state parts are fixed at the describe
  (`models/ik2/ik2_spec.hpp:418-428`), its give-way is `SAGUARO_IK2_HOST_GIVE`
  (`models/ik2/ik2_model.cpp:48-51`, `:306-323`), and its plan books the full context (`host_keep`,
  `models/ik2/ik2_spec.hpp:342-357`). The trade-off mention now quotes file:line for both references
  (`REPORT:188-191`). The prior review's objection - a bare QFN mention, "Ling" where the plan asks
  Inkling, and Inkling's non-answer unstated - is answered in every part.
- **F2 - fixed.** The false "No CUDA, no HIP" section is replaced by "The CUDA build and the HIP syntax
  pass" (`REPORT:195-247`), and the checks it records are the ones I re-ran green above - same targets,
  same results (ling_model rc 0 no warning in a changed file or ling_host.cu; ling_host.cu rc 0 clean
  for gfx1201 with the same 4 pre-existing warnings; the three `.cpp` TUs rc 0). The true-exposure trace
  (`scratch/hip_exposure.log` over the database, `scratch/trace_includes_fix.log` over the `.cu`/`.cuh`)
  matches my own direct-include grep: `models/ling/ling_host.cu` is the only CUDA/HIP TU reaching a
  changed header; the one further grep hit (`src/ling/ling_model.cu:1751`) is a comment, not an include.
- **N1 - fixed.** The test's context loop is now `{131072, kTrained, 1048576}`
  (`models/mm3/tests/mm3_spec_test.cpp:867`), the menu's reach pinned too
  (`docs/models/minimax-m3.1-flash.md:55` verified: "The menu runs from 32768 to 1048576 tokens, the
  model's own reach"). The 392 figure is 360 + 32 (2 cards x 2 chats x 8 figure checks per added
  context) and the run confirms it.
- **N2 - recorded, not fixed; accepted.** `FIX-REPORT.md:100-117`: the split's `kIndexElasticCells=4096`
  matches the host's default load cells (`app/model_host/host_main.cpp:1157` `min(ctx, 4096)`) but not a
  `--cells` override; the fix means a new `ModelConfig` field and host plumbing through a file the branch
  does not touch, reopening verified code for a placement heuristic under an advanced flag (plan validity
  is `card_demand`'/the planner's, unaffected by the split's price). The prior review itself graded this
  "heuristic drift under an advanced flag, not a correctness bug". Carried as a known nit.
- **O1 - recorded, no action owed.** The growth path is switch-independent (`Store::ensure_cells`,
  `runtime/conv/src/store.cpp:988`, reads no `grows`); the test's off-switch growth block and on-switch
  `CardBudget` block are sound; end-to-end host growth under the switch is the manager's card test 1.

## The code (re-verified, unchanged since the prior review's term-by-term pass)

The only production-code delta since `a1f47a969c` is none - `git diff a1f47a969c..HEAD` over
`include models app runtime src serve` shows `models/mm3/tests/mm3_spec_test.cpp` alone (+6/-3, the N1
loop value). The prior review's findings stand and I re-checked their load-bearing parts:

- **Off path byte-identical** (the brief's requirement): `card_demand`'s `if (!p.grows)` is a no-op where
  `grows` defaults false (`app/model_host/host_plan.hpp:178`, `include/saguaro/model/model.hpp:129-134`);
  `stages_of`'s off term `par * (double) ctx * (double) kv_layer_bytes(g)` keeps the old expression's
  association order (`models/mm3/mm3_spec.hpp:167-176`); `describe` adds no note and the same `Tier::vram`
  index part where the switch is off (`models/mm3/mm3_spec.hpp:340-351`); the Store reads no `grows`.
- **On path coherent**: the index's whole-context share leaves `device_kv_bytes_per_token` while `must`
  keeps the growth's transient `(full + 1) / 2` and the allocator rounding
  (`app/model_host/host_plan.hpp:179-182`) - pinned identical off/on by the test; the split prices the
  index at `min(ctx, 4096)` and the K/V at the whole context, consistent with the old engine's
  `min(ctx, el_pos)` (`src/mm3/mm3_model.cu:2379-2384` verified); the give-way is pre-existing and ungated
  (`models/mm3/mm3_runtime.cpp:445-460`, `app/model_host/host_main.cpp:1240`).
- **The switch** reads `SAGUARO_MM3_INDEX_GROWS == 1`, off by default (`models/mm3/mm3_spec.hpp:155-158`),
  per `ref/RULES.md:7`, and carries the load line via the existing note path
  (`models/mm3/mm3_spec.hpp:347-351`).
- **No lock/thread/stdout change**: the diff touches one planner expression, one declaration field, one
  family spec and one test; no lock acquisition, no thread, no stdout write changes.
- **`serve/qfn_engine.py` untouched; no generated file changed** (verified by `git diff --name-only`).
- **No paths outside the repo, no secrets** in the code diff; the report's `/opt/llm/...` paths are the
  manager's card commands on the card machine (mangonel), the branch's established pattern.
- **The report's figures re-derived independently**: index = 128 ix_dim x 2 B x 60 layers = 15,360 B a
  position; 131072 x 15,360 = 2,013,265,920 B = 1.875 GiB; (131072-4096) x 15,360 = 1,950,351,360 B =
  1.82 GiB; 65536: 0.9375 / 0.879 GiB; 2 chats double each; 262144 -> 3.75, 1048576 -> 15 GiB; the
  6-layer pack's ix = 1536 and the 16 GiB/1 chat/131072 guarantee drop 201,326,592 = 1 x 131072 x 1536 -
  all match, and the test pins them through the planner itself (392/0).
- **D-069 clean**: no decision by a card's product name anywhere in the code diff (grep over the diff for
  T4/T40/P40/RTX/9070: no match); the report's card commands name the machine the manager holds, which is
  not a product-name decision.

## Findings by severity

None blocking, none new. Carried from the prior review:

- **N2 (nit, carried)**: `kIndexElasticCells` matches the default load cells, not a `--cells` override
  (`models/mm3/mm3_spec.hpp:45` vs `app/model_host/host_main.cpp:1157`). Recorded in `FIX-REPORT.md:100-117`
  with the reasons above; the split is a placement heuristic, plan validity unaffected, the switch off by
  default. If the manager ever turns the switch on with `--cells` overrides in play, re-grade this then.

## Plan conformance

| Plan item | Status |
|---|---|
| 1. The reference record: how saguaro-mm3 grows its index (file:line), how QFN and Inkling do the same on the host (the state part's growth, the experts' give-way, what the plan books at the load) | done - `103aafb44d` (the report's old-engine and QFN/Inkling sections, `REPORT:27-82`); every citation verified in the tree by this review; Inkling's non-answer said so per `ref/RULES.md:5` |
| 2. Port it to models/mm3: the index as a growing part, the experts give and come back, the full context still guaranteed, behind a switch, off until measured | done - `bc43007fab` (`StatePart::grows`, `card_demand`, `stages_of`, the index part, the note, the give-way); off path byte-identical, on path coherent (verified above) |
| 3. CPU tests: the plan's figures at 16 and 24 GB with 1 and 2 chats at 131072 and at the model's full context, growth over the line, give and take back, a restored long chat; REPORT with before/after tables and the card commands | done - `e13676f040` + `65752224c0` + `b142e95d54` (N1: the menu's 1048576 pinned too); `mm3_spec_test` re-run here 392/0; the report's tables and card commands carry the figures, re-derived above |
| The plan's scope line (line 2): "CPU + CUDA build + HIP syntax only: no card" | done - `23a54951a3` (the record) and re-run by this review: CUDA `ling_model` rc 0, HIP `-fsyntax-only` rc 0 on `ling_host.cu` and the three `.cpp` TUs, no GPU load |

No required item missing or deferred. No test changed from "answered" to "refused/fails"; the test diff is
additive.

## GPU tests left to the manager (none run here - the plan's "no card"; no GPU test binary, no engine, no
## nvidia-smi/rocm-smi load in this review)

1. **The elastic index on/off and the plan's figure** (one card, a long-context chat beside experts):
   `SAGUARO_MM3_INDEX_GROWS=1` vs the reference (off), `build-host/saguaro-model --family mm3 --pack $P
   --devices 0 --parallel 1 --max-context 131072 --chunk 1024 --serve` and `--plan` with the same flags
   for each, `SAGUARO_MM3_PROFILE` as the report names (`REPORT:263-284`). Pass: the load line and
   placement note name the switch; `--plan` shows the card figure lower by 1.875 GiB at 1 chat / 131072;
   the grown chat never meets a full card (give-way lines, then take-back); greedy tokens match the
   reference within its spread; no CUDA error on stderr.
2. **The full context beside the experts at the floor** (room audit open question 4): the elastic run with
   `--parallel 2` (`REPORT:286-300`). Pass: the plan valid with the index out of the guarantee; both chats
   answer correctly as they grow; where the card cannot hold it, the growth fails by name rather than
   hanging or corrupting. The old engine's behaviour being matched is `SAGUARO_MM3_ELASTIC`, on from 32768
   by default (`docs/SETTINGS.md:2306`, verified).

Hold the cards first (`tools/card_hold.py`); the engine is not bit-repeatable - run the reference twice
where a step compares.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); ref/RULES.md lines 4, 5, 7
and D-069 checked instead; tools/review_lint.py run on this file: OK.

## Process (this review)

REVIEW-RESULT.md the only file written and committed (named-path `-f` past the shared git-dir exclude the
way every prior review commits it); no code edited, nothing else committed; worktree-contained (the
brief's toolchain paths for nvcc/ggml/rocm excepted); `scratch/` for every log and script; relative paths
only; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; test modules run one at a time;
the CUDA build and HIP passes run by me here (builds and syntax passes only - no GPU test binary, no
engine, no `nvidia-smi`/`rocm-smi` load); no Co-Authored-By / Claude-Session / Assisted-by lines;
`git add -A` never; nothing pushed (the manager's job).