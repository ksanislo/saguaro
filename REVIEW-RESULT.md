MERGE-WITH-NITS

Read-only review of `git diff 5549cb70a5a0af666f2d80fa900a5f1349b3305a..HEAD` (the five fix commits
`cd0f69cfaf`, `a506da4ba4`, `c18573c3f7`, `7b6435c77b`, `692c4c4db9`, all on local branch
`saguaro/q1-glimmer-mac-fixes-143`) against PLAN-glimmer-mac-fixes-143.md and
REPORT-glimmer-mac-fixes-143.md. CPU/compile only: no GPU test binary, no engine, no nvidia-smi/rocm-smi
load; the Mac and card checks stay on the manager's list. Logs and build dirs under scratch/
(cuda_configure.log, cuda_build.log, build-cuda/, hip_review/, plus the coder's hip-syntax/ database).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this tree, verified by ls;
ref/RULES.md holds - the new host-facing lines are the setup's own say/ok/warn lines, unchanged channel).

## Plan conformance

| Item | Status |
|---|---|
| 1. Metal need from the planner's own numbers, one source, GB and GiB apart, only fitting contexts offered, warn-not-refuse near the limit | done - `cd0f69cfaf`: families/glimmer.py:84-106 reads tools/glimmer/setup.py's section-3 constants (WEIGHTS_GIB 13.89, EMBED_GIB 0.70, DRAFTER_GIB 1.74, KV_GIB_PER_M 4.06, LOCAL_RING_MB 82 - all present, tools/glimmer/setup.py:56-62) at call time; the old second table (13.89 + 0.70 + 1.74 + ctx*4.06/1e6 + par*82/1024) is gone; `metal_fit` prints GiB for the computed need and the measurement keeps decimal GB (families/glimmer.py:117-119, renamed METAL_MEASURED_*_GB at :69-70, every caller updated - only saguaro.py:17413 and the test read them); the fit-filtered contexts (metal_contexts :122-127) and the warn-and-ask path (saguaro.py:17415-17419) are unchanged. The coder's recorded reading ("the planner's own numbers" = the setup's section-3 constants, the C++ planner not runnable here) is the only one the tree supports; the residual 18.45-vs-17.47 gap is named in the report, not hidden |
| 2. The Mac setup and update download no mmproj | done - `a506da4ba4`: `glimmer_entry(pack_name, metal=False)` (saguaro.py:16909-16923) pops the role-`mmproj` name from files/sha256/sources/source_folders (all four are name-keyed dicts in GL.entry, tools/glimmer/setup.py:352-358) and recomputes download_gb; `glimmer_model_step` (:17146-17177) passes it and returns mmproj None; both `set_up_glimmer` call sites pass `metal` (:17390, :17441 via the step call at :17466); the offer line now says the mmproj is not downloaded on the Mac (:17393-17395); the written config already carried no mmproj/vision key for a Mac (report's reading, consistent with GL.host_config's vision_exe gate) |
| 3. The wired-limit line judges the model's real need; Glimmer's context menu says no expert cache; the other families' line checked | done - `c18573c3f7`: `os_prep_mac_need_gib` (saguaro.py:13090-13100) - glimmer: ceil(metal_need_gib at the largest context this Mac's 0.85-share working set offers)/10 (32 GB -> 17.5 GiB, need_mb 17920 at tools/os_prep.py:300), every other family the stock OS_PREP_NEED_GIB; `os_prep_check(a, prev, family=None)` (:13115-13124) applies it on darwin only, both call sites pass the family (:9829 setup, :18295 --check); tools/os_prep.py's three Mac strings now say GiB (:305, :310, :314) where the need is computed - the Linux lines are untouched. GLIMMER_CONTEXT_INTRO (saguaro.py:535-537) goes to all four of glimmer's choose_context calls (:17410, :17422, :17457, :17460); the default line (with "expert cache") stays for the families that do have one - verified: models/nemochonk/model/nc_experts.hpp exists, engines/qfn/src/core/expert_cache.cpp and its tests exist, SAGUARO_GLM_EXPERT_HELPER is in docs/SETTINGS.md. The --check family-map gap (N1) is pre-existing and disclosed, not a step-3 omission |
| 4. README, docs/models/glimmer.md, docs/MODELS.md: the Mac speeds name their prompts | done - `7b6435c77b`: the plan's set (code 44, prose 19 on 500-660-token prompts, 54 on one short code answer, reading 109-112, 2026-12-26, M2 Max 32 GB) matches ref/MAC-MESSAGE.txt item 2 (code 44, prose 19, reading 109-112 on 500/662-token prompts; the 54 is the rc2 log's 164-token fizzbuzz, item a) in all three named files (README.md:22, docs/models/glimmer.md:9-11, docs/MODELS.md:530-531) and in the five extra places that carried the same unqualified 28.4/54.3/108 (docs/SPEEDS.md:56-57, docs/METAL.md:23-24 and :284-285, tools/glimmer/setup.py:327-328, saguaro.py:17414-17416, families/glimmer.py:60-62) - the scope extension is the right call: leaving the speeds page on the old figures would be the contradiction the finding is about. README's M2 Max cell ticked (:54) on the manager's passing run (MAC-MESSAGE.txt item 1: setup PASS, start OK, refusal, update) - the cell's stated condition is met |
| 5. One changed line recompiling all 65 files: find out why, fix if a one-line cause | done - `692c4c4db9`: the cause chain checks out - CMakeLists.txt:62-64 replaces the directory-wide `add_compile_definitions(SAGUARO_BUILD_STAMP=...)` with `set_source_files_properties` on exactly the six sources that read the stamp (all six carry their own `#ifndef` "unknown" fallback: src/program/generate.cpp:5913, src/hy4/hy4_main.cpp:2283, src/mm3/mm3_main.cpp:2592, src/ds4/ds4_main.cpp:5442, src/ik2/ik2_main.cu:12151, src/ling/ling_main.cu:2795); none of the six is in saguaro-model's closure (the target compiles models/glimmer's tree); engines/qfn keeps its own directory-wide definition (engines/qfn/CMakeLists.txt:113), untouched; the ik2 COMPILE_OPTIONS property at CMakeLists.txt:2155-2156 sets a different property, no clash. The plan's condition ("fix it if it is a one-line cause") is met - one cause, one statement |
| Tests for 1-3 that fail without the change | done - the four new tests (tools/test_setup_glimmer.py:521-539 need-from-plan-figures + GiB/GB apart, :601-615 mac entry without mmproj, :567-573 model step told metal, :575-592 no-expert-cache intro; tools/test_os_prep.py:345-358 mac judges the real need) each bind to the changed code: against the pre-change module (the coder's scratch/glimmer_old.py keeps the hardcoded 13.89+0.70+1.74+... table, verified) the constants-patch test cannot move the need; against the pre-change glimmer_entry the mmproj stays in files; against the pre-change os_prep_check the glimmer case gets the stock floor. TestAbout's old 28.4/54.3/108 assertions are replaced by the prompt-named ones (tools/test_setup_glimmer.py:489-497), not weakened; test_os_prep's "8 GB" -> "8 GiB" (:451) follows the intentional string change |
| Finish with REPORT-glimmer-mac-fixes-143.md | done - the report is on disk at REPORT-glimmer-mac-fixes-143.md (excluded from git via .git/info/exclude:2698-2699, the -143 job family's convention, so it is delivered uncommitted like the plan) |

## Checks re-run by me

Python (one module at a time, /opt/llm/saguaro/.venv/bin/python, all OK, counts match the report):
tools.test_setup_glimmer 50; tools.test_os_prep 48; tools.test_setup_menus 18; tools.test_models_doc 6;
tools.test_readme_models 1; tools.test_build_stamp 41; tools.test_build_py 19; tools.test_check_win_macros
16; tools.test_stamp 24; tools.test_maya_metal 28; tools.test_maya_parallel 16.

HIP: the branch changed no HIP source; step 5's CMake change reaches six stamp consumers, two of them .cu,
so the HIP side was checked on the real tree. The coder's one configure (tools/hip_syntax_check.py's
prepare + run_configure, --rocm /data/llm/toolchains/rocm-7.1-syntax, --ggml /data/llm/toolchains/llama.cpp-3cf03257,
gfx1201) is intact at scratch/hip-syntax/configure/compile_commands.json (676 entries). I verified from the
database that SAGUARO_BUILD_STAMP appears in exactly the six root consumers' commands plus engines/qfn's own
subtree (which carries it through its own definition, by design) and in no other root target, then ran
-fsyntax-only myself on the six changed-flag files with the database's own commands: generate.cpp,
ds4_main.cpp, mm3_main.cpp, hy4_main.cpp, ik2_main.cu, ling_main.cu - 6 of 6 rc 0. The 668-file sweep was
not run (integration runs it once). No HIP entry exists for files this branch did not touch; none needed.

CUDA: the change touches the build of two .cu sources, so the CUDA side was built here, not left to the
manager: configured the tree (scratch/build-cuda, Ninja, Release, -DMAYA_ENABLE_CUDA=ON,
-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, -DCMAKE_CUDA_ARCHITECTURES=75,
-DSAGUARO_BUILD_STAMP=teststamp123; rc 0). The build.ninja carries the stamp definition exactly six times -
the six scoped consumers, each with the real value - and no other root target. Built the six changed
translation units at -j6: CMakeFiles/{maya,maya-ds4,maya-mm3,maya-hy4,saguaro-ik2,saguaro-ling}.dir's
generate.cpp.o / ds4_main.cpp.o / mm3_main.cpp.o / hy4_main.cpp.o / ik2_main.cu.o / ling_main.cu.o -
ninja rc 0; the only warning is ik2_main.cu:4232's unused `split_order_lane`, in a file this branch does
not touch (pre-existing). `strings` on ling_main.cu.o finds teststamp123 - the scoped definition reaches
the compiled code. Scope note: the six objects are the whole changed surface (the definition is
source-scoped; no other TU's command line changed), so no full-target link was rebuilt; the manager's
card batch (the six engines' first-load stamp line under CUDA and HIP, per the report) is unaffected and
stays owed. No GPU test binary, engine or nvidia-smi/rocm-smi load was run.

## Findings

High - none.

Medium - none.

Low / nits

- N1 (pre-existing, disclosed in the report, not a regression): --check's family map (saguaro.py:18246-18247,
  `{HY4, IK2, QFN, QWEN4, LING, MM3}.get(a.model, "glm")`) does not know glimmer, so `--check --model
  glimmer` on a Mac resolves fam "glm" and its os_prep_check (:18295) still prints the stock floor need.
  The map predates this branch and mislabels the whole --check glimmer path (check_pc, glm_fit_lines at
  :18298), so fixing the wired-limit line alone would be a partial patch; the setup path - where the 12-26
  run actually saw the line (ref/MAC-MESSAGE.txt item d) - is fixed. Worth a future branch that teaches
  --check the glimmer family.
- N2 (disclosed, the manager's call): the measured claim "used 17.4 of 17.8 GB of GPU memory" stands in
  docs/models/glimmer.md:9, docs/SPEEDS.md:57, docs/METAL.md:22 and :285, tools/glimmer/setup.py:327 and
  saguaro.py:17413-17414, while the manager's run measured differently (engine books 18.45 GiB at 256K,
  17.07 GiB allocated after the 8K read, footprint 19.0 GB, ref/MAC-MESSAGE.txt item b). Plan step 4 scoped
  to the speeds and gave no replacement figure; the fit no longer depends on the claim (step 1 reads the
  plan's figures; the built engine's `--plan --json` is the authority). Whether the sentence should move
  from the run's figures is flagged for the manager, as the report does.
- N3 (scope note, not a defect): the coder's step-5 verification carries no automated test (a CMake-level
  regression test would need a full configure per run); the plan requires tests for steps 1-3 only. The
  cause and fix are verified empirically twice over (the coder's minimal-project ninja-explain pair and the
  real-tree HIP/CUDA configures above), and scratch/hip_stamp_check.py is kept. Accepted.

## Other checks

- Feature-OFF paths byte-identical: glimmer_entry without metal returns GL.entry(pack_name) untouched
  (saguaro.py:16917-16919); os_prep_check off darwin computes need = OS_PREP_NEED_GIB exactly as before
  (:13124) and the GB->GiB strings live only in mac_wired_limit_verdict (tools/os_prep.py:305-314), a
  Mac-only path; choose_context with intro=None keeps the default line (:2500-2501), so every non-glimmer
  menu is unchanged; the CMake change only narrows where the stamp definition is defined - the six readers
  keep it, the other ~thousands of TUs never read it (grep: SAGUARO_BUILD_STAMP appears in source only in
  the six consumers and engines/qfn's own tree).
- Locks/threads/stdout: nothing new - the diff adds no lock, thread or stream use; the new setup lines go
  through the existing say/ok/warn.
- Generated file: serve/qfn_engine.py is not in the diff (correct - it is edited directly since 12-05 and
  nothing here touches it).
- Tests: no weakened assertion; the two replaced assertion sets (TestAbout's speeds, MacWiredLimit's unit)
  track intentional text changes and the module counts are unchanged (50, 48).
- D-069: clean - the new need reads mem_gb()'s machine figure and the catalog's sizes, never a product
  name; no card-name decision added.
- No paths outside the repo in the committed code (the two toolchain paths appear only in the untracked
  scratch/ configure and the reports' text, as the plan's own lines); no secrets.
- Card checks still owed (the manager's, listed unchanged from the report): the Mac run of this branch
  (the new speed line, no mmproj download, the real-need wired line, the no-expert-cache menu, and the
  one-line-changed rebuild recompiling glm_model.cpp.o alone); the card host's CUDA+HIP build of the six
  stamp consumers and each engine's first-load stamp line; the memory-claim restatement (N2). I ran none
  of them (no GPU work).

## Verdict

MERGE-WITH-NITS - every plan item is done in its commit, the changed code compiles under both toolchains
(6/6 HIP syntax, 6/6 CUDA objects with the scoped stamp reaching the code), all named test modules pass,
and the nits above are pre-existing, disclosed, or the manager's call; none blocks the merge.