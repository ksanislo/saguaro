# REPORT-gdn-groups-keep-rows - GitHub #32: SAGUARO_BATCH_SELF_COMMIT + SAGUARO_BATCH_GDN_GROUPS together corrupt output

Plan: PLAN-gdn-groups-keep-rows.md. Base: saguaro/q1-rel-1314-base (v1.3.13, 115ebcfaa). Both branches done, all
plan-named checks run CPU-only and green, no card time taken. No GPU test was run here - they are listed for the
manager below.

## What changed

The bug (the plan's description, confirmed against the code): in a verify window that keeps its own rows
(SAGUARO_BATCH_SELF_COMMIT=1, one row per slot - `keep_rows` at verify.cpp:1487), the per-slot recurrence call passes
`keep_rows ? one_ : nullptr` as n_keep (verify.cpp:1966), so the kernel's `<false,false>` mode runs the group's token,
writes the row's output AND writes the recurrent state inside the window. The grouped call (SAGUARO_BATCH_GDN_GROUPS=1,
`rowwise && gdn_groups_on && te - tb <= 8`) passed `commit=false` and left `GdnGroups.keep` null, so the kernel ran its
ALL_OUT mode: outputs yes, state NEVER - the window's rows' GDN state stayed stale and every later window of those
slots read the pre-window state. Corrupt output under both switches.

The fix (engines/qfn/src/core/verify.cpp, the grouped call in record_window):

- `gg.keep[gg.n] = keep_rows ? one_ : nullptr;` - the grouped launch takes the same keep counts the per-slot call
  passes (`one_` is the device `{1}`; a keep-rows group is one slot's one token, so 1 is the count);
- the launch's commit flag becomes `keep_rows` instead of the `false` literal.

With keep_rows the grouped launch picks the kernel's `<false,false>` mode (gdn_step_norm_groups' commit branch): per
group n = *one_ = 1, t_out_begin 0, so the row's output is written and the state is written after the token - the same
kernel template, thread mapping and per-group offsets as the per-slot call's launch, hence bitwise equal (the parity
harness's contract: "per group the same arithmetic as one call each: bit-identical"). With keep_rows false the
arguments are byte-equivalent to the old ones (null keeps, false commit - the same ALL_OUT launch as before), so a
GDN_GROUPS window that does not keep its rows is untouched; the SELF_COMMIT-alone path (the per-slot call) is code the
diff does not touch. "Each switch alone unchanged" holds by argument equivalence, and the harness's existing window
and commit cases pin the grouped kernel's other two configurations.

No fallback was needed. The plan's else-branch ("if the grouped kernel cannot take keep counts, fall back per window
- the reporter's guard") does not fire: the grouped kernel takes keep counts already - `GdnGroups.keep`
(engines/qfn/include/strata/kernels/verify_kernels.hpp:77), the kernel reads `n_keep = grp.keep[gi]`
(engines/qfn/src/kernels/cuda/verify_kernels.cu:362), and the commit graph's grouped call (verify.cpp's
SAGUARO_BATCH_GDN_GROUPS commit site) already fills and passes it. The same two-line fix exists in the object store as
upstream 05cd12e7a ("[Engine] batch window: STRATA_BATCH_GDN_GROUPS now also works with STRATA_BATCH_SELF_COMMIT",
on the old rel-02261e lineage) and neither the 1.3.x nor the 1.4 lineage ever took it - this branch re-lands it
against the SAGUARO_* names.

The test (engines/qfn/src/kernels/batch_rows_parity.cpp, case 3 - the plan's "existing GDN parity test harness";
the recurrence has no CPU twin: engines/qfn/src/kernels/cpu/ carries no GDN file, and gdn_parity.cpp's CPU reference
tests the kernels' math, not the engine's call wiring, which is where this bug lived): `gdn_case` gained a
`keep_window` mode mirroring the engine's two calls exactly - the grouped launch with commit=true and
gg.keep[i] = 1 per one-row group against the per-slot call with n_keep = 1, t_out_begin 0 - comparing the state AND
the row's output (the window's logits) with memcmp, for 1/4/8 one-row groups (the keep-rows window's shape). The
existing window and commit cases keep their seeds and calls unchanged. The harness is GPU-only, so its run is the
manager's (listed below); here both edited files were compile-verified (below).

## Files

- engines/qfn/src/core/verify.cpp - the fix (2 lines + comment at the grouped call).
- engines/qfn/src/kernels/batch_rows_parity.cpp - the keep-window parity case (header note, gdn_case's mode, three
  call sites).

Branches and commits (both plain, no attribution lines):

- saguaro/q1-gdn-groups-keep-rows (1.3.13 base): 2027682f0 - fix + test.
- saguaro/q1-gdn-groups-keep-rows-14, off saguaro/q1-int-14r (766747284, as the plan names): 9f7e44ccf - the
  cherry-pick of 2027682f0, applied clean (the 1.4 tree's grouped-call region was byte-identical to pre-fix 1.3).

## Checks run and their results (CPU only, one at a time; logs under scratch/gdn-keep-rows/)

HIP syntax check - the mandatory command (python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
--ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16), under nice:

- 1.3: rc 0, "91 of 91 HIP compiles clean for gfx1201" (this branch's tool predates the engines/qfn sweep; it covers
  src/ only). hip-syntax-13.log
- 1.4: rc 0 - engines/qfn 264 of 264, ggml 56/56, models/ 17/17, runtime/ 6/6, scratch 6/6, src/ 186/186, tests/
  75/75, tools/ 2/2 clean for gfx1201 (the 1.4 tool compiles .cpp too - SRC_EXT - so verify.cpp itself is in the
  264). hip-syntax-14.log
- Because the 1.3 tool does not sweep engines/qfn, the two edited files were additionally compiled here under the
  engine's own HIP host shape (g++ -fsyntax-only -std=c++20 with the strata_hip_runtime's force-included
  hip_qfn_pre.h / include/maya/hip_compat/cuda_runtime.h / hip_qfn_post.h shim, SAGUARO_USE_HIP=1,
  SAGUARO_HIP_ARCHS="gfx1201", SAGUARO_WMMA_GFX12=1, SAGUARO_HAVE_DFLASH2=1, STRATA_VERSION, SAGUARO_Q6K_EXPERTS=1,
  the engine's include dirs and the syntax toolchain's ROCm headers - the shape cmake/hip_backend.cmake gives
  strata_engine's .cpp files): verify.cpp and batch_rows_parity.cpp both rc 0, zero errors (the nodiscard warnings are
  pre-existing). hip-host-verify.log, hip-host-batchparity.log

CUDA sm_75 build (cmake -S engines/qfn, -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc,
-DCMAKE_CUDA_ARCHITECTURES=75, -DSAGUARO_ENABLE_CUDA=ON, -DSAGUARO_BUILD_TESTS=ON,
-DSAGUARO_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257 - the pin's checkout; under nice, ninja):

- 1.3: configure rc 0; build rc 0, 729 targets, 0 errors, 26 warnings - three in verify.cpp (unused variables
  side_proj:1440, sidem:1447, f:4189), the pre-existing set (the batch-slots-regrow report pins the same three
  byte-identical in base; the diff touches none of that code), zero in batch_rows_parity.cpp; saguaro-qfn linked
  (117,011,408 bytes), batch_rows_parity built. cuda-configure.log, cuda-build.log
- 1.4: configure rc 0; build rc 0, 815 targets, 0 errors, 25 warnings - the same three pre-existing verify.cpp
  warnings (1479/1486/4231); saguaro-qfn linked (117,763,512 bytes), batch_rows_parity built.
  cuda-configure-14.log, cuda-build-14.log

CPU ctest (root build, -DMAYA_BUILD_TESTS=ON, -DMAYA_GGML_DIR=the pin; tests/CMakeLists.txt is absent from both
trees, so the registered suite is the root CMakeLists' own; under nice):

- 1.3: first pass 75 passed, 11 "Not Run" - the EXCLUDE_FROM_ALL binaries the default ninja pass skips (the house
  pattern: built by name, rc 0); re-run: 100% tests passed, 0 failed out of 86, rc 0, 138.9 s.
  cpu-configure.log, cpu-build.log, cpu-ctest.log, cpu-build-missing.log, cpu-ctest2.log
- 1.4: same shape - first pass 142 passed + the same 11 Not Run, built by name, re-run: 100% passed, 0 failed out of
  153, rc 0. cpu-configure-14.log, cpu-build-14.log, cpu-ctest-14.log, cpu-build-missing-14.log, cpu-ctest2-14.log

check_non_linux (python3 tools/check_non_linux.py --ggml-dir /data/llm/toolchains/llama.cpp-3cf03257, under nice):

- 1.3: rc 0 - 32 of 32 sources (the Linux and non-Linux worlds compile and define the same strata:: symbols), one
  documented SKIP (kernels/cpu/pool.cpp in the Mac-approximation world - the tool's own named skip), phase 2: 641
  entry points declared, 564 called, all defined in every backend (CUDA, HIP, Metal). check-non-linux.log
- 1.4: rc 0 - 35 of 35 sources, one documented SKIP (metal/src/engine/stream.cpp, Darwin libc spellings), phase 2:
  642 declared / 564 called, all defined. check-non-linux-14.log

env_ban (1.4 only, per the plan: python3 tools/check_env_ban.py): rc 0 - 3127 reads, all in the allowlist (2276
pairs); the diff adds no env read. env-ban-14.log

## The P40 repro for the manager (the plan's ask)

The reporter's loads, per the plan: 1-chat x1500 and 8-chats x500, both switches on, greedy - on the reporter's P40
setup (GitHub #32 carries their exact recipe and script; see open question 1). Operationally:

1. Build either branch's engine (the CUDA sm_75 builds above are the verified binaries' source).
2. Start with SAGUARO_BATCH_SELF_COMMIT=1 and SAGUARO_BATCH_GDN_GROUPS=1, batch slots on (the window must keep its
   rows: 2+ slots decoding, one row each), greedy decoding (temperature 0).
3. Run the two loads: one chat x1500, then 8 chats x500 (the reporter's shapes).
4. What must hold after the fix: the greedy token-id hashes of the both-switches run equal the SELF_COMMIT-alone run
   (the per-slot path - the reference), and the GDN_GROUPS-alone run equals the no-switch baseline (that path never
   keeps rows and its launch is byte-equivalent to before). Pre-fix, the both-switches run diverged from the
   per-slot path's - the reporter's P40 numbers in issue #32 are the before figures.

GPU tests left to the manager (none run here - the cards serve other work):

- batch_rows_parity on a card, CUDA and HIP builds (ctest -R '^batch_rows_parity$' or the binary directly): the three
  new "gdn_step_norm_groups keep-window, groups of 1/1,1,1,1/1,1,1,1,1,1,1,1 rows" cases must report bitwise, and
  the existing window/commit cases must be unchanged - this is the plan's named test for the fix.
- The P40 check above (the plan: "the manager runs the P40 check").
- gdn_parity --selftest is adjacent (the kernels it covers are unchanged) - optional, not owed by this diff.

## Open questions

1. ref-issue32.md is absent: the plan says to read it (the reporter's diagnosis, the P40 numbers, their one-line
   guard), but the file is in neither this worktree nor any branch's tree nor the git history (searched: the worktree,
   every branch head's ref/ and root, all-history path listings, content greps). The plan's own bug description, the
   code and the upstream fix 05cd12e7a covered the diagnosis, and the reporter's guard is moot (the grouped kernel
   takes keep counts - the plan's fallback never fires), so no step of the plan was left undone; but the reporter's
   exact load script and the pre-fix P40 numbers live in GitHub issue #32, which the manager has - the repro above
   takes the load shapes (1-chat x1500 / 8-chats x500, both switches, greedy) from the plan's summary. If the
   reporter's script differs in a load-bearing way (e.g. slot count vs context length), the manager's issue thread
   settles it.
2. The three pre-existing verify.cpp unused-variable warnings (side_proj/sidem/f) ride in both builds' logs - not
   introduced here (the diff touches none of that code; the batch-slots-regrow report pins them byte-identical in
   base). Left as they are; a cleanup is someone else's branch.
3. The 11 EXCLUDE_FROM_ALL CPU test binaries are missing from the default ninja pass on BOTH branches (the same 11
   names) - a build-tree observation, not a tree defect; they were built by name and pass. If the CI's CPU lane ever
   wants them in one pass, the targets' EXCLUDE_FROM_ALL is the knob.
4. The 1.3 branch's tools/hip_syntax_check.py predates the engines/qfn sweep (the 1.4 tool has it and compiles .cpp
   too): on 1.3, verify.cpp's HIP shape is covered by the targeted shim compile above, not by the tool. Merging the
   1.4 tool into 1.3 would close the gap - the manager's call, not this branch's.

## Run discipline

No GPU, no engine run, no nvidia-smi; builds and CPU tests only, under nice, one at a time. Everything inside the
worktree; temp files and logs under scratch/gdn-keep-rows/ (gitignored); build trees scratch/build-qfn-cuda{,-14}
and scratch/build-cpu{,-14} (gitignored). Relative paths only; no cd, no git stash, no pkill/pgrep -f; no sub-agents;
no questions asked. Commits: named-path adds (2027682f0, 9f7e44ccf via cherry-pick), this report force-added past the
shared info/exclude that names it (the house way); no Co-Authored-By / Claude-Session / Assisted-by lines; no
git add -A; no push. serve/qfn_engine.py untouched (the diff is engine C++ only; the generator rule not engaged).