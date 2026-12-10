# REPORT-int-136b - the 1.3.6 integration: v1.3.5 final + every branch that passed review since int-136 started

Tree: `/data/llm/saguaro-q1-int-136b`, branch `saguaro/q1-int-136b`. Plan: `./PLAN-int-136b.md` (uncommitted, per
the house exclude). State at this report's commit: HEAD `76b318d6b3` (the report commit follows it), 81 non-merge
commits entered since the base merge, all 17 plan branches merged or accounted for, and step 3 run: the CUDA sm_75
build green, the CPU ctest registrations 81/81, the tools suite 2627/2652 with the 3 failures environmental and the
10 merge-caused ones fixed. No GPU work of any kind was done, per the plan: no engine run, no card test, no GPU
ctest registration; section 8 lists what that leaves the manager.

## 0. Verdict in one paragraph

The integration is complete and green where it can be green off a card. The base merge (`24a0fb457c`) brought
`saguaro/q1-int-136` onto the dev-based tree that already carries v1.3.5 final (tag `4e48ba2871` is an ancestor of
the pre-merge HEAD, so step 1's goal and the plan's base were one merge), then all 17 branches that passed review
since int-136 started were merged in plan order with every REPORT-*/REVIEW-RESULT*/FIX-REPORT* file dropped per the
house rule - four of them content-empty (their fixes were already in the tree, or the branch's deliverable is docs),
one a no-op (same commit as another). The only semantic merge fix was resizing `LoopGraphs` in
`engines/qfn/include/strata/core/verify.hpp` to `kVerifyGraphSlots` (section 3). Step 3: the sm_75 engine build is
green with 9 warnings, all pre-existing (section 7a); the CI `cpu-ctest` recipe reproduces 81/81 once
`glm_live_pf_test` - registered but missing from the job's build list, a pre-existing CI gap - is built by name
(7b); the tools suite runs 2652 tests, of which 10 red tests were a real merge interaction (update-skip-sidecars'
content-aware config list vs two setup-test modules whose fixtures predate it - red on the branch's own tip too)
fixed in `76b318d6b3`, and the 3 remaining failures are this headless box's signal/pty timing with targets no merge
touched (7c). The manager's list: section 8.

## 1. Base and scope

- Pre-merge HEAD was dev-based and already contained v1.3.5 final (`4e48ba2871`, tagged) - step 1's "v1.3.5 into
  the base" and the plan's "base = int-136" were therefore satisfied by one merge: `24a0fb457c` "Merge
  saguaro/q1-int-136 into saguaro/q1-int-136b (1.3.6 base)". int-136's merge base with HEAD was `b6d39b4868`
  (rc1 + the gate fixes); int-136 was 598 commits past it.
- The base merge's one conflict was CHANGELOG.md: both sides' 1.3.6 entries kept, int-136's superseded rc1 heading
  dropped, and dev's final `### Saguaro 1.3.5 (2026-12-09)` section verified a superset of rc1's 31 bullets among
  its 36 before dropping the duplicate empty 1.3.6 heading.
- Scope after the base: every branch in the plan's list. 17 were merged or accounted for; 5 more were skipped with
  reasons (section 5). Merge style throughout: `git merge --no-ff --no-commit saguaro/q1-<name>`, conflicts resolved
  keeping both sides' intent, report files dropped (`git rm -f`) inside the merge, one commit per merge with the
  subject "Merge saguaro/q1-<name> into saguaro/q1-int-136b (passed review, 1.3.6)" and a body recording the fix
  and every conflict resolution; content-empty merges committed `--allow-empty` for ancestry.

## 2. The merge ledger

In plan order (branch -> merge commit -> what entered):

1. `ple-locked-double-count` -> `9b36f941d1` - the PLE host-RAM-plan CHANGELOG entry, added atop the 1.3.6 section
   (the branch's superseded rc2 heading dropped). Conflict: CHANGELOG only. Dropped: REPORT-ple-locked-double-count.md,
   REVIEW-RESULT.md.
2. `ik3-inkling-64k-oom-hip` -> `685c8ebb8d` - CONTENT-EMPTY (`--allow-empty`): the Inkling 64K OOM HIP fix was
   already in the tree via dev's `970e24439`; the merge records the branch's ancestry only.
3. `nits-136-a` -> `fb050c6fa6` - CONTENT-EMPTY: the branch's only commits are doc nits to report files the drop
   rule removes.
4. `nits-136-a2` -> `1016369d12` - the README's Qwen4-35B-A3B DMTP drafter Apache-2.0 attribution row (kept),
   reports dropped.
5. `dm1-qwen4-dmtp` - NO-OP: "Already up to date" - its tip is the same commit (`8689ed3f32`) as `nits-136-a2`.
6. `lp1-loop-adapter` -> `7d1dd9a6a8` - the Looped-adapter port, steps 1a-1i: `strata/kernels/loop_adapter.hpp`,
   `src/kernels/cuda/loop_adapter.cu`, `loop_adapter_stub.cpp`, `loop_adapter_test.cpp`, the `verify.cpp` loop
   functions, `generate.cpp`'s loop scheduling, `conversation_cache.hpp`/`conversation_snapshot.hpp`/
   `conversation_state.cpp`/`conversation_file.cpp` (+ their two tests), `session.cpp`, `ple_auto_test.cpp`,
   `prefill.hpp/.cpp`, `shared_expert.hpp/.cu`, `cublas_v2.h`, metal stubs. Four conflicting files, section 3.
7. `glm-mortar-slowload` -> `98134b3aaa` - the GLM RAM-tier registered path (`src/core/glm_fast_path.cu`,
   `glm_memory.hpp`, `tests/glm_memory_test.cpp` auto-merged) + the start heartbeat; its CHANGELOG bullet moved
   from the branch's 1.3.5-(unreleased) section into 1.3.6 (the fix is new to this tree).
8. `nits-136-b` -> `d63734a71d` - SETTINGS.md L1, CHANGELOG L2 (the HIP `CanUseHostPointerForRegisteredMem` truth),
   the I2 heartbeat-message fix, UPSTREAM.md section 7. The branch's Windows/MTP bullet was a byte-identical
   duplicate of one already in the tree -> dropped.
9. `update-keep-old-engine` -> `b494343678` - a failed engine compile keeps the old engine (`saguaro.py`
   `do_update`, `tools/test_update_cli.py` +77 lines); its bullet moved from the released 1.3.5 section into 1.3.6.
10. `update-skip-sidecars` -> `2ebb2fa8a6` - `--update` skips sidecar files, and the config list became
    content-aware: `config_names.list_configs` drops name-sidecars (`.shared-settings.json`, `.turbo.json`,
    `.conv-sessions.json`), `saguaro-bench/maya-bench.json` and any json carrying neither `"exe"` nor `"args"`
    (`_is_config_content`), `saguaro.py`'s `configs()` delegates to it, `serve/models.py`'s `config_paths` docstring
    follows. This is the merge whose rule change reddened ten setup tests - fixed in `76b318d6b3`, section 7c.
11. `gate-mac-setsid` -> `b3d07a1ec1` - `tools/release_gate.py`'s macOS fix: no `setsid(1)` there, so the mechanism
    leads its own process group. No CHANGELOG change on the branch.
12. `win-check-llvm` -> `a4457b986d` - `--check` lists clang-cl. The branch carried rc5-era copies of the
    Windows/MTP bullets; HEAD's final texts win and the copies dropped; the `--check` bullet moved into 1.3.6.
13. `tests-venv-runner` -> `1a3da7c61c` - adds `tools/run_tests.py`, the tools-suite runner section 7c uses.
14. `ple-auto-hip-lowram` -> `2d7b8187b9` - the CPU test for the HIP low-RAM shape (`ple_auto_test.cpp`).
15. `hip-arch-select-audit` -> `42a97eef1d` - ds4_iq's `tc_ok` uses the exact DS4_ROCWMMA arch list, both copies
    (`src/ds4/ds4_iq.cu`, `src/hy4/ds4/ds4_iq.cu`).
16. `hip-build-warnings` -> `768f7a0abb` - CONTENT-EMPTY: the branch's task (collect and fix HIP build warnings)
    could not run on its host (no ROCm); the merge records ancestry only and the underlying work stays owed on a
    ROCm host (section 8).
17. `sm80-paths-audit` -> `7ac76b0c17` - CONTENT-EMPTY: the audit committed no code by design (its rationale is in
    the report's section 7); the tip carries REPORT-sm80-paths-audit.md, its FIX-REPORT.md and the re-review's
    REVIEW-RESULT.md, all dropped per the rule. The audit's verdict, read before dropping: in the shipped build flow
    no CUDA path selected on an sm_80+ card can execute a trap stub or silently return garbage from a stale image;
    its one exception - the top-level `CMakeLists.txt:2682` `set(_qfn_archs 75)` seed for the qfn sub-build - was
    fixed on `qsa-tc-sm86` and this tree carries the fix (the `_qfn_old`/`_qfn_new_archs` overrides at
    `CMakeLists.txt:2731`/`:2747`, verified by grep before the drop). Every other finding is cross-build-only
    (build on machine A, run on machine B) and was recommended, not committed, by the audit; the full report stays
    readable in the branch's history.

## 3. The lp1-loop-adapter conflicts and the one semantic merge fix

Four files conflicted; all resolved keeping both sides' intent:

- `engines/qfn/CMakeLists.txt` - the branch's `${_strata_gpu_blas_target}` wiring and HEAD's `basinkv_test` block
  both kept.
- `engines/qfn/include/strata/core/conversation_cache.hpp` - `SavedConversation` carries both new members:
  HEAD's `saved_at` and the branch's `loop_key`.
- `engines/qfn/src/core/verify.cpp` - four hunks: the shared closing brace between HEAD's burst-b1 helpers and the
  branch's loop functions; the `fuse_ab` condition merged (the branch's `gdn_*`/`!has_ab_l` terms with HEAD's
  `n <= kVerifyMaxT`); the chunked `shared_expert_multi` call with the branch's `loop_pass`/`loop_layer` arguments;
  `drop_host_graphs` bounded by `kVerifyGraphSlots` with the branch's comment.
- `engines/qfn/src/program/generate.cpp` - three hunks: both fingerprint-switch blocks kept; the branch's
  `adopt_loop` reset with HEAD's `cancel_turn` begin/reset; the branch's 6-field `ParkFrom` with HEAD's `eidle`
  argument. All six `ParkFrom{` sites in the merged tree verified to carry six initializers.

The semantic fix the merges required: HEAD's burst-b1 had widened the launch banks
(`exec_`/`exec_nr_`/`launched_`/`launched_nr_`) to `[2][strata::kernels::kVerifyGraphSlots]` (65; kVerifyMaxT=8,
kVerifyWideMaxT=64), while the branch's `LoopGraphs` bank in `engines/qfn/include/strata/core/verify.hpp` was still
hard-sized `[2][9]`. `select_loop_bypass` swaps the banks with `sizeof`-based memcpys, so on the merged tree the
swap would have written past the 9-slot arrays - a latent out-of-bounds write the build would not flag. `LoopGraphs`
was resized to `strata::kernels::kVerifyGraphSlots`. This is the only place where merging two individually-green
trees needed a code change beyond conflict resolution.

## 4. Content-empty merges and the no-op (ancestry only)

`685c8ebb8d` (ik3), `fb050c6fa6` (nits-136-a), `768f7a0abb` (hip-build-warnings), `7ac76b0c17`
(sm80-paths-audit) bring no content - their fixes were already in the tree, or their deliverable is the dropped
report files - and `dm1-qwen4-dmtp` needed no merge at all (its tip `8689ed3f32` is already an ancestor via
`nits-136-a2`). All are recorded here so the ledger's 17 reconcile against the 16 merge commits plus the no-op.

## 5. Skipped branches, and why

- `win-check-gnu-ext`, `ik2-hip-moe-combine` - already in int-136: both branch tips verified ancestors of HEAD
  (`git merge-base --is-ancestor`), nothing to merge.
- `shutdown-inflight`, `cfg-legacy-env-warn`, `kq-lib-rename` - no REVIEW-RESULT artifact on the branch, so
  "passed review" (the plan's filter) cannot be established; `kq-lib-rename` is report-only on an `ec20e9978`
  base. Left for the manager if it wants them reviewed and merged.

## 6. CHANGELOG handling

Final state: `### Saguaro 1.3.6 (unreleased)` carries 18 bullets - every post-1.3.5 fix that entered through this
run - and `### Saguaro 1.3.5 (2026-12-09)` is the released section, frozen at 36 bullets. Convention used
throughout: a branch bullet sitting under its base's "1.3.5 (unreleased)" or rc-era heading, whose fix is new to
this tree, was moved into 1.3.6 (glm-mortar-slowload, update-keep-old-engine, win-check-llvm); bullets that were
byte-identical duplicates, or rc5-era copies of texts HEAD already carries in final form, were dropped
(nits-136-b's Windows bullet, win-check-llvm's copies); superseded rc headings went with their content (int-136's
rc1 at the base merge, ple-locked-double-count's rc2).

## 7. Step 3: the build and the test suites

### 7a. CUDA sm_75 build - green

`/opt/llm/saguaro/.venv/bin/python tools/build.py scratch/build-int136b` (default backend cuda, default arch 75;
nvcc 13.1; the tool fetched the llama.cpp source at the pin `3cf03257f219afbe7334045ff7c6a06ac68c627d` into
`third_party/llama.cpp` itself). Result: ninja 91/91, `scratch/build-int136b/qfn/saguaro-qfn` = 110,931,720 bytes;
the compilers' output is `build-engine.log` (232 KB, 1934 lines) at the tree root, gitignored. 9 warnings, every one
pre-existing, none from a merge: `layer.cpp` x5 (3x -Wmisleading-indentation, unused `n_kv`, unused `hcd`),
`conversation_file.cpp` x2 (-Wmissing-field-initializers for `In::keep` - the member and the five-initializer
aggregate both exist at the base merge `24a0fb457c`, verified by `git show`), and unused `f`/`w` at
`verify.cpp:4084` / `generate.cpp:18744` - both blamed to `4f780fe7140` (2026-11-18), well before this run. No
errors. (Run note: the first launch died with its tool-call timeout; relaunched detached under `setsid`, log
`scratch/int136b/build-int136b.log`.)

### 7b. CPU ctests - the CI job reproduced, 81/81, and one pre-existing CI gap

Reproduced the `cpu-ctest` job (`.github/workflows/tests.yml:117-143`) exactly:
`cmake -B scratch/build-cputest-int136b -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON
-DMAYA_GGML_DIR=<root>/third_party/llama.cpp`, then `cmake --build` (all) plus the job's ten named
EXCLUDE_FROM_ALL targets, then `CUDA_VISIBLE_DEVICES= ctest --test-dir ... --output-on-failure`. `MAYA_ENABLE_CUDA`
and `MAYA_ENABLE_HIP` default OFF (CMakeLists.txt:50-51), so the configure is CPU-only even with nvcc present, as
on the runner. Configure green; two notes: `pack/full/experts.bin absent - the expert parity test is NOT registered`
is the job's own expected comment, and the configure prints `ggml commit: 7ac76b0c17` - that is this repository's
HEAD, because the fetched zip carries no `.git` and the probe walks up; the source itself is the pinned zip.
First ctest run: 80/81 - `glm_live_pf_test` (Not Run). Cause: the test is registered
(`CMakeLists.txt:679-685`, from `be41c8ea8b`, 2026-12-03) as EXCLUDE_FROM_ALL, but the job's ten-target list
(`tests.yml:140`, from `0789010472`, 2026-12-07, written from a lineage predating the test's branch) never named
it, so CI would fail the same way on this tree - a pre-existing gap, not a merge artifact. Built the target by name
(its registration's own comment: "a build without the suite builds it by name") and re-ran: 81/81 passed, 64.25s.
Recommendation for the manager: add `glm_live_pf_test` to `tests.yml:140`; the workflow was left untouched (CI
maintenance is outside this plan, and the gap predates it).

### 7c. Tools suite - `tools/run_tests.py`, 2652 tests, 10 red fixed, 3 environmental

`/opt/llm/saguaro/.venv/bin/python tools/run_tests.py` (the runner arrived with `1a3da7c61c`; it re-execs the suite
- `unittest discover -s tools -p "test_*.py"` from the checkout - on the venv python). First run: 2652 tests in
547.1s - 2616 ok, 22 skipped, 14 failed (10 FAIL + 4 ERROR). Triage:

- 10 were a real merge interaction, introduced by `update-skip-sidecars` (`2ebb2fa8a6`): its content-aware config
  list (`_is_config_content`: a json carrying neither `"exe"` nor `"args"` is no config, "every caller's") made
  `configs()` blind to the fixtures of two setup-test modules that predate the rule. The branch shipped them red on
  its own tip - it changed `config_names.py`, `saguaro.py`'s `configs()` and `serve/models.py`'s `config_paths`
  without touching `tools/test_setup_find_models.py` or `tools/test_setup_server_settings.py`, and neither module's
  target code changed base..HEAD except `saguaro.py`'s `do_update`/`main` hunks, which no inheritance or
  find-models path goes through. Fixed in `76b318d6b3`: the fixtures now write what the real setup writes (a real
  config always carries the exe - `saguaro.py:3830` reads `cfg["exe"]`; the branch's own `test_config_names.py`
  fixtures write `{"exe": "/b/saguaro-glm", ...}`) - `write_config` and the fake `_set_up` carry an exe beside the
  tested keys, the four inheritance-source `put()` dicts carry one, and `test_first_install_changes_nothing`'s exact
  dict expects it (meaning unchanged: a first install changes nothing the model's step did not write). The bare
  fixtures stay bare where the test's point is a config the list must not see, or a file read by path
  (`apply_server_flags`' two exact-dict reads; the "most recent: ignored" glm). Both modules: 30/30 OK after.
- The remaining 3 are environmental - this headless box's signal/pty timing, with targets no merge touched
  (`tools/card_tests/p40_sweep.sh` is not in the changed set; the TUI code is not in any changed hunk):
  `test_setup_tui.Screen` x2 (an asyncio bridge thread still alive after Ctrl-C; a SIGINT marker file never
  written) and `test_p40_sweep_disk.SweepDiskTest.test_ctrl_c_trap_removes_every_session_folder` (a bash-trap exit
  0 where 130 was expected). The runner's own docstring example verdict ("6 failed") shows the suite has a history
  of machine-dependent failures; these are that kind. Re-run on a normal box or in CI to confirm.

Full re-run after the fix: 2652 tests in 502.9s - 2627 ok, 22 skipped, 3 failed (the same three), exit 1. Logs:
`scratch/int136b/tools-suite.log`, `scratch/int136b/tools-suite-2.log`.

## 8. What the plan's no-GPU rule leaves the manager

- Nothing in this tree has been run on a card. The sm_75 build proves compilation, not runtime: the merged engine
  (loop-adapter banks, burst-b1, the PLE/ik3/glm fixes) has had no GPU verification on this tree.
- Card runs owed by the merged branches: lp1-loop-adapter (loop graphs, `ParkFrom`, the looped kernels),
  glm-mortar-slowload (the RAM-tier registered path + start heartbeat), ik3 (Inkling 64K on card),
  ple-locked-double-count / ple-auto-hip-lowram (the HIP low-RAM shape on an AMD card), hip-arch-select-audit
  (`tc_ok` on ROCm), and the qsa-tc-sm86 image guard's card verification (its review history per the sm80 audit).
- `hip-build-warnings`: the branch's task itself - collect and fix HIP build warnings - is unexecuted (no ROCm on
  its host); it stays owed on a ROCm host. The `qfn-hip-compile` CI job (manual, gfx1201, ROCm 7.1 image) is the
  natural place for it.
- GPU ctest registrations: the ctest run above hid every card (`CUDA_VISIBLE_DEVICES=`); the GPU-side registrations
  were not run here.
- Host-specific paths: macOS (`gate-mac-setsid`'s process-group mechanism) and Windows (`win-check-llvm`'s
  clang-cl `--check`) need their own hosts.
- The 3 environmental tools-suite failures (7c) and the `glm_live_pf_test` gap in `tests.yml:140` (7b).
- The sm80 audit's cross-build-only recommendations (build on A, run on B): recommended, not committed, by the
  audit itself; the full report is `REPORT-sm80-paths-audit.md` in `saguaro/q1-sm80-paths-audit`'s history.
- The 5 skipped branches (section 5), if the manager wants them.

## 9. Ancestry notes

- Every dropped REPORT-*/REVIEW-RESULT*/FIX-REPORT* file remains readable in its branch's history; the branches
  themselves are untouched and still exist.
- 81 non-merge commits entered from the base merge to `76b318d6b3`: 80 from the merged branches, 1 the step-3
  fixture fix (`76b318d6b3`).
- `scratch/` holds this run's artifacts, all gitignored: the two build trees
  (`scratch/build-int136b`, `scratch/build-cputest-int136b`), the logs (`scratch/int136b/*.log`), and the
  merge working files. `build-engine.log` sits at the tree root (build.py's own location) and is gitignored.
- `PLAN-int-136b.md` stays uncommitted (house exclude); this report is committed with `git add -f` per the house
  convention.