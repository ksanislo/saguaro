# REPORT-int-136c - the 1.3.6 integration: every reviewed branch since int-136b, merged one commit each, no GPU

Tree: `/data/llm/saguaro-q1-int-136c`, branch `saguaro/q1-int-136c`. Plan: `./PLAN-int-136c.md`. State at this
report's commit: HEAD is the report commit following `7fb5506935` (the fixes commit), which follows `15fd362516`
(merge 34); the range `28c1305200..7fb5506935` carries 34 merge commits and 190 non-merge commits (the
branches' 189 plus the fixes commit), and this report's commit follows it; all 35 plan branches are merged or
accounted for; step 2 ran: the CUDA sm_75 build is green, the
CPU ctests are 83/83, the tools suite is 2721/2746 with the 3 failures this headless box's known signal/pty
timing (section 5), and `tools/check_hip_compat.py` is rc 0. No GPU
work of any kind was done, per the plan: the engine was compiled but never run, no card test, no GPU ctest
registration; section 6 lists what that leaves the manager.

## 0. Verdict in one paragraph

The integration is complete and green where it can be green off a card. The worktree branch had been placed at
`015264caea`, an ancestor of the plan's base; it was fast-forwarded to `saguaro/q1-int-136b`'s tip `28c1305200`
first (the same situation REPORT-int-136-buildfix records - nothing lost). All 35 plan branches were checked with
`git cherry` / `git log`: 34 were merged in plan order, one commit each, every REPORT-*/REVIEW-RESULT/FIX-REPORT
file dropped per the house rule (working copies kept under `scratch/int136c/reports/<branch>/`, DESIGN-* docs
kept; the three branches' force-added `scratch/<branch>/run.sh` card scripts were kept at merge time and later
came off the index in the fixes commit per test_repo_tidy's rule - section 5c); five of the 34 are
content-empty merges for ancestry (audits whose verdict was "nothing to port", or report-only branches). `win-probe-dll` was
skipped: its steps 1-3 are already in int-136b under other shas (`c9ba1249d4` / `6a645f4e54` / `818f1c0861`). The
seven survey/report-only branches the plan names (up-basalt/maya/poly/strata-1209, rc136-cardplan,
notice-136-check, c136-changelog-draft) are skipped and listed with their contents verified (section 4). No
conflict needed a design choice; the only semantic conflict git could not see was in merge 34 (win-gate-host):
its win dry-run test asserted the pre-prod-clear header line that HEAD's prod-clear work rewrote - the assertion
  was updated to HEAD's wording, the test's intent preserved (section 3). Step 2: the sm_75 engine build is
  green (111,201,568-byte `saguaro-qfn`, 9 warnings, all pre-existing), the CI `cpu-ctest` recipe reproduces
  83/83, and the tools suite runs 2746 tests: the first pass's 8 failures were 5 merge-caused - fixed in
  `7fb5506935` (the rename gate's exception list gains the merges' QFN strata references, SAGUARO_NUMA_CARD
  joins the neutral baseline, the generated switch table's docstring example stops reading as a call site and
  the table comes current with 90 switches the merges added, the three scratch/ card scripts come off the
  index) - and the 3 remaining are this headless box's signal/pty timing with targets no merge touched
  (section 5). The manager's list: section 6.

## 1. Base and scope

- The worktree branch `saguaro/q1-int-136c` had been placed at `015264caea`, an ancestor of the plan's base
  `28c1305200` (int-136b's tip, the 1.3.6-rc1 candidate). Fast-forwarded to it before any merge; the plan says do
  not change int-136b, and it was not.
- Survey: all 35 named branches exist; none was an ancestor of the base. `git cherry` against the base: every
  branch carries new commits except `win-probe-dll` (section 4).
- Merge style throughout: `git merge --no-ff --no-commit saguaro/q1-<name>`, conflicts resolved keeping both
  sides' intent, report files dropped inside the merge (`git rm --cached`, copies moved to
  `scratch/int136c/reports/<branch>/` so a later merge adding the same generic name - REVIEW-RESULT.md,
  FIX-REPORT.md - would not refuse to overwrite an untracked file), one commit per merge with the subject
  "Merge saguaro/q1-<name> into saguaro/q1-int-136c (passed review, 1.3.6)" and a body recording every conflict
  resolution; content-empty merges for ancestry.
- The standard CHANGELOG/NOTICE conflict shape (HEAD's 1.3.6 section kept, the branch's one new entry inserted at
  the section's top cluster, both NOTICE credit paragraphs kept) is resolved by `scratch/int136c/resolve_merge.py`
  from merge 7 on; every dropped non-new line is printed and was checked to be the known duplicate (the branch
  bases carried a copy of the 'small desktop card' line and sometimes a duplicated '### Saguaro 1.3.6' header).
- `serve/qfn_engine.py` is source in this tree, not generated: the generator pair (engines/qfn/serve/server.py +
  tools/saguaro/extract_qfn_engine.py) does not exist here (verified; two prior reviews say the same). It was never
  hand-edited - merges 18 and 32 touched it and both merged clean.
- One fix commit between merges: `3cff964acd` NOTICE.md - the six keep-both resolutions of merges 2,3,4,6,7,8 had
  left the branch's credit paragraph stuck to the preceding one (the separating blank line was common context
  outside the conflict); blank lines restored, no text changes, resolver updated to do it as of course.

## 2. The merge ledger

In plan order (branch -> merge commit -> what entered, conflicts, drops):

1. `port-numa-gpu-affinity` -> `9d9b801e69`. Conflicts: NOTICE.md (additive: HEAD's Basalt credits + the branch's
   PolyStrata PR 607 credit - kept both), tools/test_settings_doc.py's switch list (HEAD's
   SAGUARO_MTP_VRAM_RESERVE + the branch's SAGUARO_NUMA_CARD - kept both). Dropped:
   REPORT-port-numa-gpu-affinity.md.
2. `port-pcie-fast-link` -> `41a4c670a3`. Conflicts (all additive, kept both sides): CHANGELOG.md, NOTICE.md,
   tools/test_repeatable_switches.py (HEAD's SAGUARO_MTP_VRAM_RESERVE + the branch's SAGUARO_PCIE_FAST_LINK
   classification). The branch's base carried a duplicated '### Saguaro 1.3.6' header; HEAD's single header won.
   Dropped: REPORT-port-pcie-fast-link.md, REVIEW-RESULT.md.
3. `port-t4-int8-prompt` -> `50d7010991`. Conflicts (additive, kept both): CHANGELOG.md (HEAD's section kept, the
   branch's new T4-int8 line inserted at the section's top), NOTICE.md. Dropped: REPORT-port-t4-int8-prompt.md,
   REVIEW-RESULT.md.
4. `port-qwen4-dflash2` -> `ba3ab2bd30`. Conflicts (additive): CHANGELOG.md (the branch's new --draft dflash2 line
   at the section top; duplicated header dropped), NOTICE.md. DESIGN-qwen4-dflash2.md KEPT (design doc). Dropped:
   REPORT-port-qwen4-dflash2.md.
5. `port-qwen4-dflash2-hip` -> `5efe8f92c7` (merge base advanced to the dflash2 tip `50dd397127`; only the 10 HIP
   commits merged). Conflict: CHANGELOG.md (same shape as 4). DESIGN-qwen4-dflash2-metal.md KEPT. Dropped:
   FIX-REPORT.md, REPORT-port-qwen4-dflash2-hip.md, REVIEW-RESULT.md.
6. `port-ds4-part-copy` -> `261fcb3323`. Conflicts (additive): CHANGELOG.md (the branch's new --mmap-experts
   part-copy line at the section top), NOTICE.md. Dropped: REPORT-port-ds4-part-copy.md, REVIEW-RESULT.md.
7. `port-glm-pascal-prefill` -> `d52c07ac82`. Conflicts (additive): CHANGELOG.md, NOTICE.md. Dropped:
   REPORT-port-glm-pascal-prefill.md, REVIEW-RESULT.md.
8. `port-hip-q4k-down` -> `bce1972da2`. Conflicts (additive): CHANGELOG.md, NOTICE.md. Dropped:
   REPORT-port-hip-q4k-down.md, REVIEW-RESULT.md.
   (fix `3cff964acd`: NOTICE.md blank lines, section 1)
9. `port-batch-vram-reclaim` -> `48458ce710`. Conflicts (additive): CHANGELOG + NOTICE. Dropped:
   REPORT-port-batch-vram-reclaim.md, REVIEW-RESULT.md.
10. `port-cuda-stack-bytes` -> `0bcf1d9a35`. Conflicts: CHANGELOG + NOTICE AND src/core/glm_model.cu (HEAD's
    kv_relief.hpp include vs the branch's device.hpp include - both kept; the branch's apply_stack_limit(dev_) call
    site verified present after the merge). Dropped: REPORT-port-cuda-stack-bytes.md, REVIEW-RESULT.md.
11. `port-batch-window-slots` -> `1868f5ed6f`. CONTENT-EMPTY merge for ancestry: the NO-COUPLING audit of basalt
    `d63c9e5a3` committed no code by design (verdict: this tree's batch windows never exceed 8 rows -
    kVerifyMaxT=8 - so the bug class cannot reach us). Dropped: REPORT-port-batch-window-slots.md,
    REVIEW-RESULT.md.
12. `port-cgroup-free-mem` -> `fdfdff9bcb`. Conflicts (additive): CHANGELOG + NOTICE. Dropped:
    REPORT-port-cgroup-free-mem.md.
13. `port-ds4-ar-f32` -> `249a776e6d`. Conflicts (additive): CHANGELOG + NOTICE. Dropped:
    REPORT-port-ds4-ar-f32.md, REVIEW-RESULT.md.
14. `port-fused-gr-fmaf` -> `adc09c30af`. CONTENT-EMPTY merge for ancestry: the audit of Strata PR 9069's fused_gr
    fmaf parity fix found our tree does not carry the mismatch (nothing to port). Dropped:
    REPORT-port-fused-gr-fmaf.md.
15. `port-kv-finite-hold` -> `fa3ac81f45`. Conflicts: CHANGELOG + NOTICE AND src/kernels/cuda/glm_fast.cu (HEAD's
    <cstring> include for the graphs' launch hook vs the branch's q8_1_finite.hpp include - both kept; both
    verified in use: std::memcpy at :7461/:7464, q8_1_finite at :2912). Dropped: REPORT-port-kv-finite-hold.md.
16. `port-qwen4-tool-markup` -> `274c38e065`. Conflicts (additive): CHANGELOG + NOTICE. Dropped:
    REPORT-port-qwen4-tool-markup.md, REVIEW-RESULT.md.
17. `port-start-total-ngram` -> `9083b7c334`. CONTENT-EMPTY merge for ancestry: the NO-GAP audit of Basalt
    `b583adde4` found nothing missing (the start's one total already includes the n-gram table; the three named
    sites exclude it deliberately). Dropped: REPORT-port-start-total-ngram.md, REVIEW-RESULT.md.
18. `port-win-shutdown-deadlock` -> `931bdf14b7`. serve/qfn_engine.py + serve/server.py merged CLEAN (the branch's
    err_pump thread handling vs HEAD's re.ASCII fix - different regions). Conflicts: CHANGELOG + NOTICE. Dropped:
    FIX-REPORT.md, REPORT-port-win-shutdown-deadlock.md, REVIEW-RESULT.md.
19. `gh7-ernie-quant-choices` -> `beecf358b5`. Conflict: CHANGELOG only (NOTICE auto-merged clean). Dropped:
    REPORT-gh7-ernie-quant-choices.md, REVIEW-RESULT.md.
20. `gh8-glm-elastic-grow` -> `cffc78d66b`. Conflict: CHANGELOG only. Dropped: REPORT-gh8-glm-elastic-grow.md,
    REVIEW-RESULT.md.
21. `arch14-d-handshake` -> `ed8ae5232f`. No conflicts. docs/design/arch14/D-handshake.md KEPT (design doc).
    Dropped: REPORT-arch14-d-handshake.md.
22. `bs1p1-fix` -> `484655c906`. Conflict: NOTICE.md only (CHANGELOG auto-merged; branch adds no line). Dropped:
    REPORT-bs1p1-fix.md.
23. `cfg-legacy-env-warn` -> `a791fc3adc`. Conflict: CHANGELOG only (large block - ours spanned into the 1.3.5
    section; kept whole, branch's new line at the 1.3.6 top cluster). serve/server.py merged clean. Dropped:
    REPORT-cfg-legacy-env-warn.md.
24. `docs-amd-136` -> `577c13f08f`. No conflicts; docs only (AMD_SAGUARO.md, TROUBLESHOOTING.md). Dropped:
    FIX-REPORT.md, REPORT-docs-amd-136.md, REVIEW-RESULT.md.
25. `evict-skip-other` -> `afce008571`. Conflict: tests/ik2_convs_test.cpp - both sides added a test block at the
    same spot (HEAD's "10. kv-priority evict_for" vs the branch's evict-skip-saved blocks); kept both, closed
    HEAD's block, renumbered the branch's 10/11 -> 11/12 (braces 84/84). scratch/evict-skip-other/run.sh KEPT
    (branch's force-added manager card script, not a report) - later dropped from the index by the fixes commit
    (section 5c). Dropped: REPORT-evict-skip-other.md.
26. `ik2-wgmma-90a` -> `96bc1023c8`. Conflict: CHANGELOG only. Dropped: REPORT-ik2-wgmma-90a.md, REVIEW-RESULT.md.
27. `kq-lib-rename` -> `b8b9d54010`. Four conflicts, all keeping both sides' intent: CMakeLists.txt (HEAD's
    compiler-passing if(WIN32) block + branch's renamed --target list), windows.yml (HEAD's three-engine list +
    branch's saguaro_kq*.dll rename), tools/win_syntax_check.py (HEAD's TOP_TARGETS/QFN_MARK + branch's renamed
    QFN_TARGETS), CHANGELOG. No strata_kq refs remain. Dropped: REPORT-kq-lib-rename.md.
28. `kvp-hy4` -> `5635ae65dd`. No conflicts. scratch/kvp-hy4/run.sh KEPT (manager card script) - later dropped
    from the index by the fixes commit (section 5c). Dropped: REPORT-kvp-hy4.md.
29. `kvp-mm3` -> `435b664311`. Conflict: CHANGELOG only. scratch/kvp-mm3/run.sh KEPT - later dropped from the
    index by the fixes commit (section 5c). Dropped: REPORT-kvp-mm3.md.
30. `nhs-other-engines` -> `c6ab8faf64`. Four conflicts, all keeping both sides: ik2_main.cu (2 spots) +
    generate.cpp - HEAD's evict-skip-saved early-return kept, then the branch's BatchStallPhase guard wrapping the
    capture; test_settings_doc.py - HEAD's CUDA_STACK_BYTES kept beside the branch's STALL_WARN_MS, and the
    add/add duplicate of STALL_WARN_MS (HEAD's Qwen-section copy `af9b451388` vs the branch's engine-wide entry)
    collapsed to the branch's (ENGINE_CHECKED 182 unique). Branch adds no CHANGELOG line. Dropped:
    REPORT-nhs-other-engines.md.
31. `ple-auto-metal-fnext` -> `6934e4a5a6`. CONTENT-EMPTY merge for ancestry (report-only branch). Dropped:
    REPORT-ple-auto-metal-fnext.md, REVIEW-RESULT.md.
32. `shutdown-inflight` -> `1f215ccf0f`. Conflict: serve/server.py - HEAD's can_pause/SAGUARO_CANCEL_STOP branch
    kept, branch's widened (OSError, ValueError) catch applied to the STOP write. qfn_engine.py merged clean.
    Branch adds no CHANGELOG line. Dropped: REPORT-shutdown-inflight.md.
33. `up1-upstream-intake-14` -> `529f54f4b2`. CONTENT-EMPTY merge for ancestry (report-only branch: its REPORT +
    REVIEW-RESULT carry the upstream intake analysis, no code or docs changed). Dropped:
    REPORT-up1-upstream-intake-14.md, REVIEW-RESULT.md.
34. `win-gate-host` -> `15fd362516`. The win host (the Windows 11 VM on mortar, no GPU passthrough yet) gets a
    release gate: steps_for_win's PowerShell steps (update/check/setup/build-log/probe/update-running, then the
    model steps which SKIP while nvidia-smi does not answer), _psq as its one quoting rule, a stand-in
    nvidia-smi.exe compiled by the .NET Framework's csc.exe, and a cuda_arch knob (86). Seven conflicts, all
    keeping both sides' intent - detailed in section 3. tools.test_release_gate: 109 tests OK. Branch adds no
    CHANGELOG line. Dropped: REPORT-win-gate-host.md, REVIEW-RESULT.md.

## 3. Resolutions worth recording

- Merge 34 (`win-gate-host`) carried all seven of its conflicts in the two release-gate files, and one semantic
  conflict git could not see:
  - tools/release_gate.py (2): the module docstring keeps HEAD's prod-clear paragraph beside the branch's win-host
    paragraph; steps_for's docstring merges HEAD's prod-clear sentence with the branch's win-host PowerShell
    sentence, keeping the `if host == "win": return steps_for_win(ref, a)` dispatch.
  - tools/test_release_gate.py (5): the module docstring (both sides were two versions of the same sentence) keeps
    HEAD's superset (prod-clear, run_host mocked) with the branch's win/PowerShell note woven in; knobs() takes
    HEAD's metrics_url/prod_key beside the branch's cuda_arch; the test-class block keeps HEAD's
    ProdClear/InflightWait/RunHost beside the branch's Win* classes; ProductionIsNeverTouched keeps HEAD's general
    per-host loop (which now covers win's non-model steps) and its paul's-clear method, dropping the branch's
    mortar-only loop (would fail now that the prod-clear work wraps the model steps and names production by design)
    and the branch's win loop (win's model steps are SKIP scripts that never name production, and WinModelSteps
    pins their content); the dry-run tests keep both sides.
  - The semantic conflict: the branch's win dry-run test asserted the pre-prod-clear header line "production and
    its ports are never touched", which HEAD's prod-clear work rewrote to "the gate never writes into the
    production install, nor uses its ports". The assertion was updated to HEAD's wording - the test's intent (the
    production-untouched guarantee) preserved; the header region auto-merged to HEAD because the branch never
    touched it. Side effect noted and left as HEAD's behaviour: win's dry-run now also prints the prod-clear block
    (cosmetic; no test asserts it; steps_for_win itself does not wrap the win model steps in the clear - they are
    SKIP scripts referencing $BETA only).
- Merge 25 (`evict-skip-other`): two test blocks added at the same spot in tests/ik2_convs_test.cpp; both kept,
  the branch's renumbered 11/12 so the file's numbering stays sequential (braces balanced 84/84).
- Merge 30 (`nhs-other-engines`): the add/add duplicate of STALL_WARN_MS in tools/test_settings_doc.py collapsed
  to the branch's engine-wide entry, keeping ENGINE_CHECKED at 182 unique names (the module's
  test_engine_checked_list_is_stable enforces that).
- Merge 27 (`kq-lib-rename`): the rename touched build, CI and the syntax checker together; each conflict kept
  HEAD's structural change beside the branch's renamed names, and no strata_kq references remain anywhere.
- The six NOTICE keep-both resolutions of merges 2,3,4,6,7,8 needed one follow-up fix (`3cff964acd`, section 1):
  blank lines between credit paragraphs are common context outside the conflict hunk, so git glued the paragraphs.

## 4. Skipped, and why

- `win-probe-dll` - SKIPPED, already in int-136b under another sha. `git cherry` and direct comparison: its steps
  1-3 are in the base as `c9ba1249d4` / `6a645f4e54` / `818f1c0861`; engine_env and win_exit_note are in HEAD's
  saguaro.py, tools/test_setup_engine_env.py and tools/qwen4_fit.py identical; the CHANGELOG line is in HEAD's
  CHANGELOG under the 1.3.5 rc5 section. Only REPORT-win-probe-dll.md would be new, and that is dropped anyway.
- The plan's survey/report-only list, skipped and verified as carrying no code: `up-basalt-1209`, `up-maya-1209`,
  `up-poly-1209`, `up-strata-1209` (only REPORT/REVIEW-RESULT files), `rc136-cardplan` (a card-plan doc + a card
  script), `notice-136-check` (a NOTICE.md check note), `c136-changelog-draft` (a CHANGELOG draft doc).
- No conflict needed a design choice, so the plan's "stop and report" clause was never triggered.

## 5. Step 2 - build and tests

All with `/opt/llm/saguaro/.venv/bin/python` (the setup's venv; cmake/ninja come from the same bin). No GPU was
touched: the build compiles, the ctests run with the GPU hidden, the tools suite is CPU-only by construction.

a. CUDA sm_75 build - GREEN. `tools/build.py scratch/build-int136c --arch 75 --nvcc
   /usr/local/cuda-13.1/bin/nvcc`: the toolchain resolved (nvcc 13.1.115 with the default g++), the pinned
   llama.cpp (`3cf03257f219afbe7334045ff7c6a06ac68c627d`, 25.2 MB) was fetched by the setup's own getter into
   third_party/llama.cpp, and the engine compiled for sm_75 in 8:56 (8 files). Result:
   `scratch/build-int136c/qfn/saguaro-qfn`, 111,201,568 bytes. The compilers' output (build-engine.log, gitignored)
   carries no error and 9 warnings - the same count int-136b's build reported - every one in code no merge
   touched (layer.cpp, conversation_file.cpp and verify.cpp are untouched by all 34 merges; generate.cpp's
   single unused-variable sits in a band between two hunks no merge reaches), the pre-existing kinds: 3x
   -Wmisleading-indentation, 2x -Wmissing-field-initializers on the session In{} initializer, 4x unused-variable.

b. CPU ctest - GREEN, 83/83. The CI `cpu-ctest` recipe reproduced: configured
   `scratch/build-int136c-cputests` with `-G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON
   -DMAYA_GGML_DIR=<worktree>/third_party/llama.cpp` (no CUDA/HIP - the CPU blocks only), built `all` plus the
   job's ten EXCLUDE_FROM_ALL programs by name and `glm_live_pf_test` with it (registered but missing from
   tests.yml:140's list - the pre-existing CI gap REPORT-int-136b flagged; the workflow is untouched), then ran
   `CUDA_VISIBLE_DEVICES= ctest --test-dir scratch/build-int136c-cputests --output-on-failure`:
   **100% tests passed out of 83**, 65.76 s. The registrations are 83 where int-136b's run had 81 - the merges
   since added two; all pass with the GPU hidden, per the recipe.

c. Tools suite - GREEN but for the box's 3 known environmental failures. `tools/run_tests.py` on the venv
   python (the release check's and CI's own command - `unittest discover -s tools -p "test_*.py"`): first pass
   2746 tests in 610.8s - 2716 ok, 22 skipped, 8 failed. The 8: three are this headless box's signal/pty
   timing, the same three int-136b recorded, on targets no merge touched (test_p40_sweep_disk's Ctrl+C trap
   exit code, test_setup_tui's two screen tests); five were merge-caused and are fixed in `7fb5506935`:
   - test_rename_upstream's two RealTree tests: the rename gate's --check was rc 1 over eight files the merges
     brought in (the two DESIGN-qwen4-dflash2 docs, arch14's D-handshake.md, include/maya/kernels/
     q8_1_finite.hpp, include/maya/platform/host_ram.hpp, the PCIe card test and its mirror, tools/host_mem.py),
     every "change" it wanted rewriting a reference to engines/qfn's real strata paths and symbols - engines/qfn
     keeps include/strata, namespace strata and STRATA_ options, and the family's engines/qfn/ protections only
     cover the full-path form while these texts use the short forms (a bare strata/... path, a strata:: symbol,
     the "include" / "strata" path pieces). Applying them would have falsified the texts - the D-handshake
     rewrite would collapse its B.4 STRATA_-magic-against-MAYA_-magic contrast, and the card test's HEADER
     (engines/qfn/include/strata/core/pcie_fast_link.hpp, verified on disk) would stop resolving. Fixed with
     the tool's own mechanism: eight EXC_TEXT entries in tools/saguaro/rename_rules.py, an INT-136C block after
     INT-136's arch14 precedent - kept, reported by --check, not a reword. Both gates now rc 0, CHECK OK.
   - test_repeatable_switches: SAGUARO_NUMA_CARD - read by engines/qfn since port-numa-gpu-affinity, which
     never classified it (red on the branch's own tip; neither the base nor the branch carries an entry) -
     added to NEUTRAL beside its siblings SAGUARO_NUMA_PLACE/POOL/SPLIT, per its docs/SETTINGS.md row (opt-in,
     "thread placement only, so the same tokens").
   - test_settings_doc: SAGUARO_X was serve/env_switches.py's generated docstring using getenv("SAGUARO_X")
     as the scan's second read-shape example - the settings scanner excludes # comments but not docstrings, so
     the example read as a call site. Fixed at the source: the generator's HEADER template now writes
     getenv("SAGUARO_<X>") (matching its saguaro_env("X") metavariable), and the table was regenerated - which
     also brought it current: the branch's table predated the merges and the merged tree reads 90 more
     switches (SAGUARO_BATCH_SLOT_RECLAIM, SAGUARO_CUDA_STACK_BYTES, SAGUARO_DF2_ATTN_MODE,
     SAGUARO_DS4_COPY_PART, SAGUARO_NUMA_CARD, SAGUARO_STALL_WARN_MS and the rest of the scan's), 1870
     written, none removed. serve/test_legacy_env_warn.py's TableCurrent passes with it - that module lives
     under serve/, so the tools suite never ran it, which is why the staleness went unseen.
   - test_repo_tidy: the three branches' force-added scratch/<branch>/run.sh manager card scripts (merges 25,
     28, 29 - the merge log had kept them) come off the index per the gate's own rule (its TASK regex treats
     everything under scratch/ as an agent task file: "drop them at the merge"); they stay in the branches'
     histories and on disk, untracked and ignored.
   After the fixes the suite re-ran clean: 2746 tests in 582.6s - 2721 ok, 22 skipped, 3 failed, and the 3 are
   the environmental ones above and nothing else.

d. `tools/check_hip_compat.py` - rc 0, tree-wide: every CUDA name and header the HIP build compiles has a
   mapping, no inline PTX, no void* arithmetic, no CUDA-only declaration the HIP build uses. Run after the
   last merge and again after the fixes commit `7fb5506935` - rc 0 both times (the fixes touched no CUDA/HIP
   source).

## 6. What the no-GPU rule leaves the manager

- No card run at all: the sm_75 engine was compiled but never executed; the merged branches' card verifications
  (the ports' parity runs, ik2-wgmma-90a's card checks, nhs-other-engines' runtime behaviour) stay the manager's.
- The GPU ctest registrations (the parity tests, the engine gates, the device selftests) - CI runs none of them on
  this recipe either; they live on the maintainers' cards (CONTRIBUTING.md).
- The HIP side: check_hip_compat.py is static and green, but the gfx1201 build and any on-card HIP tests need a
  ROCm host, which this box is not.
- win-gate-host: the PowerShell steps were verified as far as this box allows (109 unit tests, the quoting rule,
  the stand-in nvidia-smi.exe's compile path); the real run against the Windows 11 VM on mortar is the manager's.
- The production server on this box (`/opt/llm/saguaro`) was left untouched throughout: no stop, no restart, no
  port touched.
- The rename gate's two reported (non-failing) collisions are left for review, as the tool asks: MAYA_GLM_SPLIT
  in serve/test_legacy_env_warn.py (the legacy-name fixture - the old name is that test's point) and
  STRATA_LOGPOS in tools/qfn/kl.py (the qfn tree's real switch name; tools/qfn keeps strata names by design).
- test_repo_tidy will name this report: REPORT-int-136c.md is tracked by the house force-add (its filename sits
  in the repo's local .git/info/exclude, so git add refuses it without -f) and the gate's TASK regex treats
  every REPORT-*.md as an agent task file - exactly int-136b's situation (REPORT-int-136b.md / REVIEW-RESULT.md
  tracked at int-136b's tip, dropped at the next merge per REPORT-int-136-buildfix's note). The next
  integration's merges drop it per the house rule.