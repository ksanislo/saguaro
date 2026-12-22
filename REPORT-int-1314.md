# REPORT-int-1314.md - the 1.3.14 hotfix integration record

Base v1.3.13 (115ebcfaa). Branch saguaro/q1-int-1314 in worktree saguaro-q1-int-1314. CPU only; every
build/test under `nice -n 19`, foreground, touched targets only; cards hidden (CUDA_VISIBLE_DEVICES=
HIP_VISIBLE_DEVICES=); TMPDIR under scratch/. No push, no tag. The plan's checks, all run first-hand:
CUDA sm_75 build, HIP syntax, CPU ctest, check_non_linux, gen_* --check, serve suite per module, tools
suite - plus env_ban's substance (the tool does not exist on this lineage; section 4).

## 1. What was merged, in the plan's order

| # | branch | tip | merge commit | what it carries |
|---|--------|-----|--------------|-----------------|
| 1 | saguaro/q1-mac-mtp-width-13 | 8ac8f6b11 | 30c3449cb | Metal drafter race (e04c5dd9c), verify-window position/raw-key fix (e2bff7a46 + 4cfc1bbbf + d9145e1c3), pre-fix Metal saves retired not deleted (8ac8f6b11) |
| 2 | saguaro/q1-kv-stream-28672 | 03b4ffb50 | ce0cafe36 | GitHub #31 crash fix (1.3 port, reviewed) |
| 3 | saguaro/q1-win-far-small | a3c05ba82 | 68d78222a | the Windows build fix (1.3 version, reviewed): the ik2::k::pascal -> pascal60 rename, NOMINMAX guards, tools/check_win_macros.py + its test |
| 4 | saguaro/q1-gdn-groups-keep-rows | 4a29bb393 | bcfb1c08c | GitHub #32: SAGUARO_BATCH_SELF_COMMIT + SAGUARO_BATCH_GDN_GROUPS together no longer corrupt output (fix 2027682f0) |

Item 4 was merged ONLY on the manager's authority: the 12-22 addendum in PLAN.md ("item 4 PASSED review -
merge ... and add its CHANGELOG 1.3.14 bullet"), which arrived mid-run and is quoted in the plan file's
last two lines. Each merge is --no-ff off the previous step; each merge commit's tree is its branch tip's
tree byte-for-byte except the task papers (below). The two files branches 1 and 3 both touched
(engines/qfn/src/program/generate.cpp, engines/qfn/src/core/conversation_file_test.cpp) auto-merged with
both sides' intent verified in the merge commit.

Task papers out of the tree (the plan's clause, and the addendum's "papers out"):
590c9e27c drops REPORT-mac-mtp-width-13.md; d9add567a drops REPORT-gdn-groups-keep-rows.md and
REVIEW-RESULT.md (the gdn branch's MERGE-WITH-NITS review). All three read for this report and saved at
scratch/int1314/. `git ls-files` names no agent task file at final HEAD (test_repo_tidy's regex,
tools/test_repo_tidy.py:12, matches nothing tracked; re-verified at the end of the run).

The run's own commits, in order:

- 30c3449cb merge mac-mtp-width-13; 590c9e27c its paper out
- ce0cafe36 merge kv-stream-28672
- 68d78222a merge win-far-small
- bcfb1c08c merge gdn-groups-keep-rows; d9add567a its papers out
- e3b59990b the env fixup (section 4)
- e6034796e VERSION 1.3.14-rc1 + CHANGELOG (section 2)
- (this report's commit)

## 2. Files changed

Merged diff (115ebcfaa..HEAD before this report): 81 files, +1393 -308. The run's own edits, four files:

- VERSION: 1.3.13 -> 1.3.14-rc1 (trailing newline preserved).
- CHANGELOG.md: six bullets under "### Saguaro 1.3.14 (unreleased)" - the three Mac ones first (wrong
  positions on reply tokens with --vision and parallel chats since 1.3.4; the drafting race; old Mac saves
  retired not continued), then #31, then #32 (the addendum's bullet: the two batch switches together gave
  wrong text), then the win branch's own Windows build bullet last, untouched as reviewed (its line names
  the one changed log text, ik2::k::pascal60::<kernel>: launch failed, and the NOMINMAX rule). The section
  header keeps the win branch's "(unreleased)" - the 1.3.13-rc1 precedent dated its section at rc1, but the
  plan names no date and the reviewed bullet's section is the branch's own; the date is the final release's.
- serve/env_switches.py: regenerated (+1 line, SAGUARO_KV_HOST_PREFIX) - the tool's own flow, section 4.
- tools/test_repeatable_switches.py: SAGUARO_KV_HOST_PREFIX classified NEUTRAL - section 4.

## 3. The plan's checks, with results

Logs: scratch/int1314/. Build trees: scratch/build-cpu (engine CPU), scratch/build-qfn-cuda (CUDA),
scratch/build-cputop (root CPU) - all gitignored.

1. **CUDA sm_75 build** (plan item 1's shared-session-files condition, and the tree's GPU build gate):
   cmake -S engines/qfn -B scratch/build-qfn-cuda -DCMAKE_BUILD_TYPE=Release
   -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
   -DSAGUARO_ENABLE_CUDA=ON -DSAGUARO_BUILD_TESTS=ON. Step-1 full build after merge 1: rc 0, 729/729
   targets, 0 errors, 26 warnings (scratch/int1314/cuda-build-step1.log). Final incremental build at HEAD:
   rc 0, 193 steps, 0 errors, 12 warnings (scratch/int1314/cuda-build-final.log) - every warning in the
   final set is in step-1's set, only line numbers shifted (verify.cpp's f 4188->4189, the gdn fix's own
   line). saguaro-qfn links at 117,016,616 B (step 1) and 117,016,648 B (final). batch_rows_parity and
   mtp_prefill_pass_test build (their GPU runs are the manager's, section 5).
2. **CUDA/HIP identity unchanged** (plan item 1: "a test pins it"): conversation_file_test's fingerprint
   pin (base == 0xef0d1863379a8d36ull, "a CUDA or HIP runtime's saved files still match") passes - 279
   checks OK; with session_dir_test (235 checks OK) and session_log_test (86 checks OK), re-run at HEAD
   after all merges (scratch/int1314/cpu-build-engine-final.log's build; the three binaries' runs in the
   engine ctest log, all green).
3. **HIP syntax check** (mandatory, re-run on the final tree - branch 3 changed src/, the tool's sweep):
   `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
   /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` - rc 0, "91 of 91 HIP compiles clean for
   gfx1201", 0 FAIL (scratch/int1314/hip-syntax-final.log; step-1's run identical,
   hip-syntax-step1.log). The 1.3 tool sweeps src/ only; the engines/qfn HIP shape is not in its sweep
   (disclosure, section 6).
4. **CPU ctest** (root, the plan's named run; the gdn precedent's reading): cmake -S . -B
   scratch/build-cputop -DMAYA_BUILD_TESTS=ON -DMAYA_GGML_DIR=<pin>, the 11 EXCLUDE_FROM_ALL targets built
   by name (ds4_engram_reader_test ds4_multi_attn_plan_test ds4_prompt_mem_test ds4_cpu_prepare_rows_test
   ds4_cpu_prepare_stub_test hipblaslt_table_list_test env_report_test env_switch_test idle_gate_test
   glm_live_pf_test granule_arena_test - 23 steps rc 0), then ctest: **100%, 86/86 passed, rc 0, 211.21 s**
   (scratch/int1314/cpu-ctest-top-2.log) - the gdn 1.3 record's exact result.
5. **The engine's CPU build + ctest** (the int-1312e precedent's addition): cmake -S engines/qfn -B
   scratch/build-cpu -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON -DSAGUARO_GGML_DIR=<pin>
   - build rc 0, 415 steps, 0 errors, 0 warnings (scratch/int1314/cpu-build-engine-final.log). ctest -j1:
   **165 tests, 162 passed, 3 failed** (scratch/int1314/ctest-cpu-engine-final.log) - all 3 triaged in
   section 4.1; none is a merge regression.
6. **check_non_linux**: `python3 tools/check_non_linux.py --ggml-dir
   /data/llm/toolchains/llama.cpp-3cf03257` - rc 0: 32 of 32 sources (the Linux and non-Linux worlds
   compile and define the same strata:: symbols), one documented SKIP (kernels/cpu/pool.cpp in the
   Mac-approximation world - the tool's own named skip), phase 2: 641 entry points declared, 564 called,
   all defined in every backend (scratch/int1314/check-non-linux.log). The gdn 1.3 record's exact shape.
7. **gen_* --check**: the 1.3 lineage has exactly one generator, tools/gen_env_switch_table.py.
   `--check` at final HEAD: rc 0 (scratch/int1314/gen-check-final.log). It failed (rc 1) before the
   e3b59990b regeneration and is rc 0 after - the tool's own flow (section 4).
8. **check_win_macros** (the win branch's new guard, run as the tree's own check): rc 0, "clean: no
   Windows SDK macro word used as an identifier in the 1221 file(s) of the Windows-compiled source set"
   (scratch/int1314/check-win-macros.log).
9. **serve suite per module** (the plan's "serve suite per module", one module at a time, the sanctioned
   venv python, the NVML stub shadowing the real library - scratch/nvml-stub/libnvidia-ml.so.1, an empty
   ELF shared object, 0 NVML symbols among its 4 dynamic ones; serve/telemetry.py's _open_nvml() verified
   first-hand to load it with all 22 declared symbols missing, the no-driver path): **115 of 115 modules
   rc 0** (scratch/int1314/serve-summary-clean.log; per-module logs in scratch/int1314/serve-mod/).
   Disclosure: my resume loop and the interrupted first loop overlapped briefly, and two modules failed in
   the collided runs - test_priority's ordering assertion inverted under the doubled load, and
   test_starting's note file crossed between the two processes sharing TMPDIR (the failure output shows
   two different tmp dirs' configs in one assertion). Both pass on solo re-run (rc 0,
   scratch/int1314/serve-mod/test_priority-rerun.log, test_starting-rerun.log); the summary above is the
   deduplicated per-module result with the two re-runs standing in.
10. **tools suite**: `tools/run_tests.py` on the sanctioned venv python: **3081 tests in 990.6 s - 3033 ok,
    44 skipped, 4 failed** (scratch/int1314/tools-suite.log). The 4, all triaged in section 4.2: none is
    a merge regression; 3 are proven pre-existing at base, 1 is a load flake that passes solo.
    test_repo_tidy passed in the suite and on solo re-run (the papers' drop's effect; the int-1312c/
    int-1312e precedent's line holds). The one "FAIL:"-shaped line in the log ("the on arm's mean KL
    0.009000 ...") is a check tool's stdout, not a test failure (the int-1312c record's line-126 shape,
    named as such in the int-1312e record); the suite's failure count is the summary's 4.

## 4. Failures triaged, and env_ban's substance

### 4.1 The engine ctest's 3 (section 3 item 5)

- **pool_tasks_test** (Timeout, 180.28 s) and **pool_cores_test** ("the workers sit on the topology's
  cores, in its order", Failed 0.25 s): the house-recorded environmental pair on this box class - the
  deterministic 2-NUMA-host timeout and the NUMA topology assertion (the int-1312e record's 2, the int-p6b
  record's). Signatures match the records exactly. Not merge code: the merges touched neither the pool nor
  its tests.
- **arch_kernel_map_test** (Failed): the sm_61 scenario's pin
  `nv_default_env(6, 1).size() == 6` (engines/qfn/src/kernels/arch_kernel_map_test.cpp:122) against a
  table that now has **7** entries - the 7th is SAGUARO_SIDE_MIXER=2, added to the sm_61 defaults by
  3ad2cfefe ("sm_61: SAGUARO_SIDE_MIXER=2 on by default (PR #22 measured on a P40...)"), a 1.3.13 change
  whose CHANGELOG line is in this tree. **The pin was never updated when the 7th entry landed: the test
  fails identically at base 115ebcfaa.** Proof: the test's whole compilation set (the test,
  core/nv_defaults.cpp, nv_defaults.hpp, emulate.hpp, mmvq_il_table.hpp, compiled_geo.hpp) is 0-line in
  the merged diff (`git diff 115ebcfaa..HEAD --` over all six: empty), the base test file carries the same
  `== 6` pin (git show 115ebcfaa:...:122), and the base nv_defaults.cpp already carries the 7-entry table
  (git show 115ebcfaa:... | grep SIDE_MIXER). It reproduces deterministically with a clean environment
  (`env -i`, scratch/int1314/akmt-direct-clean.log) and with the inherited one, so it is not env
  contamination. It survived to 1.3.13 because the 1.3 CI does not run the engine's CPU suite (the
  tests.yml comment: "engines/qfn's own CPU suite is a follow-up"). The one-line fix (== 7, and the
  comment naming SIDE_MIXER) belongs to the 1.3.13 owner's (PR #22's) follow-up, not to this integration
  run - left as found, disclosed. Open question for the manager: whether to schedule that pin fix before
  the 1.3.14 final.

### 4.2 The tools suite's 4 (section 3 item 10)

- **test_rename_upstream.RealTree x2** (test_check_passes_over_the_worktree,
  test_internal_tool_check_passes_over_the_worktree): **proven pre-existing at base.** The gate's findings
  at HEAD (both tools, rc 1: "3 file(s) would change ... serve/test_batch_slot_penalties.py,
  tools/test_check_non_linux.py, tools/test_hang_2111_grow_beats.py"; scratch/int1314/rename-head.log,
  rename-internal-head.log) are byte-identical to what rename_upstream.py --check prints over a base tree
  (scratch/int1314/rename-base.log, rc 1, same 3 files - a `git archive 115ebcfaa` copy at
  scratch/int1314/basetree, walked with os.walk, no .git needed). The gate's whole machinery - the two
  tools, tools/saguaro/rename_rules.py (the shared skip/exception lists) and all 3 flagged files - is
  0-line in the merged diff. The internal tool enumerates via `git ls-files`, so its base-vs-HEAD inputs
  differ by exactly the merge's 4 tracked files (two new under tools/, two +1-line) - none appears in the
  findings, none can add one without being named - so its base behavior is the same rc 1. The int-1312e
  record names this pair as "the plan's known base failures ... the inherited int-1312a N1 rename-gate
  class (the strata::kernels exception-list entry), 0-line under tools/ on this line"; both failed there
  on the 1.3.12 base too. (The basetree run of the internal tool alone is vacuous - no .git under it, so
  `git ls-files` lists nothing - disclosed here so the record is not over-read; the rc 0 it printed is an
  artifact, not a base result.)
- **test_setup_ling.Steps.test_model_step_checks_the_sha256** ("SystemExit not raised"): **proven
  pre-existing at base** - the same test on the basetree copy fails with the identical assertion
  (scratch/int1314/rerun-setup-ling-base.log, rc 1). The house record: the sha256 cache class, the
  int-1312a N3 size+mtime_ns memory on this box's ZFS (the int-1312e record's 4th flake, same signature).
  tools/test_setup_ling.py and its tool are 0-line in the merged diff.
- **card_tests.test_win4.TestClaimRace.test_two_windows_together_one_takes_the_other_waits** ("exactly
  one window must have waited: 0 != 1"): **a load flake, not a code failure.** tools/card_tests/ is 0-line
  in the merged diff (the test and the win4.sh harness it drives are untouched). The harness is a
  sleep-busy-wait timing test (the check-and-write of the CLAIM line under win4.sh); under the suite's
  parallel load both windows pass the claim check before the CLAIM file lands, and the expected order
  inverts. Solo re-run: rc 0, OK (scratch/int1314/rerun-tools_card_tests_test_win4_*.log). The same
  family as the int-1312e record's "four house-recorded flake classes, all load-dependent" - this one not
  previously listed there, so its solo re-run is the evidence.

### 4.3 env_ban - the tool is absent on this lineage; its substance ran

The plan names env_ban. **tools/check_env_ban.py does not exist on the 1.3 lineage** - it is a 1.4-lineage
tool needing config/env_reads_allow.txt and settings.toml, neither of which is in this tree (verified:
no such paths, no ref/ directory). Rather than BLOCK on a tool the lineage never had, its substance ran,
and the substitution is disclosed here and in the e3b59990b commit:

- **The whole merged diff's env surface, scanned at final HEAD** (scratch/int1314/full-merged.diff):
  exactly **one** new getenv - SAGUARO_KV_HOST_PREFIX (engines/qfn/src/core/layer.cpp, the reviewed #31
  repro knob: prefix mode on any card, every re-registration counted as a moved alias - the Linux repro of
  the P40's path). Exactly one setenv-shaped line, which is a comment-only change in
  tests/ik2_pascal_bench.cu (the ik2 rename's trailing comment, k::pascal:: -> k::pascal60::; the call
  itself byte-identical; a GPU bench file, not a read in any scan's shape). Nothing else.
- **The tree's own flows carried the one new read** (e3b59990b): serve/env_switches.py regenerated (the
  tool's own flow - gen_env_switch_table.py --check rc 1 before the write, rc 0 after;
  serve/test_legacy_env_warn.py fails while the file is stale, green after), and the switch classified
  NEUTRAL in tools/test_repeatable_switches.py (--repeatable level 1 does not touch it - no host-prefix
  reference in generate.cpp's repeatable gates - and with the #31 fix in, prefix mode keeps the output
  identical, the fix's own invariant; the branch landed the read without either file, its 6-file diff
  carrying neither). Verified: the 5-module test green (scratch/int1314/test-repeatable-switches.log),
  gen_env_switch_table --check rc 0 at final HEAD.
- **The in-suite env checks**: test_engine_env_names (engine ctest, green) and serve/test_legacy_env_warn
  (serve suite, green).

Open question for the manager: whether the 1.3 lineage should adopt the 1.4 env_ban tool and its allowlist
before the 1.3.14 final, or whether this run's scan stands as the record.

## 5. Left to the manager (this run is CPU-only)

- **Metal (mac-mtp-width-13)**: the drafter race fix and the verify-window position/raw-key fix need a Mac
  with Metal and a model (the branch's own report, saved at scratch/int1314/, lists what needs a model);
  the pre-fix-save retirement wants a pre-fix save on hand.
- **CUDA**: batch_rows_parity on a card (the #32 fix's parity harness - "the recurrence has no CPU twin,
  so the parity run stays the manager's GPU test"); the #32 P40 check (the reporter's 1-chat x1500 /
  8-chats x500 loads, both switches, greedy; the both-switches run's token hashes must equal the
  SELF_COMMIT-alone per-slot reference's - note the gdn review's N1: the P40 needs a CUDA 12.x card-host
  build, 13.1 dropped Pascal); the #31 P40 crash repro (the reporter's loads; SAGUARO_KV_HOST_PREFIX=1 is
  the Linux prefix-mode knob added by this merge).
- **HIP**: batch_rows_parity and the ik2 kernels (ik2_pascal_bench et al.) on the AMD side - the win
  branch's target is the AMD Windows build; the 1.3 HIP tool's src/-only sweep does not cover
  engines/qfn (section 6).
- **Windows**: the actual MSVC build (the win branch's purpose). check_win_macros is green on the merged
  tree (section 3 item 8), but the C4005/-Wmacro-redefined class it guards is proven by the build itself.

## 6. Disclosures and open questions

1. **This report is tracked with `git add -f`** - the shared info/exclude names REPORT-*.md (and
   REPORT-int-1314.md), and test_repo_tidy's regex would flag it if tracked. House precedent (the gdn
   review's REVIEW-RESULT.md, the int-1312 line): the rc-final run's untracking of the report is the
   manager's call. PLAN.md (the manager's addendum) and PLAN-int-1314.md are left untracked, as found.
2. **The serve suite's two collided-run failures** (section 3 item 9): an artifact of this run's resume
   loop overlapping the interrupted first loop, not of the tree; both modules green on solo re-run.
3. **arch_kernel_map_test's stale sm_61 pin** (section 4.1): pre-existing at base, one-line fix owed by
   the 1.3.13 owner; left as found.
4. **The 1.3 HIP syntax tool sweeps src/ only** (91 files); the engines/qfn HIP shape is not in its sweep
   (the gdn review's N2 named the same gap; the 1.4 tool's sweep covers engines/qfn - 264/264 there). The
   merged tree's engines/qfn GPU-side code rests on: the CUDA sm_75 build (green, section 3 item 1), each
   branch's own review records (the gdn review ran the 1.4 tool's full sweep on both lineages), and the
   disjoint-footprint merge argument.
5. **The 11 EXCLUDE_FROM_ALL root targets** are absent from a default ninja pass (build-tree shape; the
   gdn review's N3) - built by name before the root ctest (section 3 item 4).
6. **env_ban** (section 4.3): the tool is 1.4-only; the substance ran; the open question stands.
7. No ref/ directory exists; nothing was read from or written outside the worktree except the sanctioned
   /opt/llm/saguaro/.venv/bin/python (executed, never listed) and the plan-named toolchain paths
   (/data/llm/toolchains/rocm-7.1-syntax, /data/llm/toolchains/llama.cpp-3cf03257).

## 7. Rules compliance

Worktree only; relative paths throughout (the two sanctioned exceptions above). Every build/test under
`nice -n 19`, foreground, touched targets only. Cards hidden for every run; the serve suite's NVML contact
is the empty stub (no driver, no GPU load; the suite's only nvidia-smi-class contact in the house record -
test_alloc_recovery's import-time read-only probe - skips here as recorded). Named-path commits only,
never git add -A; no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked; no attribution
lines; no push, no tag; scratch/ for every log, the stub, the build trees and the basetree copy; no test
weakened, no code edited outside the four files of section 2.