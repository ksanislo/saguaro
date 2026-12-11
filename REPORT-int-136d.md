# REPORT-int-136d - the late passed branches merged onto int-136c (the next rc's base)

Base: `saguaro/q1-int-136c` at cf8d51987f, this worktree's branch `saguaro/q1-int-136d`. Plan: PLAN-int-136d.md.
No GPU was run of any kind: the engine was compiled for sm_75 and never executed, no card test, no nvidia-smi,
no CUDA/HIP test binary. All builds and tests are CPU-only (the sm_75 build compiles; ctests run with
`CUDA_VISIBLE_DEVICES=` hidden). The plan said this report is "not committed"; the operator's run instruction
said to commit it, so it is committed here by named-path force-add (REPORT-*.md sits in the shared
info/exclude - the way int-136c's report went in at 41ad7f6cda), which leaves tools.test_repo_tidy red on this
file alone until the next merge drops it.

## 1. What changed

- **02a45c8d44** - the plan's first step: int-136c's tracked FIX-REPORT.md dropped (`git rm`), so
  `tools.test_repo_tidy` passes on the tree again (it was red on that file alone, per int-136c's report).
- **c180e4cde7** - merge `saguaro/q1-session-hash-cost` (tip 158862324e): the turn save's compare-then-decide
  hash saving (a chunk the file already holds at the same key and chunk length is read from the file's own
  bytes and memcmp'd instead of hashed; equal, it keeps the file's hash and stays where it is), the
  `session_log_hash_test` fixture, and its one CHANGELOG line. Files: CHANGELOG.md,
  engines/qfn/CMakeLists.txt, engines/qfn/include/strata/core/session_log.hpp,
  engines/qfn/src/core/session_dir.cpp, engines/qfn/src/core/session_log.cpp,
  engines/qfn/src/core/session_log_hash_test.cpp (new).
- **096e581545** - merge `saguaro/q1-qfn-ram-tier-overcommit` (tip c0713ab4ba): the expert RAM tier never
  exceeds MemAvailable (tier_room + the K/V-aware clamp_resident_budget / expert_tier_want /
  pin_cache_complement and the stock-shape fallback), the Qwen4 setup asks the RAM question with the expert
  set, and a `--yes` re-run keeps the install's own GPU set at any size; its three CHANGELOG lines kept.
  Files: CHANGELOG.md, engines/qfn/include/strata/core/expert_source.hpp,
  engines/qfn/src/core/expert_source.cpp, engines/qfn/src/core/ple_auto_test.cpp,
  engines/qfn/src/program/generate.cpp, engines/qfn/tests/core/file_expert_source_test.cpp, saguaro.py,
  tools/test_setup_qwen4.py.
- **fbb8ec6782** - merge `saguaro/q1-glm-hip-elastic-700` (tip 703f36b18f): the HIP elastic zeroing fill runs
  in the grant's bounded spans (coverage unchanged, the CUDA vmm_back byte-for-byte unchanged so the CUDA
  build is identical), bisectable via SAGUARO_GLM_ELASTIC_ZERO; its one CHANGELOG line kept.
  Files: CHANGELOG.md, src/core/glm_multi.cu.
- **8976aff145** - merge `saguaro/q1-rc1-soak-mac` (tip 4a317bd958): the soak tool (tools/soak_report.py,
  imported from saguaro/q1-rc1-soak-tool) reads the serial single-GPU batch shape too, so a one-GPU Mac's log
  no longer reads "none / n/a" for the batch figures; its test module comes with it.
  Files: tools/soak_report.py (new), tools/test_soak_report.py (new).
- **b46c62ec34** - merge fix: serve/env_switches.py regenerated (tools/gen_env_switch_table.py, 1871
  switches, the diff one line) - the glm merge added SAGUARO_GLM_ELASTIC_ZERO and the generated table was a
  name behind, which failed serve.test_legacy_env_warn's table-vs-scan check (the same merge-caused class
  int-136c fixed in 7fb5506935). The generator's --check and the test module pass after it.

None of the four branches was already merged (checked with `git merge-base --is-ancestor` before each merge).
`saguaro/q1-solo-mode-flag` was NOT merged, per the plan (it follows later). serve/qfn_engine.py is untouched
by every merge (verified: `git diff cf8d51987f HEAD -- serve/qfn_engine.py` is empty) - it stays
hand-maintained and no merge needed the generator pair.

## 2. Conflicts and what was kept

- **CHANGELOG.md, twice** (the session-hash-cost and the glm-hip merges), both resolved keeping both sides:
  - session-hash-cost: the branch's side carried the small-card reserve line plus the new hash line; the
    small-card line already sits further down on our side (int-136c's order), so the resolution kept our
    block plus the branch's one new line - the net CHANGELOG delta vs our HEAD is exactly one added line.
  - glm-hip-elastic-700: our three ram-tier lines (merged the step before) vs the branch's one GLM line; both
    kept, net delta one added line.
- **The rc1 lineage label was NOT taken** (the ram-tier merge): that branch is cut from the rc1 tip
  0f8aac4cf1 "Saguaro 1.3.6-rc1 (prerelease)", which git auto-merged as VERSION 1.3.6-dev -> 1.3.6-rc1 and
  the CHANGELOG heading "### Saguaro 1.3.6 (unreleased)" -> "(release candidate rc1, 2026-12-10)". int-136d
  is the NEXT rc's base and the int-136c line deliberately carries 1.3.6-dev / "unreleased", so both were
  restored to ours before the commit; the branch's three CHANGELOG content lines were kept.
- **No REPORT / REVIEW / FIX-REPORT / PLAN file was carried** (the plan's rule): each merge's
  REPORT-*.md / REVIEW-RESULT.md was dropped from the index before the merge commit
  (REPORT-session-hash-cost.md, REPORT-qfn-ram-tier-overcommit.md + REVIEW-RESULT.md,
  REPORT-glm-hip-elastic-700.md + REVIEW-RESULT.md, REPORT-rc1-soak-mac.md + REVIEW-RESULT.md), and
  int-136c's own FIX-REPORT.md was dropped in the plan's first step. The tree's only root-level plan-era file
  is INT-136-LIST.md, which was already tracked on the int-136c base (not carried by these merges;
  test_repo_tidy accepts it).

## 3. Tests run and their results (all CPU-only, one at a time)

Per branch, after each merge (build dir scratch/build-cpu - engines/qfn configured
-DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON -DSAGUARO_NATIVE_EXPERTS=OFF, since the
session/conversation tests live in the conversation-tests block and no local llama.cpp checkout exists):

- session-hash-cost: `session_log_hash_test` pass (ctest), `session_log_test` pass, `turn_save_test` pass,
  `park_release_test` pass, `session_dir_test` 186 checks pass. Note: session_dir_test's first ctest run
  failed one timing-dependent check ("cap: an append crossing the cap evicts the least recently used
  conversation") under load; the binary run directly passed 186/186 and three consecutive ctest re-runs
  passed. The merge's session_dir.cpp delta is a log-line only (the turn-save line's compared figure), so
  the flake is not merge-caused; recorded as an open question below.
- qfn-ram-tier-overcommit: `ple_auto_test` 61 checks pass (scratch/build-cpu build,
  `CUDA_VISIBLE_DEVICES= nice -n 19`, rc 0, the Paul-box line matching the branch's),
  `tools.test_setup_qwen4` 110 OK (via `-m unittest tools.test_setup_qwen4`, the branch's own invocation and
  the discovery form the release check/CI use; run as a script the file collects 107 - a pre-existing quirk
  on the int-136c base, not the merge's: three test classes sit below the file's mid-file
  `if __name__ == "__main__": unittest.main()` line, so a direct script run exits before defining them),
  `tools.test_setup_qfn` 219 OK, 1 pre-existing skip (ref/ not in the checkout).
- glm-hip-elastic-700: `glm_memory_test` rebuilt standalone (g++ -std=c++20 -Wall -Wextra -Iinclude, rc 0,
  no warnings) and passed ("GLM memory policy checks passed (CPU only)") - it pins the fill arithmetic
  (check_vmm_grant_plan) and the switch (check_elastic_words).
- rc1-soak-mac: `tools.test_soak_report` 27 OK (the 22 + SerialBatchTest's 5, TMPDIR under scratch/).

Final gates (the plan's end):

- **CUDA sm_75 engine build - GREEN**, in the NEW dir `scratch/build-int136d-sm75`:
  `tools/build.py scratch/build-int136d-sm75 --arch 75 --nvcc /usr/local/cuda-13.1/bin/nvcc`. The pinned
  llama.cpp (3cf03257f219afbe7334045ff7c6a06ac68c627d) was fetched by the setup's own getter into
  third_party/llama.cpp; the engine compiled for sm_75 in 8:25 (8 files); result
  `scratch/build-int136d-sm75/qfn/saguaro-qfn`, 111,207,032 bytes. build-engine.log (gitignored): no error,
  9 warnings - the same count and kinds int-136c's build reported (3x -Wmisleading-indentation,
  2x -Wmissing-field-initializers on the session In{} initializer, 4x unused-variable). The binary was
  compiled and never run, per the no-GPU rule.
- **CPU ctest - GREEN, 83/83**, the CI `cpu-ctest` recipe (tests.yml): configured
  `scratch/build-int136d-cputests` with `-G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON
  -DMAYA_GGML_DIR=<worktree>/third_party/llama.cpp` (venv cmake 4.5.1), built `all` plus the job's ten
  EXCLUDE_FROM_ALL programs by name and `glm_live_pf_test` with it (the pre-existing CI gap's workaround,
  the workflow untouched), then `CUDA_VISIBLE_DEVICES= ctest --test-dir scratch/build-int136d-cputests
  --output-on-failure`: 100% tests passed out of 83, 67.09 s - the same 83 registrations int-136c's run had.
- **Tools suite - GREEN but for the box's 3 known environmental failures**: `tools/run_tests.py` on the venv
  python: 2777 tests in 596.5s - 2752 ok, 22 skipped, 3 failed. The 3 are the same signal/pty timing
  failures int-136b and int-136c recorded on this headless box, on targets no merge touched
  (test_p40_sweep_disk's Ctrl+C trap, test_setup_tui's two screen tests). (One "FAIL: the on arm's mean KL"
  line in the log is a card-simulation test's own printed verdict on its synthetic fixture, not a unittest
  failure.) The count grew from int-136c's 2746 by the merges' new tests (soak's 27, ram-tier's
  test_setup_qwen4 additions).
- **Serve suite - one real failure found and fixed, two environmental flakes**:
  `python -m unittest discover -s serve -p "test_*.py" -t .` (docs/RELEASE-CHECKS.md's command), 1838 tests:
  - first run: 1 failure - serve.test_legacy_env_warn's table-vs-scan check, the merge-caused
    env_switches lag above; fixed in b46c62ec34 (regenerated table, generator --check rc 0, module 13 OK).
  - two further full runs (post-fix): only the same 2 errors every time, both `subprocess.TimeoutExpired` on a 15 s
    `p.wait(15)` in the SIGINT-shutdown step of serve.test_load_crash.RealCrash and
    serve.test_starting.RealStart (the tests launch a real server subprocess). Evidence they are
    environmental, not the fix's: both test files are untouched by every merge
    (`git diff cf8d51987f HEAD` empty for both); the only post-fix delta is one string in the generated
    switch table, which the shutdown path does not read; both tests wait_health-verified and served pages
    fine before timing out in the shutdown; both pass in isolation 3/3 consecutive runs (42 tests OK) even
    while another tenant's test run (serve.test_priority) was active on this shared machine; and the
    machine carries another tenant's activity during these runs, the same load class as the tools suite's
    3 known failures.
- **tools/check_hip_compat.py - rc 0** (after the last merge and after the env_switches fix; the
  "<string>:1 SyntaxWarning" it prints is pre-existing - the tool is untouched by these merges - and does
  not affect the rc).
- **tools.test_repo_tidy - OK** after the FIX-REPORT drop and after the last merge; it is red on
  REPORT-int-136d.md alone from this report's commit onward, the same situation int-136c left for this merge
  to drop (and this merge drops; the report's own force-add re-creates it until the next one).

## 4. Nits from the branches' REVIEW-RESULTs

The plan: apply open nits only when one-line and safe; list the rest. **None was applicable** - every finding
is either inside a REPORT/REVIEW-RESULT file the house rule does not carry, a design question for the
manager, or a rename the reviewer reserved for the manager:

- qfn-ram-tier-overcommit: LOW-1 (pin_cache_complement's new kv_bytes path and the generate.cpp fallback
  have no CPU test runnable in this worktree - a coverage note, disclosed by the review; the file_expert_source_test
  pins were verified verbatim through a scratch TU there) - not a code nit. LOW-2 (the fallback's budget is
  not subject to the P124x cap; on a box where it fires the budget sits below the cap anyway, but on a host
  with most RAM free it could exceed it - "worth a manager's nod") - a design decision, not a one-liner.
  INFO-1 (three open questions) - design points for the manager.
- glm-hip-elastic-700: LOW-1 (the branch REPORT's stale CMakeLists.txt cite for glm_memory_test) - lives in
  the REPORT file, which is not carried. INFO-1/2/3 (the fill loop has no direct CPU test; a large grow now
  does ~47 memset+sync instead of 1+1 - the intended bounded-fill trade; the gran==0 edge is unreachable) -
  disclosures, nothing to change.
- rc1-soak-mac: INFO-1 (the report's "group-steps" label at tools/soak_report.py:366 now also covers the
  serial path's windows - "a one-word rename is the manager's call") - NOT applied: the label is pinned by
  tools/test_soak_report.py:170's assertion, so the rename is a two-file change the reviewer reserved for
  the manager, not a safe one-liner. INFO-2/INFO-3 (the report's paraphrased rc1 quote and its "mangonel's"
  wording) - live in the REPORT file, which is not carried.
- session-hash-cost: the branch carries no REVIEW-RESULT (its tip is the REPORT commit).

## 5. The manager's card list (the GPU work left owed)

No GPU work of any kind was done here, per the plan. Left to the manager:

- **session-hash-cost** (from the branch's REPORT, dropped per the house rule - working copy in its history
  at 158862324e): the on-card run that decomposes the 561 MiB hashed / 282 MiB written turn save and
  confirms the compared figure; the cold-cache check (the comparison trades hash CPU for reading the file's
  own chunks - slower than hashing on a cold cache); the standard conversation tests. The change itself is
  host C++ only. The sm_75 engine build the branch listed is done here (section 3).
- **qfn-ram-tier-overcommit** (from its REVIEW-RESULT, c0713ab4ba): the `file_expert_source_test` ctest
  (needs the CUDA toolkit; its clamp/tier_room pins were verified verbatim through a scratch TU in the
  review); the gate re-run on a Paul-like box: `./saguaro.sh --setup --yes --no-start --ram-budget-gib 12`
  on a 31 GB RAM + P40 box with Qwen4-35B-A3B UD-Q4_K_XL, then start and confirm the engine loads the
  shrunk tier not 19.92, keeps `"gpu": [1]`, and does not OOM. Plus the LOW-2 P124x-cap nod (section 4).
- **glm-hip-elastic-700** (from its REVIEW-RESULT, 703f36b18f): the gfx1201 HIP build (no ROCm/hipcc on
  this box) and the on-card arms - arm 0 (defaults, SAGUARO_GLM_VMM_DEBUG=1 under AMD_SERIALIZE_KERNEL=3
  HIP_LAUNCH_BLOCKING=1), arm 1 (SAGUARO_GLM_ELASTIC_ZERO=0 bisect) - and the standing answer/decode +
  10-clean-starts proof if a start loads. The CUDA gate build is done here (the sm_75 build, section 3);
  the CUDA vmm_back path is byte-identical, so the CUDA side owes nothing beyond a normal gate run.
- **rc1-soak-mac** (from its REVIEW-RESULT, 4a317bd958): the live soak run over mac's production log with
  the report's section-2 command (`python3 tools/soak_report.py "<the IQ3_XXS config .log>" --since
  "2026-12-10 11:34" --baseline-hours 24`, plus --baseline-split if a knob moved inside the baseline) and
  the reading of its section 5 - the production log is outside this worktree, so the run is the manager's.
  No engine build, card test or nvidia-smi is owed for the tool itself (read-only log analysis).
- The sm_75 engine binary (`scratch/build-int136d-sm75/qfn/saguaro-qfn`) was compiled and never run - a
  first start on a card is the manager's.

## 6. Open questions

- session_dir_test's timing-dependent cap/LRU eviction check flaked once under load on this box (section 3)
  - pre-existing in kind (the merge does not touch that path), but worth a look if it recurs.
- The serve suite's two RealCrash/RealStart 15 s shutdown timeouts under full-suite load on this shared box
  (section 3) - pass in isolation; if they reproduce on an idle box, the shutdown path's thread joins are
  the place to look.
- session-hash-cost's REPORT left four design questions (the engine-side keep-mask extension over the
  deterministic re-read region, the production split, SAGUARO_CKPT_LIVE_REUSE's hash side, the spread-slide
  identity keying) - all for the manager, none blocking.
- qfn-ram-tier-overcommit's INFO-1 design points (the empty-rank fallback on profile-less configs, the
  named-budget clamp unchanged) and LOW-2's cap nod - for the manager.
- rc1-soak-mac's REPORT (at its branch tip ebeaceac9e, not carried) carries seven open questions, including
  the group-steps label rename (section 4).
- This report's own force-added tracked state: tools.test_repo_tidy is red on REPORT-int-136d.md alone
  until the next merge drops it - the situation int-136c left this merge to drop.