# REVIEW-RESULT - p40-identity-136

Verdict: **MERGE** (docs-only diff; one commit `470cfd72db` adding REPORT-p40-identity-136.md, 302 lines, no code/engine/test/build changes; every checkable factual claim in the report verified against git below; one trivial path-naming nit, no blocker).

## Scope

`git diff 015264caea..HEAD` = 1 commit, 1 file: `REPORT-p40-identity-136.md` (+302). The plan
(`PLAN-p40-identity-136.md`) is a no-GPU source-analysis task and names no test modules, so none
were run (the report says the same, REPORT-p40-identity-136.md:33, :271-273). Working tree clean.
No GPU command was run by this review; the report's GPU work is already listed for the manager at
REPORT-p40-identity-136.md:293-302.

## Checklist results (per REVIEW-BRIEF.md)

- **Correctness bugs**: N/A - no code in the diff. The report's claims were spot-verified instead
  (below); all held.
- **Feature OFF unchanged / byte-identical paths**: N/A for code; the report's central equivalence
  claim was verified: `git diff --name-only 07edddee24..0f8aac4cf1 -- engines/qfn` returns exactly
  the 3 files the report names (native_mmvq.cu, native_mmvq.hpp, the mmvq_il_parity test), and
  `1204c62d5f`'s subject confirms the default-OFF flip ("default SAGUARO_SM61_Q8IL off on sm_61 for
  1.3.6 (p40-nonfinite-136)").
- **Locks / threads / stdout interleaving**: N/A - no code.
- **Generated file `serve/qfn_engine.py`**: untouched in this diff. The report's historical claim
  about the in-range `re.ASCII` fix was verified in the v1.3.5..rc1 diff (a `re.ASCII` digit-parse
  change is present in serve/qfn_engine.py's range diff).
- **Tests really exercising the change**: N/A - no code change to exercise; plan names no tests.
- **No paths outside the repo, no secrets**: checked - the report contains only repo-relative
  paths, commit hashes, and one citation URL (the Basalt attribution already in NOTICE.md); no
  absolute filesystem paths, no credentials.
- **Report vs plan**: the report answers every element the plan names (all enumerated areas
  §2.1-§2.9, the PLE direct-vs-RAM question §3, the RAM-tier question §4, a 1-3 ranking with
  off-switches/bisect commits §5). Ancestry claims verified: `e3c77549ae`, `24a0fb457c`,
  `e1fbec2133`, `4657095438` are all ancestors of `07edddee24`; `4e48ba2871` (tag v1.3.5) is an
  ancestor of `0f8aac4cf1`; range counts match exactly (729 commits / 406 files / 99 under
  engines/qfn).

## Verification of the report's load-bearing claims (all confirmed at `0f8aac4cf1` unless noted)

- Range counts and the 3-file `07edddee24..rc1` engines/qfn diff: confirmed (git commands above).
- nv_defaults zero in-range diff and the sm_61 table's single `SAGUARO_PATTN_SM60=1` entry:
  confirmed (`git diff --stat` empty; engines/qfn/src/core/nv_defaults.cpp:67; the test at
  engines/qfn/src/core/nv_defaults_test.cpp:43 pins size==1).
- `SAGUARO_ROUTE_TAIL_SKIP` default-ON gate and its "answers differ slightly from 0.1.41, KL
  ~0.003-0.006" text: confirmed at engines/qfn/src/program/generate.cpp:13761-13807 (the cited
  lines; the gate conditions - env unset, not all resident, <90% cached via
  `SAGUARO_TAIL_SKIP_MAX_CACHED`, batch==0, no peer, not NVFP4, CUDA/HIP-arch OK - all present);
  reader side at engines/qfn/src/core/expert_source.cpp:5495-5508 (cited :5496-5508, matches).
- PLE per-token path: `ple_issue_token`/`ple_finish_token`/`ple_stage_token` at
  engines/qfn/src/core/layer.cpp:4238/4246/4257 (cited lines match); `PleTable::open`'s Direct vs
  Mmap branch and the Direct-gated `prefetch_rows` at engines/qfn/src/ngram.cpp:345-361 and :432
  (cited lines match).
- verify burst helpers: `mmvq_columns` at engines/qfn/src/core/verify.cpp:~1312 (cited :1312,
  matches); `kResidentPlanEntries` 128 -> 512 in range (introduced 128 by `dfd91b8708`, raised to
  512 by `cfdd9e5a19`, arithmetic unchanged per that commit) - the report's "128 -> 512" is
  accurate; `kMaxSplitMulti` 96 -> 512 net (via 128) confirmed, on-demand growth confirmed.
- qsa_select sm60 scorer gating: engines/qfn/src/kernels/cuda/qsa_select.cu:977 (scorer block),
  :2315 and :2472 (dispatch sites) - cited lines match.
- No in-range diff to sampler, coupled_draft.hpp, dflash2.cu, dmtp.cu, and no `clamp_resident_budget`
  /`expert_tier_want` function-body diff (only comment/caller touches, consistent with §2.5/§2.6/§2.8).
- serve claims: `re.ASCII` parse fix and `pause(keep=True)` behind `SAGUARO_CANCEL_STOP != "1"`
  both present in the v1.3.5..rc1 serve diff; `loop_key` (default 0) present in
  engines/qfn/include/strata/core/conversation_cache.hpp:145 etc.
- CHANGELOG quote about Q8IL shipping off on sm_61 for 1.3.6 (p40-nonfinite-136 blocker): confirmed
  at CHANGELOG.md:54-64.
- basinkv "new but unwired": confirmed - referenced only by its own directory, CMake test targets
  (engines/qfn/CMakeLists.txt:432-436, :697-700) and docs; no engine source reference.

## Findings by severity

### Blocker / Major / Minor

None.

### Nit

1. REPORT-p40-identity-136.md:26 - the third file of the `07edddee24..0f8aac4cf1` engines/qfn diff
   is named `tests/mmvq_il_parity.cpp`; its actual path is
   `engines/qfn/src/kernels/mmvq_il_parity.cpp` (not under `tests/`). Cosmetic only - the file,
   its role (the Q8_0 parity test) and the count (3 files) are all correct. No action required.

## Note on method

The diff contains no code, so the brief's code-level checks (locks, threads, stdout interleaving,
generated-file provenance, feature-OFF byte-identity, test coverage) have nothing to bite on; they
are recorded as N/A above and the report's own factual assertions - which is the artifact under
review - were verified independently with git (ranges, ancestry, per-file diffs, line citations,
CHANGELOG text) rather than taken on trust. No test module named by the plan exists to run; the
GPU runs the analysis needs are correctly left to the manager and listed in the report §9.