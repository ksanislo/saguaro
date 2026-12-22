# REVIEW-RESULT.md - rel140-greedy-cause (review of f46361a5f..HEAD against PLAN/REPORT-rel140-greedy-cause)

VERDICT: MERGE

Read-only review of `git diff f46361a5fcce19bea7ee43e3a7a68df98e7a251a..HEAD` (2 commits, 2 files:
CHANGELOG.md +24/-1 at commit 44664de30, REPORT-rel140-greedy-cause.md +212 at commit aa458c454) against
PLAN-rel140-greedy-cause.md and REPORT-rel140-greedy-cause.md. Docs-only diff: no code, no test, no generated
file touched, so the feature-OFF byte-identity and lock/thread/stdout checks are vacuous; serve/qfn_engine.py
is untouched (the diff names only CHANGELOG.md and the report). Every load-bearing claim re-verified
first-hand against the tree and the history, not taken on the report's word.

## What I re-ran and checked (all CPU-only, all in this worktree, outputs under scratch/)

- **The HIP syntax check, re-run first-hand** (the brief's exact command, never deferred):
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` -> **rc 0**, "engines/qfn 264 of 264,
  ggml 56 of 56, models/ 17 of 17, runtime/ 6 of 6, scratch 6 of 6, src/ 186 of 186, tests/ 75 of 75, tools/
  2 of 2 HIP compiles clean for gfx1201" - the coder's tally reproduced exactly (log:
  scratch/hip_syntax_check_review.out). Compile-only; no GPU binary, engine or nvidia-smi.
- **No CUDA build owed**: the plan names none (investigation + one CHANGELOG/doc commit), and the diff is
  docs-only - there is no compiled artifact the change could affect. Nothing run, nothing owed.
- **No test module run**: the plan names none, and the brief limits runs to the plan's; the coder's section 7
  says the same. Correct on both sides. (The pin test the line cites, tools/test_resolved_settings.py, was
  not re-run by either side; its 6-OK record stands at its own commits - noted, not required.)
- **All 35 shas the report cites exist** (4c2569183, 594668d2b, cb09952f1, 91c4d2788, e6b114256, e2b092b53,
  dd0a1d38c, dcc8182b8, 3bde78b71, 66d7328a4, 6a5173c86, b2c5fcdb2, 95fe807e0, d606d2337, 84959dcfd,
  24f5b0db8, 263eedac8, 3cf2f925a, fe2ce124d, 46f3768de, 94f46e945, 115ebcfaa, 03e455909, 6cb6cc5db,
  3d067fc6e, b7736ac69, ead0855aa, 53680e9af, 191b5cd13, 4bbb0f7ac, 933e25235, 66a7c1e4d, 94dfc603e,
  27f433033, 69a72d50f) - none missing.
- **The step-2 range claim verified**: 115ebcfaa ("1.3.13: VERSION") is an ancestor of f46361a5f, and
  `git rev-list --count 115ebcfaa..f46361a5f` = **2215**, exactly the report's figure (REPORT section 3).
- **The P40 cause claims verified at the sources**: 594668d2b's own message carries the report's citation
  verbatim ("the first beat after the load read avg10 over the bar from the load's own stalls, the host give
  order emptied the expert RAM tier and took it back seconds later, and 2 of 5 fresh loads answered greedy
  prompts differently (beta.10 P3 exit G1)"); 4c2569183's message confirms the row_dot tree and
  token-identity to `SAGUARO_SM61_EXPERT_GRP=0`'s bits; CHANGELOG.md:203 ("Fixed/changed since beta.10"
  P40 line) carries the same 2-of-5 record the CHANGELOG's new line alludes to; docs/SETTINGS.md's cited
  rows exist at the cited lines - `sm61_dense_mmq` at :2544 and :2961 ("Not token-identical: the
  activations are rounded to q8_1 ... so greedy answers can differ", default false) and `p40_expert` at
  :2562 and :2931 (false by default since 1.4, the register kernels carry the PRE-1.4 reporter's-order
  values) - so the M2 evidence the plan names (594668d2b + the `sm61_dense_mmq` row) is real and correctly
  characterized.
- **The Mac cause claims verified**: 91c4d2788's message confirms MTP drafting off by default on the Mac
  (D-056) with CUDA/HIP/Pascal untouched; e6b114256's message confirms the race mechanism the report quotes
  (nb_ left true after the v_proj GEMV when the indexer projection was skipped, qsa_prep running beside the
  K/V GEMVs, drafts/window shapes/greedy answer moving between fresh starts, "the main model's windows were
  bit-identical throughout") and that the fix is the barrier; scratch/window-v1313.cpp re-extracted by me
  from the v1.3.13 tag (`git show v1.3.13:engines/qfn/metal/src/engine/window.cpp`) is byte-identical to
  the coder's extract, and its `nb_ = true` sequence is there as claimed - the "present in 1.3.13's code"
  claim holds at the tag. REPORT-metal-draft-default-off.md's survey line ("--mtp <shard 1> into every
  fitting Mac Qwen4 config") confirms the 1.3.x-defaults-drafting side.
- **The T4/gfx1201 "no cause found" side verified as far as the tree allows**: tools/gate/g1.py is indeed
  the repeatability gate (one build against itself on the fixed prompt set - short, 32K, 120K, picture),
  not a 1.4-vs-1.3.x compare, so the report's section-2 reading of it is accurate; the tools it names
  (tools/test_resolved_settings.py, tools/resolved_settings.py, tools/hip_syntax_check.py) all exist;
  runtime/tuning/qfn.toml:146-152's `SAGUARO_SM61_EXPERT_GRP` comment is indeed stale against 4c2569183
  ("Not token-identical, so the KL against the old kernel is not the bar") - the report's open question 4
  is accurate and honestly flagged rather than silently fixed outside its one-line scope.
- **The M2 obligation itself**: the rel-140-notes review's M2 (scratch/rel140-notes-REVIEW-RESULT.md,
  extracted from 94dfc603e) asks exactly for this: the Known-differences sentence filled with the cause,
  "tree evidence the REPORT files: 594668d2b and docs/SETTINGS.md's `sm61_dense_mmq` row". Both pieces of
  evidence are used, and the line now names causes per architecture with the restore settings where they
  exist (`p40_expert = true`) - the plan's step-3 content requirements, met.
- **Commit hygiene**: both commits authored Ken Sanislo, plain messages, no Co-Authored-By /
  Claude-Session / Assisted-by trailers (grep over f46361a5f..HEAD empty); 44664de30 touches only
  CHANGELOG.md; aa458c454 adds only the report. No paths outside the repo in the diff (the report's
  mentions of the external folders are text describing what was NOT read), no secrets.
- **The plan's step-1 deviation judged, not waved through**: the plan's step 1 names external outputs
  (/data/llm/bench/gate-140*/, /data/llm/bench/*p3*/, /data/llm/logs/opencode-dev/plans/q1/*exit*,
  /tmp/mac-agent-notes, /data/llm/saguaro-q1-rel-140-notes/) for the per-prompt / first-token detail. This
  run's harness rule - binding on the coder exactly as on me - forbids reading, listing or writing any path
  outside the worktree and states everything needed is in the worktree (git history included). The coder
  therefore grounded the causes in the tree and history (which is what M2 itself pointed at), used the
  plan's own step-3 fallback for T4/gfx1201 ("no explained cause ... said plainly and listed as a card
  check"), and disclosed the unread folders in REPORT section 2 and open question 1 rather than deferring
  silently. That is the correct handling of a plan input the binding rule makes unreachable: the
  deliverable (the CHANGELOG line naming the cause) is complete, the uncovered architectures are handled by
  the plan's own clause, and the residual detail is owed the manager's card runs (REPORT section 6), not a
  coder action. Not a conformance failure; the per-prompt/first-token quotes, if the manager wants them in
  the line, ride the section-6 runs.

## Findings by severity

None. No correctness bug (docs-only), no weakened or changed test (none in the diff), no generated file
touched out-of-band, no behaviour change of any kind.

Notes for the manager (not findings against this diff):

- **N1 NOTE** - runtime/tuning/qfn.toml:146-152's `SAGUARO_SM61_EXPERT_GRP` comment is stale against
  4c2569183 (it still describes the old reporter's-order kernel's KL bar). Pre-existing, outside this
  plan's one-line scope, and already flagged by the report's open question 4 - a docs follow-up the
  manager may want before rc1 so the release notes and the tuning table do not disagree.
- **N2 NOTE** - the CHANGELOG bullet (CHANGELOG.md:147-170) is denser than the plan's "short" suggests,
  but it carries exactly the three things the plan asked for per architecture (what changed, that it is
  rounding-level within the KL bar, which setting restores 1.3's kernel choice where one exists) and the
  known-differences section is the one place a reader looks; tightening at the rc1 cut is the manager's
  editorial call, not a defect.
- **The GPU/card work owed is listed in REPORT section 6** and stays the manager's (nothing run here - no
  card time, no engine, no nvidia-smi): (1) the T4 (mangonel) and gfx1201 (mortar) unexplained-cause
  ladder - the no-card config diff via tools/resolved_settings.py, the first-diverging dump bisect, the
  one-variable A/B (`SAGUARO_SM75_STACK=0` / `SAGUARO_GFX12_DEFAULTS=0`); (2) the P40 (paul) standing
  confirm steps plus the `p40_expert` trade-off check and the `sm61_dense_mmq` arm if Paul's config sets
  it; (3) the Mac drafted-vs-undrafted A/B on Qwen4-35B-A3B (decides the last open piece of the Mac
  cause); (4) the residency discriminator log diff on any host with an expert RAM tier. No GPU test
  binary, engine or nvidia-smi was run by either side; the only compile run is the HIP syntax check above.
- **The push is the manager's** (2 commits on the local branch `saguaro/q1-rel140-greedy-cause`; the
  harness denies push by design - not a conformance issue per the brief).

## Plan conformance

| # | Plan item | Status |
|---|---|---|
| 1 | Step 1 - the gate / exit-set evidence per architecture (identical or not, which prompts, where the first token differs) | done as far as the binding worktree rule allows: the external folders the plan names are unreadable under this run's rule (REPORT section 2 discloses it, not silent); the causes are grounded in the tree and history - the evidence M2 itself names - and T4/gfx1201 take the plan's step-3 no-explained-cause clause, said plainly with the card checks listed |
| 2 | Step 2 - the commits between v1.3.13 (115ebcfaa) and f46361a5f that change numerics or kernel choice by default per architecture, each named with sha and architecture | done (REPORT sections 3a/3b: 9 change commits + the checked-equal-or-inert list; all shas exist, the 2215-commit range count verified, the load-bearing messages re-read at the sources) |
| 3 | Step 3 - the cause per architecture written into the CHANGELOG's Known-differences line (what changed, rounding-level within the KL bar, the restoring settings where one exists; no-explained-cause architectures said plainly + card checks), committed on the local branch, plain message | done (44664de30, CHANGELOG.md:147; the P40 three mechanisms, the Mac MTP-default + race pair, T4/gfx1201 said plainly; plain message, no trailers) |
| 4 | REPORT-rel140-greedy-cause.md with the evidence table | done (aa458c454; REPORT section 5's nine-row evidence table, every row's record located in the tree or the history) |
| 5 | CPU only, no card time (plan's own constraint) | done (no GPU test binary, no engine, no nvidia-smi; the HIP syntax check is compile-only and was re-run here, rc 0) |

No item is outstanding, and no test in the diff changed or weakened (the diff carries none). The step-1
deviation is the harness's own boundary, disclosed by the coder and covered by the plan's fallback clause -
it is not a coder omission, and the residual per-host detail is manager card work (REPORT section 6), so
this is not FIX-FIRST ground.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree; the diff is
docs-only and changes no rule's behaviour - the line the CHANGELOG fills is the one rel-140-notes' review
M2 left for the manager).

tools/review_lint.py: OK (run on this file before committing).

REVIEW-RESULT.md is the only file written and committed (git add -f past the shared exclude, the house
pattern); no code edited; no BLOCKED.md (verdict MERGE, nothing blocked, no manager-gated remainder of
the plan); no GPU/engine/nvidia-smi; relative paths only; scratch/ for the outputs (hip_syntax_check_review.out,
window-v1313-verify.cpp); no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked;
no Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A; no push.