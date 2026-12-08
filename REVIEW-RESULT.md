# REVIEW-RESULT-port-basalt-draft-costing

VERDICT: MERGE-WITH-NITS

Scope: `ec20e9978..HEAD` (four named-path code commits aa36a66b3, f6682b69b, ae1189935, 1ef7ed90c + the
force-added REPORT 4c2bc90ee; 6 files, +317/-4) against PLAN-port-basalt-draft-costing.md and
REPORT-port-basalt-draft-costing.md. No HIGH or MEDIUM finding. The port is faithful to the upstream sources
(re-checked against the worktree's own copies), the default-off configuration is behaviour-preserving by
construction and pinned by tests that pass, and the report's claims all check out. Four nits and three
observations below, none blocking.

## What was verified, with file:line

### Fidelity to upstream (the report's central claim)

- The calibrated table is upstream's DFlash2 row exactly: 0.12/0.32/0.50/0.64/0.75/0.85/0.93/0.99 at the
  0.30/0.50/0.70/0.80/0.90/0.95/0.99 breakpoints - engines/qfn/src/spec/draft_policy.cpp:31-34 against
  scratch/port-basalt-draft-costing/draft_cum_main.hpp:37-38 (draft_cum_acc's first row). The comment's
  "the bin below 0.30 ... keeps the old value" (draft_policy.cpp:29) means upstream's 0.12 for that never-observed
  bin (draft_cum_main.hpp:31), not our previous prior - accurate as written against the table.
- The DraftRule constants match 87bb6a52.diff exactly: Beta(2.4, 1) prior with mass 3.4
  (draft_policy.cpp:42 vs the diff's kPriorAlpha/kPriorMass), the weaker-prior rule for deeper depths
  (draft_policy.cpp:239 vs the diff's fill), the [0.02, 0.98] survival clamp (:241), the 0.35/0.65 log-odds
  blend with p clamped [0.01, 0.99] (:37-41 vs the diff's draft_rule_chance), the 0.92/0.95 decays and
  tested = min(drafts, accepted + 1) (:216-225 vs the diff's DraftRuleAdapt::observe), and the per-depth
  attempt/accept arrays sized by our kMaxT where upstream uses its own kDraftRuleMax (draft_policy.hpp:113) -
  the report's "would widen automatically if burst-b1's kMaxT = 16 merges" is right (the loops and the clamp
  all key off kMaxT). rule_surv's clamp of idx (draft_policy.cpp:237) keeps the arrays in bounds even if a
  future S_mtp passes kMaxT.
- The log-odds/survival arithmetic was re-derived by hand and re-run through the report's own float32 mirror
  (scratch/port-basalt-draft-costing/mirror.py): every pin reproduces - 0.35556 / 0.63876 / 0.85000 at the
  zero-data prior survival 2.4/3.4, 0.76568 after 30 held rounds, and the direction scenario's 2 rows (rule)
  against 5 (default).

### Feature OFF unchanged (the plan's gate)

- Every changed line is gated: draft_rate's ternary (draft_policy.cpp:204), observe_probs' whole new block
  (:215-226), chain_chance's default branch returning draft_rate(p) verbatim (:229-232), keep_draft's one call
  site whose expression is unchanged in value (:250). The new members default false (draft_policy.hpp:111-113).
- The switches only ever reach keep_draft()/draft_rate()/observe_probs(), and every production caller of those
  runs under SAGUARO_SPEC_COST=1: the chain-rule callbacks are gated `spec_cost && use_mtp`
  (generate.cpp:14591, :27615), the two dry-run window loops under `spec_cost` (generate.cpp:25543, :27737),
  observe_probs under `spec_cost && use_mtp && timed_round && !from_sfx` (generate.cpp:25933, :27933). The
  report's claim (REPORT:88-89) holds; the production min-p path cannot see the switches.
- The wiring adds only side-effect-free getenv reads beside the existing SAGUARO_SPEC_COST read and two setters
  (generate.cpp:14584-14585/:14589-14590 and :27560-27561/:27613-27614), at both and only both DraftPolicy
  construction sites (grep: the tree's two `DraftPolicy policy(` lines are :14579 and :27594).
- The tests pin the default path exactly: draft_rate(0.6) == 0.6 and draft_rate(0.2) == 0.2
  (draft_policy_test.cpp:124) - exact in binary floating point because (4*x)/4 scales exactly, as the report
  says (kPriorN = 4.0, draft_policy.cpp:22).

### Brief's checklist

- Correctness bugs: none found. rule_chance's inputs are clamped away from 0 and 1 (draft_policy.cpp:38-39,
  :241) so the log-odds cannot divide by zero or take logf(0); cal_acc's bins cover all p; keep_draft and
  chain_chance are const, so the dry-run callers (generate.cpp:25545, :27739) cannot mutate the rule state -
  only observe_probs does (draft_policy.cpp:215-226); a policy with draft_rule on but observe_probs never
  called prices every depth at the prior, which is the intended cold-start.
- Locks/threads/stdout: no new locks, no new threads, no new engine stdout in the range. DraftPolicy is a
  per-request object (constructed at generate.cpp:14579/:27594), the chain-rule callback runs on the drafting
  thread, and the test's stdout is single-threaded.
- Generated file: serve/qfn_engine.py untouched (not in the diff; sha256
  e4b6bd5cd84244ab09696ba18271c4892fc909f9e7935a281e0f43c53ad962ec re-computed, matches the report's record),
  so the extractor rule is not engaged and nothing is owed to it.
- Tests that really exercise the change: yes - the eight new checks (draft_policy_test.cpp:120-169) hit the
  cal prior (table exact at zero data, a measured window overriding it), the blend (prior survival at three
  probabilities, learned shallow survival vs an unseen depth keeping the prior, precedence over cal_prior, and
  the direction scenario where the same rounds keep a narrower window). I rebuilt and re-ran them (below). The
  generate.cpp wiring is exercised only by a verbatim compile-check (scratch/port-basalt-draft-costing/
  wiring_check.cpp) plus inspection - no full TU compile is possible without the CUDA toolchain; disclosed at
  REPORT:117-121 and left to the manager's engine build.
- No paths outside the repo, no secrets in the diff: clean (the NOTICE.md URLs are public project pages; the
  scratch/ references are relative; no tokens, keys or absolute paths on any + line).
- License/credit: NOTICE.md:20-25 names basalt (MIT, (c) 2026 Jesús Gulfo) and NInfer (Apache-2.0, Neroued and
  contributors) per the intake's license position - matches REPORT-up-basalt-1207's item-10 guidance.

### The report's factual claims, re-checked

- "Four commits, named paths, no attribution lines": true - each code commit touches only its named file(s)
  (per-commit --stat verified), and no commit message in the range carries Co-Authored-By/Claude/Assisted
  trailers (grep clean).
- "The existing 17 untouched and passing": true - the test diff is additive (header comment, one #include, two
  new blocks); I count 17 pre-existing checks and 8 new = 25, and all 25 pass (below).
- The cmake target is at engines/qfn/CMakeLists.txt:1692 and the Metal build compiles the changed TU at
  engines/qfn/metal/CMakeLists.txt:105 - both verified.
- "The SAGUARO_SPEC_* family ... appears in no doc today": true - grep over docs/ finds no SAGUARO_SPEC
  string, so the no-doc-footprint decision is consistent with the family's existing treatment.
- 55a02423's NOT-APPLICABLE verdict (REPORT:63-77): sound on the facts given - dfd91b870/13240d261 are not
  ancestors of HEAD, no SAGUARO_BURST exists in engines/qfn, docs/design/burst-b.md is absent, and the only
  batch check in the tree is DS4's q8_batch_check (a quantization check); the diagnostic hangs on basalt's
  ModelSession vocabulary, which dev does not have. The recommendation to land it with the burst line is the
  right disposition, and the report records the two fresh-start passes for that future port.
- Open question 2 is real: upstream's second table row (the MTP row, 0.26/0.43/0.51/0.59/0.66/0.79/0.96) is at
  draft_cum_main.hpp:39-40, and the port put the DFlash2 row (the row a6052564's change is about) into our
  MTP-only draft_rate. Flagged not decided; the manager should settle it before grading the cal arm's value -
  it is a one-line table swap.

## Findings

### Nits

- N1 (comment inaccuracy): engines/qfn/include/strata/spec/draft_policy.hpp:69-70 describes chain_chance as
  "(the trace and the tests)", but nothing in the trace path calls it - grep finds chain_chance only in
  draft_policy.cpp:230 (keep_draft) and draft_policy_test.cpp. SAGUARO_SPEC_TRACE prints probabilities, not
  chances. One-word fix whenever the file is next touched.
- N2 (commit message): ae1189935's message says "after the existing thirteen"; the existing count is
  seventeen (25 total, 8 new). The report discloses it (REPORT:156-157) and declines the history rewrite -
  acceptable, recorded here so the count discrepancy is not read as missing checks.
- N3 (plan vs house convention, disclosed): the plan says "never commit REPORT/PLAN files", yet the REPORT was
  committed (4c2bc90ee, -f past the shared exclude). This is exactly the house pattern - 4335a9de9 and
  d2fc8cef8 are REPORT-only force-adds of the same shape - and the report discloses it (REPORT:179-180).
  Recorded, not a defect; the PLAN correctly stays uncommitted.
- N4 (plan's PER HOST CLASS rule, partially met): the plan requires the card script to run on every class the
  change touches and to "say which apply", printing per class exactness (bit-identical / KL) and speed on vs
  off. scratch/port-basalt-draft-costing/run.sh is class-agnostic (BIN/PACK/TOKENS_FILE variables, so it runs
  wherever each class's binary is) and prints the committed-token agreement plus tok/s per arm, but (a) neither
  run.sh nor the report's GPU list (REPORT:129-138) maps the change onto the four classes - it is host-side C++
  compiled into every engine class, so all four apply at build level and the runtime A/B is what the manager
  schedules per class; and (b) the script's exactness gate is a 1% spread of rounded rounds x tokens-per-round
  (run.sh:62-67), not bit-identical/KL - disclosed at run.sh:10-14 and REPORT:133-137 (the CLI one-shot prints
  no token dump; the real token-level identity gate is the serve harness's BDONE pattern). Non-blocking because
  disclosed, because the switches are bench-only under SAGUARO_SPEC_COST=1, and because the policy's contract
  is that it only chooses which rows are verified - but the manager should treat the serve-harness identity
  gate as the exactness check for the cal/rule arms and not read run.sh's spread line as one.

### Observations (no action owed by this port)

- O1: run.sh's spread gate would be stricter as exact equality - every arm runs to MAX_NEW, so the committed
  counts should be identical, not merely within 1% (run.sh:65-67). Fine as a smoke gate on rounded output.
- O2: the direction scenario's check (draft_policy_test.cpp:152-168) asserts best_rows ordering, not exact
  widths - the mirror gives 2 vs 5; if a future cost-shape change moves the default arm's width the assertion
  could weaken before it breaks. Acceptable for a direction test.
- O3: open question 1 (REPORT:142-145) is accurate and the right framing - the cal arm ships basalt's measured
  prior for their model/hardware; our own recalibration needs SAGUARO_SPEC_TRACE logs the repo carries none,
  and the trace's columns are exactly what observe_probs consumes.

## Tests run (CPU-only, one at a time, nice -n 19, no GPU)

The plan names no test module; the module run is the repo's own test of the changed files, as the report
defines it (REPORT:104-106):

- draft_policy_test rebuilt standalone from HEAD (g++ 14.2.0, -std=c++20 -Wall -Wextra, into
  scratch/port-basalt-draft-costing/build/review/): zero warnings; PASS, all 25 checks (the 17 pre-existing
  default-path checks and the 8 new), exit 0.
- draft_policy.cpp compiled standalone the same way: zero warnings (the report's clean-TU claim).
- wiring_check.cpp compiled against the real header (compile-only, the claim's exact scope): zero warnings.
  (My first attempt linked it and failed on the undefined DraftPolicy symbols - my error, the report claims
  compile only; the re-run as claimed is clean.)
- mirror.py re-run (the venv python): every pin in the test reproduces, including the direction scenario's
  2-vs-5 rows.
- bash -n run.sh: clean.

No GPU code run, no engine run, no nvidia-smi. The cmake draft_policy_test target and the full engine build
were not run here (they need the CUDA toolchain).

## The manager's GPU list (the report's, verified reasonable; nothing added, nothing removed)

1. The full engine build (nvcc, the house's arches) - compiles generate.cpp's real TU, the one file the wiring
   touched, and the cmake draft_policy_test target (engines/qfn/CMakeLists.txt:1692-1694).
2. The Metal build (engines/qfn/metal/CMakeLists.txt:105 compiles src/spec/draft_policy.cpp) - the new code is
   portable C++ (cmath/algorithm only), expected clean.
3. scratch/port-basalt-draft-costing/run.sh per card class (all four classes apply at build level; see N4) -
   the four arms off/base/cal/rule, the committed-token agreement, the tok/s and "spec cost table" lines as the
   value metric, the NOTE when an arm never traced past T1; the serve harness's BDONE pattern is the exactness
   gate if the manager wants token-level identity.
4. The Windows syntax gate: not owed - no _WIN32 code changed (agreed with REPORT:138).

## Process disclosures

- The review ran read-only in the worktree: git reads, source reads, greps, the CPU test runs above; no code
  edited; scratch artifacts only under scratch/port-basalt-draft-costing/build/review/ (gitignored).
- One metadata read outside the worktree, disclosed per the sibling reviews' pattern: a grep over the shared
  git common dir's info/exclude (the repository's own metadata, read by git check-ignore on every command) to
  learn the REPORT-*/REVIEW-RESULT exclusion; nothing under /tmp, /opt/llm or another /data/llm folder was
  read, listed or written beyond git's own gitdir resolution.
- Relative paths only; no cd, no git stash, no pkill -f/pgrep -f; no sub-agents.
- REVIEW-RESULT.md is excluded by the shared info/exclude (:42, confirmed via git check-ignore --no-index, the
  house way) and is untracked here; it is committed named-path with -f past that exclude, the house way per
  the sibling reviews (7d8df34f5/846034be8/08d1ae41d/1a01f90bf), per the run instruction to carry through
  until the report is committed; nothing else is committed; no attribution lines.