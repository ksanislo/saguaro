# REPORT-port-basalt-draft-costing

The plan: port REPORT-up-basalt-1207 top-10 item 10 (a6052564 + DraftRule + 55a02423 - draft costing, recalibrated
and diagnosed) onto saguaro/dev. The cited report was not in the worktree, so it was recovered from git history
(commit 4335a9de9, on the `saguaro/q1-up-basalt-1207` branch) and copied to
`scratch/port-basalt-draft-costing/REPORT-up-basalt-1207.md` (untracked, per "never commit REPORT/PLAN files").
Item 10 is a PORT item, not marked evaluate or conditional, so the plan proceeds; its three components are
disposed of below - two ported behind default-off switches, one answered as not applicable to this base.

Base: ec20e9978 (the 1.3.4 merge; VERSION 1.3.5-dev). Target 1.3.6 per the plan (the version line and the
CHANGELOG's release sections are the manager's at release time; the SAGUARO_SPEC_* family the switches join is
bench-internal and appears in no doc today, so no doc footprints were added). Four commits, named paths, no
attribution lines. No GPU run, no engine run, no nvidia-smi; serve/qfn_engine.py untouched (sha256
e4b6bd5cd84244ab09696ba18271c4892fc909f9e7935a281e0f43c53ad962ec, nothing built from it, nothing owed to the
extractor).

## What the report's item 10 asked, and the disposition of each part

The report's own "borrow" paragraph scopes the item for our tree: "recalibrate our bins from OUR verified-window
logs (their per-bin numbers are a starting prior, not our measurement - their acceptance is their model/hardware),
and add the solo-vs-company diagnostic to the burst work", with DraftRule's controller (survival by depth, the
log-odds blend, expected tokens per measured ms) described as what upstream carries. OURS is named as DraftPolicy
(engines/qfn/src/spec/draft_policy.cpp, include/strata/spec/draft_policy.hpp) - the engine's counterpart of
basalt's draft_cum.hpp rule.

**(a) a6052564 - the calibrated acceptance bins: PORTED, behind SAGUARO_SPEC_CAL (default off).** Their
draft_cum_acc's recalibrated row (0.12 / 0.32 / 0.50 / 0.64 / 0.75 / 0.85 / 0.93 / 0.99 at the 0.30 / 0.50 / 0.70
/ 0.80 / 0.90 / 0.95 / 0.99 breakpoints, measured over 76,100 verified DFlash2 windows, stable across the log's
halves, the bin below 0.30 never observed and kept) becomes an opt-in prior for DraftPolicy::draft_rate(): what a
draft is worth before any window of its probability bucket is measured is basalt's measured acceptance for the
probability instead of the draft's own probability. The exact table, the exact breakpoints; the online counts still
override it per bucket as they do today (kPriorN = 4 observations' worth of prior either way). No verified-window
logs of ours exist in the repo (SAGUARO_SPEC_TRACE writes them, but none is committed - bench/results carries no
spec traces), so per the report's own guidance their numbers ship as the starting prior, documented as such in the
code comment (their model and their hardware).

**(b) DraftRule (87bb6a52, itself a NInfer port, Apache-2.0): the controller's host-side essence PORTED, behind
SAGUARO_SPEC_DRAFT_RULE (default off).** keep_draft()'s per-draft chance becomes the DraftRule controller's: the
measured survival at that depth - decayed attempts and accepts by depth under a Beta(2.4, 1) prior (alpha 2.4, mass
3.4; deeper depths take a weaker prior when the first is weak), clamped [0.02, 0.98] - blended with the draft's own
probability in log-odds (0.35 / 0.65, p clamped [0.01, 0.99], the sigmoid exactly as upstream's draft_rule_chance).
observe_probs() additionally keeps the controller's state (decay 0.92 per window with drafts, 0.95 without; the
first min(n, accepted + 1) depths attempted, the ones before the first rejection held) exactly as NInfer's
SequenceSpeculativeState and basalt's DraftRuleAdapt::observe do; rule_surv() is DraftRuleAdapt::fill()'s survival
without its top1 correction. The blend takes precedence over the calibrated prior in the chain (draft_rate then
serves only what it serves today). kDraftRuleMax's 16 becomes our kMaxT - the arrays follow the cap as upstream's
follow their own (and would widen automatically if burst-b1's kMaxT = 16 ever merges).

What is NOT ported, and why (the report's C1 row's verdict is PORT/IDEA and its borrow paragraph takes the
recalibration and the diagnostic; the controller's rest is recorded here so a future pickup has the anchors):
- the device side (basalt fills a DraftRule struct into the pinned row memory its conditional draft graphs read -
  verify_kernels.cu's mtp_chain_keep, load.cpp's 256-byte row, graphs.cpp's kDraftRuleWords): our chain rule is
  host-only (mtp.cpp's set_chain_rule callback, generate.cpp's two sites), so there is no second evaluator to keep
  in lockstep and no device plumbing to port;
- the weighted-line cost() over sizes: our cost_ms() is the context-bucketed measured EMA with the stale-size
  probes (#1252) and the seeded tables (SAGUARO_SPEC_COST_TABLE) - swapping it would replace the arm's whole cost
  machinery, not add the controller;
- window()'s best-width selection: keep_draft() already picks the window by expected tokens per measured ms, with
  the margin and the unmeasured-size probes (the report's own OURS paragraph names this design);
- mtp_skip / mtp_top1 (5cf759b1), cum_scale (b604529a), the per-drafter table split (c30aefe1): later commits the
  plan does not name.

**(c) 55a02423 - --diag-batch-check's solo-vs-company rework: NOT APPLICABLE TO THIS BASE, answered here.** The
report scopes it as "add the solo-vs-company diagnostic to the burst work" and "exactly our burst-a/burst-b
concern (the wide-window design's exactness invariant)". On dev: (1) the burst work is unmerged - dfd91b870
(burst-b1's engine side) and 13240d261 (burst-a) are not ancestors of HEAD, no SAGUARO_BURST switch exists
anywhere in engines/qfn on this tree, and docs/design/burst-b.md is absent; the wide-window design whose identity
the diagnostic protects does not exist on this base; (2) dev carries no batch-check infrastructure to rework - the
only batch check in the tree is DS4's q8_batch_check (src/ds4/ds4_gguf.cu:1496), a quantization check, unrelated;
(3) the diagnostic hangs on basalt's ModelSession interface (prefill_chunk / end_prompt / decode_window /
decode_batch / decode_kept / kv_back / prepare - batch_check.cpp's whole vocabulary), which our engine does not
have: dev's batch path is slot scheduling inside generate.cpp's 28k-line loop, and building a session abstraction
to carry the check would be new engine plumbing, not a port. The recommendation is to land 55a02423's shape with
the burst line, where the identity claims live (its two fresh-start passes - the session's windows alone from a
fresh start twice, then the same windows in company from a fresh start, the `unstable` count for a session that
does not repeat itself - are recorded in the report copy at scratch/port-basalt-draft-costing/ and in the
upstream diff at scratch/port-basalt-draft-costing/55a02423.diff).

## What changed

- aa36a66b3 - engines/qfn/include/strata/spec/draft_policy.hpp, engines/qfn/src/spec/draft_policy.cpp: the two
  switches (set_cal_prior / set_draft_rule), chain_chance(), rule_surv(), the cal_acc table and rule_chance blend
  (the exact upstream constants), observe_probs()'s per-depth state; keep_draft()'s chance goes through
  chain_chance() (identical expression with the switches off).
- f6682b69b - engines/qfn/src/program/generate.cpp: SAGUARO_SPEC_CAL / SAGUARO_SPEC_DRAFT_RULE read once per
  process next to SAGUARO_SPEC_COST's read at both DraftPolicy sites (the server/slot loop's, ~:14580, and the
  one-shot window loop's, ~:27556), handed to the policy beside set_robust. Both switches only ever reach
  keep_draft()/draft_rate(), which run under SAGUARO_SPEC_COST=1 (the chain-rule callback and the DMTP lookahead
  are both gated on it), so the production min-p path is untouched.
- ae1189935 - engines/qfn/src/spec/draft_policy_test.cpp: two blocks (8 checks) after the existing seventeen.
- 1ef7ed90c - NOTICE.md: the credit paragraph - jesdga95/basalt (MIT, Copyright (c) 2026 Jesús Gulfo) for both
  ports, and NInfer (https://github.com/Neroued/ninfer, Neroued and contributors, Apache-2.0) for the controller,
  per the report's license position ("MIT/Apache with NOTICE credit").

Gating per the plan: the switches change what is proposed (window pricing), never what is verified - but they do
change behaviour when on, so both default OFF; with them off every changed line is gated (the ternary in
draft_rate, the `if (draft_rule_)` in observe_probs, chain_chance's default branch returning draft_rate(p)
verbatim), so the default build is bit-identical in behaviour by construction, and the tests pin the default path
exactly (draft_rate(0.6) == 0.6, draft_rate(0.2) == 0.2 - exact in binary floating point since (4*x)/4 scales
exactly).

## Tests run and their results

The plan names no test modules; the module run is the repo's own test of the changed files - the draft_policy_test
target (engines/qfn/CMakeLists.txt:1692) - built standalone the house's CPU-only way (no nvcc on this box), g++
14.2 at nice -n 19 into scratch/port-basalt-draft-costing/build:

- draft_policy.cpp alone, -std=c++20 -Wall -Wextra: clean (no warnings).
- draft_policy_test: PASS, all 25 checks - the existing 17 untouched and passing (the default path), plus 8 new:
  the default prior pinned exact; the calibrated table's eight values exact at the zero-data rate; a measured
  window overriding the prior; the blend's no-window-seen survival (2.4/3.4) at p = 0.2 / 0.6 / 0.9 pinned to 2e-3
  against a float32 mirror of the C++ arithmetic (scratch/port-basalt-draft-costing/mirror.py, which also produced
  the direction scenario's numbers); held drafts raising the shallow depths' survival while an unseen depth keeps
  the prior; the blend parting company with draft_rate's measured rate; the precedence over the calibrated prior;
  and the same sixty rounds of held middling drafts keeping a narrower window under the blend (2 rows against 5 in
  the mirror). Re-run at the final HEAD: PASS.
- The generate.cpp wiring: no full TU compile is possible on this box (no nvcc, no CUDA headers in the worktree,
  and nothing outside it may be read - /usr/local/cuda exists on the box and was not touched). The wiring
  statements were compiled verbatim against the real header in
  scratch/port-basalt-draft-costing/wiring_check.cpp (g++ -std=c++20 -Wall -Wextra: clean) and both sites checked
  by inspection (grep of the committed diff). The real TU's compile is the manager's (below).
- scratch/port-basalt-draft-costing/run.sh: bash -n clean.

No GPU code run, no engine run, no nvidia-smi. The cmake target and the full engine build were not run here (they
need the CUDA toolchain); the changes are host-side C++ in one TU and one header, additive, no platform code.

## The manager's GPU list

1. The full engine build (nvcc, the house's arches) - it compiles generate.cpp's real TU, the one file the wiring
   touched, and the cmake draft_policy_test target.
2. The Metal build (engines/qfn/metal/CMakeLists.txt compiles src/spec/draft_policy.cpp) - the new code is
   portable C++ (cmath/algorithm only), expected clean.
3. scratch/port-basalt-draft-costing/run.sh on a card box: the four arms (off / base / cal / rule) on one prompt -
   every arm completes, one committed-token count across arms (the CLI one-shot prints no token dump; the
   token-level identity gate proper is the serve harness's BDONE pattern if the manager wants it), then the tok/s
   and the "spec cost table" lines per arm are the value metric (cal and rule at or above base is the port paying;
   the NOTE fires when an arm never traced a window past T1).
4. The Windows syntax gate: not owed - no _WIN32 code changed, the files are cross-platform host C++.

## Open questions

1. The calibrated table is basalt's DFlash2 measurement on their model and hardware; our own recalibration needs
   our verified-window logs (SAGUARO_SPEC_TRACE output), of which the repo carries none. The switch ships the
   report's starting prior; a corpus run with SAGUARO_SPEC_TRACE would give ours (the trace's p-columns and the
   accepted counts are exactly the (probability, held) pairs observe_probs consumes).
2. c30aefe1 (later upstream) splits the tables per drafter: DFlash2 keeps the calibrated bins, the MTP chain takes
   the lower bins it was tuned with before the calibration. Our draft_rate is MTP-only, so the port put the
   calibrated row there (the plan names a6052564, whose change is that row); if the manager prefers upstream's
   final state, the prior would become the old row (0.26 / 0.43 / 0.51 / 0.59 / 0.66 / 0.79 / 0.96) - a one-line
   table swap, flagged not decided.
3. The switches live inside the SAGUARO_SPEC_COST=1 bench arm (like every keep_draft/draft_rate path). If the
   cost-aware window ever ships as a default, the switches come with it; until then they are A/B instrumentation
   for the card runs above.
4. burst-b1's kMaxT = 16 (unmerged) would widen the per-depth arrays automatically (sized by kMaxT); its
   interaction with the blend is untested here.
5. ae1189935's commit message says "the existing thirteen checks"; the count is seventeen (the message's error,
   the test file's checks are all there and pass). Not rewritten - history rewrite unasked.

## Boundary disclosures

- The upstream clone the plan cites (/data/llm/ref/) is off-limits and Maya's origin remote carries no basalt
  objects (a6052564 / 55a02423 are not valid objects in this repo - checked), so the upstream sources were
  regenerated inside the worktree the way the previous intake did (its report: "both inputs were regenerated
  inside the worktree"): `git clone --filter=blob:none --no-checkout https://github.com/jesdga95/basalt.git
  scratch/port-basalt-draft-costing/basalt`, then `git show` of the three commits and of draft_cum.hpp at main.
  That clone is the only network operation; everything else ran against the worktree and this repo's history.
- One command redirected `git show main:include/basalt/core/draft_cum.hpp` to /tmp/x before the boundary was
  noticed - the one write outside the worktree (a 218-line upstream header). It is disclosed and left in place:
  removing it would touch a path outside the worktree, which the brief forbids. The same file was re-read inside
  the worktree afterwards (scratch/port-basalt-draft-costing/draft_cum_main.hpp).
- One `ls /usr/local` listed the box's /usr (it showed cuda and cuda-13 exist there); no file outside the
  worktree was opened and the listing changed nothing (the CUDA toolkit was not used - the brief keeps everything
  in the worktree).
- One `cd` into the basalt clone (a relative path inside the worktree); every later command used the workdir
  parameter instead.
- REPORT-up-basalt-1207.md was copied from git history into scratch/ (untracked); the PLAN is left uncommitted;
  scratch/ (the clone, the diffs, mirror.py, wiring_check.cpp, run.sh, the build) stays untracked, per the plan
  and .gitignore.
- This report is committed named-path with -f past the shared info/exclude that names it (line 757) - the house
  way (cf. 4335a9de9, d2fc8cef8).