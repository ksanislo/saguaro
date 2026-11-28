# Code review - P125y expert RAM tier gives back before a conversation is dropped

Reviewed `git diff 463c09b2682109c2e4ab6db1806a16e28c2bc31d..HEAD` in `saguaro-q1-p125y-expert-ram-giveback`
against `PLAN-p125y-expert-ram-giveback.md` and the coder's report the brief names,
`REPORT-p125y-expert-ram-giveback.md`, which is not in the worktree.

**FIX-FIRST** - the plan's work is not in the tree: the reviewed diff is EMPTY, the step-1 REPORT is
missing, and no P125y code, test or build exists anywhere in the worktree. There is nothing to merge.

## Blocker

1. **HEAD IS THE BASE - nothing was committed, nothing was changed.**
   (a) `git log 463c09b26..HEAD` prints nothing and `git diff --stat 463c09b26..HEAD` is empty: HEAD *is*
   `463c09b26`, the base the brief names; the branch's entire reflog is one entry,
   `saguaro/q1-p125y-expert-ram-giveback@{0}: branch: Created from saguaro/qfn-first`.
   (b) No uncommitted work either: `git status` clean (`git status --ignored` shows only the four ignored
   files: PLAN, REVIEW-BRIEF, opencode.json, `ref/park-card-mortar-20261128.log`), `git stash list` empty.
   (c) No lost work: `git fsck --unreachable` lists no orphan P125y commit - every unreachable commit is an
   old stash entry from other branches (read-rate, amd-ds4mm3, p40-batch, kv-memory, qfn-first ...).
   So the brief's per-step commit rule ("commit after each numbered step") produced zero commits.
2. **All three plan steps are absent.**
   - Step 1 (PLAN:15-17, the REPORT): no `REPORT-p125y-expert-ram-giveback.md`, and no `REPORT*` file of any
     name anywhere in the worktree or index (`find` at depth 3 outside `third_party/`: nothing;
     `git ls-files | grep REPORT`: nothing).
   - Step 2 (PLAN:18-19, the give-way order 1)-3) + policy unit test): the plan's log strings exist nowhere -
     `expert RAM tier gives back` and a new `takes back` have zero hits in `engines/ serve/ tools/ src/
     include/ tests/`, and `p125y|P125y` has zero hits at all; no new floor/regrow knob either (the only
     `EXPERT_RAM` names are the pre-existing, QFN-ignored `SAGUARO_EXPERT_RAM_GB`, e.g. serve/models.py:85).
     No unit test was added beside the policy tests: `engines/qfn/src/core/park_policy_test.cpp` was last
     touched by `3b4cae905` (an ancestor of the base) and still pins the OPPOSITE rule at :125 -
     "the host is out of RAM, the pinned tier gives no calm".
   - Step 3 (PLAN:20-21, HIP + CUDA): nothing was built - `scratch/` holds only
     `card-test-lost-read.sh`, a tracked P124b card test (`90e807a79`). No new sm_75 build dir, no HIP
     syntax check, because no source changed.
3. **The defect the plan targets therefore stands unchanged at HEAD.** The ~1 Hz RAM-pressure tick still runs
   memory sample -> pooled park buffers back to the OS (`generate.cpp:19056-19064`) -> straight to
   `pk::plan`/`pk::release` dropping parked conversations (`generate.cpp:19067-19102`); the pinned expert
   tier is only ever CREDITED against the shortage (`generate.cpp:19031-19040`) and its own drop line still
   self-diagnoses the card's problem - "P124x: the host is out of RAM, the engine's own pinned tier gives no
   calm" (`generate.cpp:19083-19086`), with the "dropped N tokens (...), on disk: no (...)" line at
   `generate.cpp:19095-19097` the exact shape the card log complains about. The primitive rung 1 needs
   exists but is wired to the other caller only: `strata::core::set_host_relief` is installed at
   `generate.cpp:6909-6922` (a load-scope hook for a K/V host copy that cannot pin, P124e) and the coldest-
   first unpin with its "GiB of its coldest experts handed back" line lives at
   `engines/qfn/src/core/expert_source.cpp:3494-3601` (API: `include/strata/core/expert_source.hpp:226`,
   `:923`; `include/strata/core/layer.hpp:487-490`; the only callers are the grow/pin paths
   `engines/qfn/src/core/layer.cpp:1022`, `:1052`). Nothing in the pressure tick calls it, no configurable
   expert-RAM floor exists, and nothing re-pins when RAM frees - rungs 1 and 3 of PLAN:9-13 are simply not
   there, and rung 2's "only once its session file is complete" precondition is unenforced for the pressure
   drop path as before.

## The brief's checks, against an empty diff (all vacuously green)

- Feature OFF byte-identical: nothing changed, so trivially true - the check becomes meaningful only once the
  feature exists and must be gated.
- Locks / threads / stdout line interleaving: nothing to check. For the redo: `park_tick` runs on the serve
  thread about once a second (`generate.cpp:19013-19021`) and the relief callback runs wherever a pin fails;
  the drop already prints one stdout `INFO sess_event=dropped` line (`generate.cpp:19098-19100`), so a new
  give-back rung must keep to whole-line single `fprintf`s as the plan's log lines imply.
- Generated file: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are untouched (`serve/qfn_engine.py`
  last changed by `476ef3dc2`, a base ancestor) - the extractor owed nothing and ran nothing.
- Tests that exercise the change: none exist and none was run. The plan names no module to run here
  (PLAN:19 describes the NEW test in park_policy_test's shape, "Do not run the full suite ... Do not start
  servers or touch GPUs" PLAN:22, and `tools/card_tests/park.sh` is the manager's after-merge card test
  PLAN:23-24), so running anything would have tested only the unchanged base.
- No paths outside the repo, no secrets: trivially satisfied - there is no diff; the worktree's only extra
  files are the ignored brief/plan and the referenced card log under `ref/`.

## What the redo owes, in the plan's order

Step 1's REPORT as a committed file with the file:line trace (the anchors above verified: drop decision
`generate.cpp:19018-19104`, pinned tier sizing/pin `expert_source.cpp:3607` `pin_cache_complement` and its
`--resident-budget-gib` handling :3671-:3819, the ready line :4276, P125q's mlock-failure tail in
`engines/qfn/src/platform/memory.cpp` `lock_resident` / `lock_resident_ranges` (`ff2238628`), the
runtime-safe unpin primitive and its in-flight cautions `expert_source.cpp:3494-3601`); step 2's
give-way order behind a default-off env, its two log lines, its floor, its rate-limited regrow, and a
CPU-only policy unit test registered like `park_policy_test`; step 3's CUDA sm_75 build in a new `scratch/`
dir plus the HIP syntax check; the extractor re-run only if a serve-side protocol line changes.
