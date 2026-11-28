# Code review (round 2) - P125y expert RAM tier gives back before a conversation is dropped

Reviewed `git diff 463c09b2682109c2e4ab6db1806a16e28c2bc31d..HEAD` in this worktree against
`PLAN-p125y-expert-ram-giveback.md` and the coder's report the brief names,
`REPORT-p125y-expert-ram-giveback.md` - which still does not exist.

**FIX-FIRST** - the plan's work is still not in the tree. The only commit since the base is the previous
review's own report (`2ced907cd`, diff content: `REVIEW-RESULT.md | 78 +++`, nothing else); no code, test,
build or REPORT for P125y exists anywhere. There is nothing to merge.

## Blockers

1. **The diff contains no implementation.** `git log 463c09b26..HEAD` lists exactly one commit, `2ced907cd`,
   whose entire content is the prior review's `REVIEW-RESULT.md`. The branch reflog is two entries: branch
   creation from `saguaro/qfn-first` at `463c09b26`, then that review commit. `git status` is clean
   (`--ignored` shows only the four ignored inputs: PLAN, REVIEW-BRIEF, opencode.json,
   `ref/park-card-mortar-20261128.log`), `git stash list` is empty, and `git fsck --unreachable` yields no
   commit whose subject mentions p125y / giveback / "give back". The plan's "commit after each numbered
   step" produced zero implementation commits, before or since the first review.
2. **Step 1 (PLAN:15-17, the REPORT) is absent.** No `REPORT-p125y-expert-ram-giveback.md`, and no `REPORT*`
   or `FIX-REPORT*` file of any name in the worktree or index.
3. **Step 2 (PLAN:18-19, the give-way order 1)-3) + policy unit test) is absent.** `p125y|P125y` has zero hits
   outside the PLAN and the two review reports. Neither log string the plan names ("expert RAM tier gives
   back N GiB (coldest K experts) for RAM pressure", a "takes back" line) exists in `engines/ src/ include/
   serve/ tools/`. No new knob exists either: the only host-expert-RAM env name is the pre-existing,
   non-QFN-tree `SAGUARO_EXPERT_RAM_GB` (`src/core/expert_source.cpp:1852-1856`, mentioned as doing nothing
   on the QFN path at `serve/models.py:18`, `:85`); the only `giveback` names are the older VRAM-side
   `vram_floor_givebacks` counter (`serve/engine_stats.py:178`, `:293`). No unit test was added beside the
   policy tests: `engines/qfn/src/core/park_policy_test.cpp` was last touched by `3b4cae905` (a base
   ancestor) and still pins the OPPOSITE rule at `:125` - "the host is out of RAM, the pinned tier gives no
   calm". That test was compiled standalone (`g++ 14.2 -std=c++20 -I engines/qfn/include`, binary in
   `scratch/`) and run: 56 checks passed - the unchanged base rules are green, and the plan's new
   give-way-order test simply is not there.
4. **Step 3 (PLAN:20-21, HIP + CUDA) is absent.** Nothing changed, so nothing was built: `scratch/` holds
   only `card-test-lost-read.sh`, a tracked P124b card test (`90e807a79`); no sm_75 build dir, no HIP
   syntax check.
5. **The defect the plan targets stands unchanged at HEAD** (all anchors re-verified this round):
   - The ~1 Hz RAM-pressure tick `park_tick` (`engines/qfn/src/program/generate.cpp:19018-19104`) still runs
     memory sample -> pooled park buffers back to the OS (`:19056-19065`) -> `pk::plan` / `pk::release`
     dropping parked conversations (`:19067-19102`). The pinned expert tier is only ever CREDITED out of the
     shortage, never given way (`:19031-19040`), and the drop's own line still self-diagnoses the card's
     complaint - "P124x: the host is out of RAM, the engine's own pinned tier gives no calm"
     (`:19083-19086`), followed by the card log's exact shape "dropped N tokens (...), on disk: no (...)"
     at `:19095-19097`.
   - PLAN rung 2's precondition (a parked conversation leaves RAM only once its session file is complete)
     remains unenforced on the pressure path: a not-on-disk entry can be dropped unsaved - the `u`/disk
     string "no - dropped unsaved: the next turn reads its prompt again" at `:19075`.
   - PLAN rung 1's primitive exists but is wired only to the K/V host-grow caller: the coldest-first unpin
     `FileExpertSource::relieve_ram` (`engines/qfn/src/core/expert_source.cpp:3507-3605`, API
     `engines/qfn/include/strata/core/expert_source.hpp:231`, `:925`) with its "coldest experts handed back"
     line at `:3600-3602` is reached only through the `host_relief` callback installed at
     `engines/qfn/src/program/generate.cpp:6909-6922`, whose only call sites are
     `engines/qfn/src/core/layer.cpp:1022` (`host_make_room`), `:1052` and `:1129` (the `qsa_host_grow`
     retries) - a failed/forecast K/V pin, not RAM pressure. Nothing in `park_tick` calls it, no minimum
     expert-tier floor exists, and nothing ever re-pins when RAM frees (rung 3): `pin_cache_complement` is
     one-shot ("the cache complement is already pinned", `engines/qfn/src/core/expert_source.cpp:3614`).

## The brief's checks, against this diff

- **Feature OFF byte-identical**: the diff changes no code, so trivially true. For the redo it becomes
  meaningful: rungs 1-3 must sit behind a default-off knob that leaves the `park_tick` path
  (`generate.cpp:19018-19104`) byte-for-byte as it runs today.
- **Locks / threads / stdout**: nothing to check now. For the redo: `park_tick` runs on the serve thread
  about once a second (`generate.cpp:19013-19021`) and prints whole-line single writes only (the
  `INFO sess_event=dropped` `printf`+`fflush` at `:19098-19101`); `relieve_ram` takes
  `complement_mu_` for phase 1 and sleeps the grace window only AFTER releasing it
  (`expert_source.cpp:3541-3583`, `:3590-3599`), and today runs serialized under `layer.cpp`'s
  `g_host_mu` (`:1031`, `:1009-1012` comment). A pressure-tick caller must therefore call the relief
  WITHOUT holding `g_host_mu` (nested acquisition of that non-reentrant mutex by a concurrent
  `qsa_host_grow` would deadlock) and must not call it while any `complement_mu_` writer is in flight; the
  two plan-mandated log lines stay single whole-line `fprintf`s.
- **Generated file**: `serve/qfn_engine.py` and its source `engines/qfn/serve/server.py` are both untouched
  (last commit `476ef3dc2`, an ancestor of the base) - `tools/saguaro/extract_qfn_engine.py` owed nothing.
- **Tests that really exercise the change**: none exist (finding 3). Nothing runnable by the plan was
  skipped: PLAN:19 describes the NEW test (not yet written), PLAN:22 forbids the full suite/servers/GPUs,
  and `tools/card_tests/park.sh` (PLAN:23-24) is the manager's after-merge card test. The existing
  `park_policy_test` was run only as a base sanity check (56 OK, finding 3).
- **No paths outside the repo, no secrets**: the diff is one markdown report; no secrets in it.

## Process note

`REVIEW-RESULT.md` is gitignored (`info/exclude:42` in the common git dir); the previous round force-added
it and this round's file is committed the same way, alone.

## What the redo owes, in the plan's order

Step 1's REPORT as a committed file with the file:line trace (anchors above re-verified: pressure check and
drop decision `generate.cpp:19018-19104`; tier sizing/pin `expert_source.cpp:3607` `pin_cache_complement`
with the `--resident-budget-gib` handling `:3671-:3819`, the ready line `:4276`; P125q's mlock tail
`engines/qfn/src/platform/memory.cpp` `lock_resident`/`lock_resident_ranges` `:24`/`:63`, the note text
`:189`, `:206`; runtime-safe unpin and its in-flight cautions `expert_source.cpp:3494-3605`); step 2's
give-way order 1)-3) behind a default-off env, the two plan log lines, a configurable expert-RAM floor, a
rate-limited regrow never while pressed, and a CPU-only policy unit test registered beside
`park_policy_test` (which at `:125` must gain the new order, not keep asserting "gives no calm" for the
pressure drop while a coldest-first rung stands unexercised); step 3's CUDA sm_75 build in a NEW `scratch/`
dir plus the HIP syntax check; the extractor re-run only if `engines/qfn/serve/server.py` changes. Commit
after each step - this branch needs its first real commits.
