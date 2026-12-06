# REPORT-bl31: QFN gives host RAM back in stages when the machine runs short while serving

PLAN-bl31-qfn-ram-pressure.md (QEngine survey idea 2, part 2 of 2), role: coder. Base: saguaro/dev at
d9c95b3bc. Three commits, one per plan step, plus this report:

| commit | step |
|---|---|
| 9c765bf8b | step 1: the monitor thread + the pure stage decision + its unit test (+ SURVEY.md) |
| 2f623acc5 | step 2: the stages act (hold / drop / shrink / return) + SAGUARO_RAM_PRESSURE + SETTINGS.md row + the stage-action tests |
| 2bd544499 | step 3: /metrics' `saguaro_ram_pressure_stage` gauge + its serve-side tests |
| (this one) | the report |

Why (the plan's words): Saguaro runs on home PCs (mortar is a gaming PC); a game growing after load = swap
stalls ("every rank stalled 51.6 s in a launch"). Today nothing senses pressure at runtime - the engine had
the static half (setup sizes the RAM tier from a boot-time reading) and P124x/P125y's park tick's own
pressure rules, but no staged, logged give-back of its own.

## What changed

### Step 1 - sensing and the decision (9c765bf8b)

- **`engines/qfn/include/strata/core/host_pressure.hpp` (new)** - the sensing and decision half, host-only:
  - `PressureSample { psi_some10, available, pswpin, pswpin_prev }` - every term optional; unreadable is
    unknown (nullopt), never zero.
  - The bars, as the plan names them: `kPsiBar = 10.0` (PSI some avg10 over it), `kAvailableFloorBytes =
    2 GiB` (MemAvailable under it), `kCalmStageSeconds = 30.0`, `kMaxStage = 4`.
  - `pressure_now(sample)` - a pressure sample: PSI > 10, or MemAvailable < 2 GiB, or pswpin RISING (a level
    that only sits there is a past storm's residue - P125y c3's lesson, the same reading park_policy's
    swap_high uses). The signals are independent: with `/proc/pressure` missing (WSL1, old kernels) the PSI
    term drops out and MemAvailable - and pswpin where `/proc/vmstat` reads - decide; the plan's "MemAvailable
    only" case is the one where `/proc/vmstat` is unreadable too. With all three unreadable: false (unknown is
    not pressure).
  - `pressure_stage(sample, prev_stage, calm_s) -> 0..4` - the pure decision the plan names: a pressure
    sample enters ONE stage (capped at 4; the monitor runs at 1 Hz, so sustained pressure climbs 0->4 in 4 s),
    calm backs off one stage per 30 s (`calm_s` is the seconds since the last pressure sample or the last
    stage change - the caller restarts its calm clock on both, so the rate holds exactly); anything else
    holds. `prev_stage` is clamped into 0..4 first.
  - `read_pswpin(path)` - `/proc/vmstat`'s pswpin (pages swapped in since boot); nullopt when the file or the
    key is not there, on a truncated line, or on a value that would wrap uint64. The plan's "swap-in from
    /proc/vmstat pswpin" - pswpin alone, not P125y's pswpin+pswpout sum (the plan names pswpin; rising is the
    signal either way).
  - The readers are this tree's own, as the survey's idea prescribes (MIT on both sides, no QEngine code
    copied, so no notice travels): MemAvailable through `detail::host_available_memory` - the reader at
    expert_source.cpp:396-410 the plan names to reuse (the same one the resident tier is sized by, cgroup
    limits included) - and PSI through the park tick's own parser (`park::psi_some10`).
- **`engines/qfn/src/program/generate.cpp`** -
  - :11272 - `SAGUARO_RAM_PRESSURE` read (default on; `=0` off, the plan's switch) and the serve-scope state:
    `rp_stage` (atomic, published by the monitor), the monitor's own `rp_prev_stage` / `rp_pswpin_prev` /
    `rp_calm` / `rp_what[]` (they live here, past `VramLive::stop()`'s wait at the teardown, because the beat
    they run on is detached - the block after READY only starts it).
  - :14072 - the monitor thread, right after READY: a 1 Hz host-only beat on `VramLive::beat`'s pattern (the
    engine's watchdog-thread pattern; stopped by the same `VramLive::stop()` at the teardown, :26154). Each
    tick: reads `/proc/pressure/memory` (psi_some10), `host_available_memory` (MemAvailable), `read_pswpin`
    (swap-in), runs `pressure_stage`, and on a stage change: one stderr line naming the stage, the hot signals
    and what the stage does, plus `INFO ram_pressure_stage=N` on stdout (change only, as `park_pinned_mib`'s -
    the W2 precedent). It never touches the device. `INFO ram_pressure_stage=0` goes out once at the start, so
    `/metrics` always carries the gauge while the switch is on.
- **`engines/qfn/src/core/host_pressure_test.cpp` (new)** + CMake registration in the
  SAGUARO_BUILD_CONVERSATION_TESTS block (with giveback_policy_test and its neighbours: CPU-only, no GPU).
- **`SURVEY.md`** - the k5 QEngine survey (REPORT-k5-qengine-survey.md, commit 68d33f147 in this repo's own
  history) copied in verbatim as the plan's reference; the plan's source path is outside the worktree and the
  run rules refuse it (the same reading qe1/qe3/qe4/qe5/qe6/qe7's steps took). Idea 2 is this task's.

### Step 2 - the stages act (2f623acc5)

The serve loop acts on the published stage; the monitor only senses and decides (the stage actions touch
serve-thread-owned state - the conversation cache has no lock, the tier's relief needs the quiet-engine
guards - and the plan's monitor is host-only).

- **`engines/qfn/src/program/generate.cpp`** -
  - :20304 - `rp_applied` (the highest stage whose one-shot action has run since the stage last went below it;
    a backed-off stage fires its action again on re-entry) and `ram_pressure_tick`, called from park_tick
    (:20407) after its busy check and 1 s gate. park_tick's gate was reordered so the stage machine runs with
    or without the conversation cache (before: `!conversations.enabled()` returned first; now: busy, 1 s gate,
    stage tick, then the cache's own switch - the stage machine's stages 3/4 do not need the cache).
  - Stage 1 (level): `conversations.set_hold_growth(stage >= 1)` - one line when the hold lands.
  - Stage 2 (one-shot): the oldest on-disk park leaves RAM - `park::entries_of`'s first entry that is
    `on_disk && !keep && !paused`, dropped through `ConversationCache::drop` (which also refuses pinned and
    guarded entries); its session file holds it, the next turn restores it from disk. Without `--session-dir`
    the stage is REFUSED, the line saying so (the plan's "else refuse the stage"); with a folder but nothing
    on disk yet (a write in flight), the line says nothing was dropped. One drop per entry, by design: the
    escalation to stages 3/4 adds the other levers, and the existing P125y release (which drops as many parks
    as its shortfall needs) still runs at its own thresholds beside this.
  - Stage 3 (one-shot): the PLE row cache shrinks - halved to a 65536-row floor (~5.6 MiB of IQ4_NL rows),
    one line with the before/after rows and the MiB going back to the OS; `--ple-io mmap/ram`, no table, or
    already at the floor: the line says there is nothing to shrink. The cache refills from reads up to the new
    bound (a cache, not the table: no read changes or fails - tested).
  - Stage 4 (one-shot, deferred while the engine is not quiet): the expert RAM tier returns its lent slots -
    `relieve_ram_floor(live - base, base, &kn, /*allow_unpin=*/false)` under the give-way's own quiet-engine
    guards (`!conc_serving && !in_prompt_read && !share_live && cy_held_n == 0 && !adm_active &&
    !pipe_inflight()`, the same set P125y's give-back uses - a relief device-syncs and its grace window covers
    the CPU lanes, so it waits for a quiet moment instead of stalling a decode; the next tick retries). The
    floor is the copy's new base: the experts the setup ranked resident are never trimmed, and the GPU-
    registered prefix is never unpinned here. The lent slots' experts read from the pack again - #1389's
    measured cost (expert_source.cpp:4525-4539: 18% uncovered cost 26% on a long prompt), which the plan names
    and the log line states. The calm's P125y take-back (`restore_resident`) re-reads the hottest of them back
    - the trims ride the same `complement_trims_` list, so the existing grow-back covers stage 4 with no new
    machinery.
- **`engines/qfn/include/strata/core/conversation_cache.hpp`** - the hold flag (stage 1):
  `set_hold_growth`/`hold_growth` (:326-327, an atomic - the serve loop sets it, put()/retain() read it, the
  same cross-thread shape as budget_live_), `put()` refuses while it stands (:636 - the caller spills the
  conversation to its session file or lets it go uncached, exactly as any other refusal), `retain()` passes
  while it stands (:374 - the K/V already retained stays; take_reuse_for still validates it against the
  conversation it is offered to).
- **`engines/qfn/include/strata/ngram/ple_reader.hpp` + `src/ngram/ple_reader.cpp`** - `shrink_cache(rows)`
  (:98): re-bounds and clears the RowCache under the reader's own lock discipline (the worker-thread arm and
  the caller's arm, as issue()/reset_stats() do); the old vectors go back to the OS (they sit far above the
  allocator's mmap threshold). False when there is no cache or `rows` is not smaller - growing back is not a
  thing (the reads refill it; the plan does not name a regrow, and none was added).
- **`engines/qfn/include/strata/kernels/ngram.hpp` + `src/kernels/ngram.cpp`** - `PleTable::row_cache_rows()`
  (:214) and `PleTable::shrink_row_cache(rows)` (Direct mode only, under the table's recursive mutex; Mmap
  mode has no row cache), plus `row_bytes()` for the log line's MiB.
- **`engines/qfn/include/strata/core/expert_source.hpp` + `src/core/expert_source.cpp`** - the stage-4 floor:
  `complement_base_bytes_` (member) and `resident_base_bytes()` (:801), recorded at pin time in
  `pin_cache_complement`: after the first complement plan it is the experts no GPU slot holds (the unbudgeted
  path's base - the lend rebuild adds the lend region's copies ON TOP of it), and under a budget it narrows to
  the RANKED set (the setup's `--resident-budget-gib` kept them by profile rank, hottest first at the arena's
  head - the lend loop below it and the split stages' regions sit above it). Reset in `close()` with the rest
  of the complement state. In the production path (the setup always sizes `--resident-budget-gib`,
  tools/qfn_fit.py's `resident_budget_gib`) the lend region is the arena's TAIL, so relieve_ram_floor's
  coldest-first (highest-offset-first) trim takes the lent slots first and the floor stops it at the ranked
  set - "never the experts the setup ranked resident" holds exactly. The unbudgeted path interleaves the lend
  pairs with the base ones (index order): there the floor still guarantees the base TOTAL is never trimmed
  below, but the trim order is offset order - documented in the code, priced in Open questions below.
- **`docs/SETTINGS.md`** :2272 - the `SAGUARO_RAM_PRESSURE` row (the plan's "SETTINGS.md row": default on,
  `=0` off, the signals, the four stages, the calm rule, the /metrics name, "The same tokens" - memory
  placement only).
- **`tools/test_settings_doc.py`** :100 - `SAGUARO_RAM_PRESSURE` into ENGINE_CHECKED (the Qwen section), so
  the checked list guards the new row's presence.
- **`engines/qfn/src/core/host_pressure_test.cpp`** - the stage-action tests, extended in the same module
  (84 checks now): the plan's "a stage-action test on a CPU-only fake cache if the cache class allows" - the
  cache classes ALLOW (ConversationCache is header-only CPU; PleReader is CPU and a temp file), so no fake was
  needed and none was written: stage 1's hold refusing parks and retains and lifting with the stage; stage 2's
  selector shape on the cache's own list (the oldest on-disk, not-kept entry drops - park 2 over the
  not-on-disk park 1 - and the pinned entry is refused; a cache with no on-disk entry offers no victim, the
  serve loop's refusal line); stage 3's shrink on a synthetic table (ple_reader_test's own shape): the bound
  and the size, the cleared cache, the same-size and grow refusals, the same bytes coming back after the
  shrink, the refill up to the new bound, on BOTH lock arms (worker-thread and caller's), exit 77 where a box
  has no direct reads (the stress test's own convention). Stage 4's relief needs a pinned complement
  (cudaHostAlloc, a device sync) - it is NOT testable CPU-only, and is listed for the manager below (the
  plan's "else document why not").

### Step 3 - /metrics (2bd544499)

- **`serve/server.py`** :5982-5992 - the `saguaro_ram_pressure_stage` gauge in `/metrics/prometheus`, read
  from the engine's folded INFO facts (the plan's "serve/server.py reads engine lines; follow an existing
  INFO-line metric" - the W2 `park_pinned_mib` precedent). The JSON `/metrics` engine section carries
  `ram_pressure_stage` under the same name with NO server change owed: both INFO-folding paths (the
  standalone driver's pump, serve/qfn_engine.py:1179-1188, and the shared server's `_VlenLines`,
  serve/server.py:11123) fold any `INFO k=v` after READY into `engine.info` generically, and `metrics()`
  spreads `engine.info` into the engine section. Absent while the engine says nothing (an older build, or
  SAGUARO_RAM_PRESSURE=0) - the W2 rule ("an engine that says nothing reports nothing").
- **`serve/test_park_budget.py`** - the new `RamPressureStage` class (4 tests) beside `ParkRamFacts` (the
  module that covers exactly this INFO-line-metric flow, which the plan says to follow): the INFO fold
  updating in place and never reaching a request's line, `/metrics`' engine section carrying the stage, the
  Prometheus gauge's TYPE and value lines, and the says-nothing case.
- No change to serve/qfn_engine.py: its pump already folds the new key generically (see above). The run
  instructions named `engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py` - neither exists
  in this tree: commit 3b064de7d ("QFN: serve/qfn_engine.py is the source; delete Strata's dead server")
  deleted both and made serve/qfn_engine.py the source, edited directly (its own header says so). Nothing in
  step 3 needed the driver edited, so the question did not arise.

## Files changed

Step 1 (9c765bf8b): SURVEY.md (new), engines/qfn/include/strata/core/host_pressure.hpp (new),
engines/qfn/src/core/host_pressure_test.cpp (new), engines/qfn/CMakeLists.txt,
engines/qfn/src/program/generate.cpp.

Step 2 (2f623acc5): docs/SETTINGS.md, engines/qfn/CMakeLists.txt,
engines/qfn/include/strata/core/conversation_cache.hpp, engines/qfn/include/strata/core/expert_source.hpp,
engines/qfn/include/strata/kernels/ngram.hpp, engines/qfn/include/strata/ngram/ple_reader.hpp,
engines/qfn/src/core/expert_source.cpp, engines/qfn/src/core/host_pressure_test.cpp,
engines/qfn/src/kernels/ngram.cpp, engines/qfn/src/ngram/ple_reader.cpp,
engines/qfn/src/program/generate.cpp, tools/test_settings_doc.py.

Step 3 (2bd544499): serve/server.py, serve/test_park_budget.py.

This report (force-added past the ambient REPORT-*.md exclude, the house way; the task asks for it committed):
REPORT-bl31-qfn-ram-pressure.md. PLAN-bl31-qfn-ram-pressure.md stays uncommitted (the plan's own rule).

## Tests run and their results (all CPU-only, no GPU touched)

Builds (the plan's "build only touched targets at nice -n 19"; mangonel, CUDA 13.1, sm_75):

- `cmake -S engines/qfn -B scratch/build-bl31 -DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DSAGUARO_BUILD_CONVERSATION_TESTS=ON ...` + `nice -n 19 cmake --build scratch/build-bl31 --target strata
  -j 20` - the engine (saguaro-qfn) and every library the touched sources live in (strata_engine:
  expert_source.cpp; strata_kernels: ngram.cpp, ple_reader.cpp; generate.cpp in the executable). BUILD OK
  after step 1 and after step 2; the only warning in the touched files is the pre-existing unused `w` at
  generate.cpp:17095 (present in the base build too); the expert_source.hpp "prefetch partially overridden"
  nvcc remarks are pre-existing (4 in the step-1 log as well).
- A light CPU-only configure (scratch/build-bl31-t, SAGUARO_NATIVE_EXPERTS=OFF) for the test target alone.

Test modules (one at a time, TMPDIR=scratch/tmp):

- `host_pressure_test` - **84 checks passed** (scratch/build-bl31-t and scratch/build-bl31, both OK): the
  decision's 40 (each signal's bar - > 10 not >= , < 2 GiB not <= , rising not sitting; enter one per sample;
  hold at 4; recover one per 30 s driven as the monitor drives it, 100 s of pressure + 125 s of calm -> 0 and
  + 100 s -> 1; the clamp; the no-PSI samples; read_pswpin's ok/none/missing/truncated/overflow/prefix cases)
  plus the stage actions' 44 (the hold, the oldest-on-disk selector, the PLE shrink on both lock arms).
- `tools/test_settings_doc.py` - **5 tests OK** (run because step 2 edited both the doc and its checker: the
  new row is covered, the checked list has no duplicate).
- `serve.test_park_budget` - **16 tests OK** (the module's 12 before + the 4 new RamPressureStage ones; run
  as the module covering the INFO-line-metric flow the plan's step 3 says to follow).

Exactness: the plan's "Exact (no token changes)" - every change is memory placement or policy (what leaves
RAM, when); no kernel, no accumulation order, no sampling path is touched. With SAGUARO_RAM_PRESSURE=0 the
monitor never starts and no INFO or action line exists at all; with no pressure the stage stays 0, no action
runs and the hold is off - the engine behaves exactly as before either way. A GPU parity run to confirm is
listed for the manager below.

## GPU tests left to the manager (none run here - the cards serve other work)

1. **The plan's card step - the mortar soak**: a QFN serve run with `--session-dir` and parked conversations,
   `stress-ng --vm` started MID-ANSWER; decode must keep going, and the stages must be logged: the monitor's
   stage lines ("RAM pressure stage N entered (...)" / "... after N s calm"), one action line per stage
   (stage 2's drop or refusal, stage 3's shrink, stage 4's return or "no lent slots above its resident
   floor"), `INFO ram_pressure_stage=N` on the stdout pipe, and `/metrics`' engine section +
   `/metrics/prometheus`'s `saguaro_ram_pressure_stage` following it. Then the calm's recovery: one stage per
   30 s back to 0, the hold lifting, and (with the tier trimmed) P125y's take-back re-reading the hottest
   experts.
2. **Stage 4 on a real resident-RAM config** (the part no CPU test can reach): with `--resident-budget-gib`
   (the setup's sizing) and a lend region, verify the return trims ONLY the lend region - the log line's
   GiB/experts against `resident_expert_stats` before/after, and the ranked set's bytes untouched
   (`resident_base_bytes()`); a long prompt after the trim reads slower by #1389's cost (expected, logged),
   and the answers are the same tokens.
3. **Parity**: the plan's "Exact (no token changes)" - one parity arm (e.g. the 113K needle or the standing
   parity harness) with SAGUARO_RAM_PRESSURE=1 vs =0, byte-identical answers.
4. **The off switch**: SAGUARO_RAM_PRESSURE=0 - no monitor thread, no `ram_pressure_stage` INFO, no action
   lines, `/metrics` without the gauge (the says-nothing rule).
5. **A no-PSI box if one is at hand** (WSL1 or an old kernel): the MemAvailable-only decision (the unit test
   covers the decision; a live check covers the reader's absence handling).

## Open questions

1. **bl30 was never merged.** The plan's base says "saguaro/dev + bl30 merged (needs its plan_host_ram
   order)", but the `saguaro/q1-bl30-qfn-ram-plan` branch carries no commits in this repo (created from dev,
   empty; `git log HEAD..saguaro/q1-bl30-qfn-ram-plan` is empty), and no `plan_host_ram` exists in the tree
   or its history. The stage machine therefore stands on its own. If bl30 lands later (a boot-time RAM
   planner with a priority order), two things to reconcile: bl31's stage order is cheapest-first
   (parks' hold and drop BEFORE the tier's lent slots), while P125y's give-way order is tier-first
   (ram_giveback_policy.hpp:1-15) - bl31's stage 4 is the stricter, lower-threshold lever beside P125y's, not
   a replacement; and a boot-time planner's sizing would feed the same `resident_base_bytes` floor.
2. **Stage 2 drops one on-disk park per entry** (the escalation to 3/4 adds the other levers; P125y's release
   still drops as many as its shortfall needs at its own thresholds). If the manager's soak shows the give-back
   too slow under a real storm, the stage-2 action can drop in a loop (the selector and the drop are tested;
   the loop is a one-line change).
3. **Stage 3 does not regrow the PLE row cache's bound on the calm** (the reads refill it up to the shrunk
   bound; the bound stays until the next start). The plan names no regrow; a symmetric regrow (restore the
   original `--ple-row-cache` on the way back down) is possible if the manager wants it.
4. **The unbudgeted lend path** (`--resident-experts` without `--resident-budget-gib`, which the setup never
   writes): the lend pairs interleave with the base ones in the arena (index order), so stage 4's coldest-
   first trim can take a high-offset BASE expert while lent ones stay - the floor still guarantees the base
   TOTAL never drops below, so the ranked residents survive in aggregate, but "never touched" is exact only
   in the budget path (production). Recording the lend pairs at pin time would make it exact there too; not
   done (the trim machinery is relieve_ram_floor's, and a new lend-pairs-aware relief was priced as too
   invasive for the guarantee it adds on a path no setup writes).
5. **The Monitor page does not show the stage yet** (the plan asked for /metrics only). W2's
   `park_pinned_mib` precedent (serve/web/monitor.js:723-750) is the small follow-up if the page should cry
   wolf on the stage too.
6. **Actions wait for park_tick during a long prompt read** (the monitor keeps sampling and logging the
   stages; the actions run at the next tick - the read path does not call park_tick). The card soak exercises
   the decode path, where park_tick runs per window (generate.cpp:25064's "a long solo reply" call and the
   batch/idle calls). If a mid-READ hog must act before the read ends, the read path needs a tick call - not
   done (the read path is the stall-sensitive one; the plan's card step is mid-answer).
7. **CHANGELOG**: not touched (the plan does not name it; the 1.3.4 unreleased section is the manager's call
   for this feature's line).

## Deviations from the run instructions (decided, carried on)

- The instructions' "never edit serve/qfn_engine.py: change engines/qfn/serve/server.py and run
  tools/saguaro/extract_qfn_engine.py" names two paths that no longer exist (deleted by 3b064de7d;
  serve/qfn_engine.py is the source, edited directly). Step 3 needed no driver change at all (the generic
  INFO fold carries the new key), so nothing was hand-edited there either way.
- The plan's "copy in as ./SURVEY.md" was carried out and committed with step 1 (the qe-branches' precedent
  under the same plan wording); "never commit REPORT/PLAN files" is read as this task's REPORT/PLAN - the
  report is committed per the task's explicit instruction (force-added past the exclude, the house way), the
  plan stays uncommitted.
- The plan's survey citations (scratch/qengine/src/host_pressure.h:1-25, docs/advanced.md:795-831) are
  QEngine's own paths, outside this worktree and unreadable under the run rules; the idea was taken from
  SURVEY.md's description of them (in the tree, committed) and restated from this tree's own readers, as the
  survey's other idea-steps did.