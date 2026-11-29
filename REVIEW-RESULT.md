# Code review (round 3) - P125y expert RAM tier gives back before a conversation is dropped

Reviewed `git diff 463c09b2682109c2e4ab6db1806a16e28c2bc31d..HEAD` (7 commits, steps 1-3 plus the
card-batch-3 fixes 74aeecd34/1f81a2392/5f91ad6bb) against `PLAN-p125y-expert-ram-giveback.md`,
`REPORT-p125y-expert-ram-giveback.md` and `FIX-REPORT.md`.

**MERGE-WITH-NITS** - the give-way order is implemented as the plan states it and the brief's checks are
green; one MEDIUM gap (the GPU registration never regrows after a deep give-away, so PLAN rung 3's
"re-pins hot experts" is only half true after that round) and three LOW findings, none a proven
correctness bug. The next card batch (mortar / Paul) is the gate for the runtime paths, as the plan says.

## Findings

### MEDIUM

1. **The GPU-registered prefix never grows back after a give-away that re-registered it smaller.**
   The unpin step remembers the old prefix in `complement_pin_pref_` (expert_source.cpp:3628), re-registers
   "the hottest share of what stays" - the trim frontier, which is below the old prefix once the trims have
   eaten into the registered region (`want = min(high, complement_pin_pref_)`) - and then CLEARS the memory
   of the old prefix on success (expert_source.cpp:3654-3666). The take-back's re-register only runs while
   `complement_pin_pref_ > 0` (expert_source.cpp:3792-3802), i.e. only for the driver-refused case. So after
   a deep give-away (exactly what the c3 card showed: the tier went to 0.00 GiB) a successful re-register
   pins only the bytes kept; `restore_resident` re-reads the hot experts into the arena and re-takes the
   working-set lock (expert_source.cpp:3757-3791) but nothing ever registers them again - a later give-away
   only re-remembers the SMALLER `complement_pin_limit_` (expert_source.cpp:3628), and the original share is
   not recorded anywhere. The machine runs with a permanently shrunken PCIe-read share (CPU-copied hot
   experts, #1250 mode) until restart - the opposite of PLAN rung 3 "the tier grows back (re-pins hot
   experts) when RAM is free again", and the same slow-decode symptom the card complained about. Reads stay
   CORRECT (`pinned()` answers per slot off offset+limit, expert_source.cpp:4984-4995); this is a
   performance regression. Fix shape: keep the ORIGINAL prefix (never overwrite the record until the tier is
   back at it), or retry `re_register_prefix` toward the pin-time limit once `live` has grown past the
   frontier. The card test on mortar will hit this path (its give-away reached the registered prefix).

### LOW

2. **The take-back has no quiet-engine guard, while its callee's contract says "engine quiet".**
   The give-way branch checks `!conc_serving && !in_prompt_read && !share_live && cy_held_n == 0 &&
   !adm_active && !pipe_inflight()` (generate.cpp:19164-19165); the take-back branch (generate.cpp:19119-
   19140) checks only calm RAM - yet `park_tick` is also called with windows in flight
   (`if (batch_on() || (piped && pipe_inflight())) ... park_tick();`, generate.cpp:19546-19548), and
   `restore_resident`'s header comment promises "only ever from its own thread while the engine is quiet
   (park_tick's quiet path): between windows" (expert_source.cpp:3720-3723). Current code makes it
   survivable - restore writes only kNoComplement places (expert_source.cpp:3759-3777), and the
   `cudaHostRegister` there can only fire in the unregistered state whose alias was nulled before any
   current window started (expert_source.cpp:3629-3633, 3795) - but a GiB-scale `cudaHostRegister`/`mlock`
   mid-pipeline is exactly what the give-way gate exists to avoid. Gate the re-register (or the whole
   take-back) on the give-way's guards, or fix the comment to say what is actually guaranteed.

3. **`complement_locked_` is grown with a plain `+=` in the take-back** (expert_source.cpp:3785) while the
   file's own rule for that counter is the `atomic_ref` store, because `locked_bytes()` is read lock-free
   ("the only writer ... the atomic_ref only makes the load-time/teardown reads race-free",
   expert_source.cpp:3595-3598). Same-thread writers are serialised under `complement_mu_`, so it is benign
   in practice, but it breaks the documented pattern; use the same `std::atomic_ref` store (or a plain store
   of a read-modified value via `atomic_ref`).

4. **Feature OFF: the knob pair disables the tier paths, but not all of P125y's behaviour changes.**
   `SAGUARO_EXPERT_TIER_STEP_GIB=0` + `SAGUARO_EXPERT_TIER_TAKE_GIB=0` switch the give-way/take-back off
   completely (`relieve_ram_floor(0)` returns at expert_source.cpp:3524; `tier_take_back_bytes` returns 0 on
   `regrow_bytes == 0`, ram_giveback_policy.hpp:71-72; the unregister is only reachable through the give
   loop), and with the tier not movable `park_tick` behaves as before. But two changes are not behind any
   knob: the P124x swap rule now reads MOVEMENT where the kernel exposes pswpin/pswpout
   (park_policy.hpp:134-138, sampled at generate.cpp:19084-19092 - the level-only P124x rule survives only
   on the first sample and off Linux), and with a session folder an unwritten entry under the hard floor
   stays as `Do::write` instead of ever being dropped unsaved (park_policy.hpp:193-198, set at
   generate.cpp:19198). Both are demanded by the plan (PLAN:9-12 "never 'on disk: no'") and were the c3
   FIX-FIRST asks, so this is a manager note, not a blocker: there is no env under which the tree behaves
   byte-identically to the base, and `SAGUARO_PARK_SWAP_IO_MIB=0` means "any movement is a storm", not
   "restore the level rule".

### Nits

- The startup line still advertises "unsaved ones only under %lld MiB" (generate.cpp:10944) - untrue with
  a folder now, where an unsaved park never leaves RAM.
- expert_source.cpp:3792-3794: the comment says the prefix goes back "once the tier has grown at least to
  it (no hole below it)", but the test is the max live END (expert_source.cpp:3796-3800); a registration
  over a still-trimmed hole pins zero pages - harmless (`pinned()` answers per slot) but the comment
  promises more than the code checks.
- The give-way log block has stray single-space indentation (generate.cpp:19182-19190).
- Accounting asymmetry by design (recorded in FIX-REPORT "Not changed"): a give counts page-discarded
  bytes (expert_source.cpp:3604), a take counts whole blobs (`got += t.len`, expert_source.cpp:3790), so
  the log's "takes back N GiB" can exceed what the matching give logged for the same experts.

## The brief's checks

- **Correctness bugs**: none found in the new paths. The delicate ones were walked through: a relief
  snapshot can never name a place the take-back is republishing (the publish is under `complement_mu_`,
  expert_source.cpp:3770-3777, and a relief's phase-2 discards only runs it SNAPSHOT-ed live), so no
  restored bytes can be zeroed; the adaptive tier only adopts LIVE places (`at != kNoComplement` under the
  lock, expert_source.cpp:4684-4690, 4735-4743), which is the invariant `restore_resident`'s
  copy-outside/flip-inside split relies on (expert_source.cpp:3728-3729); duplicate trim records are
  impossible (give skips flipped slots, expert_source.cpp:3613); the unregister-failure path restores
  registered/limit/partial/alias and keeps `close()` able to un-register (expert_source.cpp:3637-3652);
  `close()` and a re-pin clear all new state (expert_source.cpp:1597-1600, 4474-4478); `plan()`'s
  `Do::write` never appears in `Released`, so the drop-log loop and the `sess_event=dropped` INFO line are
  unchanged (generate.cpp:19204-19209); with a folder "on disk: no" is unreachable (keep_unsaved set iff
  can_write, generate.cpp:19198, park_policy.hpp:193-197).
- **Behaviour with the feature OFF**: see LOW 4 - tier paths fully knob-off; the two plan-mandated rule
  changes stay on by design.
- **Locks / threads / stdout**: no nested acquisition anywhere new - `park_tick` runs on the serve thread
  holding no mutex (call sites generate.cpp:19548, 19578, 23378; `g_host_mu` appears zero times in
  generate.cpp), `complement_mu_` is taken in sequential single scopes (expert_source.cpp:3558-3667,
  3743-3746, 3759-3765, 3770-3791, 3794-3801), `re_register_prefix`/`give`/`trim` take nothing (their
  callers hold it), `ram_queued` (`ram_mu_`, expert_source.cpp:4777-4782) and `copy_from_files` are called
  OUTSIDE the complement lock (expert_source.cpp:3768-3769), and the K/V-grow relief path is untouched
  (still `relieve_ram` via the handler, generate.cpp:6910-6919). All new log lines are single whole-line
  `fprintf(stderr,...)` writes (generate.cpp:19112-19115, 19133-19137, 19182-19187); the INFO/sess_event
  stdout writer is byte-identical, and `ConvCacheLog`'s regexes (engines/qfn/serve/server.py:836-840)
  cannot match the new stderr lines.
- **Generated file**: `serve/qfn_engine.py` AND `engines/qfn/serve/server.py` are untouched across
  `463c09b2..HEAD` (empty `git log` range), and the new lines are stderr-only - `tools/saguaro/extract_qfn_engine.py`
  owed nothing. Verified by hand, not just by the report's claim.
- **Tests that really exercise the change**: ran the plan's two modules, one at a time, fresh g++ 14.2
  `-std=c++20 -I engines/qfn/include` builds in `scratch/`: **giveback_policy_test: 37 checks passed**,
  **park_policy_test: 56 checks passed** (unchanged - its only edit is `said()` learning the `q` marker,
  and `Do::write` is unreachable without the default-off flag, park_policy.hpp:193-205). They pin the new
  arithmetic directly: the order end-to-end through `park::plan`, the hard-floor `Do::write` vs the old
  `2u`, the mortar c3 figures behind the swap-MOVEMENT bar, and the quarter-of-a-claim answer bar. The
  CMake+ctest registration is beside `park_policy_test` (engines/qfn/CMakeLists.txt:173-177), and the
  coder's `scratch/p125y-c3-build` binaries re-run green too. The give-way/unregister/restore EXECUTION
  paths stay card-test material per PLAN:23-24; no server or GPU was run here.
- **HIP/CUDA (step 3)**: every CUDA name the diff adds is mapped in
  `include/strata/platform/hip_compat/strata_hip.h` - `cudaHostRegister/cudaHostUnregister/
  cudaHostGetDevicePointer` :128-130 (hipHostUnregister at :129), `cudaHostRegisterMapped|Portable` :59-60,
  `cudaSuccess` :28, `cudaGetLastError` :82. The sm_75 build the report claims exists and is clean
  (`scratch/p125y-c3-build.build.log` ends 180/180, `saguaro-qfn` linked). The clang HIP sweep could not
  run on this host (no ROCm) - the plan's own recorded gap.
- **No paths outside the repo, no secrets**: the code reads only `/proc/meminfo`, `/proc/vmstat`,
  `/proc/pressure/memory`; the diff's only absolute paths are the pre-existing `/opt/rocm` tool default in
  report prose; nothing secret.
- **Process**: one commit per plan step/fix, each commit message carrying its own test record; REPORT and
  FIX-REPORT match the diff (37/56 checks, 180/180 build, hip map) in every particular checked.

## Process note

`REVIEW-RESULT.md` is excluded via the common git dir's `info/exclude`; it is already tracked from the
prior rounds, so this file is committed alone, as in `2ced907cd` / `3d87749a2`.
