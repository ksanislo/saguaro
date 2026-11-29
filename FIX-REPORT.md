# FIX-REPORT - P125y card batch 3 (manager, mortar 9070 XT 16 GB / 96 GB RAM, HIP) -> what changed

Reviewed finding: `REVIEW-RESULT.md` (round: card batch 3, logs `ref/card-mortar-c3/`).
One FIX-FIRST, no nits listed. Each fix is its own commit; tests run one at a time; engine rebuilt
in the NEW dir `scratch/p125y-c3-build` (CUDA sm_75). No GPU runs, no servers started.

## FIX-FIRST 1 - "the expert RAM tier did NOT give way first" (the branch's goal, not met)

**What the engine log actually shows** (the review's find-requests, answered):

- *Did the give-back path run?* **Yes** - 15 logged rounds from 00:23:37 to 00:24:51
  ("expert RAM tier gives back N GiB (coldest K experts) for RAM pressure"), and the **order held**:
  the tier went 68.00 -> 0.00 GiB *before* the first drop; the drop only came after the tier hit zero.
- *What did it ask and what did it get?* It asked the raw shortfall (~2.4-5.7 GiB a tick: the 16 GiB
  floor less `available`, plus an eighth) and claimed to get all of it. It got **nothing**: across the
  window where the tier "gave" 68 GiB, the host's free RAM never left 12.3-15.9 GiB, swap kept growing
  (1.3 -> 2.4 GiB) and one decode logged 18 591 major faults - the kernel was still starving the whole
  time. `MADV_DONTNEED` is a request, and the HIP box's driver-registered pages survived the zap; the
  per-round unregister/re-register cycle kept the pin alive. `gave` counted bytes *advised*.
- *Why the drop decision came first?* It did not come first - but it came, because (a) the give-way was
  fake and its counted bytes were fed to `park::plan` as `pending_bytes`, and (b) the **"no calm"
  condition** held forever: 1.3-2.4 GiB of swap over the 256 MiB bar voided the `own_pinned` credit from
  the engine's *first* tick - swap its own 68 GiB load created, which even *drained* 1.4 -> 1.3 GiB
  between rounds, and which a resident-RAM box can never drain; and (c) since the credit is the tier's
  *live bytes*, every fake round cut the credit further: the calm the rule demands could not come back
  by construction. (d) `keep_unsaved` was on (the session folder) and did stop the unsaved drops - but 5
  of the 7 releases were `write_drop`, logging exactly what PLAN-p125y 2 forbids: "on disk: no (its
  session file is written now...)". The decode also fell 28.8 -> 4.2 tok/s as the tier was stripped.

### Fix 1 (commit 74aeecd34) - the "no calm" rule reads MOVEMENT, not the swap level

`park::Memory::swap_recent` (pswpin+pswpout bytes since the previous sample; `host_swap_io_bytes()`
reads `/proc/vmstat` on Linux, nullopt elsewhere and on the first sample, where the rule stays exactly
P124x) and `park::Limits::swap_io_bytes` (`SAGUARO_PARK_SWAP_IO_MIB`, default 128 MiB a sample: above
mortar c3's file-thrashing leak (~30 MiB/s while its 68 GiB tier loads and 100K parks churn; its worst
round leaked ~24 MiB/s), under every real storm - PLAN-p124x: GBs a minute with 100k+ major faults;
0: any movement is a storm). `swap_high`: over the level bar AND moving over the io bar. A swap that
only sits there keeps the credit - on the c3 machine state (13 GiB free behind a 70 GiB credit) that
means `pressure_need` = 0: no give-way storm, no "no calm" drop line, the parks stay - which is exactly
the bar. park_tick samples the counters between its 1 s reads.
Tests: `giveback_policy_test` 28 PASS (6 new, pinned on mortar's figures), `park_policy_test` 56 PASS
unchanged (no `swap_recent`: the level rule, exactly as P124x pinned it).

### Fix 2 (commit 1f81a2392) - the give-way is measured against the HOST

`giveback::give_was_answered` (pure): a round claiming N bytes is answered when the next sample shows
available RAM up by >= N/4 (a quarter, not all - the returning RAM is shared with every other hand, and
the check guards against a give-way that answers *nothing*, not against noise; `mincore`-style page
probes were rejected deliberately: a GUP-pinned page leaves the page tables when madvise zaps it while
its physical page stays charged to the driver, so mincore would have certified the very lie c3 shows).
park_tick arms a claim after each give round (>= 1 GiB), verifies it on the next tick, and after two
unanswered rounds in a row logs "WARNING: the expert RAM tier give-way handed back no RAM ... the host
keeps those pages pinned - not asking the tier again while this pressure lasts" and stops asking for
that storm (a calm tick re-arms). The tier can no longer be stripped to zero on bytes that never came -
which also stops the fake rounds from cutting the live-byte credit that decides "calm".
Tests: `giveback_policy_test` 34 PASS (6 new: the quarter bar, a round largely consumed still answered,
mortar's 12.4 -> 12.7 GiB never answers a 5 GiB round, a falling reading answers nothing).

### Fix 3 (commit 5f91ad6bb) - "only once its session file is complete" made literal

`park::Do::write`: with `keep_unsaved` and a folder, an unwritten entry's file is queued and expedited
and the entry **keeps its RAM**; a later tick - when `SessionDir::saved` reports the file complete -
performs the ordinary on-disk drop. `park::release` executes it (queue only if `Saved::no`, expedite
that image, release nothing, log nothing - the card test's release grep stays silent). Without the
flag nothing moves (`write_drop` and the hard-floor `drop_unsaved` stand, `park_policy_test` as
written). "on disk: no" is now unreachable with a folder: every release line says "on disk: yes".
Tests: `giveback_policy_test` 37 PASS (the keep_unsaved pins read `2q`; the file-complete tick releases
oldest-first; the budget and idle paths queue instead of releasing); `park_policy_test` 56 PASS
unchanged. `park_release_test` compiles clean (not run - not plan-named).

**The bar, on these fixes:** under the c3 pressure the credit holds (fix 1) so nothing is asked and no
park is released; under a *moving-swap* storm the tier shrinks with its log lines and its bytes are
credited only when the host proves they came back (fix 1's gate + fix 2); a park that must still go
goes with a complete file (fix 3), and unsaved drops stay impossible with a folder (already pinned,
unchanged).

## Not changed - why

- **`relieve_ram_floor`'s byte counting**: left as bytes-discarded (P124e r2 finding-9 semantics for
  its K/V-grow caller); the *host-side* truth is now enforced one layer up where the host's reading
  lives (fix 2), which covers every backing (registered, mlocked, driver-refuses-to-unpin) without
  pretending the engine can audit the driver's pins.
- **HIP syntax check**: `tools/hip_syntax_check.py` needs a ROCm clang and this host has none (the
  plan's own step 3 records the same gap). Mitigations run here: `check_hip_compat.py` passes (every
  CUDA name the HIP build compiles has a mapping - this fix adds no new CUDA API calls at all), the
  new code is platform-guarded (`/proc` reading Linux-only, macOS keeps its pressure-gated swap rule
  and takes the level-only path with `swap_recent` nullopt), and the whole engine + tests compile in
  the sm_75 build.
- **`park_policy_test`'s 56 checks**: untouched (the pinned P124a/P124x rules hold when no activity
  reading is supplied); **`serve/qfn_engine.py`**: untouched and no extractor run - the new lines are
  engine stderr only, no `sess_event` field, INFO token or drop-message format changed.
- **Card tests**: not run (no GPU, no servers, per the brief). The next card run on mortar (96 GB) and
  Paul's box (31 GB) is the acceptance test for fix 1 + fix 2 together.

## Verification (this session)

- `giveback_policy_test`: 37 PASS standalone (g++ 14.2 -std=c++20) and PASS in the new build's CTest;
  `park_policy_test`: 56 PASS standalone and in CTest - run one at a time, the plan's two modules only.
- `tools/qfn/build.sh` fresh dir `scratch/p125y-c3-build`: **QFN BUILD OK 5f91ad6bb** (CUDA sm_75,
  `QFN_TARGETS=strata`, ggml at `../strata-main/third_party/llama.cpp`).
- `generate.cpp` / `conversation_memory.cpp` compile clean (the one warning is the pre-existing 16348).
- `tools/check_hip_compat.py`: hip_compat green (no unmapped CUDA name, no inline PTX).
