# p3-delete-engine-refusals-2 - REPORT

**Base:** `p3-grow-path` (`f92329d0b`, the round-4 review tip). **Job:** `PLAN-p3-delete-engine-refusals-2.md` - rows
1/2/3/4/6/7 of the re-filed `p3-delete-engine-refusals`, now that grow-path's Broker (the admission wait, the
working-minimum give, the rank-7 staging seat) has landed. **Role:** coder. **CPU only** - no GPU, no engine build or
run, no `nvidia-smi`, no CUDA/HIP binaries. **Governing constraint** (ref/PLAN-p3-delete-engine-refusals.md:4,
inherited by this plan's "Same checks"): *delete only what the P3 paths have replaced; nothing new.*

**Landed - two commits, named paths, plain messages, no attribution:**
- `76a393482` - row 1: the slot budget is no longer an env read (`SAGUARO_ELASTIC_SLOTS_MIB`).
- `3b0c401b8` - rows 2/3/4: the admission memory refusal is a wait marked `solo`, not a refusal.

Rows 6 and 7 are **disclosed, not landed** - see their sections; neither is a deletion this job can make safely or
alone, and both are owned or unblocked by jobs that have not landed.

## The deleted list (file:line on base `f92329d0b`)

| Row | What | Where (base) | Status |
|---|---|---|---|
| 1 | `elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB", 1024)` slot-budget reads -> the compiled `1024 << 20` default the env carried | generate.cpp:7721, :17718 | deleted `76a393482` |
| 1 | doc comment naming the env as the budget source | generate.cpp:299 | reworded `76a393482` |
| 1 | REVIEW catalog entry `"SAGUARO_ELASTIC_SLOTS_MIB": 'inert: no batch slots'` | tools/test_repeatable_switches.py:65 | deleted `76a393482` |
| 2 | `give_floor` (the staging ring's floor) and its ~20 uses | generate.cpp:17591 + uses | **not deleted** - Row 2 below |
| 3 | `give_tail` lambda + its dedicated comment | generate.cpp:18842-18856 | deleted `3b0c401b8` |
| 4 | `slot_admit_fit`'s three-way memory refusal -> one neutral line | generate.cpp:19169-19177 | deleted `3b0c401b8` |
| 4 | `slot_grow_or_end`'s once-per-wait stderr detail (reworded off the refusal wording and the deleted env name; the wait is unchanged) | generate.cpp:19333-19336 | reworded `3b0c401b8` |
| 4 | `no_room`'s BRA `ram`/`solo` classifier -> always `solo` | generate.cpp:22485 | deleted `3b0c401b8` |
| 4 | `adm_ram` declaration | generate.cpp:30021 | deleted `3b0c401b8` |
| 4 | takeover-branch classifiers `adm_ram = se.rfind("no RAM is left"...)` -> `adm_solo` on the neutral prefix | generate.cpp:30053, :30058 | deleted `3b0c401b8` |
| 4 | serial classifier's three memory matches -> `adm_solo` on the neutral prefix; the stderr detail's `no VRAM`/`slot budget` ternary | generate.cpp:30067-30074 | deleted `3b0c401b8` |
| 4 | BADM `adm_ram ? " ram" : adm_solo ? " solo"` -> `adm_solo ? " solo"`, and its comment | generate.cpp:30313-30319 | deleted `3b0c401b8` |
| 6 | `slot_end(b, "vram", true)` (YaRN move), `slot_end(b, "vram", false)` (`end_slots_vram`), `finish = vram ? "vram" : "ram"` (the solo one-shot) | generate.cpp:19591, :20269, :29330 | **disclosed, not landed** - Row 6 below |

## Row 1 - the slot budget is no longer an env read (done)

The two load-time sizing sites read the per-card slot budget from `SAGUARO_ELASTIC_SLOTS_MIB`. Both now use the
env's own default as a compiled figure: `std::min<uint64_t>((uint64_t) 1024 << 20, reserved)`. The deleted name is
gone from the engine entirely (row 7's env-read clause for row 1), and `tools/test_repeatable_switches.py`'s REVIEW
entry is deleted with it - its `READ` regex matches the `*env*` helper form, so a stale entry would fail
`test_review_has_nothing_stale`. The `elastic_slots_env` helper stays (other envs still use it:
`SAGUARO_ELASTIC_IDLE_SPARE_MIB`, `SAGUARO_ELASTIC_SLOTS_STEP`).

**Why the compiled default and not a new "Broker figure":** ref/REVIEW-RESULT.md F1 re-verified first-hand that *no
plan-supplied budget figure exists anywhere in the tree* (plan_main.cpp re-scanned), and grow-path's Broker supplies
the admission wait / working-minimum give / staging seat - not a load-time slot budget the slots size from. Deleting
the reads outright would size the slots by nothing (F1's exact blocker); keeping the env's own default (1024, which
setup's `QFN_SLOT_BUDGET_MIB` mirrors at saguaro.py:12264) is the behaviour-preserving deletion - identical when the
env is unset, and the env no longer reaches the engine when it is set. The alternatives were weighed and rejected:
`reserved` (the slot's full reservation) would squeeze the auto expert cache at load and risk the tuned
paul-kv-giveway balance; first-cell-plus-spare would break the give-off path. This is the one judgement call in the
landed rows and is flagged for the manager: if a plan figure is meant to exist, it does not, and F1 says so.

`saguaro.py` still reads the env for its own setup-time validity check (`qfn_parallel_slot_check`, allowlisted at
config/env_reads_allow.txt:910). That read is out of this job's scope (the plan's grep post-condition is scoped to
`engines/qfn`, and the engine's helper-form read was never visible to `tools/check_env_ban.py` - the baseline is
unchanged at 3118 reads / 2265 pairs). The consequence is disclosed: setup validates against the env while the engine
now uses the compiled default, so an operator who sets the env changes setup's check but not the engine's budget.

## Row 2 - `give_floor` IS the staging ring; no deletion (done, pinned)

The plan lists `give_floor` with the note "the floor is the staging ring", and F1 re-verified that deleting it "now
leaves the ring unsized". That is still true after grow-path, and for a structural reason: `give_floor` (128) is the
caller's sizing the routine give seat passes to `ExpertVramEvictable` as `staging_slots`, and
evict_experts.hpp:12-13 requires exactly that - "the expert VRAM floor at the staging ring the expert stream needs,
which the caller sizes and passes in (`staging_slots`) - never a compiled constant". grow-path did not replace it; it
*added a second seat alongside it*. generate.cpp:17875-17880 records the design: "the Broker can be handed a SECOND
seat of the same card sized for the admission's give - the working minimum 0 ... while the routine seat keeps
`give_floor` exactly as it was." The two seats are `make_vram_evictable(k, give_floor)` (routine, :17915) and
`make_vram_evictable(k, 0)` (the Broker's rank-7 seat, :18920).

So row 2 is already realised: the staging ring is sized, by the value that *is* the ring. There is no separate
"Broker figure" to substitute and no deletion to make - deleting `give_floor` would leave the routine seat's ring
unsized (F1) and violate the caller-sizes-the-ring contract. `tools/test_delete_engine_refusals.py`'s
`Row2StagingRingStaysSized` pins the invariant (give_floor, the routine seat's ring, and the Broker's rank-7 seat all
stay) so a future deletion that unsizes the ring fails the pin.

## Row 3 - `give_tail` (done)

`give_tail`'s only use was the suffix of `slot_admit_fit`'s slot-budget refusal (base :19177). Row 4 removed that
refusal, so the lambda is dead and is deleted with its dedicated comment. `serve/test_paul_kv_giveway.py`'s pin that
asserted it is repurposed (Row 4 below).

## Row 4 - the admission memory refusal is a wait marked `solo` (done)

A memory shortfall at batch admission is now a wait, never a refusal (CTX-1). grow-path's Broker already says
`BWAIT <slot> memory` when the fit fails (gated by `bwait_mem`, :19148); this row removes the refusal wording that
used to ride beside it and collapses the marker:

- `slot_admit_fit`'s `!ok` block: the three-way refusal (`qsa_host_pin_failed` -> "no RAM is left to pin ...",
  `qsa_dev_pin_failed` -> "no VRAM is left for ...", else -> "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has no
  room ...") is one neutral line, `e = "elastic slots: the slot is not backed for this conversation"`.
  `device_fatal_if_sticky` still names a poisoned card's own fault, and the two device-sync paths keep their own
  words ("elastic slots: device sync failed") - so a device fault still rides out unmarked, never as a memory wait.
- serial classifier (:30067): `adm_ram`/`adm_solo`'s three memory matches collapse to `adm_solo` on the neutral
  line's prefix; the stderr detail loses its `no VRAM`/`slot budget` ternary.
- takeover classifier (:30053/:30058): `adm_ram` -> `adm_solo` on the neutral prefix. This also closes a latent
  asymmetry F1 did not name: a takeover-branch VRAM refusal previously set *neither* marker (`adm_solo` was never
  set in that branch) and so rode out as a device refusal; every memory shortfall now marks `solo`, as the serial
  path always did. `takeover_save` fails only on device/checkpoint/MTP errors (verified), so it never marks solo.
- `no_room`'s BRA (:22485): the `ram`/`solo` split went with the wording it classified on - it always says `solo`.
- BADM (:30318): `adm_ram ? " ram" : adm_solo ? " solo"` -> `adm_solo ? " solo" : ""`.

**Why collapsing `ram` into `solo` preserves driver behaviour:** the QE treats the two markers alike - both mean "the
solo session still holds it; continue the request there" (serve/test_batch_admit_fallback.py's own docstring, and the
fake-engine tests that read them). The marker's only job is to keep the request answered rather than failed; `solo`
does that for every memory shortfall. The QE-side vocabulary that distinguished them (`EngineOutOfRam`/
`EngineOutOfVram`/`RAM_SHORT`/`VRAM_SHORT`) is `p3-delete-qe-refusals`' to remove (ref/REVIEW-RESULT.md I5) - this
job changes only the engine side that emits the marker.

**Pins updated in the same change** (F1's warning: deleting the strings without the wait "would leave admission
refusing while those pins kept passing on their literals"):
- `serve/test_batch_admit_fallback.py` `test_the_engine_speaks_it` host-compiles the new single neutral classification
  + the BADM `solo` line; the fixture's three memory shapes collapse to the neutral line and the two device shapes
  still carry no marker (expected `solo`, no-marker, no-marker).
- `serve/test_paul_kv_giveway.py` `test_the_refusal_says_what_the_give_way_had_done` (which pinned the budget refusal
  + `give_tail`) is repurposed to `test_the_memory_refusal_wording_is_gone` - `assertNotIn` give_tail / the budget
  refusal, `assertIn` the neutral line - following grow-path F3's pattern of pinning removed behaviour. The give-way
  mechanism itself (give_floor, the rank-7 seat, give_body's floor) is still pinned by the neighbouring methods.
- `tools/test_delete_engine_refusals.py` gains the Row2/Row3/Row4 CTX-1 source pins (item 2 below).

## Row 6 - the `ram`/`vram` finish words: disclosed, not landed

The plan wants the slot's `ram`/`vram` finish words gone - "a memory shortfall is a wait or a pause, nothing else."
Three sites remain (base :19591, :20269, :29330; grow-path's step 1 removed the finish words inside its own
`slot_grow_or_end` slice). grow-path carried these as **M2** - "still end an active slot vram for memory, outside
step-1's scope, accurately recorded not fixed, the plan title not yet true engine-wide" - and this job does not land
them either. Each is a deep behavioural change to a runtime path that cannot be verified without a card, and one has
no wait mechanism to convert to:

- **YaRN move (:19591, `slot_end(b, "vram", true)`)** - ends a slot whose move to YaRN RoPE failed; the slot is
  `sl.tainted = true` there. Converting it to a wait means a tainted slot holding and retrying a move that already
  failed, which is not obviously a wait but a retry of a non-retryable state.
- **`end_slots_vram` (:20269, `slot_end(b, "vram", false)`)** - ends *every* slot in a group mid-window ("the request
  fails, the engine goes on"); the stages before k may already have run the window. A BWAIT + hold here must clear
  the group's in-flight state and re-run a partially-executed window at the next settle - a pipeline-state change.
- **the solo one-shot (:29330, `finish = vram ? "vram" : "ram"`)** - the solo reply loop, when the reply cannot grow
  (`!solo_host_fit_r`), ends the reply. There is no settle in this loop to retry a wait at; grow-path's REPORT 9.1
  scopes the true hold-and-retry to "the hold mechanism p3-pause-engine has not added".

None of the three is CPU-testable: unlike row 4 (whose classifier `test_the_engine_speaks_it` host-compiles), these
are serve-loop/pipeline runtime paths with no fake-engine or host-compile coverage, so a change here could not be
verified at all short of a card - and a wrong one risks a stuck hold, a window that never re-runs, or a flooded
busy-spin. Landing an unverifiable change to the engine's hot paths is the one thing this job must not do; the
responsible move is to carry M2 forward with the analysis above so the manager can sequence row 6 behind
p3-pause-engine's hold mechanism (the dependency chain ref/REVIEW-RESULT.md:74 already places p3-pause-engine before
this job) and verify it on cards (CB2).

## Row 7 - item 1's grep post-condition: in-scope closed; the remainder is the successors'

Item 1 has two clauses.

**"no env read of the deleted names" - met.** `SAGUARO_ELASTIC_SLOTS_MIB` is gone from `engines/qfn` (grep: 0);
`tools/check_env_ban.py` is unchanged at 3118 reads / 2265 pairs, all allowlisted. No `config/env_reads_allow.txt`
update is needed: the engine's read was the `elastic_slots_env` helper form, which the ban never saw, and the only
allowlisted read of the name is `saguaro.py`'s (setup's own check, out of scope - Row 1 above).

**"no 'no VRAM is left' / 'no RAM is left' text in engines/qfn" - closed for this job's slice; the rest is owned by
jobs that have not landed.** Row 4 removed every in-scope hit (slot_admit_fit's refusal, the serial and takeover
classifiers, `no_room`, and `slot_grow_or_end`'s wait detail). The 16 remaining hits are exactly the set F1 assigned
to successors, and the governing constraint ("delete only what the P3 paths have replaced; nothing new") forbids
touching them here, because the paths that replace them have not landed:

| Remaining hits | Owner |
|---|---|
| the solo-session ERR paths - generate.cpp:25987, :26342, :26346, :26366, :26434, :26991, :27855, :27856, :27862, :29491 | `p3-delete-solo-session` |
| the expert-cache stderr - generate.cpp:9380, and verify.cpp:892 | `p3-delete-qe-refusals` |
| the comment-shaped hits that quote a still-LIVE refusal - vram_park_pick.hpp:2, device_error.hpp:7, generate.cpp:8129, :26340 | dropped only with their refusals (see below) |

F1 is explicit that the plan's "history comments ... you also drop" clause "has no remaining work on this branch":
the deleted slice's own old wording is recorded by no comment, and the comment-shaped hits that remain *document
refusals still live* (the solo ERRs, the expert cache, vram_reclaim) - "so dropping them now would be 'new'." They
are removed when their successors remove the refusals they describe, not before.

### The scope tension the manager should see

This plan says "item 1's grep post-condition must hold", and the original scope call (ref/PLAN-...-refusals.md:18-22)
moved "item 1's grep post-condition (row 7)" here on the grounds that it "need[s] the Broker's budget/floor
(p3-grow-path)". That reasoning holds for the hits this job deleted (row 4's were Broker-gated), but not for the
remainder: the solo-ERR and expert-cache hits do not need the Broker - they need `p3-delete-solo-session` and
`p3-delete-qe-refusals`, neither of which has landed, and deleting them here would violate "nothing new" and collide
with those jobs. So the grep post-condition cannot fully hold from this job alone without breaking the plan's own
governing constraint. It is reported as: **met for this job's slice, met for the env-read clause, and closing with
the two successor jobs for the rest.** If the manager intends this job to close the *whole* post-condition, that is a
scope call that overrides F1's successor assignment and the "nothing new" constraint, and the solo-ERR /
expert-cache / comment deletions should be re-scoped here deliberately - not folded in silently.

## Rules checked

- **CTX-1** (ref/SPEC-saguaro.md:35 - DECIDED, Ken 12-15 binding: a conversation that cannot fit is not a valid
  state; the request waits, it is never failed for memory). Rows 4 and 6 are this rule: row 4 makes the admission
  shortfall a wait marked `solo` (the request is continued, never failed); row 6 is the same rule for the three
  finish-word sites, disclosed because it needs p3-pause-engine's hold.
- **CTX-2** (the length verdict stays the verdict's own - max_context, never memory). Untouched: the `length`/
  `ContextTooLong` path is not a memory path and is not modified; row 4's neutral line and row 6's sites are memory
  only.
- **MEM-8** (the budget comes from the plan; the staging ring's floor is the caller's). Rows 1 and 2: the budget is
  the compiled plan figure (no env read), and the staging ring stays sized by `give_floor`.
- **The ERR set, section 7 "Removed"** (ref/SPEC-saguaro.md:179/:186-187) and **ARCH 5.4** (ref/ARCH-saguaro.md:582):
  the engine no longer emits a memory refusal on the batch-admission path; the request-time memory refusal is gone
  from `slot_admit_fit`/its classifiers. The solo-session and expert-cache ERRs are section 7's remaining removals,
  owned by the successors (Row 7).

Nothing weakened: no test changed from answered to refused, no assertion was dropped without a replacement pin (the
one obsolete giveway pin is repurposed to pin the deletion, grow-path F3's pattern), and the admission classifiers'
host-compile pin is strengthened (it now runs the single neutral classification and checks the device shapes still
carry no marker).

## Verification (CPU only, run list one at a time)

- `python3 -m unittest tools.test_delete_engine_refusals` - **6 OK** (row 1's env-read + bare-name pins; row 2's
  staging-ring invariant; row 3's give_tail; row 4's classifier/BADM/neutral-line pins). This is item 2's CTX-1 pin.
- `serve/test_batch_admit_fallback.py` - **14 OK**, including `test_the_engine_speaks_it`, which host-compiles the
  new neutral classifier + BADM `solo` line with the host C++ compiler (`tools/engine_lines.py`, `-std=c++17
  -Wall -Wextra -Werror`) and runs it: the neutral memory line marks `solo`, the two device shapes mark nothing.
- `serve/test_paul_kv_giveway.py EngineSpeaksTheGiveway` - **4 OK** (the repurposed deletion pin + the give-way
  mechanism pins: give_floor, the rank-7 seat at 0, give_body's floor).
- `serve/test_qfn_vram_finish.py` + `serve/test_vram_refusal.py` - **10 OK** (QE-side `engine_refusal`, untouched by
  this job; they pin the QE's classification of the solo-ERR/expert-cache strings the successors own).
- `python3 tools/check_env_ban.py` - **3118 reads / 2265 pairs, all allowlisted** (unchanged; the engine's helper-form
  read was never visible to it).
- `python3 tools/lint/stdout_lint.py` - **7 failures, all pre-existing on base `f92329d0b`** (the `--plan` JSON print
  at generate.cpp:4214/4216 and six sibling P3 test files). This job adds none: every new line is `protocol_printf`
  (the protocol writer) or `fprintf(stderr, ...)`. Ref/REVIEW-RESULT.md I1 records that these failures belong to their
  own jobs.
- grep: zero `elastic_slots_env("SAGUARO_ELASTIC_SLOTS_MIB"` reads, zero `adm_ram`, zero `give_tail`, and zero
  `SAGUARO_ELASTIC_SLOTS_MIB` occurrences remain in generate.cpp; the only `no RAM is left`/`no VRAM is left` left in
  the engine are the 16 successor-owned hits tabulated in Row 7.

The engine build/link is unproven (no CPU engine build exists; this is grow-path's I2, owed to the manager's card
rig) - the host-compile pin and the `-Werror` fixture build are the only compile evidence for the changed region.

## GPU work owed (the manager's)

- **The engine build/link** on a card rig (unproven - I2 above), now including row 4's rewired admission path.
- **CB2** for row 4: a table-exhausted slot holding with `BWAIT <slot> memory` and continuing `solo` on a real card -
  the request answered, never failed for memory - and the takeover-branch VRAM refusal now marking `solo` (the latent
  asymmetry this row closed).
- **Row 6**, sequenced behind p3-pause-engine's hold mechanism and verified on cards (the three finish-word sites;
  see Row 6 for what each needs).
- **The blocked remainder** (Row 7): the solo-ERR paths with `p3-delete-solo-session`, the expert-cache stderr and the
  comments that document them with `p3-delete-qe-refusals`, at which point item 1's grep post-condition closes
  engine-wide.

## Process

No GPU, no engine build, no engine binary, no `nvidia-smi`, no CUDA/HIP test binaries. The run list only
(`tools/test_delete_engine_refusals.py` + `tools/check_env_ban.py` + `tools/lint/stdout_lint.py`), plus the directly
affected CPU tests (`test_batch_admit_fallback`, `test_paul_kv_giveway`, `test_qfn_vram_finish`,
`test_vram_refusal`), one at a time. Relative paths only; worktree-contained; scratch under `scratch/`. No `cd`, no
`git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked. Committed with named paths, never
`git add -A`; this REPORT is `git add -f` per the plan. No `Co-Authored-By` / `Claude-Session` / `Assisted-by` lines.
No secrets; no outside-repo paths in the code diff.