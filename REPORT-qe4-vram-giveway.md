# REPORT-qe4-vram-giveway - the VRAM give-way: when another process takes the card's memory, the expert cache gives way in bounded steps and grows back

Base: saguaro/dev (branch `saguaro/q1-qe4-vram-giveway`, from `ee4a813bb`). Plan: PLAN-qe4-vram-giveway.md (qe4,
idea 5 of the k5 QEngine survey).

Mortar is a gaming PC and the owner's rule is that the engine gives way to other apps. QFN already carries a static
`--vram-reserve-mib` and a once-a-second floor give-back (`SAGUARO_VRAM_FLOOR_MIB`: the card's expert cache gives the
difference back when free VRAM falls under the engine's own working slack) - but the floor's give-back is **one-way**
(released chunks never come back) and **nothing watches for the card being taken and then freed again**. This adds
the watcher: free VRAM under a trigger means another process has the card, so that card's expert cache gives chunks
to the driver in bounded steps; free VRAM back above a band top means the card is free, so the cache maps them back
and refills its hottest experts first. The band is the hysteresis - no thrash across one line. QEngine (MIT) does
the same shape (`flash.cu:3062-3120`: watch free VRAM every 200 ms, move resident expert groups to host in <= 256 MB
steps at the same address, come back when freed); the policy here is re-stated, no QEngine code copied, so no notice
travels. Four commits plus this report:

- `4f59448f0`  step 0: the k5 QEngine survey into the tree as `SURVEY.md` (the plan's source path is outside this
  worktree and the run rules refuse it, so the report is read back out of this repository's own history - commit
  `68d33f147`, byte for byte).
- `db608ca8b`  step 1: the pure policy - `engines/qfn/include/strata/core/vram_giveway.hpp` and its CPU unit test
  `engines/qfn/src/core/vram_giveway_test.cpp` (49 checks), registered under `SAGUARO_BUILD_CONVERSATION_TESTS`.
- `280ae495d`  step 2: the engine wiring - `giveway_step` on the serve loop's quiet settle, the `SAGUARO_VRAM_GIVEWAY*`
  knobs, and the `eidle_tick` park bar that drops under pressure (`engines/qfn/src/program/generate.cpp`).
- `80ff7fb48`  step 3: the `docs/SETTINGS.md` row (the five knobs, default off, with the measurement note).

**No GPU runs were made (owner rule).** Everything below that was measured was measured on the CPU; the build was a
compile only (`nice -n 19`, no engine started, no card touched). The card A/B that says whether the give-way wins is
the manager's - it is at the end.

## Why the floor give-back was not enough

`SAGUARO_VRAM_FLOOR_MIB` (default 160 with `--batch`) answers one question: *has the card's free VRAM fallen under
the slack the engine itself needs to run a window?* When it has, the card's expert cache gives the difference back to
the driver (`free_to_driver`, generate.cpp:15062). Two gaps for the gaming-PC case:

- **It is one-way.** A chunk released to the driver is gone (`qsa_slot_budget_release` -> `vmm_chunk_free`,
  layer.cpp:1620). When the engine's own pressure passes, the elastic-slot settle maps budget chunks back
  (`elastic_idle`, generate.cpp:15446) - but only chunks the budget still holds, never chunks the floor gave to the
  driver. So once the floor fires, that VRAM does not come back to the expert cache even when the card is idle again.
- **It watches the wrong line.** The floor is the engine's *working* slack (160 MiB). The owner's rule is about
  *other apps*: a game taking the card does not need the engine to drop to 160 MiB free - it needs the engine to give
  way well before the driver starts paging GPU memory (the #2065 line, `vram::safe_floor_mib()` = 512 MiB on Linux),
  under which a window can never finish. The floor at 160 MiB is far below that.

The give-way is the watcher for the owner's rule: a trigger at the #2065 line, a bounded give to the driver, and a
growth back when the card frees - with a hysteresis band so a give-way and a growth back cannot chase each other.

## What the policy is (`vram_giveway.hpp`, step 1)

Pure, header-only, no engine or GPU dependency - the same shape as `ram_giveback_policy.hpp` / `park_policy.hpp`, so
the CPU unit test covers it whole. `Limits{below_bytes, band_bytes, step_bytes}` and four functions:

- `band_top(l)` = `below_bytes + band_bytes` - what a give-way round tops the card up to, and what the growth back
  must exceed to run at all.
- `shrink_ask(free, l, giveable)` - the bytes the cache gives the driver this round: 0 while free is at or above the
  trigger or there is nothing to give; under the trigger, the top-up to the band top, capped by the step and by
  `giveable` (the budget's spare plus the cache above its floor).
- `grow_ask(free, l, room)` - the bytes the cache maps back: 0 while free is at or under the band top (the
  hysteresis) or there are no holes; above it, the excess over the band top, capped by the step and by `room` (the
  given region's unmapped bytes).
- `give_was_answered(claimed, free_before, free_now)` - a give-way's bytes count as answered when the next sample's
  free VRAM rose by at least a quarter of them (giveback's rule, on the card). Free that fell over the round answers
  nothing.

The band **is** the hysteresis: the resting place between the trigger and the band top moves nothing in either
direction, so a give-way that lands the card at the band top is neither given nor grown again by the sample that sees
it there. The unit test walks a level-triggered storm (the game takes what the give-way just freed, so every round
samples under the trigger and asks the step until the cache is at its floor), a small-band top-up, the growth back
landing exactly on the band top and stopping, no thrash across the band, the answered check's quarter bar, and the
live shape (a card sitting at a 689 MiB reserve is not "taken" - the trigger is the #2065 line, not the reserve).

## What the engine does with it (`generate.cpp`, step 2)

`giveway_step(k)` (generate.cpp:15251) runs beside `vram_floor(k)` on the same once-a-second quiet settle
(`elastic_idle`, past its `may_give` gate - so never while a read or a prompt loan holds the card). It samples the
card with `cudaMemGetInfo` and:

- **Under the trigger** it gives the driver the step's worth, in `free_to_driver`'s order: the budget's spare above
  the decoding slots' need first, then the cache from below its prompt loan (`give()`'s own floor and loan guard). The
  ask is capped by what the card can actually give this round (the budget's spare plus the cache above its floor).
- **Above the band top** it maps the cache's holes back. Because the give-way *released* those chunks to the driver
  (they are gone from the budget), the growth back recreates them: `qsa_slot_budget_add` makes fresh chunks from the
  driver's now-free pool (it succeeds only while the card really is free - `vmm_chunk_new` returns 0 on OOM), and
  `take_back` maps them into the cache's holes and refills the hottest experts first from the host blob store. This
  is what makes it a true give-way: the VRAM is genuinely handed to the other process, and genuinely taken back when
  the card frees.
- **The answered check** runs first each round: if the last give-way's bytes did not show up as free VRAM (a quarter
  of them), the card is not asked again after two such rounds - another hand is taking what the card gives, and
  stripping the cache in a tug-of-war it cannot win is the failure P125y c3 paid for on the host side. It warns once
  and stops until the pressure clears.

The knobs (all read in generate.cpp:15103-15147, default off until the manager's A/B):

| Knob | Default | |
|---|---|---|
| `SAGUARO_VRAM_GIVEWAY` | off | the switch (needs the give path: `ELASTIC_SLOTS` + `_GIVE`, CUDA) |
| `SAGUARO_VRAM_GIVEWAY_MIB` | `vram::safe_floor_mib()` (512 on Linux) | the trigger - the #2065 paging line |
| `SAGUARO_VRAM_GIVEWAY_BAND_MIB` | 512 | the hysteresis band above the trigger |
| `SAGUARO_VRAM_GIVEWAY_STEP_MIB` | 256 | the most one round moves (QEngine's bound) |
| `SAGUARO_VRAM_GIVEWAY_PARK_S` | 0 | the park bar under pressure (see below) |

**The park lever.** The expert cache is the first thing to give, but it has a floor (its prompt loan) and the budget
has the decoding slots' need. When a card sits under its trigger with its cache *at its floor* (`gw_press`), the
conversations' slot VRAM is all that is left to give - so `eidle_tick`'s park bar (generate.cpp:20508) drops from
`SAGUARO_ELASTIC_IDLE_S` to `SAGUARO_VRAM_GIVEWAY_PARK_S` seconds: a kept slot idle this long parks its conversation
and its slot VRAM goes to the budget, where the next give-way round gives it to the driver. `0` parks any kept slot
on the first tick under pressure. The give-way never parks a conversation itself - that stays `SAGUARO_ELASTIC_IDLE`'s
machinery; it only lowers the bar.

## Verification (CPU only)

- **Unit test.** `vram_giveway_test` - 49 checks, all pass, `-Wall -Wextra` clean:
  `g++ -std=c++20 -Wall -Wextra -I engines/qfn/include -o scratch/vram_giveway_test
  engines/qfn/src/core/vram_giveway_test.cpp && ./scratch/vram_giveway_test`
  -> `vram_giveway_test: 49 checks passed`. It is registered under `SAGUARO_BUILD_CONVERSATION_TESTS` beside
  `giveback_policy_test` (CMakeLists.txt:184), so `ctest -R vram_giveway_test` runs it in the project's build too.
- **Build.** CUDA sm_75 at `nice -n 19` on mangonel (`tools/build.py scratch/build-t4`, the setup's own recipe):
  the engine compiled and linked (`[192/192] Linking CXX executable saguaro-qfn`, `[8/8] Completed 'qfn_engine'`;
  `scratch/build-t4/qfn/saguaro-qfn`, 106 MB) with nvcc 13.1 (V13.1.115) and the default g++. `generate.cpp.o`
  built with **no diagnostic from this change** - the only `generate.cpp` warning is the pre-existing unused `w` at
  line 17023 (the batch-timing lambda, outside every edited range), and `vram_giveway.hpp` produced none. The build
  is a compile only: no engine was started, no card touched.

## What is left to the manager (the GPU A/B - a card batch, not a run here)

The give-way is **off by default** because whether it wins is a measurement on a real card under real contention,
and that is a card batch run later on mortar/Paul (the plan is explicit it is not a run here). The A/B:

- **Arms.** Run the engine with the give path on (`SAGUARO_ELASTIC_SLOTS=1 SAGUARO_ELASTIC_SLOTS_GIVE=1`, CUDA) and
  `SAGUARO_VRAM_GIVEWAY=1` against the same run with `SAGUARO_VRAM_GIVEWAY=0`, the `SAGUARO_VRAM_FLOOR_MIB` floor and
  `--vram-reserve-mib` held beside it (they compose: the floor still answers the engine's own 160 MiB slack; the
  give-way answers the owner's 512 MiB rule and grows back, which the floor never does).
- **Contention.** While the engine serves, let another process take the card's memory (a game, or a `cuda` stress
  alloc) and then free it. Watch the engine's own lines:
  - startup: `saguaro batch: SAGUARO_VRAM_GIVEWAY: free VRAM under ... MiB ...`;
  - a give: `saguaro batch: VRAM giveway: CUDA0: ... MiB of VRAM free, under its ... line (another process has the
    card): ... MiB of expert cache / slot budget given back to the driver ...`;
  - a growth back: `saguaro batch: VRAM giveway: CUDA0: ... over its ... line + ... band: the expert cache maps
    ... MiB back and refills`;
  - a tug-of-war (the answered check tripping): `saguaro serve: WARNING: the VRAM give-way handed CUDA0 ... MiB back
    and the free VRAM did not come up ...`.
- **What to measure.** (1) How fast free VRAM recovers for the other process once the trigger fires (the give-way's
  point); (2) the engine's own throughput before, during and after the contention - the growth back refilling the
  cache must not cost more than it saves; (3) that the band holds: no give/grow oscillation when the card rests
  between the trigger and the band top (the hysteresis), and the answered check stopping a real tug-of-war rather
  than stripping the cache.
- **Knobs to turn if it misbehaves.** A card that gives too eagerly: raise `SAGUARO_VRAM_GIVEWAY_MIB`'s headroom by
  widening `SAGUARO_VRAM_GIVEWAY_BAND_MIB` (the dead zone). One round giving too much at a time: lower
  `SAGUARO_VRAM_GIVEWAY_STEP_MIB`. Conversations parking too readily under pressure: raise
  `SAGUARO_VRAM_GIVEWAY_PARK_S` (it is 0 - park anything - by default; a nonzero bar is the gentle setting).

One documentation follow-up, out of this plan's scope: `tools/test_settings_doc.py`'s `ENGINE_CHECKED` list is a
curated set the R3 audit verified name by name (not every user-facing setting), and `SAGUARO_VRAM_GIVEWAY` is not on
it - the list's own comment says further engine switches live in the source comments and the R3 report, not there.
The test passes as it stands (it does not parse C++ `getenv` sites, and this change adds a doc row without removing
one). Folding `SAGUARO_VRAM_GIVEWAY` into `ENGINE_CHECKED` is a one-line addition for whoever re-runs the audit.