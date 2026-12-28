# REPORT-ling-joined-144

Base: saguaro/q1-int-144. Plan: PLAN-ling-joined-144.md. No card, no model start; CPU build and tests only.
All work inside this worktree. The three branch reports were read from this repo's git history
(`git cat-file -p 59c6701569:REPORT-ling-experts-144.md`, `587a567a80:REPORT-ling-draft-144.md`,
`4987a43416:REPORT-ling-server-144.md`, copied to ./scratch/) because reading the sibling worktrees
/data/llm/saguaro-q1-ling-{experts,draft,server}-144/ is outside this one.

Commits on this branch:
- b4b93632c5 — Q4: serve/families/ling.py translates the drafting settings; serve/test_ling_host.py tests it.
- d8127ac5b5 — Q6: docs/design/LING-ON-HOST.md unit states + the one card-test list.
- (this report, force-added past the info/exclude task-report entry, as the branch reports precedent).

## 1. The give-way vs the drafter's booked block (host_mtp_slots)

Answer: the give-way can neither take the block's slots nor shrink the pool under them. Three independent
guards stand between it and the block, and the take-back has nothing to restore:

1. The block's experts live in their own `cudaMalloc`, outside the VMM elastic pool the mover works on:
   `src/ling/ling_model.cu:2104` (`dev_alloc`, a plain `cudaMalloc`, defined at :153-160); the block's
   `vram_pool_off = 0` (:2105) marks it as not in `gp->pool_reg` (the pool regions are built at :1957-1990).
2. The block is absent from the Residency table entirely: the facts are built from the trunk MoE layers
   only — `f.geo.n_layers = n_moe` and `layer_bytes` from `layers_[n_dense_lead + l]`
   (`src/ling/ling_model.cu:2547-2553`); `mtp_.layer` is a separate object the table never indexes, so
   `place_at_load` seeding and `give_up` cannot see it.
3. Even a stray call cannot reach it: `PoolMover::upload` and `PoolMover::drop` both reject any layer
   outside the trunk — `layer >= n_moe` returns false (`src/ling/ling_model.cu:746-747`, `:794-795`).

On the budget side the block's seat is taken out of the card's booked pool before the trunk split
(`src/ling/ling_model.cu:1927-1934`, `mtp_pool_here` subtracts `mtp_pool_slots_ * mtp_blob_` from `budget`),
and the host seat takes exactly the plan's slots — `mnr = min(mtp_pool_slots_, n_expert)` (:2101), never
"what is free now" (:2100). The block is also kept out of the host tier's layer list (:2235,
`tk.il >= c.n_layers` → skip).

A draft running meanwhile reads the block's own fixed slots and is untouched by any give-way (which only
moves trunk experts). The take-back (`Model::host_give_way`/take-back at :3083-3116) restores trunk slots
only; the block never left, so there is nothing to restore.

Known edge (unreachable, see Known gaps): were `host_pool_bytes[gi]` ever negative (`cache_slots < 0`),
`mtp_pool_here` would be false → `mtp_pool_slots_ = 0` → the block would load with 0 experts and no tier.
The plan cannot produce a negative `cache_slots` (`models/ling/ling_spec.hpp:595` starts at
`moe * n_expert` ≥ 0), so this cannot happen through the host.

## 2. The plan's bookings: once each, on, off, and full pool

Answer: yes — each figure is booked exactly once, and the plan's total is what the engine takes.

With drafting on (all under `if (last && s.drafter)`, the head/last card only,
`models/ling/ling_spec.hpp:580-601`):
- block weights: `d.weight_bytes += f.mtp.dense` (:581);
- block buffers + the read's: `d.work_bytes += mtp_work_bytes(f.c) + mtp_read_bytes(f.c, s.chunk)` (:582);
- cache: `d.cache_slots += f.c.n_expert` (:599) and `d.cache_slot_bytes = max(max_blob, f.mtp.blob)` (:598).

The engine takes `cache_slots * f.max_blob` for the head card's pool (`models/ling/ling_host.cu:46-49`),
and for Ling `f.mtp.blob <= f.max_blob`, so the plan's per-slot figure is the engine's own. The block is
not booked into `expert_ram_bytes` (:612 — trunk layers only) nor into `expert_file_bytes` (:617 — the one
figure `::ling::expert_file_bytes(f.max_blob)` gives, which the engine's tier opens with).

With drafting off: none of the above is added — :580 and :597 both gate on `s.drafter` (pinned:
`models/ling/tests/ling_spec_test.cpp:157-158`, no `mtp_lat`/`mtp_kpe`/`mtp_h` parts, "no drafter" note).

Full pool: the same figures; `pool_floor` enters only through `cache_min_slots` (:596, :600).

Plan line vs engine: `ling_spec_test` pins the booked deltas against the drafter-off plan
(`models/ling/tests/ling_spec_test.cpp:162-167`: `dw == f.mtp.dense`, `db == mtp_work_bytes +
mtp_read_bytes`, `cache_slots + NE`, `cache_min_slots + 4`) and the file-cache figure (:226), and the
engine's pool bytes are exactly `slots * max_blob` (`models/ling/ling_host.cu:48`).

Known gap: `cache_min_slots += pool_floor` for the block (:600) under-states the block's true floor
(its `n_expert` slots are pinned, Q1) — see Known gaps 1.

## 3. Waits for a give/take: between decode windows, during a prompt read, during the drafter's catch-up

Answer: the waits are in place. Every give/take runs on the host_loop thread between steps, and the
movers synchronise before any slot table moves:

- Single thread: `sc.make_room` (:1151-1153), `hc.on_quiet` → `budget->cards.quiet` (:1262-1267),
  `hc.on_ended` (:1271-1274) in `app/model_host/host_main.cpp` all run from the loop
  (`runtime/sched/src/host_loop.cpp:350-353`: the idle point calls `cfg_.on_quiet()` then `m_.quiet()`).
  No concurrent caller exists.
- Steps are synchronous: a family step runs and `host_sync`s before returning, so a give between two
  decode windows cannot overlap a running step; a prompt read is likewise a step on the same thread, and
  the give happens before/after it, not during.
- Before any table moves: `PoolMover::prepare` lands any promotion under way (`cudaEventSynchronize` on
  `ev_promo`), then `cudaStreamSynchronize(gp.s)` and `(gp.s_copy)`, then `graphs_off` — `n_res` is baked
  into the graphs, so they die first (`src/ling/ling_model.cu:841-863`); `upload`/`drop` call `prepare`
  before touching slots (:761).
- During the drafter's catch-up: `mtp_draft` (`src/ling/ling_model.cu:6863-6915`) touches only the block's
  own buffers and never reads or writes trunk slot tables, so a trunk give/take cannot disturb it and vice
  versa.

## 4. serve/families/ling.py: translate the drafting settings (done, commit b4b93632c5)

What changed — `serve/families/ling.py` (`to_host`, :245-333):
- `--drafting mtp|on|1|auto` and `--spec-k auto` → `out["draft"] = -1` (the drafter's own most; the host's
  DraftWidth weighs the width per step); `--drafting off|none|0`, `--spec-k 0`, negative `--spec-k` →
  `0` (none); `--spec-k N` → `N` (the host's window clamps it to kWindow - 1). The last of
  `--drafting`/`--spec-k` in the args' own order wins, as the engine's parse takes the last (:256-262).
- `--mtp`, `--mtp-check`, `--draft-floor`, `--draft-cum` become host_notes only and left REFUSED (:287-299);
  `--lookahead`/`--lookup` are still refused when on and noted when off (the old program's lookup drafter
  is not carried; :245-254).
- The old program's default stays the default: `out["draft"]` is set only when a `--drafting`/`--spec-k`
  is present (:332-333); with neither, the host runs its own `--draft 0` (`app/model_host/host_main.cpp:101`),
  which is what the old program reads as "none" for this model (`serve/models.py` `ling_draft_of`).

Tests — `serve/test_ling_host.py`: new class `LingHostDrafting` (10 tests) covering every mapping above
plus the last-wins rule and the production shape pinning `("--draft", "-1")`; three cases removed from
`test_what_the_host_does_not_do_is_refused_by_name` (now translated, not refused). Shown to fail without
the fix: with the old `ling.py` restored, the new tests give 12 errors; with the fix, 35 pass, 1 skip.

## 5. A RAM give (RamStore) while an expert is being copied to the card

Answer: safe. Three reasons, each independently sufficient:

1. The copy reads into a private buffer first: `PoolMover::upload` fills `std::vector<uint8_t> tmp(l.blob)`
   via `read_expert_blob`, then `cudaMemcpyAsync` from `tmp` (`src/ling/ling_model.cu:776-780`). A give
   that hides or moves the store's copy mid-read cannot corrupt bytes already in `tmp`.
2. The reader fence holds across the whole read: `read_expert_blob` goes through `tier_->read`
   (`src/ling/ling_model.cu:3513-3519`) → `ExpertTier::read` (`src/ling/ling_expert_tier.hpp:169-180`) →
   `src_->acquire`, whose `Batch` takes `hold_async()` before the first pointer is taken
   (`runtime/experts/src/source.cpp:110-111`); `RamStore::give_way` hides places, opens an epoch and waits
   it quiet outside the lock — `fence_.wait_quiet(epoch, o_.quiet_ms)`
   (`runtime/experts/src/ram_store.cpp:248-274`, esp. :267-272).
3. Thread-wise, `give_way` and `upload` are called from the same host_loop thread anyway (Q3); the
   RamRefill thread coordinates through `RamStore::mu_` and the same fence.

## 6. docs/design/LING-ON-HOST.md (done, commit d8127ac5b5)

Unit states brought up to date: section 1's MTP drafter row now on the host; section 2's state-parts note
adds `mtp_lat` / `mtp_kpe` / `mtp_h`; section 3 says only pictures remain and closes gap item 4; section 4
marks units 3, 4, 7 "(done, not run on a card)". New section 5 "The card tests, in the order to run them":
one consolidated list (A build/carry, B drafter, C experts tiers/give-way, D drafter robustness, E server
path; one T4 first), each step with its exact command and what must come out, merged from the three branch
reports as the plan asked.

## Done / not done (honest)

Done:
- Q4 fixed, with tests shown to fail without the fix (commit b4b93632c5).
- Q6 done (commit d8127ac5b5).
- Q1, Q2, Q3, Q5 answered with file:line above; all four found correct by design. No C++ change was
  needed for them and none was made.

Not done / deliberately not done:
- No CUDA/HIP compile was run: the plan compiles only the files the change touches, and the changed files
  are `serve/families/ling.py`, `serve/test_ling_host.py`, `docs/design/LING-ON-HOST.md` — none has a CUDA
  or HIP part, so per the rule there is nothing to check and nothing to defer. The C++ baseline was
  exercised instead through the CPU build and the test binaries below.
- No card test was run (no card here); the ordered list for whoever has one is docs/design/LING-ON-HOST.md
  section 5.
- The `cache_min_slots` floor figure (Known gaps 1) left as-is on purpose.

## Known gaps

1. `cache_min_slots` books `pool_floor` for the block (`models/ling/ling_spec.hpp:600`, pinned as `+4` at
   `models/ling/tests/ling_spec_test.cpp:167`), but the block's `n_expert` slots are pinned and never
   given (Q1). `CardBudget.room` (`app/model_host/host_plan.hpp:517-518`, `(slots - floor) * slot_bytes`)
   therefore counts `n_expert - pool_floor` slots of the head card as giveable that are not. Effect: under
   memory pressure the host may plan a give-way that comes up short; the shortfall is handled (the give
   simply gives less), so this is a planning inaccuracy, not a correctness failure. Left unchanged because
   the figure is pinned by a reviewed test and changing it moves the planner's room for every head-card
   placement; flagged for the manager rather than fixed unilaterally.
2. The unreachable edge in Q1 (a negative `cache_slots` would load the block with 0 slots and no tier);
   the plan cannot produce it, noted for completeness.
3. Everything in docs section 5 is unrun on a card — the join's behaviour under real give/take/draft
   interleavings is argued from the code, not observed.

## Tests run (CPU only, one module at a time)

Python (after the Q4 change, all green):
- `serve.test_ling_host`: 35 passed, 1 skipped (12 errors with the old ling.py restored — the fix is what
  makes them pass).
- `tools.test_setup_ling`: 39 passed.
- `tools/check_env_ban.py`: 3199 reads, all in the allowlist (2342 pairs).
- `serve.test_legacy_env_warn` + `tools.test_settings_doc`: 23 passed.

C++ (CPU build in ./scratch/build-cpu, `-DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=OFF`, all green):
- `models/ling/ling_spec_test`: 181 checks, 0 failed.
- `models/ling/ling_draft_test`: 42 checks, 0 failed.
- `models/ling/ling_expert_tier_test`: 342 checks, 0 failed.
- `experts_source_test`: 1636 checks, 0 failed.
- `experts_residency_test`: 120 ok.

Note: `ling_unit_test` does not exist in a CPU build — root `CMakeLists.txt:1274` guards the
CUDA/HIP block that defines it (:2537) — so it is not in the list; it belongs to the card tests
(docs section 5).

## Open questions (for the manager)

1. Should `cache_min_slots` book `n_expert` (the block's true pinned floor) instead of `pool_floor`?
   One line in `models/ling/ling_spec.hpp:600` plus the pin at `models/ling/tests/ling_spec_test.cpp:167`;
   worth a look at how the planner behaves under real pressure before flipping.
2. The card tests in docs section 5 — is the run order (A→E, one T4 first) confirmed?