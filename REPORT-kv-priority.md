# REPORT - kv-priority (Ken 12-07 RULE: memory context-wins-over-caches)

Task: `./PLAN-kv-priority.md`. Role: coder. Base: `saguaro/dev` @ `ec20e9978` (the q1-batch-admit-fallback work is
already an ancestor of this branch). Worktree: `saguaro-q1-kv-priority`, branch `saguaro/q1-kv-priority`.

The rule: conversation K/V has priority over experts, the PLE table/row cache, parked conversations, the page cache
and anything else that can fall back to SSD reads with only a speed penalty. Saguaro must run 1M context AND several
conversations at once anywhere the bare minimum fits. A refused request, a failed admission or a truncated answer
because a cache would not give way is a BUG.

---

## What changed (committed)

### Commit `4fa3018e2` - the solo host K/V copy's RAM relief takes from the PLE row cache before the expert RAM tier

**File:** `engines/qfn/src/program/generate.cpp` (the `strata::core::set_host_relief(...)` lambda, ~line 7310).

**The bug (Paul's P40 evidence):** a growing conversation's host K/V copy, when it cannot pin for lack of RAM, asks
`host_relief` for the bytes. That callback used to ask **only** the resident expert tier
(`srcp->relieve_ram(bytes)`). `FileExpertSource::relieve_ram_floor` returns 0 whenever the tier cannot give -
`!complement_ready_`, `complement_host_ == nullptr`, `exchange_storage_.active()`, `complement_pinned_ &&
!complement_registered_` (a `cudaHostAlloc` the driver holds whole), a non-page-aligned arena, or the tier already at
its floor. On the P40 that produced `the expert RAM tier gave 0.00 GiB back (9.79 asked)` and the K/V grow then
failed - a cache that could still give way (the PLE row cache) was never asked.

**The fix:** the relief now takes from the EVICTABLE consumers in order of **cheapest to refetch first**, down to
their floors:
1. **PLE row cache** first - a pure cache (the rows it drops are re-read from the table on demand; no state to
   keep), shrunk to free the ask, floored at 65536 rows (the same floor RAM-pressure stage 3 uses,
   `generate.cpp:20805`). Its bytes go back to the OS; no read changes or fails.
2. **Expert RAM tier** for the remainder (`srcp->relieve_ram`), down to its floor - unchanged behaviour, now only
   reached after the PLE cache has given what it can.

The device-quiet loop (`device_sync` per device before trimming an expert) is kept, but only runs when the tier is
actually asked (the PLE shrink is host-side and needs no quiet card).

**Why this is the right seam:** `host_relief` is the single hook `host_make_room` (`layer.cpp:1135`) calls before a
host K/V grow pins, and it is the exact site the P40 log line comes from (`layer.cpp:1145`). Making it walk the
evictable consumers is the smallest change that turns "the tier gave 0 and we failed" into "the caches gave way in
order and the K/V grew".

---

## Step 1 - inventory (MUST vs EVICTABLE), with file:line and today's give-back rule

**MUST (never evicted):**
- Dense weights / minimum working set (VRAM) - the model's dense layers. No give-back.
- K/V of live conversations (VRAM/RAM) - `layer.cpp:1135 host_make_room`, `generate.cpp:15950 slot_admit_fit`.
  This is what the rule protects.

**EVICTABLE, ordered cheapest-to-refetch first:**

| # | consumer | file:line | give-back rule | floor |
|---|----------|-----------|----------------|-------|
| 1 | PLE ram/row cache | `ngram/ple_reader.hpp:46 PleReader`; `kernels/ngram.hpp:217 shrink_row_cache`, `:219 row_bytes`; driven at `generate.cpp:20802-20816` (pressure stage 3), now also `generate.cpp:~7310` (host relief) | `PleTable::shrink_row_cache(rows)` - clears + bounds the cache, bytes back to OS, reads refill | 65536 rows (~5.6 MiB) |
| 2 | expert RAM tier | `core/expert_source.cpp:3521 relieve_ram`, `:3531 relieve_ram_floor`, `:3768 restore_resident`; policy `core/ram_giveback_policy.hpp:40 tier_give_bytes` | `relieve_ram_floor(bytes, floor, ...)` - trims coldest experts, reads route to files | `floor_live_bytes` (0 where SSD fallback) |
| 3 | parked/retained conversations | `core/conversation_cache.hpp:305`, `:319 set_budget`, `:562 evict_oldest`; policy `core/park_policy.hpp:178 plan` | `evict_oldest()` / park - only once the session file is complete (`keep_unsaved`) | 0 parked (restored from disk) |
| 4 | expert VRAM cache | `core/expert_cache.hpp:84`, `:142 shrink`, `:146 grow`; `core/vram_giveway.hpp` | `ExpertCache::shrink(keep_bytes)` unmaps tail segments | 0 slots (refetch from RAM tier / SSD) |
| 5 | checkpoint pool | `generate.cpp:2385 CheckpointPool`, `:332 ckpt_pool_env` | `give()` / `erase_if()` | 0 checkpoints |
| 6 | draft / MTP records | `generate.cpp:15589, :21335, :23669` | (outside the expert cache and slot budget) | 0 |
| 7 | OS page cache | `expert_source.cpp:162 page_cache_hint`, `:881/:4122/:4133/:4474 posix_fadvise(POSIX_FADV_DONTNEED)` | `posix_fadvise` hint (OS-managed) | not forceable to 0 |

**The four K/V growth paths the rule must cover (plan step 2):**
1. **solo host copy** - `layer.cpp:1135 host_make_room` -> `host_relief` callback. **DONE (commit 4fa3018e2).**
2. **batch slot cells** - `generate.cpp:15950 slot_admit_fit`, `:21271 ram_reclaim`. Takes from idle slots then the
   conversation cache; does NOT yet ask the PLE cache / expert tier first.
3. **elastic slot budget** - `generate.cpp:6398 qsa_set_host_elastic_slots`, `:6449-6490`; budget fixed at load
   (`SAGUARO_ELASTIC_SLOTS_MIB`, default 1024).
4. **admission** - `generate.cpp:~26264 "batch admission failed"`. Refuses instead of taking from caches.

**Today's give-back orders are INCONSISTENT** (the bug the rule fixes):
- `ram_giveback_policy.hpp`: expert tier first, then parked conversations.
- `host_pressure.hpp` stages: 1 hold growth, 2 drop oldest park, 3 shrink PLE cache, 4 return lent tier slots
  (PLE *before* tier - the opposite of the policy header).
- `host_ram_plan.hpp` / `tools/qfn_fit.py:215 host_ram_plan` (load-time): cut pinned extras -> conversation cache ->
  PLE -> expert tier **last** (the tier is the most protected at load).

The load-time plan protects the tier (it is what makes decode fast); the **runtime relief** is what must make it give
way to K/V. Commit 4fa3018e2 makes the runtime relief walk the caches cheapest-first.

---

## Step 2 - make every K/V growth path take from the evictable consumers (status)

- **2a solo host copy: DONE** (commit 4fa3018e2, build-verified). The relief walks PLE row cache -> expert RAM tier.
- **2b batch slot cells / elastic budget / admission: designed, not yet coded.** Design: route `slot_admit_fit`'s
  short-budget branch and `ram_reclaim`'s entry through the same cheapest-first walk (PLE cache -> expert tier ->
  then the existing park/evict path), so a slot that cannot fit first drains the caches before it drops a
  conversation. The elastic budget (`SAGUARO_ELASTIC_SLOTS_MIB`) must be allowed to grow from the expert VRAM cache
  (`vram_giveway`) rather than being a fixed load-time figure. Only when MUST + K/V alone does not fit may admission
  refuse, and then with the numbers.

## Step 3 - setup plans for MUST + K/V (status: designed)

`tools/qfn_fit.py:215 host_ram_plan` and `saguaro.py:1307 qfn_ram_question` currently size the expert tier from
`resident_budget_gib()` (a fixed ask) and only cut caches when over-committed. The rule wants the reverse: plan
**MUST + K/V at the configured context x conversations first**, then give the caches what is left, and allow
`--parallel N` wherever MUST + N conversations' working K/V fit. The ADDED note is the key constraint: the setup's
*suggestion* logic stays (it suggests levels with the speed each implies, as 1.3.4's RAM question does), but the
**engine must honour any configured context x conversations that fits MUST + K/V**, shrinking caches as needed -
only a performance penalty, never a refusal or a truncated answer. Commit 4fa3018e2 is the engine-side half of that
(the engine shrinks caches to fit K/V); the setup-side change is to stop recommending a tier size that starves the
configured K/V.

## Step 4 - low-memory proof plan (card scripts for the manager)

For the manager to run on real cards (this worktree has no GPU and runs none):
- **16 GB / 8 GB card + 16/32 GB RAM:** the 1.3.4 `lowmem-sim` setup (`tools/card_tests/lowmem_sim.sh`,
  `lowmem_minram.sh`, `lowmem_ask.py`, `lowmem_holder.cpp/.cu`). Target: 1M context + 2-4 conversations. Expect the
  PLE cache and expert tier to shrink to their floors and the K/V to grow; NO refusal, NO truncated answer.
- **Paul's P40 (24 GB VRAM / 31 GB RAM) at `--parallel 2`:** two 150K+ agent conversations. This is the exact rig
  that produced the two evidence lines. Expect: the solo host relief logs the PLE cache giving way (new log line)
  before/instead of the tier giving 0; `--parallel 2` admission succeeds (batch-admit-fallback already fixes the
  truncation; this task fixes the priority).

## Step 5 - what the other engines need (separate follow-ups)

`ref/` carries `glm.py`, `ling.py`, `load.py`, `upstream-llama.cpp`. Each engine needs the same rule applied to its
own K/V growth path: identify its MUST (dense weights + live K/V) and EVICTABLE (expert/KV caches, any RAM tier,
page cache) consumers, and make its K/V growth take from them cheapest-first down to their floors before it ever
refuses or truncates. This is deliberately out of scope here (QFN first, per the plan) and is listed as follow-ups.

---

## Tests run and results

- **Build (the only verification possible here - no GPU, no GPU runs):** full CUDA sm_75 engine build into
  `scratch/build-kvp` via `python3 tools/build.py scratch/build-kvp` (nice -n 19). Result: **PASS** - llama.cpp
  fetched at the pin, `generate.cpp` compiled (`strata.dir/src/program/generate.cpp.o`), engine linked to
  `scratch/build-kvp/qfn/saguaro-qfn` (108 MB), **no new warnings or errors** from the change (the only warnings are
  pre-existing `#177-D` unused-variable/function notes in unrelated `.cu` kernels).
- **No CPU test module was named by the plan for this change;** the change is in the serve loop's relief callback,
  which the CPU unit tests do not exercise. The build is the compile-level proof.
- **No GPU runs** (per the constraints). The runtime behaviour (the P40 log line turning into the PLE-cache-gives-way
  line, `--parallel 2` admission succeeding) is left to the manager on the cards in step 4.

## GPU tests left to the manager

1. P40, solo, 1M context: confirm the new `KV streaming: the PLE row cache gives X MiB back ...` line appears and the
   K/V grow succeeds where it previously failed with `the expert RAM tier gave 0.00 GiB back`.
2. P40, `--parallel 2`, two 150K+ conversations: confirm admission succeeds and the answer is not truncated.
3. 16 GB / 8 GB card + 16/32 GB RAM via `lowmem-sim`: 1M context + 2-4 conversations, caches shrink to floors, no
   refusal / truncation.

## Open questions

- **Why did the P40 tier give exactly 0?** The early-returns in `relieve_ram_floor` (`expert_source.cpp:3534-3545`)
  are the candidates (cudaHostAlloc / at-floor / empty / non-page-aligned arena). The fix makes the K/V grow take
  from the PLE cache regardless, so the grow no longer *depends* on the tier giving - but if the tier is meant to be
  able to give on that rig, its floor/registration state is worth a separate look.
- **Batch path ordering:** should `ram_reclaim` drain the PLE cache / expert tier *before* parking a conversation
  (cheapest-first), or is parking already cheaper than a tier trim on some rigs? The plan says cheapest-first; the
  batch change (2b) should preserve that.
- **Elastic budget growth:** whether `SAGUARO_ELASTIC_SLOTS_MIB` should be allowed to grow from the expert VRAM
  cache at runtime (via `vram_giveway`) rather than being fixed at load.

## Notes on process

- Commits are named-path (`git add engines/qfn/src/program/generate.cpp`), no attribution lines.
- `scratch/` (build dir, `inventory.md`, `build-kvp.log`) is not committed.
- This REPORT is committed per the task instruction ("write ./REPORT-kv-priority.md ... and commit it"); the plan's
  "never commit REPORT/PLAN files" is read as covering the PLAN and intermediate scratch reports, with the final
  task REPORT force-added past the shared `info/exclude` the house way (as prior task reports were).