# REPORT-ple-auto-oom2: the 1.3.5 blocker's second round - the stock config's expert RAM is the ARENA, and nothing turned the tier on

Base: saguaro/release/1.3.5 (v1.3.5-rc2, e0806cf3a - it carries ple-auto-oom's d3ad433d8..598f4fcb5). The branch was
fast-forwarded from ec20e9978 onto the plan's base first (the same move ple-auto-oom's report records). Five commits,
one per step plus the CHANGELOG; named paths only, no attribution lines.

## What the code actually does (the finding the plan's NOTE asked for)

The plan's NOTE: "the resident/expert RAM tier must be getting switched on implicitly later (a Pascal / low-VRAM
default, or FileExpertSource's own auto), after the PLE decision, while `o.resident_cpu_experts` is still false when
ple-auto-oom's check runs. Find where it turns on."

**Nothing turns it on.** The resident mode is set by the command line only (generate.cpp:3594-3615:
`--resident-cpu-experts`, `--resident-experts`, `--resident-budget-gib` - each sets `o.resident_cpu_experts` and the
others it needs; no engine path, no Pascal/low-VRAM default, no env reads it). The stock beta config carries no
`--resident-*` flag, so `o.resident_cpu_experts` is false at the decision and stays false - and FileExpertSource is
never used at all: the expert source is chosen by `if (o.mmap_experts)` (generate.cpp:7278), and with no
`--mmap-experts` the engine takes the **ARENA** branch (generate.cpp:7380-7516): `ArenaExpertSource::open` reads
**every** expert of the pack into one anonymous RAM arena (the layout's `total` bytes plus one blob of slack - the
same figure its own #633 RAM check uses, expert_source.cpp:6471-6500), then registers/pins part of it for the GPU.
The server's own start line for this config said exactly that - "loading the experts into RAM (about 25 GB) and
locking part of them for the GPU" is `experts_loading_words`' default branch (serve/qfn_engine.py:640), the shape
with no `--resident-budget-gib`, no `--resident-experts` and no `--mmap-experts`.

So the RAM that kills the 31 GiB box is the arena's whole load - not FileExpertSource's tier (the plan attributed it
there; the production log's "FileExpertSource: host RAM plan" line is the OTHER config's - the one carrying
`--resident-budget-gib 8`, which does set the resident mode at parse time and does take the FileExpertSource path).
Both shapes now count: the decision computes the expert RAM claim for EVERY config shape up front, in one function.

The rc2 sequence, in the code's terms: decision counted tier 0 (ple-auto-oom's step 1 counts the tier only with the
resident mode on) -> room 15.29 GiB >= the 10.73 GiB table -> `ram` -> the table reopened mapped and locked, mlock
failed (ENOMEM), "loaded (not locked)" -> the downgrade's old gate (`left` under the 4 GiB margin alone) did not fire
(the table's pages are the shard's FILE-BACKED ones - PleIo::Mmap maps the original GGUF shard read-only,
ngram.hpp:143-161 - so MemAvailable still counts them and `left` read ~19 GiB) -> the arena then loaded every expert
over it -> the kernel OOM-killed the engine (dmesg anon-rss 21.99 GB).

## What changed (per step, per commit)

### Step 1 (24c2563b6) - one function for the expert RAM claim; the decision counts it
- `engines/qfn/include/strata/core/expert_source.hpp`: `detail::expert_tier_want(...)` next to
  `clamp_resident_budget` - inline in the header so every caller shares the ONE definition (the house move of
  ple-auto-oom's step 3). The host RAM bytes the engine's expert RAM takes for THIS config, by shape:
  - a named budget (`--resident-budget-gib N`, after the cap generate.cpp applies above the decision): N;
  - the resident mode on auto (no budget): the what-fits clamp - `clamp_resident_budget(kResidentWhatFits, ...)`,
    the same call pin_cache_complement's soft retry makes (available less the headroom and the clamp's 256 MiB);
  - **no resident mode and no `--mmap-experts` - the stock config's shape: the ARENA's whole load**, the layout's
    `total` + `max_blob` (the figure `ArenaExpertSource::open`'s #633 check uses);
  - `--mmap-experts` with no budget: 0 - the file cache IS the tier, nothing claimed up front.
  An unloaded layout (or a model with no experts) counts 0, as before.
- `engines/qfn/src/program/generate.cpp` (the decision block, ~7188): `pf.tier` is now `expert_tier_want(...)` on
  the loaded layout's figures - replacing ple-auto-oom's step 1 `if (pf.tier == 0 && o.resident_cpu_experts && hm_ok)`
  (which counted the auto tier only with the resident mode on, and never the arena). The decision line's
  "less the X GiB expert tier" is the real number for every shape; `ple_auto.hpp`'s `decide` is untouched (pure,
  unchanged - the plan's rule lives in the facts it reads).

### Step 2 (b8fd4cb9e) - the host-RAM plan counts the PLE table when the PLE is in RAM
- `engines/qfn/src/program/generate.cpp` (the `ram_others` block, ~10236): the plan's `ple` want is the table's own
  bytes (`rows x row_bytes`) when the table is open in `PleIo::Mmap` (the `--ple-io ram` mode, or auto's choice) -
  ram mode carries no row cache (row_cache_rows() is 0 in Mmap mode, ngram.hpp:212-214), the table IS the PLE
  consumer's RAM. Direct keeps the row cache's want, as before. FileExpertSource's plan (plan_host_ram inside
  pin_cache_complement) then keeps the sum of PLE-in-RAM + the tier + the room under the machine's available RAM by
  cutting from the bottom of the order - context (the tier) first in the order's head, the caches giving way first
  in the cut (the memory rule). The decision (step 1) already counted the tier beside the table, so whichever runs
  first the sum holds; the what-fits retry (#467) passes no `others` and re-reads available at pin time, which
  already excludes the table's pages - unchanged. `host_ram_plan.hpp` itself is untouched.

### Step 3 (48af5a4a3) - the mlock-failure downgrade's gate, against this log
- `engines/qfn/src/program/generate.cpp` (the downgrade block, ~7246): the gate was `left < kReserveBytes` (the
  4 GiB margin ALONE) - the rc2 log shows why it missed: the table's file-backed pages kept MemAvailable at ~19 GiB,
  over the margin, while the arena's ~20 GiB anonymous claim was already doomed. The table's bytes are faulted in
  either way, so what `left` must still hold is **the tier the decision counted beside the table, the committed K/V
  and the margin** (`need = sat_add(sat_add(pf.tier, pf.kv), kReserveBytes)`); under that sum the table gives way -
  reopened direct with the rule's row cache, and the line now says the tier's and the margin's figure. With the tier
  at 0 (the `--mmap-experts` shape, or an unknown layout) the gate degenerates to the old one, byte-for-byte the
  same decision. The stale comment's claim ("an unlocked table over the margin is left as it is: its pages are
  reclaimable and the OS gives them back") is gone - the rc2 box died with the table's cache still held.

### Step 4 (a24010e99) - the CPU test
- `engines/qfn/src/core/ple_auto_test.cpp`: +18 checks (50 total, the 32 standing ones unchanged). The plan's step 4,
  with THIS config's knobs (no resident flag, no `--mmap-experts` - `--expert-cache auto` does not enter the
  decision's arithmetic; it sizes VRAM later):
  - a fake 31.25 GiB / 20 GiB-available host, the arena's 18.25 GiB counted (18 GiB of experts + the 0.25 GiB slack
    blob, the Qwen4-35B-A3B UD-Q4_K_XL shape rounded): **direct**, the decision line carrying "18.25 GiB expert
    tier", the cache at the rule's floor;
  - the same box with a 4 GiB arena: **ram** (the sum stays under available - margin);
  - a 251 GiB host, the arena counted: **ram** (the fix must not turn auto into never-ram);
  - the sum check pinned: ram exactly when PLE-in-RAM + tier + K/V + margin stay under available, over it direct;
  - `expert_tier_want`'s shapes pinned: arena / mmap-experts-no-budget (0) / resident-auto (the clamp, 15.75 GiB as
    ple-auto-oom's test already pinned) / named budget (the budget, whatever the layout) / unloaded layout (0);
  - the downgrade's gate pinned on the rc2 box's figures: 19.3 GiB left - the old gate (under 4) MISSED it, the new
    one (under arena + margin = 22.25) fires;
  - the plan's side pinned through `plan_host_ram`: with the table's bytes as the ple want beside an 8 GiB tier on a
    20 GiB-available host, the plan is over-committed, the PLE cache gives way first, the tier keeps its ask, and
    the sum after the cuts is under the room.

### Step 5 (no commit of its own - scratch/, temp) - the standalone reproduction
- `scratch/ple_repro.cpp` (git-ignored, like all of scratch/): the decision code standalone, no GPU, no engine, with
  the figures the plan quotes from paul-rc2-server.log line 41 (the log and the config are NOT in the worktree - as
  ple-auto-oom's report already noted for rc1's). Room 15.29 with the tier at 0.00 and the margin at 4.00 reads
  MemAvailable as 19.29 GiB; the repro uses 19.30 (193/10) and prints room 15.30 - the log's 15.29 is the same
  figure at its own rounding. It reproduces:
  - (a) the bug: tier 0 -> "15.30 GiB of room are left ...: ram" - the log's line, modulo the 0.01;
  - (b) the fix: the arena counted (swept over 14-22 GiB of experts, the model file being 24.7 GB and the experts
    its bulk - the arena's exact bytes are the engine's layout's, not in the worktree): **direct for every one**
    (the choice is direct for any arena past 4.56 GiB, which is all of them);
  - (c) the downgrade's gate at `left` = 19.30 (the table's cache still counted): the old gate MISSED it, the new
    one fires for every arena past ~11.3 GiB.

### CHANGELOG (2d1925cd0)
- ple-auto-oom's 1.3.5 line amended, as the plan asks: the rc2 round (the stock config's shape - no `--resident-*`
  flag, the expert RAM being the ARENA's whole load - counted 0 and OOM-killed again), the one function, the plan
  counting the table, the downgrade's gate. The feature line (37) and the rest are untouched.

## Tests run (CPU only, the plan's one module, one at a time)

- `ple_auto_test` (engines/qfn/src/core/ple_auto_test.cpp), built fresh at HEAD with
  `g++ -std=c++20 -Wall -Wextra -Werror -O2 -I engines/qfn/include` (g++ 14.2.0): **zero warnings, rc 0, 50 checks
  passed** (32 standing + 18 new), run twice identically; the new decisions printed with their figures (above).
- `generate.cpp` and `expert_source.cpp`: `-fsyntax-only -std=c++20 -Wall` with the CUDA 13.1 headers
  (`/usr/local/cuda-13.1/include`, the toolkit's headers only - nvcc never invoked): clean at every committed step
  (the two known pre-existing warnings - 18382's unused `w`, 11321's `p2p_ok` - and none in an edited range). The
  intermediate states were checked too: each step's staged tree was syntax-checked before its commit (the staged
  generate.cpp written over the working copy, compiled, restored - the index never left alone).
- No GPU run of any kind: no CUDA/HIP test binary, no engine, no nvidia-smi, no card touched.

## The manager's list (GPU / card work, left undone here)

1. The full CUDA and HIP builds of the engine and the binary (only `-fsyntax-only` was run here).
2. **Paul's 31 GiB box with the STOCK beta config** (the release gate's served smoke + the mangonel/mortar smoke,
   the plan's card check): the `--ple-io auto` line must now read `direct` with the ARENA's size in it (the log will
   carry the layout's real `total + max_blob` - the worktree cannot know it), no mlock failure to downgrade (no
   table in RAM), no OOM. NOTE the arena itself still loads every expert (~18-20 GiB for this quant) on a box with
   ~19.3 GiB available: the arena's #633 line warns ("the expert arena needs X GiB but Y GiB is available") and
   loads anyway (recommend-not-force) - whether the box survives the arena ALONE (PLE direct or not) is what this
   run will say; rc1/rc2 died at anon-rss 21.99 GB with the table in the mix.
3. The mlock-downgrade staging on a card box (the plan's step 3, on hardware): force the lock to fail (a low
   `RLIMIT_MEMLOCK` or a full box) with a config whose decision is `ram`, and confirm the new gate fires (the line
   "under the X GiB the expert tier and the plan's margin need") and the table reopens direct; and the old shape's
   no-fire case (tier 0, `left` over the margin: the table stays).
4. The production shape's regression (Paul's `--resident-budget-gib 8` config, or any named tier): the decision line
   still counts the named budget (8.00 GiB) and chooses `direct` on the 31 GiB box (as rc2's production run did);
   the host-RAM plan line still prints (direct shape: the row cache's want, unchanged).
5. A big box (the 251 GiB shape): the stock knobs still choose `ram` on hardware (the test pins the rule; the card
   run pins the engine's reading).
6. `ple_auto_test` in the tests-on tree (ctest), and the auto-ram-vs-auto-direct exactness gate (the same tokens in
   both modes - the mode code is untouched here, listed as before).

## Open questions

1. **The arena shape is over-committed on a 31 GiB box even with PLE direct** (the finding above, item 2 of the
   manager's list). The engine-side fix makes the PLE decision correct for the shape; whether the arena should
   refuse or downgrade itself when available < its need (it warns, it does not force - #633's rule), or whether the
   setup should always write a named tier for such PCs, is a product decision this plan did not ask for. See the
   setup answer below - the evidence says such a PC wants the tier.
2. **The plan's attribution vs the code**: the plan named FileExpertSource's host RAM tier as the killer; the stock
   config actually takes the ARENA path (FileExpertSource runs only with `--mmap-experts` or a resident flag). The
   fix covers both (expert_tier_want gives the figure for every shape), so nothing turns on the attribution - but
   the record should carry it, and the production log's "FileExpertSource: host RAM plan" line belongs to the OTHER
   (tiered) config.
3. **Paul's two configs** (the NOTE's second question - what the setup writes and why they differ): `write_config_qwen4`
   (saguaro.py:11553-11555) writes `--resident-budget-gib` ONLY when the RAM question's answer is under the top
   (`qfn_ram_question` returns a budget; saguaro.py:1307-1331). On a 31 GiB PC the question IS asked (ram <= 64:
   tools/ram_budget.py's ASK_RAM_MAX_GIB): the menu runs from the floor (4 + min(8, spill)) to the top (4 + spill,
   spill = the experts outside VRAM), and the recommendation is the largest pick at or under 0.4 x RAM. Paul's
   PRODUCTION config's `--resident-budget-gib 8` is exactly a below-top answer (12 - the 4 GiB held = 8, the
   recommendation's shape on a 31 GiB box). The STOCK beta config's missing flag means one of: the TOP answer
   ("fastest, little left for other apps" - the dedicated shape, the arena), a spill at or under 8 GiB (no question
   at all - a card holding most experts), or a config written by hand / before the question. Which one, the worktree
   cannot say (paul-beta-config.json is not here). **Should the setup write a tier for such a PC?** On the evidence,
   yes: the arena shape claims every expert (~18-20 GiB for Qwen4 UD-Q4) on a box with ~19.3 GiB free - over-committed
   by construction, and 1.3.4's gate passed on the same box with the 8 GiB tier named. Flagged, not done (the plan's
   scope is the decision; a setup change would be a new product call - and the engine now counts the arena either
   way, so the PLE decision is safe for both).
4. **The arena's exact bytes on Paul's box** are the engine's loaded layout's (`expert_layout().total`), not in the
   worktree: the repro sweeps plausible expert totals (14-22 GiB) - the choice is direct for every one past 4.56 GiB.
   The next run's log line carries the real figure.
5. **`--shared-expert-arena`**: expert_tier_want counts the arena's full claim even when the arena file is shared
   (it may already be in RAM for another engine - the #633 check does not check the shared file either). Over-counts
   in that rare shape -> conservative (direct). Bounded, noted.
6. **The plan's K/V in the sum**: the host-RAM plan does not subtract K/V separately (committed K/V is already out of
   MemAvailable; the decision's `pf.kv` covers the reserve for what commits later - it read 0.00 on Paul's box).
   The plan's sum (PLE-in-RAM + tier + K/V + margin under available) is enforced by the decision, which counts all
   four, and by the plan's cut order for the tier's share. Unchanged semantics, noted for the record.
7. The repro's available is 19.30 GiB (193/10) against the log's 15.29 room + 4.00 margin = 19.29 - the 0.01 is the
   log's own rounding; the choice and the gates are unaffected at any figure in between.

## Hygiene

Five commits, each naming only its paths (generate.cpp's three edits were split per step with per-step patches under
scratch/, each intermediate state syntax-checked before its commit); no `git add -A`; no Co-Authored-By /
Claude-Session / Assisted-by lines; PLAN-ple-auto-oom2.md stays uncommitted (the shared exclude names it, the house
way); this report is force-added past the shared exclude that names REPORT-*.md (the house way, `git check-ignore -v
--no-index` checked, the file never read directly); scratch/ holds every temp file (the patches, the repro, the test
binary and its output - all git-ignored); relative paths only, nothing outside the worktree touched (the CUDA 13.1
toolkit's headers were used as compiler includes only); no GPU, no engine, no nvidia-smi; serve/qfn_engine.py
untouched (no server.py change, so no regeneration).