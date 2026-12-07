# REVIEW-RESULT.md - kv-vram-elastic-design (local review agent, CPU-only, in-worktree)

VERDICT: MERGE-WITH-NITS

Reviewed `git diff ec20e9978..HEAD` in this worktree against PLAN-kv-vram-elastic-design.md and
REPORT-kv-vram-elastic-design.md. The diff is DESIGN ONLY: exactly two new files, +514 lines,
no code. I re-derived the design's arithmetic independently, spot-checked ~60 of its file:line
citations against the worktree source, and checked every brief item (scope, feature-OFF identity,
locks/threads/stdout, generated files, tests, paths/secrets, commit hygiene). The design answers
every item the plan names, the math holds, and the citations are accurate except for the nits
below. No HIGH or MEDIUM findings. Nothing was edited, built, run or committed but this file; no
GPU anything (no build, no engine, no test binary, no `nvidia-smi`); nothing outside the worktree
read, listed or written.

## What the diff under review is

`ec20e9978..HEAD` is two commits on `saguaro/q1-kv-vram-elastic-design` (merge-base with
ec20e9978 = ec20e9978 itself, the plan's base):

- `1cb1dec9e` - `docs/design/kv-vram-elastic.md`, new, 395 lines. The design.
- `3ce116295` - `REPORT-kv-vram-elastic-design.md`, new, 119 lines. The coder's report.

`git diff --stat ec20e9978..HEAD` = 2 files, +514, both additions, nothing else. No engine
source, no header, no `serve/qfn_engine.py`, no test module touched - so the generated-file rule
is engaged nowhere and there is no code to compile, run or test.

## Plan compliance (PLAN-kv-vram-elastic-design.md)

Every item the plan names is in the doc, at the cited sections:

- **Where the window is fixed today** - doc §1 (`docs/design/kv-vram-elastic.md:8-45`): the four
  `g_kv_resident` fix-points (parse/validate/set, `kv_plan`'s mode-1 slot count, the `qsa_state_init`
  carve, `m.n_slots` baked into the captured graphs) plus why the elastic-slot budget cannot already
  grow it. All four sites re-verified: `generate.cpp:3231` (`--kv-resident` parse),
  `generate.cpp:4001-4005` (validate + `qsa_set_kv_resident`), `layer.cpp:622` (`g_kv_resident`),
  `layer.cpp:2237-2239` (set + `qsa_kv_resident_min()` = 20480), `layer.cpp:1509-1527` (`kv_plan`;
  mode-1 slots = `ceil(max(g_kv_resident, 20480)/page_size)` at :1523-1524), `layer.cpp:2769`
  (`add(b, p.slots, true)` - the range reserves `p.slots` units), `slot_sizing.hpp:37-44`
  (`slot_units` caps at `a.units`, :43), `layer.cpp:2727-2821`/`:2860-2868` (the carve; the five map
  arrays at exactly `p.slots`, :2862-2866), `kv_stream.cu:91` (`resolve_kernel` takes the map by
  value) and `:120` (`n = (int) m.n_slots`), `kv_stream.hpp:65` (fixed addresses), called from
  `qsa_layer` at `layer.cpp:3393` via `qsa_kv_resolve` (`layer.cpp:3127-3135`).
- **Grow/shrink protocol** - doc §3.3-3.5: granules (2 MiB chunk = 496 int8 slots = 1,984 cells;
  logical step `SAGUARO_KV_RESIDENT_ELASTIC_STEP` 8192 per the `kvg.step` precedent at
  `generate.cpp:9482`/`:9493`), eviction order (chunk-granular coldness, page table re-pointed
  before unmap, host copy authoritative per `kv_stream.hpp:16-17`), and the re-check points
  (the ~1 Hz settle where `giveway_step`/`eidle_tick` run - `generate.cpp:15748`, `:21169`; the
  admit/read fit - `session.cpp:215-272`, `generate.cpp:15510`, `:6717`; a resume - the `kvg_trim`
  hold rule inverted, `generate.cpp:9632-9639`, #1128). The captured-graph fix (`ctl[10]`, live slot
  count in the map's free control int) is sound: `kKvCtlInts` is 16 with ints 10-15 free
  (`kv_stream.hpp:78` - u64 counters take 4-9, confirmed at `kv_stream.cu:162-165` and
  `:334-337`), the kernels that read `m.n_slots` are exactly the three the doc names
  (`kv_stream.cu:120` resolve sweep, `:186` reset loop, `:234` enqueue guard; RT = 1024 at `:24`),
  and the `m.n_slots` fallback keeps every existing graph byte-identical.
- **Batch slots + prompt reserve interaction** - doc §3.6: correctness arrays first
  (`session_slot_fit`/`session_host_fit` chain, `session.cpp:215-293`), the moving conversation never
  gives way (`idle_reclaim.hpp:8`), the window frozen while a prompt chunk is read
  (`generate.cpp:15073-15074`), never mapped into the loan `[first_now, slots)`
  (`generate.cpp:9540-9543`, `:10431-10433`, `:15131-15134`), `split_pf_mib`/`stage_room` arithmetic
  untouched (`generate.cpp:5382-5396`, `:5420-5421`, `:5481-5493` - the formula
  `160 + chunk*680/1024 + 96-blob ring` re-read at `:5420-5421`, the 96/1000 MiB window/drafter
  constants at `:5429-5430`), the startability gate sees the same numbers
  (`generate.cpp:5664-5676`).
- **The switch** - doc §4: `SAGUARO_KV_RESIDENT_ELASTIC`, default off, requires `--kv-resident` > 0,
  `vmm_available()` and serve, falls back with one `vmm_reason` line (`vmm.hpp:35-38`); distinct
  from `SAGUARO_KV_VRAM_ELASTIC` (`generate.cpp:247-248`, `docs/SETTINGS.md:2288`) and `--kv-grow`
  (gate re-read at `generate.cpp:6144-6152`: one GPU, `--kv-resident <= 0`, no `--batch`, profile,
  every expert in RAM).
- **Expected gain from the PCIe numbers** - doc §5: see the arithmetic re-derivation below.
- **Test plan for a card check** - doc §6: CPU-only items 1-3, on-card items 4-10 for the manager.
- **"No code changes beyond the doc"** - honored (diff = doc + report).

## Arithmetic re-derived independently (all confirmed)

- Selection width `idx_top_k + idx_block - 1` = 2048 + 4 - 1 = 2,051 cells = 513 blocks
  (`qsa.hpp:127-136`, `geometry.hpp:46-47`). Window 32,768 cells = 8,192 blocks; coverage
  50.0% / 12.5% / 3.125% at 64K / 256K / 1M. Uniform-selection misses/layer/step <= 256 / 449 / 497
  (513 x (1 - coverage); the doc floors at 64K and ceils at 256K/1M - all valid integer bounds).
- Bytes/step (10 QSA layers x 4,224 B): 10.31 / 18.09 / 20.02 MiB (doc: 10.3 / 18.1 / 20.0);
  at 12 GB/s: 0.90 / 1.58 / 1.75 ms; cells no longer staged (misses x 4 x 10): 10,240 / 17,960 /
  19,880. Token wall 92 tok/s = 10.87 ms (`docs/MODELS.md:427`); shares 8.3 / 14.5 / 16.1%
  (doc: ~8 / ~15 / ~16%). 97.9 tok/s on 2x T4 confirmed at `docs/BENCHMARKS.md:38`.
- Page sizes re-derived from `kv_block_bytes` (`kv_stream.cu:208-216`) with `n_head_kv` 2,
  `page_size` 4, `head_dim` 256: int8 4,224 B, q4_0 2,304 B (`kv_q4.hpp:33-37`), K8V4 3,264 B
  (`kv_q8.hpp:22-26` + `kv_q4.hpp:33`). 2 MiB chunk = 496 int8 slots (496 x 4,224 = 2,095,104 <=
  2,097,152; 497 would exceed) = 1,984 cells. Over-carve at 1M: 5 x 262,144 x 4 B = 5 MiB.
  Coldness D2H: 8,192 slots x 8 B = 64 KiB. Full-window VRAM: 660 MiB / 2.58 GiB / 10.3 GiB
  (10 layers); per-card at 2-3 of 10 layers: 165-198 MiB / 0.64-0.77 GiB / 2.6-3.1 GiB.
- MTP verify floor argument: 8 x 514 = 4,112 distinct blocks < the 5,120-slot floor
  (20480/4); DMTP's verify window of 8 confirmed at `docs/MODELS.md:383`, the verify resolve at
  `verify.cpp:2086`. PCIe 3.0 x16 = 15.75 GB/s theoretical; the 12 GB/s unmeasured-link price at
  `generate.cpp:9397`; `probe_pcie_h2d_gbps` spans `generate.cpp:2640-2697`.
- Anchors: +5.4% decode at 128K, 5/5, R9700 (`tune_knobs.py:81-83`, arm `kv_resident_64k`,
  `--kv-resident 65536`); 22-34% lost below the context, never-pick list (`tune_knobs.py:151-164`);
  tuner offers 32768/49152/65536 (`tune_knobs.py:147`); setup writes 32768
  (`docs/SETTINGS.md:2422`). 4x T4 = PCIe 3.0 x16 (`docs/BENCHMARKS.md:27`).

## Citation spot-checks (~60 sites, all verified against the worktree)

Beyond the plan-compliance list above, confirmed: `kv_stream.hpp:1-21` (the header comment),
`:116-124` (`kv_pool_block_hash`/`kv_host_block_match`); `kv_stream.cu:162-165` (counters),
`:169-180` (copy kernel = zero-copy host reads), `:223-243` (resolve enqueue; guard `:231-238`),
`:330-342` (counters reader; overflow = `ctl[3]`); `layer.cpp:746` (`SAGUARO_KV_HOST_ELASTIC`
read), `:1398`/`:1473`/`:1478` (ElasticPool, grow/shrink), `:1561`/`:1598`/`:1619`/`:1627`/`:1639`
(SlotBudget + add/give/take/release), `:1659-1670` (`vram_relief`), `:1707-1738`
(`follow_fill_locked`; `kSlotFillPending` fills 0xFF = -1, zero fill = 0 - the doc's "-1 / -1 / 0"
rule), `:1761`/`:1773` (`qsa_slots_grow`; all-or-nothing), `:1810` (`qsa_slot_trim`), `:1988`
(the `SAGUARO_KV_VRAM_ELASTIC` gate `g_kv_resident > 0 && host_elastic_on() && vmm_available()`),
`:2673` (`qsa_state_bytes`), `:2783-2805` (the mode-0 ElasticPool treatment the design extends);
`generate.cpp:9466-9472` (the give path's own words), `:9503-9504` (quiesce contract),
`:9540-9543` (loan guard), `:9558-9563` (`slot_give_guard`), `:9588-9590` (device_sync before
unmap), `:9619-9624` (the grow line's shape), `:9640-9665` (give-back loop), `:7445+` (cache
sizes itself), `:6160-6165` (the `qsa_set_vram_elastic` serve scoping); `vmm.hpp:1-7`/`:33-43`/
`:69-70`; `vram_giveway.hpp:32-44` (band = hysteresis, :38-40); `vram_policy.hpp:22-28`
(`safe_floor_mib` 512/1024); `idle_reclaim.hpp:1-27` (`cache_short`, 90%); `vram_live.hpp:1-12`;
`session.cpp:215-293`; `geometry.hpp:80-81` (`n_qsa_layers()` = 40/4 = 10), `:86-106`
(`qwen4_35b_a3b`, n_layers 40); `expert_cache.cpp:31-72`; `docs/MONITOR.md` exists; commit
`ee8e3dc89` (the unit-tested-sizing-helper pattern) exists; `vmm_grow_test` is a fake-allocator,
no-GPU test (`vmm_grow_test.cpp:5`, `CMakeLists.txt:218-220`); `kv_stream_parity` is the counters'
existing seam (`kv_stream_parity.cpp:208`, GPU test, `CMakeLists.txt:1527-1530`).

## Findings

No HIGH, no MEDIUM. Six LOWs - all non-blocking; the design is sound and mergeable as-is.

**LOW-1 - the design does not say what `kv_stream_reset` does to `ctl[10]`.** The fallback
(`docs/design/kv-vram-elastic.md:111-113`: kernels read `ctl[10]`, fall back to `m.n_slots` when it
is 0) meets `reset_kernel`, which zeroes the WHOLE ctl array including int 10
(`kv_stream.cu:191`, `if (i0 < kKvCtlInts) m.ctl[i0] = 0;`). Reset runs at state init
(`layer.cpp:3037` - harmless there, the window is at its start size) and at runtime in
`qsa_rope_move` (`layer.cpp:2659` - a mid-conversation RoPE/table rebuild). After any such reset the
grown window silently falls back to `m.n_slots` until the next grow trigger rewrites `ctl[10]`.
Correctness is preserved either way (the fallback is legal; reset also clears the page table, so
nothing stale is read; the window only shrinks, and the next settle regrows it), but the implementer
needs one line in §3.2: either reset preserves `ctl[10]` or the host rewrites it after every reset.

**LOW-2 - the PCIe-fetch share range is cherry-picked.** `docs/design/kv-vram-elastic.md:279-281`:
"on the 4-GPU 128K rig the PCIe expert fetches were 20-38% of a stream's time". The cited
`bench/results/2026-11-02-4gpu-4x128k/README.md:34-37` shows per-GPU shares of 1% (RTX 3060), 38%,
20%, 10% (the three V100s) - "20-38%" describes only 2 of the 4 cards. "Up to 38%" would be
accurate. (The rig is 3x V100 + 1x 3060 running GLM-5.3-Flash Maya, not the 4x T4 Qwen4 rig the
paragraph motivates; the doc does not claim otherwise, but the range overstates it for half the
cards.)

**LOW-3 - one citation points at the wrong switch.** `docs/design/kv-vram-elastic.md:248-249` cites
"the `SAGUARO_KV_GROW`/`SAGUARO_KV_VRAM_ELASTIC` reading pattern, `generate.cpp:6144`,
`layer.cpp:746`". `generate.cpp:6144` reads `SAGUARO_KV_GROW` (correct); `layer.cpp:746` reads
`SAGUARO_KV_HOST_ELASTIC` (`host_elastic_on`, `layer.cpp:744-746`) - `SAGUARO_KV_VRAM_ELASTIC`
itself is read at `generate.cpp:247-248` (`host_vram_main_env`). The cited lines are the right
pattern, the wrong name for the second citation.

**LOW-4 - one citation is off by a few lines.** `docs/design/kv-vram-elastic.md:177` cites
"`SAGUARO_VRAM_GIVEWAY_STEP_MIB`'s 256 MiB-a-round precedent, `vram_giveway.hpp:36-40`" - the step
env name and its 256 MiB value are at `vram_giveway.hpp:42-44`; :36-40 is the trigger/band comment.
(§3.4's `:33-40` citation for the band hysteresis is fine - the hysteresis sentence is at :38-40.)

**LOW-5 - one CPU-only test-plan item is not CPU-only.** `docs/design/kv-vram-elastic.md:330-332`
(§6 item 2) puts "a map with `ctl[10] = 0` resolves exactly as `m.n_slots` (the `kv_stream`
counters' existing test seam)" under "CPU-only first (the implementer, no card)". The seam it names
is `kv_stream_parity` - a GPU test (`kv_stream_parity.cpp:208`, `CMakeLists.txt:1527-1530`) - and
`resolve_kernel` is a CUDA kernel, so the resolve-parity half needs a card; only the fill-rules half
of item 2 is host-side. The on-card item 5 covers the parity case anyway. (Items 1 and 3 are
correctly CPU-only: `vmm_grow_test` is a fake-allocator test, `vmm_grow_test.cpp:5`.)

**LOW-6 - the report's wording overstates two things.** `REPORT-kv-vram-elastic-design.md:53`:
"then ten numbered GPU checks for the manager" - the doc's plan has ten numbered items IN TOTAL, of
which 1-3 are CPU-only and 4-10 are the SEVEN on-card checks; the report's own manager list
(`REPORT-kv-vram-elastic-design.md:85-96`) has seven. And `REPORT-kv-vram-elastic-design.md:75-76`:
"every file:line citation in the design doc was checked against the worktree's source before
committing" - the citations all exist and nearly all are exact, but LOW-2/3/4 above are off, so the
claim is a shade strong. Neither affects the design's substance.

## Brief checklist

- **Correctness bugs**: none in the diff (no code). The design's own reasoning holds: the `ctl[10]`
  fallback keeps every existing graph and call site byte-identical; the grow/shrink ordering under
  the existing quiesce contract (`generate.cpp:9503-9504`, `:15073-15074`) is race-free by the same
  argument the Give path already relies on; the shrink's evict-before-unmap keeps the host copy
  authoritative (`kv_stream.hpp:16-17`); the floor (20480 cells = 5120 slots) covers the resolve
  guard (RT = 1024, `kv_stream.cu:24`, `:231-238`) and the MTP verify window (4,112 < 5,120).
  LOW-1 is the one interaction the design leaves to the implementer.
- **Feature OFF unchanged**: trivially - no code changed. The design itself commits to
  byte-identical behaviour when off (the `ctl[10]` = 0 fallback; carve-as-today when off or no VMM),
  consistent with the house pattern (`generate.cpp:6160`).
- **Locks / threads / stdout**: no code. The design adds no new lock (it reuses `g_slot_mu`,
  `layer.cpp:1628` et al., and the existing quiesce contract); grows/shrinks run host-side on a
  quiet card, never in the token path, and log one line per event via a single fprintf - the `kvg`
  line's shape (`generate.cpp:9619-9624`), so no new interleaving surface.
- **Generated file**: `serve/qfn_engine.py` not in the diff (nor any generated file) - rule engaged
  nowhere.
- **Tests that exercise the change**: nothing to exercise (design only). The doc's §6 test plan is
  the forward plan; its CPU-only scoping is right except LOW-5. The report's "Tests run: none, and
  none were due" is accurate - the plan names no test modules, so I ran none.
- **No paths outside the repo, no secrets**: both committed files scanned for absolute paths
  (/data, /home, /tmp, /opt) and secret patterns (password/secret/api-key/private-key) - clean; all
  references are repo-relative.
- **Commit hygiene**: two named-path commits (`git show --stat` each = exactly one file), author and
  committer Ken Sanislo only, zero attribution lines (no Co-Authored-By / Assisted-by /
  Claude-Session / Generated-with trailers in either body). The REPORT was force-added past the
  shared `info/exclude` that names it (line 637, and the generic `REPORT-*.md` at line 28) - the
  house way, matching the history's precedents (33d880d5b, c68c38f83, c32fd3950, 4cf7f539c,
  a3aed541a, 3a32c32cb, 0a00fc657, 4582bb764, 217dc3ae4; dev later drops task reports, 6138a04be,
  cdbbb08c7). The PLAN is left uncommitted per the plan's own rule (`info/exclude`:636 names it;
  worktree clean). Base = ec20e9978 confirmed via merge-base.

## GPU tests left to the manager

None are due for THIS diff (design only - there is nothing to run). The design's §6 on-card items
(`docs/design/kv-vram-elastic.md:336-369`) are the test batch for the future implementation, in
short: (4) build `saguaro-qfn` with `SAGUARO_BUILD_TESTS=ON`, CPU suite green; (5) greedy
correctness A/B, switch off vs on, at 64K/256K held past the window - same tokens - plus a grow
mid-decode, a giveway-trigger shrink mid-decode, and a park/resume (`SAGUARO_ELASTIC_IDLE=1`,
short `_IDLE_S`) with identical answers; (6) `kv_stream_counters` at 64K/256K/1M off vs on - misses
fall toward zero, `ctl[3]` (overflow) never set, grow/shrink lines carrying cells/MiB/source/mS;
(7) the four give-backs one at a time (giveway trigger, `cache_short` pressure, prompt-loan freeze,
idle park), all past `SAGUARO_DEBUG_SLOT_GUARD=1` with zero guard events; (8) `--bench` decode off
vs on at 64K/256K/1M, solo and `--parallel 4`; (9) the fallbacks (no VMM card, `--kv-resident 0`,
mode 0, Windows/HIP/Metal) - one line each, byte-identical to the switch off; (10) the load's
`DeviceNote` table, `VramLive` and Monitor accounting. The report's open questions (the zero-copy
read rate vs the 12 GB/s DMA assumption, one band with three customers, slot fairness across growing
windows, the window-vs-cache trade at 1M on a split rig) are the right ones for that batch.

## What I ran

Only git reads and source reads in this worktree (`git log`/`diff`/`show`/`merge-base`,
`git check-ignore`, reads of the cited files and the two committed files). No build, no test module
(the plan names none), no engine, no GPU command of any kind, nothing outside the worktree touched,
no scratch files needed. No code edited; this REVIEW-RESULT.md is the only file written or committed.