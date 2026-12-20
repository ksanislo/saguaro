# REPORT-p40-beta-divergence - why 1.4.0-beta.12 and 1.3.13 give different greedy text on Paul's P40

The plan's five suspect areas are diffed v1.3.13 -> this base (1.4.0-beta.13), with a new tool that resolves the
SAGUARO_* settings a tree gives for an arch and a config and diffs two trees.  Verdict up front: **no unintended
token-changing difference was found in the five areas on a config that sets nothing** - the P6 row move was value
for value, the sm_61 row applies identically, the greedy sampler is byte-identical, the kernel sources on the sm_61
decode path are unchanged or observe-only.  The differences that COULD change tokens, ranked: (1) a config that sets
one of the eighteen env names the settings-1311 conversion made dead (the tool names them; the manager's one command
below checks Paul's config), (2) the expert tier/lane split at answer time - the two non-bitwise sm_61 row members
(SAGUARO_TSUM, SAGUARO_SM61_EXPERT_GRP) and the lane residency both move bits, and 1.4 changed the memory-pressure
measurement and give-back pacing, (3) the cvec=0 slot honour, conditional on a control vector the gate config does
not carry by default.  Nothing needed a fix on the 1.4 line, so the plan's fix clause lands as the pin the plan
named: tools/test_resolved_settings.py pins the resolved sm_61 / sm_75 / gfx1201 settings to v1.3.13's.  The plan's
UPDATE 1 (the P40 prompt-read cost) is answered in its own section below: the four prompt-path areas it names diff
clean - no changed sm_61 prompt-path default or kernel choice exists - so the cost is ranked as candidates elsewhere,
led by the 1.4 memory runtime's pressure/give-back path on the 32 GB host and the memory-runtime env names a tuned
config may set (the tool's READ-DROPPED: 11).

## What changed (3 commits on saguaro/q1-p40-beta-divergence)

- e3ce80f5a - tools/resolved_settings.py: the resolution/diff tool (the plan's step-1 deliverable).
- 6a5173c86 - tools/test_resolved_settings.py: the pin (the plan's step-2 test clause), 6 tests.
- 53680e9af - the tool's dead_env flag: a config's env block naming a store-managed switch is now said, not
  dropped silently (the one config shape a beta can answer differently for).

No engine, kernel, config or doc source changed; serve/qfn_engine.py untouched.

## Step 1 - the five areas, diffed

### 1a. Arch rows / tuning tomls vs v1.3.13's nv_defaults/arch_defaults (the P6 move)

Identical, value for value, checked two ways - by eye and by the tool compiling each tree's OWN lookups:

- The nv rows: v1.3.13's nv_defaults.cpp:21-117 (sm_86 9 keys, sm_75 9, sm_60 8, sm_61 7) == the generated
  kQfnNvRows (include/saguaro/config/arch_rows_generated.hpp:59-104, from runtime/tuning/qfn.toml): same keys,
  same values, same order, same off switches (SAGUARO_SM86_PERF / SM75_STACK / SM60_PERF / SM61_DEFAULTS).
  The sm_61 row's seven members are all there: PATTN_SM60=1, DENSE_F32=1, KQ_SPLIT=1, EXPERT_V2K=1,
  SM61_EXPERT_GRP=1, TSUM=1, SIDE_MIXER=2.
- The AMD rows: gfx1200/gfx1201 (6 keys each) and gfx1151 (19) == v1.3.13's arch_defaults.cpp:14-77; the igpu
  rows (5 keys x gfx1103/1150/1151) == :116-122.  The matching is the same set: 1.3.13's gfx_arch_is_gfx12 IS
  gfx1200||gfx1201 (gfx_arch.hpp), exactly the generated rows' targets; exact-cc matching unchanged.
- The apply site is the same: generate.cpp:3739 (this tree) vs :3931 (v1.3.13) - same gate (every visible card
  shares one compute capability), same position (before any engine code reads its switches), apply skipping a
  name the user already set.
- The ds4 rows are empty in both.

No lost or changed row.  (The tool's diff over a v1.3.13 tree extracted with `git archive`: every row name
resolves to the same value from a row on both sides.)

### 1b. SAGUARO_* defaults resolved for sm_61 + this config

The tool (tools/resolved_settings.py --arch sm_61 --other <tree> [--config <json>]) resolves both trees' rows
through their own compiled lookups, the settings store (config/settings.toml + the config's settings block +
the old-form shim where one exists), the config's env block and the process env, and names per name whether the
difference matters.  Result over a v1.3.13 tree: **1791 names resolve identically; 18 differ**, and all 18 are
the settings-1311-env-to-toml conversion (merged as 24f5b0db8): the nine P40 names (SAGUARO_HC_P40,
SAGUARO_QKV_PACKED, SAGUARO_P40_SHGATE, SAGUARO_ATTN_P40, SAGUARO_P40_EXPERT, SAGUARO_ROUTER_P40,
SAGUARO_ROUTER_P40_DRY, SAGUARO_SCORES_P40, SAGUARO_TOPK_P40) and the nine spec-pipe names.  Each store default
is the v1.3.13 env-unset behaviour, checked at the read site it replaced (native_dense.cpp's hc_p40/qkv_packed
loads, verify.cpp's shgate, native_router.cu's two reads, the four kernel headers' on-checks; generate.cpp's
spec-pipe defaults at v1.3.13 :7408-7425 - 0/4/7/0.69/8/6/0.0/2/0.2).  The old env names are DEAD on this base
(no shim - the conversion's disclosed half), so a config's env block setting one is honoured by 1.3.13 and
ignored by 1.4: that is the one resolution fact a beta can answer differently for, and the tool flags it
(53680e9af) when --config names it.

The diff prints two more categories beside DIFFERS, and the 55 names in them are not unexplained: **READ-DROPPED:
11** - names read by a literal getenv on one side only.  Nine 1.3.13 reads and this base dropped (the removed
SAGUARO_SPEC_PROB / SAGUARO_SPEC_MIN_TEMP pair above, the removed SAGUARO_SLOT_TAKEOVER* trio, and the
memory-runtime names the 1.4 rework replaced: SAGUARO_RAM_PRESSURE, SAGUARO_VRAM_GIVEWAY, SAGUARO_SLOT_ADMIT_GAIN,
SAGUARO_ADMIT_MERGE_FIRST - UPDATE 1's candidate 2 ranks the ones a config can set), and two only this base reads
(SAGUARO_KV_HOST_ARENA, off by default; SAGUARO_OVERRIDE, the one sanctioned override channel).  **ENV-ONLY: 44** -
1.4-only settings-store names (SAGUARO_DRAFTING, SAGUARO_HOST, SAGUARO_MTP and the rest) that 1.3.13 has no store,
no row and no read for, so that side resolves nothing.  Neither category is a value difference for a config that
sets neither class; a config that sets a READ-DROPPED name is the same dead-name shape as the 18, and step 3's
command 1 prints all four categories.

Also checked and benign on the greedy path:

- SAGUARO_SPEC_PROB / SAGUARO_SPEC_MIN_TEMP: gone in 1.4 (verify_method.hpp's temperature table replaced the
  gate; 46f3768de).  The table's activation set equals the replaced gate's at the defaults (pinned by
  verify_method_test there), and a greedy request takes the greedy-match band in both trees - MTP drafts are
  verified by exact match, so the drafter's path cannot move a greedy answer.
- The 1.3.12/1.3.13 six (SAGUARO_DIRTY_CAP_MB, SAGUARO_QSA_BESIDE, SAGUARO_GDN_P40, SAGUARO_PREFILL_MMQ_SKIP,
  SAGUARO_SM61_DENSE_MMQ, SAGUARO_SM61_DENSE_MMQ_SKIP): env-reads-1313-settings is NOT an ancestor of this base
  (checked: 263eedac8 is not), rel13x-fwd IS - the six keep their env reads here, same as 1.3.13.  The pin test
  says so, so their conversion when it lands has to move the pin with it.
- no_peer: 1.3.13's top-level config key vs 1.4's settings.no_peer, with saguaro.py carrying the old key over
  (43f5552d0 + 4d23ff443).  Same resolution for a config that carries either shape.
- The config's env block rides to the engine's process env identically in both trees (serve/qfn_engine.py:4778
  here, :4619 there), and the rows/apply skip a name already set - user wins, same rule both sides.

### 1c. The decode step's op order (P4 units)

The P4 units (p4-unit-13/14/15/17/18/19 and the priority reads) moved code out of generate.cpp into seats
(read_run.cpp, admission_parse.cpp, ...); their branch reviews re-verified every move as verbatim (the p4-unit-19
review's normalized diff: "0 unexplained differences"), and the priority reads are off by default
(SAGUARO_PRIORITY_READS, 6a2572d85).  The bench is one request per slot, greedy, thinking off (maya_bench.py:79
sends `GEN n temperature=0 <ids>`; :813 the BGEN shape) - there is no interleaving to reorder.  No op-order
change found that could move a lone greedy answer.

### 1d. Sampling / penalties (cuda-batch-penalties, logit_bias)

- sampler.cu's greedy kernel is byte-identical (the `(apply_penalties)(...)` spelling is the int-14f ADL fix,
  "byte-for-byte the code before" - sampler.cu's own comment; the rest is mem_route).
- The batch-penalty port (dcc8182b8) and the batch-logit-bias work (3bde78b71 et al.) change the row decision to
  `slot_row_redraw(sp, pen, biased)` (host_sampler.hpp:271): a greedy row with neither penalty nor bias skips the
  redraw and keeps the window's pick - the same set 1.3.13's `sampler_greedy_request(sp) && !pen` skip had for an
  unbiased row.  A request that sends neither penalties nor logit_bias takes the identical path; the bench sends
  neither.
- A request WITH penalties now gets them in batch slots where 1.3.13's release line ignored them (the 1.3.12 fix,
  CHANGELOG) - not the bench's shape, but a real difference for a client that sends penalties.

### 1e. The expert kernel dispatch on sm_61

- sm61_expert_grp.cuh and qsa_pattn.cu: unchanged between the trees.
- iq_kernels.cu: 4 lines (the mem_route include and one hadamard_signs allocation).  gemm.cu, prefill.cpp,
  basinkv.cu, native_mmvq.cu, ple.cu, shared_expert.cu, gr.cu, fused_gr.cu: the mem_route conversions and the
  MU-11 host-half moves (rope.cu's table builders verbatim into rope_host.cpp; native_rope.cu's switches verbatim
  into native_rope_host.cpp; shared_expert's native_bf16 global into its accessor, same condition).
- p40_expert_on() reads the store now (e2b092b53): default true == 1.3.13's env-unset on.
- mem_route is observe-only: routed_cudaMalloc IS the raw cudaMalloc plus a Ledger record (mem_route.hpp:322-329,
  "P2 is observe-only, the admission does not change").  No allocation the kernels see moved.
- The one non-mem_route change on a read path: SAGUARO_PARTIAL_PIN_GIB's explicit-0 parse (expert_source.cpp:4463,
  old "0 -> 24 GiB default", new "0 -> 0") - the disclosed paul-oom-140b6 fix, behind the SAGUARO_PARTIAL_PIN=1
  opt-in, off on the gate config's shape.

## Step 2 - ranking: what could change tokens, and the fix

1. **A config that sets a dead env name** (the 18 conversions; plus SAGUARO_SPEC_PROB / SAGUARO_SPEC_MIN_TEMP,
   removed).  1.3.13 honours the env name, 1.4 ignores it and runs the store default - a different kernel,
   different bits, a different answer from the first token the two paths disagree.  This is the only difference
   found that changes resolution.  It is NOT an unintended change (the conversion was the plan's own, disclosed:
   "the old env names dead - no new compat path per the plan", REPORT-settings-1311-env-to-toml.md), so the fix
   is not code: if Paul's config sets one, the value moves into the config's "settings" block under the key the
   tool names.  Whether Paul's config does is checkable without a card (the manager's command below).
2. **The expert tier/lane split at answer time.**  The sm_61 row's own comments admit two members are not
   token-identical: SAGUARO_SM61_EXPERT_GRP ("Not token-identical ... relative L1 ~1e-7", nv_defaults 1.3.13
   :102-108) and SAGUARO_TSUM ("a summation-order change ... 6 of 620 answers differ", :109-111).  Both apply
   identically here - but expert RESIDENCY also moves bits (tools/maya_bench.py:1267's own words: "a timing a few
   percent apart moves experts between the CPU lane and PCIe: other bits, other greedy answers"), and 1.4 changed
   the pressure measurement and give-back pacing (CHANGELOG beta.9/beta.10: the PSI-share fix after "2 of 5 fresh
   loads answered greedy prompts differently"; relievable_ram_bytes is new in expert_source.cpp).  Each build is
   deterministic now (the plan's observation), but the two builds can settle on different splits at answer time.
   Not statically decidable - it is the first thing the card runs below look at.
3. **cvec=0 honoured in batch slots** (slot-cvec-honour, dd0a1d38c; CHANGELOG: "A request with
   experimental_speed_projection: false gets the exact (unprojected) answer on an engine with a control vector
   loaded.  Before, it silently got the projected one.").  Conditional twice over: the engine must be started with
   --control-vector-scaled (none by default, generate.cpp:1129-1131; the gate check's notes name no control
   vector) and the request must send cvec=0 (the bench sends none).  A real 1.3.13-vs-1.4 answer change for a
   client that sends both - disclosed as a fix, not reverted.
4. Everything else diffed: no token-changing difference found (1a-1e above).

The plan's fix clause ("If one is an unintended change, fix it ... with a test that pins the resolved sm_61
settings to 1.3.13's (and the same for sm_75 and gfx1201)"): no unintended change was found, and the pin is
delivered anyway - tools/test_resolved_settings.py (6a5173c86) pins the three named arches' rows to v1.3.13's
own tables taken from the tag, the eighteen store defaults to the env-unset behaviour, and the dead-name
contract; a row that later goes missing, changes, or stops applying fails it.

## UPDATE 1 - the P40 prompt-read cost (the plan's UPDATE 1, 12-20 11:45)

On Paul's P40 (par4 131K config, alternated b/p/p/b), beta.12 reads 2K prompts 852 vs 904 tok/s (-5.7 %) and 8K
987 vs 1042 (-5.3 %), while on 4xT4 beta reads +4..14 % faster.  The numbers: ref/forced-paul.out (force-added past
the ref/ exclude with a named path, the house pattern).  What it shows: 2K medians beta 854 (852-880) and 850
(827-881) vs prod 896 (846-903) and 911 (895-912); 8K medians beta 987 (962-988) and 986 (959-988) vs prod 1038
(979-1048) and 1046 (970-1053) - the medians sit apart in all four rounds, the ranges touch at their edges; beta's
1/2/4-at-once totals are faster in both rounds (51.9/49.9, 51.3/52.2, 53.3/52.9 vs 45.0/43.9, 46.4/46.8, 43.8/44.2)
and its decode is level within the overlap (86.2/93.1 vs 94.4/93.7; ranges 80.4-99.3 / 80.8-103.2).  The cost is
prompt-read-specific and consistent across rounds - not a box effect, not decode.

### The plan's four suspects, diffed v1.3.13 -> this tree (the step-1 static method, no card)

- **Prefill rows**: the sm_61 row is identical (1a; the tool resolves both trees' rows through their own compiled
  lookups).  Its prompt-path members' read sites: SAGUARO_DENSE_F32 and SAGUARO_HGEMM_SM60 are read in
  prefill/gemm.cu - whose entire diff is the mem_route allocation wrappers (the normalized diff, wrappers unwrapped,
  is empty); SAGUARO_PATTN_SM60 in qsa_pattn.cu (unchanged between the trees) and prefill.cpp - and prefill.cpp, all
  7163 lines, is byte-identical to the tag's except the routed_* wrappers (the normalized diff is empty but one
  blank line the removed include leaves).
- **MMQ/Q8 SM60 switches**: both trees read the same set of names on the prompt path (the prefill directory's
  literal-read scan: identical lists, 149 names each side).  q8_sm60.cuh and dequant_bf16.cu are unchanged;
  native_mmvq.cu's diff is the mem_route wrappers plus native_mmvq_supported moved verbatim into
  kernels/native_mmvq_host.cpp (the 18-type list identical, checked); native_dense.cpp's one-copy /
  SAGUARO_DENSE_MMQ decision is byte-identical (the q8_one_copy_matrix_ok call, same arguments).  The three new P40
  prompt switches - SAGUARO_SM61_DENSE_MMQ, SAGUARO_SM61_DENSE_MMQ_SKIP, SAGUARO_PREFILL_MMQ_SKIP (PR #24,
  CHANGELOG's beta section, "Off by default") - are opt-in and still literal env reads on this base (the pin's
  test_the_six_1313_reads_stay_env_on_this_base), so they cannot move a default config's read.
- **Chunk size**: the auto chunk scan, its byte-budget ring and set_ring_budget live in prefill.cpp - identical
  (above).  host_limits.hpp's auto_chunk_cap: the file is identical (diff empty).  generate.cpp's --prefill auto
  parsing (env_max, else 8192), own_chunk's 2048 default and the auto region: identical (window diffs empty:
  :3055-3080 vs the tag's :3577-3602, :3980-4010 vs :4172-4202, :4074-4130 vs :4259-4315).  The hand-written Qwen4
  prompt-kernel wrappers (kernels_qwen4.cu, moe_f16_kq_qwen4.cu, moe_fused_iq_qwen4.cu) are deleted and replaced by
  the build's generated variants - the same sources under the same SAGUARO_KGEO_QWEN4=1 define
  (engines/qfn/CMakeLists.txt:1099-1111, :3467-3468, BLD-4).
- **Prefill pipe**: prefill.cpp's pipe code identical (above); pipe_auto_test.cpp identical (diff empty);
  generate.cpp's --prefill-pipe parsing, set_pipe/set_pipe_auto and the saved-row logic identical (window diffs
  empty: :3086-3089 vs :3608-3611, :5876-5894 vs :5989-6007).  The auto fit only runs for a multi-GPU layer split
  (o.prefill_pipe_auto && multi_gpu, :5884) - a single P40 never takes it.

**The plan's hypothesis is not supported**: no changed sm_61 prompt-path default or kernel choice exists in the four
areas.  Every prompt-path code difference that does exist is one of: the mem_route wrappers (observe-only -
routed_cudaMalloc IS the raw call plus a Ledger record, mem_route.hpp:322-329, step 1e); the MU-11 host-half moves
(checked verbatim: gr_workspace_init in gr_host.cpp, ple_block_scratch_bytes in ple_host.cpp, native_mmvq_supported
in native_mmvq_host.cpp, plus step 1e's rope/native_rope/shared_expert moves); the settings-1311 conversions
(defaults pinned to 1.3.13's env-unset behaviour - they bite only a config that sets a dead name, ranking 2 below);
or one log-path change on the read loop: the per-chunk "PP" progress line went from std::printf + fflush(stdout)
(the tag's generate.cpp:14760) to strata::platform::protocol_printf - one lock-free write(2) to the dup'd protocol
fd (this tree's generate.cpp:13873; protocol_out.hpp:109) - cheaper than what it replaced, not a cost.  (The same
conversion covers the INFO line and every other protocol emission; the server reads the dup'd fd.)

So the cost lives outside the four areas.  Ranked candidates, each with its evidence and the check that decides it:

1. **The 1.4 memory runtime's pressure/give-back path - one structural path replacing 1.3.13's two mechanisms, on
   exactly this host shape.**  1.3.13: the bl31 staged host-RAM response (SAGUARO_RAM_PRESSURE, default ON,
   generate.cpp:13174-13183 there) - a 1 Hz monitor whose stage 4 "returns the lent RAM-tier slots (the prompt path
   reads those experts from the pack again)" - plus the qe4 VRAM give-way experiment (SAGUARO_VRAM_GIVEWAY, default
   OFF, :18200-18209 there).  This base: "THE ONE PATH for give-back to other programs (MEM-9)" replaces both
   (generate.cpp:17192-17215): the pressure thread samples foreign use and posts, the serve loop gives through the
   Broker's table at quiet settles, regrowth is "K/V first, then experts", and conversations pause (BWAIT) when the
   table is exhausted - shared mode only (:17203).  Between the two builds the behaviour changed on "P40 (32 GB
   host)" by name: beta.10's fix - "the first memory-pressure reading after a load counted the load's own stalls as
   host pressure, so the engine emptied its expert RAM tier and took it back seconds later.  Pressure is now
   measured over the monitor's own interval, not the kernel's 10-second average" (CHANGELOG) - and beta.9's regrow
   pacing - "It now grows back in the background, in steps that keep the reserve ... On a small machine it may stay
   trimmed (the experts are then read from the SSD)" (CHANGELOG; Paul's 32 GB host is the small machine).  The
   mechanism that fits the data: a prompt read streams every expert its chunk's tokens route to and re-reads a
   returned tier's experts from the pack (1.3.13's own stage-4 words), while a decode step touches few experts and
   stays compute-bound - a tier given back or staying trimmed mid-read moves prompt-read tok/s and leaves decode
   alone; on the 4xT4 box the same path does not bind (headroom) and T4 reads gain from the rest of 1.4.  Statically
   undecidable - whether it fires, and in which memory mode (the load block's own line says dedicated vs shared), is
   the two builds' full logs through one prompt-read run (the manager's list below).
2. **A config that sets one of the memory-runtime names 1.3.13 reads and this base does not** - the tool's
   READ-DROPPED: 11, a second dead-name class beyond the 18 (1b; the diff output prints it).  Nine names 1.3.13
   reads and this base dropped: SAGUARO_RAM_PRESSURE (candidate 1's switch - a tuned 32 GB host config setting =0 is
   exactly where prod keeps the tier and beta's MEM-9 path runs regardless: 1.3.13 honours =0 at :13180-13183
   there, this base has no read and the path is structural), SAGUARO_VRAM_GIVEWAY (1.3.13's default-off gate; here
   the gate is gone - the _MIB/_BAND_MIB/_STEP_MIB knobs are still read, :17211-17213 - and give-back runs
   structurally; the direction fits only if the config forced it ON on prod), SAGUARO_SLOT_ADMIT_GAIN (1.3.13
   :21239; gone), SAGUARO_ADMIT_MERGE_FIRST (1.3.13's batch-admission prompt-tail merge, default off, :381-392
   there; here "gone with it, PLAN-p3-delete-solo-session", merge_at = -1, :27694-27697), the removed
   SAGUARO_SPEC_PROB / SAGUARO_SPEC_MIN_TEMP pair (1b) and the removed SAGUARO_SLOT_TAKEOVER* trio (CHANGELOG: "The
   unused SAGUARO_SLOT_TAKEOVER* settings are removed; no behaviour changes").  Two names only this base reads:
   SAGUARO_KV_HOST_ARENA (the host arena, off by default) and SAGUARO_OVERRIDE (the one sanctioned override channel,
   overrides.hpp).  Decides with: step 3's command 1 against Paul's real config - its four categories cover all 11;
   every READ-DROPPED line whose name the config's env block sets is this class.  (The tool's dead_env mark covers
   the store-managed 18 only - the READ-DROPPED names are caught by the diff's own line, which is why command 1
   needs --other.)
3. **The auto chunk differing through load-time free VRAM**: the scan code is identical (above), but its input -
   free VRAM when Prefill::init runs - is whatever the load leaves, and 1.4's ledger/planner/reservation work
   touches the load (vmm.cpp, expert_cache.cpp, layer.cpp's host pool).  A smaller chunk on the VRAM-tight P40 means
   more per-chunk expert-streaming passes (the chunk-size-from-which-a-chunk-streams-every-expert boundary,
   stream_all_min) and slower reads; T4 unaffected (headroom).  Decides with: the INFO startup line - identical in
   both builds - logs prefill_cap=, vram_free_mib=, expert_slots=, expert_cache_mib= (this tree's
   generate.cpp:15313-15320, the tag's :16147-16155): compare them on Paul's box at load; a different prefill_cap
   or a materially different free VRAM is the mechanism.
4. **The server/driver side of the measurement**: the bench times prompt reads end to end; 1.4 split the server into
   modules, gave the engine its own protocol channel (the PP/INFO conversions above) and re-ordered admission
   (batch admission's wait-and-retry, "marked solo", beta.10+).  Ranked last: the same server code runs on the 4xT4
   box and reads gained there, so a flat per-read cost is ruled out; only a concurrency-shape difference (the
   bench's 2/4-at-once phases) could still bind.

What this adds to the manager's list: command 1 already decides candidate 2 (no card time); item 2's load-log diff
already carries candidate 3's prefill_cap/vram_free_mib half and candidate 1's expert-cache-size half; the one new
item is to capture both builds' full logs through one prompt-read bench run - not just the load - and diff the
pressure / give-back / grow-back / BWAIT / PP lines: candidate 1's discriminator.  No engine rebuild is owed (this
branch changes no engine source).

## Tests run (CPU only, one at a time) and their results

- `python3 -m unittest tools.test_resolved_settings -v` - 6 tests OK (the pin; the rows come through the tool's
  compiled lookups against this tree).
- The brief's HIP syntax check, never deferred: `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` -
  rc 0, "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201" (log: scratch/hip_syntax_check.out).
- The tool's diff run against a v1.3.13 tree (`git archive v1.3.13` into scratch/tree-1.3.13): 1791 identical,
  18 DIFFERS (the conversions, all pinned), the rest identical or source-moved with the same value.
- The tool's smoke run on a synthetic config (scratch/sample_cfg.json: ROUTER_P40=8 + TSUM=0 in env,
  topk_p40=false in settings): the dead name flagged, the env name kept, the settings key honoured.
- No engine build, no engine run, no GPU: this branch changes no engine source, so the beta build stands; the
  pin and the tool are host-side Python over the tree's own C++ lookups, compiled and run without a card.

## What the manager should run on Paul's P40 (step 3)

In order; the first two need no new build (the branch changes no engine source):

1. **The config check (no card time).**  On Paul's box, against the real config:
   `python3 tools/resolved_settings.py --arch sm_61 --config /opt/llm/saguaro-beta/saguaro-qwen4-gate192k.json --other /opt/llm/saguaro`
   (the 1.3.13 install).  Any DIFFERS line whose mark says "the config's env name is dead on this side" is the
   cause - the value belongs in the config's "settings" block under the key named there (hc_p40, qkv_packed,
   p40_shgate, attn_p40, p40_expert, router_p40, router_p40_dry, scores_p40, topk_p40, spec_pipe, ...).  Also
   grep the config's args for `--control-vector-scaled` (ranking 3) and its env for SAGUARO_SPEC_PROB /
   SAGUARO_SPEC_MIN_TEMP (removed).  If the diff is empty, resolution is not the cause and 2 follows.
2. **The first-diverging dump (the engine has one; one prompt per build, card time).**  The engine carries the
   C1 bisection ladder: `--dump-layers PATH` writes R after EVERY layer per position (generate.cpp:1277; it runs
   the layers directly - no graph replay, :9956 - so it bisects the math, not the capture), `--dump-logits PATH`
   writes one line of raw logits per position and RIDES the capture (:9616), and `--dump-routing PATH` writes the
   routed expert ids and weights per layer per position.  Add the flags to the config's args (the server passes
   cfg["args"] whole) and run both builds on one bench prompt, greedy, thinking off:
   - compare the two --dump-logits files: the first position where the logits differ is the divergence point;
   - compare the two --dump-layers files: the first layer+position where R differs bisects it;
   - compare the two --dump-routing files at that position: same ids + different weights -> the expert's bits
     (ranking 2: lane residency or the two non-bitwise members); different ids -> the router/dispatch.
   Free alongside: diff the two builds' engine logs at load (the expert cache size, the give order, the
   "native dense: hc_p40:/qkv_packed:" lines - a differing count means the auto packing flipped between builds,
   which the kernels claim bitwise-equal but the log would show).
3. **The smallest A/B if the dump is inconclusive.**  On the beta, one variable at a time, against 1.3.13's
   answer on the same prompt: `SAGUARO_TSUM=0`, then `SAGUARO_SM61_EXPERT_GRP=0` (the two non-bitwise members -
   if either turns the answers identical, the divergence is that kernel's rounding against the other build's
   residency or cache shape), then `SAGUARO_SM61_DEFAULTS=0` (the whole row; if 1.3.13's answer also moves under
   it, the row is not the cause and the divergence is in the memory runtime - 2).  Each arm is one env name on
   the engine's start, no rebuild.

## GPU / card work owed to the manager (nothing run here)

- The three confirm steps above (all card time on Paul's P40).
- The beta engine rebuild is NOT owed for this branch (no engine source changed); if the manager wants the pin's
  rows re-proved on a card box, the engine's startup line ("saguaro: sm_61 (Pascal GP102): 7 exact speed switches
  on by default ...") is the on-card proof the tool proves host-side.
- The standing list from the beta gates is untouched by this branch.

## Open questions

1. Paul's config's contents: it is not in the tree (ref/g3-paul.json names the path and sha256 only).  Whether it
   sets a dead name, a control vector, or SAGUARO_SPEC_* is the one fact that decides ranking 1 vs 2 - the
   manager's command 1 answers it on his box.
2. The G3 reference's tree stamp (d475be5d24d6) is not a commit in this repo - the beta build the check ran on is
   an unpushed tree.  Worth confirming it is beta.12/13-equivalent before chasing a build-specific cause.
3. Whether the divergence survives --dump-layers' uncaptured run: if the dump A/B shows the two builds identical
   uncaptured, the difference lives in the captured-graph path (what gets captured, or how the replay reads the
   expert cache), and the routing dump plus the load-log diff are the next lenses.
4. The plan's ref/PLAN-migration.md (cited by the tuning tomls' headers) is not in this worktree's ref/ - the P4
   unit list was reconstructed from the merge commits and the branch reviews named in 1c.