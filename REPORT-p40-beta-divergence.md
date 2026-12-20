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
named: tools/test_resolved_settings.py pins the resolved sm_61 / sm_75 / gfx1201 settings to v1.3.13's.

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