# REPORT-rel140-greedy-cause.md - the 1.4.0 CHANGELOG's greedy byte-identity line: the cause, per architecture

Branch `saguaro/q1-rel140-greedy-cause`, base `saguaro/q1-int-14t` (f46361a5f). One deliverable beyond this
paper: the CHANGELOG's Known-differences line (CHANGELOG.md:147) now names the cause per architecture
(commit 44664de30), replacing "The cause is under investigation." The review that owed it: rel-140-notes's
REVIEW-RESULT.md M2 (94dfc603e, in the history) - "the greedy cause the manager fills", with the tree
evidence it names: 594668d2b and docs/SETTINGS.md's `sm61_dense_mmq` row.

CPU only, no card time: no GPU test binary, no engine, no nvidia-smi. The one compile check the brief
mandates was run (the HIP syntax check, rc 0, below).

## 1. What changed

- CHANGELOG.md:147 (commit 44664de30) - the Known-differences line now carries the per-architecture cause:
  **P40 (sm_61)** the grouped expert kernel's summation order (row_dot's tree vs 1.3.x's reporter's order,
  4c2569183) + the memory runtime's pressure/give-back pacing moving expert residency (594668d2b, cb09952f1) +
  the dead-env-name resolution class; **Mac (Metal)** the MTP drafting default (on in 1.3.x's setup, off in
  1.4.0, D-056) + the NextN drafter race present in 1.3.13's code and fixed here (e6b114256); **T4 (sm_75) and
  RX 9070 XT (gfx1201)** - no cause found in the tree, said plainly, the card checks below.
- No code, no test, no generated file, no docs/SETTINGS.md edit. serve/qfn_engine.py untouched.

## 2. Step 1 - the gate / exit-set evidence, and the worktree boundary

The plan's step 1 names the 1.4-vs-1.3.x greedy comparison outputs at paths outside this worktree:
`/data/llm/bench/gate-140*/`, the p3 exit runs (`/data/llm/bench/*p3*/`,
`/data/llm/logs/opencode-dev/plans/q1/*exit*`), the Mac's G1 notes (`/tmp/mac-agent-notes`) and the review's
own folder (`/data/llm/saguaro-q1-rel-140-notes/`). This run's brief forbids reading, listing or writing any
path outside the worktree and states everything needed is in the worktree (git history included), so those
folders were NOT read. The plan's step 3 anticipates exactly this: an architecture with no explained cause is
said plainly and listed as a card check. The review's M2 - the item this plan executes - points at the tree
evidence instead ("Tree evidence on file: 594668d2b and docs/SETTINGS.md's `sm61_dense_mmq` row"), and the
worktree plus the history carry more than that; what follows is built from it. The per-prompt / first-token
details of the gate-140 comparison exist only in those external outputs (or in the card runs the manager
lists in section 6); the in-tree tools that reproduce them are named in section 7.

What the worktree and the history carry, per architecture:

- **sm_61 / Paul's P40 (32 GB).** The one observed 1.4-vs-1.3.x greedy divergence with a written investigation:
  REPORT-p40-beta-divergence.md (95fe807e0, in the history) - "why 1.4.0-beta.12 and 1.3.13 give different
  greedy text on Paul's P40". Its verdict: no unintended token-changing difference on a config that sets
  nothing; the ranked causes (section 4). Its UPDATE 1 answers the P40 prompt-read cost (the four prompt-path
  suspects diff clean; ref/forced-paul.out is the bench record, in this tree's ref/). The beta.10 P3 exit G1
  observation is on file twice: 594668d2b's message ("2 of 5 fresh loads answered greedy prompts differently
  (beta.10 P3 exit G1)") and the CHANGELOG's "Fixed/changed since beta.10" P40 line.
- **Mac (Metal).** The determinism record is on the 1.4 line: D-056 (MTP drafting off by default "until a
  determinism fix lands", 91c4d2788 / 84959dcfd; REPORT-metal-draft-default-off.md at d606d2337, in the
  history) and mac-mtp-stable (e6b114256 / b7736ac69): the Metal drafter's NextN path wrote its K/V cells
  while the K and V projections were still running, "the drafts and their probabilities changed from one fresh
  start to the next, so did the accepted counts and window shapes ... and the greedy answer with them. The main
  model's windows were bit-identical throughout." The same unguarded `nb_` sequence is in v1.3.13's
  `engines/qfn/metal/src/engine/window.cpp` (verified at the tag: the `nb_ = true` after the v_proj GEMV stays
  set when the indexer projection is skipped and the rows are not full), and 1.3.x's Mac setup wrote `--mtp`
  by default - so 1.3.x's Mac Qwen4-35B-A3B answers carried the same exposure. The Mac's own G1 notes are the
  external `/tmp/mac-agent-notes` (not read, above).
- **sm_75 / mangonel (4x T4) and gfx1201 / mortar (RX 9070 XT).** No observed-divergence record and no
  cause-bearing commit in the tree: the resolved-settings pin (tools/test_resolved_settings.py, 6a5173c86 +
  the b2c5fcdb2 repair) holds the sm_75 and gfx1201 rows to v1.3.13's own tables; REPORT-p40-beta-divergence's
  five-area diff (v1.3.13 -> beta.13) found no unintended token-changing difference anywhere; the greedy
  sampler is byte-identical (its 1d). The G1 gate itself (tools/gate/g1.py) is repeatability - one build
  against itself on the fixed prompt set (short, 32K, 120K, picture) - not a 1.4-vs-1.3.x compare; the
  1.4-vs-1.3.x compares are the gate-140 runs (external) and the P40 divergence report (above).

## 3. Step 2 - the commits between v1.3.13 (115ebcfaa) and f46361a5f that move numerics or kernel choice

2215 commits in the range; the categories the plan names, each checked. "Changes" = a default that resolves
or computes differently than 1.3.13's; the rest were checked and are pinned equal or inert.

### 3a. Changes the default numerics or kernel choice

| sha | architecture | what it changes |
|---|---|---|
| 4c2569183 (+ 6cb6cc5db docs; merged 03e455909) | sm_61 (P40) | `sm61_grp_kernel` (`SAGUARO_SM61_EXPERT_GRP`, on by default on sm_61 since 1.3.10) now runs row_dot's summation tree - token-identical to the per-entry kernels - where 1.3.x ran the reporter's re-ordering (relative L1 ~1e-7, "greedy answers can differ", runtime/tuning/qfn.toml's own comment). `p40_expert`'s default flips on -> off in the same commit: the PR #25 register kernels carry the PRE-1.4 (reporter's-order) values, so `p40_expert = true` restores 1.3.x's values for the Q5_K / Q6_K gate/up and Q6_K down calls; no setting restores 1.3.x's grouped bits of the other types (the old order's accuracy gate was the KL / checkable-question set, not greedy equality). |
| 594668d2b | every host with an expert RAM tier (observed on Paul's 32 GB P40) | the host PSI share is measured over the monitor's own beats (`PSI some total=`), not avg10 - the first post-load beat no longer reads the load's own stalls as host pressure, so the expert RAM tier is not emptied and retaken seconds later. Changes WHEN experts leave/return to the RAM tier against 1.3.13's bl31 stage machine -> residency at answer time can settle differently -> rounding-level text differences. Fixed the beta.10 P3 exit G1 finding (2 of 5 fresh loads answered differently). |
| cb09952f1 (p3-foreign-pressure step 2, MEM-9) | every host (structural; UPDATE 1 ranks it as not binding on the 4x T4's headroom, and it is the Mac arena's wear-down mechanism) | the one foreign-pressure path replaces 1.3.13's qe4 `SAGUARO_VRAM_GIVEWAY` gate + bl31 `SAGUARO_RAM_PRESSURE` stage machine (both env gates removed): a new give-back / regrow pacing (Broker table, quiet settles, K/V-first regrow, BWAIT pauses) -> the expert residency at answer time can settle differently from 1.3.13 on the same box -> rounding-level. The beta.9 regrow-pacing change ("on a small machine it may stay trimmed") is part of the same rework. |
| 91c4d2788 (+ 3d067fc6e tests; merged 84959dcfd; D-056) | Mac (Metal) only | MTP drafting off by default: 1.3.x's Mac Qwen4 setup wrote `--mtp <shard 1>` into every fitting config; 1.4.0 writes none unless `--drafting on`. The engine drafts only with `--mtp`, so 1.4.0's Mac runs undrafted by default. (Drafting is verified by exact match on a deterministic engine - p40-beta-divergence 1b, 46f3768de - so the flip matters on the Mac through the race below and the window shapes it moved, not through draft acceptance per se.) |
| e6b114256 (mac-mtp-stable; merged b7736ac69) | Mac (Metal) only | the Metal drafter's `qsa_prep` behind a barrier on the NextN path: fixes the race (present in v1.3.13's window.cpp, verified at the tag) that moved the drafts, their probabilities, the accepted counts and the window shapes - and the greedy answer with them - from one fresh start to the next, Qwen4-35B-A3B's NextN block only. |
| e2b092b53 (+ merge 24f5b0db8; settings-1311-env-to-toml) | all architectures, config-conditional | the eighteen env names (the nine P40 - `HC_P40`, `QKV_PACKED`, `P40_SHGATE`, `ATTN_P40`, `P40_EXPERT`, `ROUTER_P40`, `ROUTER_P40_DRY`, `SCORES_P40`, `TOPK_P40` - and the nine spec-pipe) become settings keys; every store default is the 1.3.13 env-unset behaviour (checked at each read site), but the old env names are DEAD (no shim): a config whose env block sets one is honoured by 1.3.13 and ignored by 1.4 - a different kernel, different bits, from the first token the paths disagree. The one resolution difference the diff found; `tools/resolved_settings.py --config` names it (the dead_env mark, 53680e9af). |
| dd0a1d38c (slot-cvec-honour) | all architectures, request-conditional | `experimental_speed_projection: false` honoured in batch slots (before, the request silently got the projected answer). Conditional twice over: the engine started with `--control-vector-scaled` (none by default) AND the request sending cvec=0 (the bench sends neither). A real 1.3.13-vs-1.4 answer change for a client that sends both; disclosed as a fix, not reverted. |
| dcc8182b8 / 3bde78b71 (batch penalties port / batch logit_bias) | all architectures, request-conditional | batch slots count their own penalties on CUDA/HIP (the 1.3.12 fix ported onto the new base) and apply a request's `logit_bias` (1.3.x refused the key with 400). A greedy request with neither takes the identical skip set - the bench's shape - so plain greedy text is untouched; a penalised or biased request differs by design. |
| 66d7328a4 (+ merge 263eedac8; env-reads-1313-settings) | all, config-conditional | the six 1.3.12/1.3.13 switches (`dirty_cap_mb`, `qsa_beside`, `gdn_p40`, `prefill_mmq_skip`, `sm61_dense_mmq`, `sm61_dense_mmq_skip`) become settings keys - but WITH the old-form shim (the old env names still work, one notice line), and the defaults are the env-unset behaviour: no resolution change for any config, dead or not. This is the `sm61_dense_mmq` row's 1.4 home (docs/SETTINGS.md:2961). |

### 3b. Checked, and pinned equal or inert (no default change)

| sha(s) | category (the plan's list) | finding |
|---|---|---|
| 66a7c1e4d, 3cf2f925a, 4bbb0f7ac, 933e25235 (p6-arch-rows) | defaults tables | the per-arch default rows (nv_defaults.cpp's sm_86/75/60/61, arch_defaults.cpp's gfx1200/1201/gfx1151/igpu, ds4's) moved value for value into runtime/tuning/*.toml -> the generated include/saguaro/config/arch_rows_generated.hpp; proven by tools/tuning/arch_rows_equiv.py (both trees' OWN lookups compiled; the two stdout dumps byte-identical). The ds4 rows are empty in both. |
| fe2ce124d (p6-kernel-registry step 1) | arch_kernel_map / kernel choice | the kernel registry (variant capabilities -> per-card pick) is data + tests only: "The engines do not read the header yet ... No behaviour change". arch_kernel_map_test / kernel_registry_test pin the pick against the engine's own lookups. |
| 46f3768de + 191b5cd13 (p6-exact-verify) | Turbo/exact switches, draft verify | ONE temperature table picks the draft-verify method (the `SAGUARO_SPEC_PROB` / `SPEC_MIN_TEMP` gate replaced): the table's activation set equals the replaced gate's at the defaults (pinned by verify_method_test), a greedy request takes the greedy-match band in both trees, and drafting ON vs OFF agrees statistically (two-sample chi-square, several temperatures). |
| 94f46e945 (p8-one-sampler) | sampler / reduction | QFN's sampler ALIASES onto the one sampler (same types, same expressions, `sampler_greedy_request` delegating to the same expression it always had); the parity reference re-extracted from the pre-port base still records 205 entries, 0 mismatches. |
| 6a5173c86 + b2c5fcdb2 | the pin | tools/test_resolved_settings.py pins the resolved sm_61, sm_75 and gfx1201 settings to v1.3.13's own tables taken from the tag (the goldens are the tag's nv_defaults.cpp / arch_defaults.cpp, not this tree's): a row lost, changed or no longer applying fails it. 6 tests OK at commit. |
| (UPDATE 1's diff) | MMQ/MMVQ routes, the P40 dense path | the sm_61 prompt path: prefill.cpp byte-identical but the mem_route wrappers (observe-only - `routed_cudaMalloc` IS the raw call plus a Ledger record); the MMQ/Q8 SM60 read set identical (149 names each side); q8_sm60.cuh / dequant_bf16.cu unchanged; native_dense's one-copy / DENSE_MMQ decision byte-identical; the chunk-size machinery and the prefill pipe identical (the auto fit is multi-GPU-only); the three new P40 prompt switches (`sm61_dense_mmq`, `sm61_dense_mmq_skip`, `prefill_mmq_skip`) opt-in, default off. `SAGUARO_DENSE_MMQ` (the HIP prompt MMQ) is opt-in too (native_dense.cpp's `mmq[0] == '1'`). |
| (1c/1d of the same report) | reduction order, sampling | the P4 units are verbatim moves (each branch review's normalized diff); the bench's bare temperature=0 BGEN takes the identical greedy skip set in both trees; sampler.cu's greedy kernel byte-identical. |
| Turbo (1.4 declaration) | Turbo | opt-in in both: 1.3.x's per-request Turbo was "off by default" (CHANGELOG:2498), 1.4.0's chats start off with the config's level as the ceiling; a plain greedy comparison sends no `turbo` field, so Turbo cannot move it. |

## 4. The cause, per architecture (what the CHANGELOG line now says)

- **P40 (sm_61)** - three mechanisms, all rounding-level:
  1. the grouped expert kernel's summation order changed by design (4c2569183): 1.4.0's default answers in
     row_dot's tree (token-identical to the per-entry kernels, the switch-off's bits), 1.3.x answered in the
     reporter's order. `p40_expert = true` restores the pre-1.4 values of the Q5_K / Q6_K register-kernel
     calls; nothing restores 1.3.x's grouped bits of the other types.
  2. the memory runtime's pressure measurement and give-back pacing changed against 1.3.13's (594668d2b,
     cb09952f1): with an expert RAM tier, the residency at answer time can settle differently - the experts
     then compute on another lane / from another copy, "other bits, other greedy answers" (tools/maya_bench's
     own words, quoted in REPORT-p40-beta-divergence's ranking 2). The beta.10 P3 exit G1 is this mechanism
     caught mid-flight (2 of 5 fresh loads differed; each build is deterministic now, the two builds can
     settle on different splits).
  3. a config setting a dead env name (the eighteen, e2b092b53) resolves to the store default where 1.3.13
     honoured the name - the only resolution difference the diff found, and the first thing to check on a
     real box (`tools/resolved_settings.py --config`).
  The `sm61_dense_mmq` row (docs/SETTINGS.md:2544, :2961 - the review's M2 evidence) belongs to mechanism 3's
  class, not the default path: opt-in since 1.3.13, default off in both trees, documented "Not token-identical:
  the activations are rounded to q8_1 ... so greedy answers can differ" - it moves a P40's prompt text only
  where a config sets it.
- **Mac (Metal)** - 1.3.x's Mac setup drafted with MTP by default and its Metal drafter carried the NextN-path
  race (the unguarded `nb_` sequence verified at the v1.3.13 tag); the race moved the drafts, the window
  shapes and the greedy answer between fresh starts (e6b114256's record), so 1.3.x's Mac text for
  Qwen4-35B-A3B was not reproducible across fresh starts by itself. 1.4.0 fixes the race AND defaults drafting
  off (D-056); whether 1.4.0's undrafted answer equals 1.3.x's drafted one is the pending Mac A/B (section 6).
  Qwen3.8-Flash-Next's Mac path never wrote `--mtp` and its drafter was never affected (the CHANGELOG's Mac
  line; REPORT-metal-draft-default-off's survey).
- **T4 (sm_75) and RX 9070 XT (gfx1201)** - no cause found in the tree, said plainly in the line: the
  resolved settings are pinned to v1.3.13's for both (6a5173c86), the five-area diff found no unintended
  token-changing difference, the greedy sampler is byte-identical, the kernel registry is inert, and the
  give-back path is recorded as not binding on the 4x T4's headroom (UPDATE 1's ranking). A divergence the
  gate-140 runs saw on these hosts is therefore unexplained here - the card checks in section 6 are what
  would explain it (the same ladder the P40 investigation used: the config diff, then the first-diverging
  dump, then the one-variable A/B).

## 5. Evidence table

| # | architecture / host | record (in the worktree or the history) | shows |
|---|---|---|---|
| 1 | sm_61 / paul | 594668d2b's message + the CHANGELOG's "Fixed/changed since beta.10" P40 line: beta.10's P3 exit G1, "2 of 5 fresh loads answered greedy prompts differently" on Paul's 32 GB P40 | the residency mechanism (expert RAM tier churn under a misread pressure) moves greedy text on a real box; fixed - but the measurement change itself is a 1.4-vs-1.3.x residency difference |
| 2 | sm_61 / paul | REPORT-p40-beta-divergence.md @ 95fe807e0: "why 1.4.0-beta.12 and 1.3.13 give different greedy text on Paul's P40"; the five-area diff's verdict + the three ranked causes; UPDATE 1 (the prompt-read cost, the four suspects diff clean) | the observed beta-vs-1.3 P40 divergence and its ranked causes; no unintended default change on a config that sets nothing |
| 3 | sm_61 | 4c2569183 (+ 6cb6cc5db): row_dot's tree in `sm61_grp_kernel`, `p40_expert` default on -> off; docs/SETTINGS.md's `p40_expert` row (:2562, :2931); the CHANGELOG 1.4.0 P40 bullet | 1.4.0-final's default expert rounding differs from 1.3.x's by design; `p40_expert = true` restores the pre-1.4 values for the register-kernel calls only |
| 4 | sm_61 | docs/SETTINGS.md:2544 + :2961 (`sm61_dense_mmq`): opt-in, default off, "greedy answers can differ" | the review's M2 evidence: a documented answer-moving route on sm_61 - a candidate only where a config sets it (default off in both trees) |
| 5 | Mac / Metal | 91c4d2788 + REPORT-metal-draft-default-off.md @ d606d2337 (the survey: the Mac Qwen4 writer was the one place drafting got on); e6b114256's record (the race moved the drafts / window shapes / greedy answer between fresh starts); the same unguarded sequence verified at the v1.3.13 tag's window.cpp | the Mac cause: 1.3.x drafted by default with the racy drafter; 1.4.0 is undrafted + fixed; the drafted-vs-undrafted A/B is pending |
| 6 | sm_75 / mangonel | the pin (tools/test_resolved_settings.py's sm_75 goldens from the tag); REPORT-p40-beta-divergence 1a/1c/1d (rows identical, units verbatim, sampler byte-identical); UPDATE 1 (the 4x T4 reads gained, the give-back path not binding) | no in-tree default change that could move T4's greedy text - an observed divergence there is unexplained (card checks below) |
| 7 | gfx1201 / mortar | the pin (the gfx1201 goldens); REPORT-p40-beta-divergence 1a (the gfx1200/1201 rows identical, six keys value for value); the gfx12 opt-ins (`PF_FUSED_IQD`, `DENSE_MMQ`, `DS4_GFX12_DEFAULTS` empty) all default off / inert | no in-tree default change that could move gfx1201's greedy text - an observed divergence there is unexplained (card checks below) |
| 8 | all hosts with an expert RAM tier | cb09952f1 (MEM-9 replaces the qe4/bl31 gates); the beta.9 regrow-pacing CHANGELOG lines; REPORT-metal-decode-slowdown @ ead0855aa (the Mac's arena give/regrow churn - speed; the same residency mechanism) | the give-back pacing difference is structural and host-wide; residency at answer time is the mechanism that turns it into rounding-level text differences |
| 9 | all, config-conditional | e2b092b53 + 24f5b0db8 (the eighteen dead names); REPORT-p40-beta-divergence 1b (READ-DROPPED: 11 / ENV-ONLY: 44 categories); tools/resolved_settings.py | a config setting a dead name resolves differently - the one resolution difference the diff found; the tool names it per config |

## 6. GPU / card work left to the manager (nothing run here - no card time, no engine)

1. **T4 (mangonel) and RX 9070 XT (mortar) - the unexplained-cause checks.** If the gate-140 runs saw greedy
   divergence on these hosts, run the P40 investigation's ladder there (REPORT-p40-beta-divergence's step 3,
   host-adapted): (a) no-card config diff -
   `python3 tools/resolved_settings.py --arch sm_75 --config <mangonel cfg> --other <the 1.3 install>` (and
   `--arch gfx1201` for mortar): any DIFFERS line whose mark says the config's env name is dead on this side
   is the cause; (b) the first-diverging dump - both builds on one greedy prompt (the G1 set's short / 32K
   prompts first) with `--dump-logits` / `--dump-layers` / `--dump-routing`, the first differing position and
   layer bisecting it, the routing dump separating the expert-bit question; (c) the one-variable A/B -
   `SAGUARO_SM75_STACK=0` / `SAGUARO_GFX12_DEFAULTS=0` (the rows' off switches) against 1.3's answer.
2. **P40 (paul) - the standing confirm steps.** The three the P40 report names, in order: the config diff
   against the real install, the first-diverging dump + the load-log diff, then the one-variable A/B
   (`SAGUARO_TSUM=0`, `SAGUARO_SM61_EXPERT_GRP=0`, `SAGUARO_SM61_DEFAULTS=0`) - plus, new since that report's
   base: the `p40_expert` trade-off check (4c2569183's REPORT - not in this tree - named the manager's P40 card
   checks for the exact kernel) and the `sm61_dense_mmq` arm if Paul's config sets it.
3. **Mac - the determinism fix's A/B.** Drafted (`--drafting on`) vs undrafted, token-identical or not, on
   Qwen4-35B-A3B (REPORT-metal-draft-default-off's owed Mac round): it decides whether 1.4.0's undrafted text
   equals 1.3.x's drafted text, the last open piece of the Mac cause.
4. **Any host with an expert RAM tier - the residency discriminator.** Both builds' full logs through one
   prompt-read run (UPDATE 1's candidate 1): the pressure / give-back / grow-back / BWAIT / PP lines diffed -
   whether the residency split settles differently is statically undecidable.

## 7. Tests run and their results

- The plan names no test module (an investigation + one CHANGELOG/doc commit), so none were run.
- The brief's HIP syntax check, never deferred: `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`
  -> rc 0, "engines/qfn 264 of 264, ggml 56 of 56, models/ 17 of 17, runtime/ 6 of 6, scratch 6 of 6, src/ 186
  of 186, tests/ 75 of 75, tools/ 2 of 2 HIP compiles clean for gfx1201" (log: scratch/hip_syntax_check.out;
  the "scratch" six are the tool's own build folder scratch/hip-syntax's stand-ins, not this run's scratch
  files). Compile-only; no GPU binary, engine or nvidia-smi.
- The pin test the line cites (tools/test_resolved_settings.py, 6 tests) was NOT re-run here - the plan names
  no test module and the brief limits runs to the plan's; its 6-OK record stands at its commits (6a5173c86,
  b2c5fcdb2) and at the p40-beta-divergence reviews (27f433033, 69a72d50f).

## 8. Open questions

1. **The gate-140 / p3-exit / Mac-G1 outputs were not read** (section 2): the per-host "identical or not,
   which prompts, where the first token differs" detail the plan's step 1 asks for lives there. The causes
   above are grounded in the tree and the history - which is what the review's M2 itself pointed at - but if
   the manager wants the line to quote a host's first differing token, that needs those outputs (or the
   section 6 card runs).
2. **Whether 1.3.x's Mac installs actually hit the NextN race** depends on their model file's MTP block
   (the NextN tensors) and on timing - the unguarded sequence is verified at the tag, the recorded
   observation is on the 1.4 line (D-056, mac-mtp-stable). The section 6 Mac A/B settles the 1.4 side.
3. **The residency question on T4 / gfx1201** (does the expert tier move on those boxes?) is statically
   undecidable - UPDATE 1 ranks the give-back path as not binding on the 4x T4's headroom for the read cost;
   the text question needs the hosts' load / answer-time logs (section 6 item 4).
4. **runtime/tuning/qfn.toml's `SAGUARO_SM61_EXPERT_GRP` comment is stale** against 4c2569183: it still
   describes the kernel as "Not token-identical ... the KL against the old kernel is not the bar" - true of
   the old (reporter's-order) kernel, not of the row_dot one that ships now. A docs follow-up, outside this
   plan's one-line scope; flagged so it is not forgotten.
5. **Paul's config's contents** (does it set a dead name, a control vector, `sm61_dense_mmq`?) remain the
   P40 report's open question 1 - the manager's no-card command answers it on his box.

## 9. Run discipline

Inside the worktree only: no path outside it read, listed or written (the plan's step-1 external folders
named in section 2 were NOT touched - the brief's rule, and the judgment call is disclosed there rather than
deferred: the deliverables are complete from the tree and the history, and the plan's own no-explained-cause
clause covers T4 / gfx1201). No GPU test binary, no engine, no nvidia-smi; the HIP syntax check is the one
compile run, rc 0. Relative paths only; no cd, no git stash, no pkill -f / pgrep -f; scratch/ for every temp
file and output (the extracted history papers - scratch/REPORT-p40-beta-divergence.md,
scratch/REPORT-metal-draft-default-off.md, scratch/REPORT-metal-decode-slowdown.md,
scratch/REPORT-rel-140-notes.md, scratch/rel140-notes-REVIEW-RESULT.md, scratch/window-v1313.cpp, the log
lists and scratch/hip_syntax_check.out - gitignored, the house pattern); no sub-agents; no questions asked;
named-path commits only (CHANGELOG.md, then this report), never git add -A; no Co-Authored-By /
Claude-Session / Assisted-by lines; no push (the manager's). serve/qfn_engine.py untouched.