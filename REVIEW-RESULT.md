# REVIEW-RESULT.md - p40-beta-divergence (review of git diff 0bc232cfc..HEAD, 7e443c63d)

VERDICT: FIX-FIRST

One required plan item is missing: the plan's UPDATE 1 (PLAN-p40-beta-divergence.md:15-18, added 12-20 11:45,
before the report commit 7e443c63d at 12:22) - explain the P40 prompt-read cost - is not addressed anywhere in
REPORT-p40-beta-divergence.md.  Per the brief, a missing required item is FIX-FIRST whatever the reason.  The
diff that IS here passes every check I ran (evidence below); the two nits are worth folding into the fix.

## Findings

### FIX-FIRST

F1. PLAN UPDATE 1 missing from the report (REPORT-p40-beta-divergence.md, whole file; PLAN-p40-beta-divergence.md:15-18).
    UPDATE 1: "also explain a P40 prompt-read cost: on Paul's P40 (par4 131K config, alternated b/p/p/b), beta.12
    reads 2K prompts 852 vs 904 tok/s (-5.7 %) and 8K 987 vs 1042 (-5.3 %), both rounds, while on 4xT4 beta reads
    +4..14 % faster.  Look for an sm_61 prompt-path default or kernel choice that changed (prefill rows, MMQ/Q8 SM60
    switches, chunk size, prefill pipe).  Numbers: /data/llm/bench/p40-issue30/forced-paul.out (copy in ref/)."
    - The report never mentions prompt-read throughput, prefill-path defaults, chunk size, or the MMQ/Q8 SM60
      switches as a performance question: grep for tok/s, prompt-read, regression, chunk, UPDATE over the report
      returns nothing on point (the only prefill.cpp mention, REPORT:101, is the step-1e kernel-source diff list,
      not an explanation of -5.3 %).
    - The numbers file IS copied: ref/forced-paul.out exists and corroborates the plan's figures (beta-1 2K median
      854 (852-880), beta-2 850 (827-881) vs prod-1 896 (846-903), prod-2 911 (895-912); 8K beta 987/986 vs prod
      1038/1046; beta's decode and 1-at-once totals are FASTER, so the regression is prompt-read-specific).  But it
      is untracked - the shared info/exclude ref/ rule (check-ignore:1839) covers it - so it does not ride the
      branch; the house pattern is a named-path force-add (4928e72ec, dda06010e).
    - Why this is the coder's, not a block: the same static method as step 1 answers it without a card - diff the
      sm_61 prompt-path defaults and kernel choices v1.3.13 -> this tree (prefill rows in the nv/arch defaults,
      the MMQ/Q8 SM60 switch reads, the prefill chunk-size defaults, the prefill pipe), the way 1a-1e were diffed;
      scratch/tree-1.3.13 (git archive of the tag) is already in the worktree for exactly that.  No BLOCKED.md:
      nothing here needs a manager action, a missing tool, or a scope decision.
    - What "done" looks like: a report section explaining the -5.7 %/-5.3 % (or a ranked list of candidate
      prompt-path differences with the evidence for each, the way step 2 ranks the token ones), plus
      ref/forced-paul.out force-added past the exclude with a named path, committed.

### Nits (fold into the fix; not verdict-changing)

N1. tools/resolved_settings.py:74 - the dump driver parses any 3-digit "sm_1XX" as major=10
    (`mj = 10; mn = rest[2] - '0'`), so --arch sm_120 resolves as (10, 0) -> target "sm_100"
    (nv_defaults.cpp:27-28 formats "sm_%d%d").  Latent today: neither tree carries an sm_100 or sm_120 row
    (kQfnNvRows is sm_86/75/60/61, arch_rows_generated.hpp:97-102; v1.3.13's nv_defaults.cpp has no mj==10/12
    case), so both sides return empty either way - but when a 3-digit row lands, the sm_120 arm would silently
    read the wrong row.  Two digits (sm_60/61/75/86 - every arch the plan and the pin use) parse correctly.
N2. REPORT:51-52 states the tool's diff as "1791 names resolve identically; 18 differ" without the other two
    categories the tool prints.  Re-running it (scratch/tree-1.3.13) gives "1791 identical; DIFFERS: 18,
    READ-DROPPED: 11, ENV-ONLY: 44".  The extra categories are benign - they are 1.4-only settings-store names
    (SAGUARO_DRAFTING, SAGUARO_HOST, SAGUARO_MTP, ...) that 1.3.13 has no store, no row and no read for, so one
    side resolves nothing - but the report should name them so a reader of the diff output alone is not left
    wondering whether 55 names went unexplained.

### Checks that passed (the brief's list, with evidence)

- Diff scope: `git diff 0bc232cfc..HEAD --stat` = 3 files, +779/-0: REPORT-p40-beta-divergence.md,
  tools/resolved_settings.py (new, 398 lines), tools/test_resolved_settings.py (new, 173 lines).  No engine,
  config, kernel or doc source changed; serve/qfn_engine.py (generated) untouched - no generator run owed.
- Correctness: the goldens were verified against the tag, not against this tree - v1.3.13's nv_defaults.cpp sm_61
  row (7 members: PATTN_SM60/DENSE_F32/KQ_SPLIT/EXPERT_V2K/SM61_EXPERT_GRP/TSUM=1, SIDE_MIXER=2, off switch
  SAGUARO_SM61_DEFAULTS) and sm_75 row (9 members) match GOLDEN_NV name-for-name and value-for-value; arch_defaults.cpp's
  gfx12 row (6 members, gfx_arch_is_gfx12 = gfx1200||gfx1201) matches GOLDEN_ARCH; this tree's generated rows
  (arch_rows_generated.hpp:59-102, from runtime/tuning/qfn.toml) carry the same values in the same order - the P6
  move is value for value, as claimed.  All 18 store defaults in config/settings.toml match GOLDEN_STORE
  (hc_p40/qkv_packed "auto"; p40_shgate/attn_p40/p40_expert/router_p40_dry/scores_p40/topk_p40 true; router_p40
  16; spec_pipe false, rows 4, chain 7, gate 0.69, copy_rows 8, copy 6, adapt 0.0, rows_lo 2, gate_lo 0.2), and
  the v1.3.13 read site they replaced (generate.cpp:7408-7425 at the tag) confirms the env-unset defaults
  (0/4/7/0.69/8/6/0.0/2/0.2 for the spec-pipe nine).
- The conversion's dead-name half: grep over src/ + engines/ (third_party out) finds 0 literal getenv or
  saguaro_env reads for all eighteen names on this base; the six 1.3.12/1.3.13 names (DIRTY_CAP_MB, QSA_BESIDE,
  GDN_P40, PREFILL_MMQ_SKIP, SM61_DENSE_MMQ, SM61_DENSE_MMQ_SKIP) each keep exactly one literal read, and
  263eedac8 (env-reads-1313-settings) is NOT an ancestor of HEAD (merge-base checked) - the pin test's premise
  holds.
- Tests run (plan-named, one at a time, CPU only): `/opt/llm/saguaro/.venv/bin/python -m unittest
  tools.test_resolved_settings -v` - 6 tests OK.  The test exercises the change for real: it resolves through
  tools/resolved_settings.py's compiled dump driver (the tree's OWN nv_defaults.cpp + arch_defaults.cpp,
  SAGUARO_* stripped) against goldens taken from the v1.3.13 tag, and checks the row-source and dead-name
  contracts too - a lost, changed, or un-applied row fails it.
- HIP syntax check (never deferred; the report cites it, I re-ran it): `python tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` -
  rc 0, "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201" (log:
  scratch/review-hip_syntax_check.out).  Compile-only, no GPU touched.  No CUDA build owed: this branch changes
  no engine source, so no rebuild is required to stand the report's claims.
- The tool's diff re-run against scratch/tree-1.3.13 (git archive of the tag): 1791 identical, DIFFERS: 18 - and
  the 18 DIFFERS are exactly the settings-1311 conversions (the nine P40 names + the nine spec-pipe names), each
  "(unset) (site default)" on the 1.3-side vs the store default here.  The report's central resolution claim
  reproduces.  The dead_env smoke (scratch/sample_cfg.json) also reproduces: SAGUARO_ROUTER_P40=8 in a config env
  resolves 16 from the store and carries the dead-name mark; SAGUARO_TSUM=0 stays "config env" (still a literal
  read on this base); settings.topk_p40=false is honoured - all three as 53680e9af describes.
- Behaviour with the feature OFF / unchanged paths: this branch adds no feature and changes no engine source, so
  every runtime path is byte-identical to the base by construction; the pin test is what guards the resolved
  settings against future drift.
- Locks / threads / stdout interleaving: not applicable - both tools are single-threaded host scripts; the dump
  driver is compiled and run as a subprocess with a clean environment (SAGUARO_* stripped, resolved_settings.py:115-120),
  so no host env leaks into a row resolution.
- Generated file: serve/qfn_engine.py not in the diff; no source+generator change to audit.
- No paths outside the repo: the tools write only under ROOT/scratch/ (the driver cache and tempfiles,
  resolved_settings.py:135-141); --other and --config are caller-supplied.  The report's manager commands name
  /opt/llm paths on Paul's box - instructions for the manager's own machine, not run here.
- No secrets: none in either tool or the report (the report quotes a config path and a sha256 reference only).
- No test flipped or weakened: the diff changes no existing test; the new module only adds assertions.
- Report claims spot-verified beyond the above: apply site generate.cpp:3739 (this tree) vs v1.3.13
  generate.cpp:3931 - same same-cc-across-visible-cards gate, same call (apply_nv_defaults +
  apply_spec_adapt_default), same position before engine reads; sampler.cu v1.3.13 -> this tree differs only by
  the mem_route include, the (apply_penalties) ADL parenthesisation (semantics identical; the comment at
  engines/qfn/src/kernels/cuda/sampler.cu:93-95 says "byte-for-byte the code before"), a comment update, and
  cudaMalloc -> routed_cudaMalloc - the report's 1d claim holds; host_sampler.hpp:271 slot_row_redraw as cited;
  maya_bench.py:79 sends `GEN {n} temperature=0` as the report's 1c bench-shape claim says.
- Open question 4 of the report is honest and confirmed: ref/PLAN-migration.md is not in this worktree (no
  plans/ directory, nothing in ref/); the report says so rather than pretending.

## Plan conformance

| # | Plan item (PLAN-p40-beta-divergence.md) | Status |
|---|------------------------------------------|--------|
| 1 | Diff every sm_61 default and kernel choice v1.3.13 -> q1-int-14n across the five areas (arch rows / tuning tomls vs nv_defaults/arch_defaults, resolved SAGUARO_* for sm_61 + this config via a new print-and-diff tool, decode op order / P4 units, sampling / penalties, expert dispatch on sm_61) | done - e3ce80f5a (tools/resolved_settings.py); report sections 1a-1e; re-verified above (rows value-for-value, 18-name diff reproduced, sampler and apply site checked) |
| 2 | For each difference: would it change tokens? Rank them. If one is an unintended change, fix it on the 1.4 line with a test pinning the resolved sm_61 settings to 1.3.13's (and the same for sm_75 and gfx1201) | done - 6a5173c86 (the pin: sm_61, sm_75, gfx1201 rows + the 18 store defaults + the dead-name contract, goldens from the tag, 6 OK), 53680e9af (dead_env flag); ranking in the report's Step 2; no unintended change found, so the conditional fix clause is satisfied and the pin was delivered anyway |
| 3 | Say exactly what the manager should run on Paul's P40 to confirm (first-diverging layer dump if the engine has one; else the smallest A/B). Commits on the local branch (the manager pushes) | done - 7e443c63d: the report's three confirm steps (no-card config diff, the engine's --dump-logits / --dump-layers / --dump-routing bisection + load-log diff, the one-variable A/B); commits e3ce80f5a, 6a5173c86, 53680e9af, 7e443c63d are on the local branch; pushing is the manager's job per the brief - not a finding |
| U1 | UPDATE 1 (12-20 11:45): also explain the P40 prompt-read cost (2K 852 vs 904, 8K 987 vs 1042 tok/s; look for changed sm_61 prompt-path defaults or kernel choices - prefill rows, MMQ/Q8 SM60 switches, chunk size, prefill pipe); numbers copied into ref/ | missing - F1: the report does not address it; ref/forced-paul.out is copied but untracked |

## GPU / card work (nothing run here beyond compile-only checks)

- Nothing in this review used a GPU: the pin test and the tool are host-side Python over compiled host lookups;
  the HIP syntax check compiles only.
- The manager's card-time list stands as the report leaves it: the three Paul's-P40 confirm steps (config diff -
  no card time; the dump bisection; the TSUM / SM61_EXPERT_GRP / SM61_DEFAULTS A/B), and any re-proof of the pin's
  rows on a card box via the engine's startup line.  No engine rebuild is owed for this branch (no engine source
  changed).

Rules checked: none touched - the branch adds two host-side tools and a report; no engine behaviour and no SPEC
rule is affected (plans/arch-next/SPEC-saguaro.md is not present in this worktree).