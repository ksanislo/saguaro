# FIX-REPORT.md - REVIEW-RESULT.md (FIX-FIRST) fixed on saguaro/q1-p40-beta-divergence

Nothing blocked: every finding was fixed here, no GPU touched, no BLOCKED.md owed.
Commits, in order: 509269c60 (N1), 3ae2ce148 (F1's numbers file), 95fe807e0 (F1's report section + N2 folded in),
and this report.

## F1 (FIX-FIRST) - the plan's UPDATE 1 missing from the report

**Fixed.** The plan's UPDATE 1 (PLAN-p40-beta-divergence.md:15-18) asks for an explanation of the P40 prompt-read
cost (2K 852 vs 904 tok/s, 8K 987 vs 1042; 4xT4 +4..14 % faster) via the sm_61 prompt-path defaults and kernel
choices - prefill rows, MMQ/Q8 SM60 switches, chunk size, prefill pipe.

- What changed: a new report section, "UPDATE 1 - the P40 prompt-read cost" (REPORT-p40-beta-divergence.md, between
  Step 2 and Tests run; the top summary points at it), answering it the way the review's "done" allows - a ranked
  list of candidate prompt-path differences with the evidence for each, because the static diff found no changed
  default or kernel choice in any of the four named areas:
  - Prefill rows: the sm_61 row identical (step 1a + the tool); DENSE_F32/HGEMM_SM60 read in prefill/gemm.cu whose
    whole diff is the mem_route wrappers (normalized diff empty); PATTN_SM60 in qsa_pattn.cu (unchanged) and
    prefill.cpp - all 7163 lines byte-identical to the tag's but the routed_* wrappers (normalized diff empty).
  - MMQ/Q8 SM60 switches: identical literal-read set on the prompt path (149 names each side, diffed); q8_sm60.cuh
    and dequant_bf16.cu unchanged; native_mmvq.cu mem_route-only plus native_mmvq_supported verbatim into
    kernels/native_mmvq_host.cpp (type list checked identical); native_dense.cpp's one-copy/DENSE_MMQ decision
    byte-identical; the three new P40 prompt switches (SM61_DENSE_MMQ, SM61_DENSE_MMQ_SKIP, PREFILL_MMQ_SKIP)
    opt-in, off by default, still env reads on this base (the pin covers them).
  - Chunk size: the auto chunk scan/ring budget in prefill.cpp (identical, above); host_limits.hpp's
    auto_chunk_cap file-identical; generate.cpp's --prefill auto parsing, own_chunk default and auto region
    window-diff empty (:3055-3080/:3980-4010/:4074-4130 vs the tag's :3577-3602/:4172-4202/:4259-4315); the
    deleted hand-written Qwen4 wrappers replaced by build variants under the same SAGUARO_KGEO_QWEN4=1 define
    (engines/qfn/CMakeLists.txt:1099-1111, :3467-3468).
  - Prefill pipe: prefill.cpp's pipe code identical; pipe_auto_test.cpp diff-empty; generate.cpp's --prefill-pipe
    parsing/set_pipe/set_pipe_auto/saved-row logic window-diff empty; the auto fit is multi-GPU-only, so a single
    P40 never takes it.
  - The four ranked candidates that remain: (1) the 1.4 memory runtime's MEM-9 give-back path - one structural path
    replacing 1.3.13's bl31 RAM_PRESSURE stage machine (default ON; stage 4 "returns the lent RAM-tier slots (the
    prompt path reads those experts from the pack again)") and the qe4 VRAM_GIVEWAY experiment, with beta.9/beta.10's
    changes to it naming "P40 (32 GB host)" and a small machine that "may stay trimmed (the experts are then read
    from the SSD)" - the mechanism that fits reads -5.5 % with decode level and T4 unharmed; (2) a config setting
    one of the tool's READ-DROPPED: 11 memory-runtime names (RAM_PRESSURE=0 is exactly where prod keeps the tier
    and beta runs regardless), decided by step 3's command 1, whose four categories cover all 11; (3) the auto
    chunk differing through load-time free VRAM (scan identical, input not), decided by the INFO line's
    prefill_cap=/vram_free_mib= on both builds; (4) the server/driver side, ranked last (the same server gained on
    4xT4). The section names the one new manager item: capture both builds' full logs through one prompt-read run
    and diff the pressure/give-back/grow-back/BWAIT/PP lines.
- ref/forced-paul.out: force-added past the shared ref/ exclude (info/exclude:1839) with a named path - the house
  pattern (4928e72ec, dda06010e) - commit 3ae2ce148. The report section (commit 95fe807e0) cites it and quotes its
  medians (2K beta 854/850 vs prod 896/911; 8K 987/986 vs 1038/1046; beta's 1/2/4-at-once faster,
  decode level within the overlap).
- No BLOCKED.md: the same static method as step 1 answered it without a card, exactly as the review said.

## N1 - the dump driver's 3-digit sm target parsed as major 10

**Fixed.** tools/resolved_settings.py:74 (the DRIVER_SRC the tool compiles): `mj = 10; mn = rest[2] - '0'` became
`mj = 10 + (rest[1] - '0'); mn = rest[2] - '0'`, so sm_120 parses as (12,0) and formats against nv_defaults.cpp's
"sm_%d%d" row target as "sm_120" instead of silently reading the sm_100 row. sm_100 -> (10,0) and the two-digit
sm_60/61/75/86 (every arch the plan and the pin use) are unchanged. Verified through the same parse+format line
(scratch/parse_probe.cpp: sm_61->sm_61, sm_100->sm_100, sm_120->sm_120, sm_130->sm_130); the driver recompiles from
the changed source (the tool's content hash) and tools.test_resolved_settings re-ran 6 OK. Latent today as the
review says - neither tree carries an sm_100 or sm_120 row - so no resolution moves. Commit 509269c60.

## N2 - the report's diff claim without the other two categories

**Fixed, folded into the F1 report commit** (95fe807e0), as the review's "fold into the fix" says. 1b now names
them: READ-DROPPED: 11 (nine names 1.3.13 reads and this base dropped - SPEC_PROB/SPEC_MIN_TEMP, SLOT_TAKEOVER*,
RAM_PRESSURE, VRAM_GIVEWAY, SLOT_ADMIT_GAIN, ADMIT_MERGE_FIRST - and two only this base reads, KV_HOST_ARENA and
OVERRIDE) and ENV-ONLY: 44 (1.4-only settings-store names - SAGUARO_DRAFTING, SAGUARO_HOST, SAGUARO_MTP and the
rest - that 1.3.13 has no store, no row and no read for). The 55 are no longer left unexplained for a reader of the
diff output alone, and the note cross-references UPDATE 1's candidate 2 (a config setting a READ-DROPPED name is
the same dead-name shape as the 18). Reproduced before writing: the tool's diff against scratch/tree-1.3.13 prints
"1791 names resolve identically; DIFFERS: 18, READ-DROPPED: 11, ENV-ONLY: 44" - the review's exact numbers.

## Checks run for this fix round (CPU only, one at a time)

- tools.test_resolved_settings: 6 tests OK, re-run after the N1 change (the driver recompiles from the new source).
- The tool's diff re-run against scratch/tree-1.3.13 (sm_61): 1791 identical, DIFFERS: 18, READ-DROPPED: 11,
  ENV-ONLY: 44 - the N2 categories reproduced, the 18 still exactly the conversions.
- The HIP syntax check, never deferred: `python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` -
  rc 0, "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201" (log:
  scratch/fix-hip_syntax_check.out). Compile-only, no GPU touched. This round changes no engine source (the tool,
  the report and a ref file), so no rebuild is owed and the result stands the report's claims.

## GPU / card work left to the manager (nothing run here)

Unchanged from the report, plus UPDATE 1's one new item:

- The report's three confirm steps on Paul's P40 (the no-card config diff - which UPDATE 1's candidate 2 now also
  uses, its four categories covering the READ-DROPPED: 11; the dump bisection; the TSUM/SM61_EXPERT_GRP/
  SM61_DEFAULTS A/B).
- New: capture both builds' full logs through one prompt-read bench run (not just the load) and diff the
  pressure / give-back / grow-back / BWAIT / PP lines - UPDATE 1 candidate 1's discriminator. The load-log diff in
  the report's step 3 item 2 already carries candidate 3's prefill_cap/vram_free_mib half.
- No engine rebuild is owed for this branch (no engine source changed on it).