# Code review - A2 P40/QFN read-only audit (`bf965c50..HEAD`)

**Verdict: MERGE-WITH-NITS**

Scope reviewed: `git diff bf965c50bbb7f6dffec62cfe340f096772934c42..HEAD` = one commit (`da5717d9e`) adding
`REPORT-a2-p40-qfn-audit.md` (153 lines) and nothing else.

## Plan conformance / brief checklist (all pass)

- **Diff matches the plan's mandate.** The plan is explicitly read-only ("no code changes, no builds, no servers,
  no GPUs", `PLAN-a2-p40-qfn-audit.md:17`) and its deliverable is the report itself. The diff touches only the
  report; no engine, build or tool file changed. Working tree is clean at HEAD.
- **Behaviour OFF unchanged / byte-identical paths:** trivially true - no runtime code changed.
- **Locks, threads, stdout interleaving:** no code changed; nothing introduced.
- **Generated file:** `serve/qfn_engine.py` is untouched by the diff (and `engines/qfn/serve/server.py`,
  `tools/saguaro/extract_qfn_engine.py` are not involved in this change at all).
- **Tests:** the plan names no test modules, so none were run, exactly as the report states at
  `REPORT-a2-p40-qfn-audit.md:132-138`; the bench/parity harnesses it lists for the manager exist
  (`engines/qfn/src/kernels/qsa_pattn_parity.cpp`, `mmvq_il_parity.cpp`, `q8_gemv_bench.cpp`,
  `engines/qfn/src/prefill/gemm_f32_parity.cu`, `tools/qfn/kl.py`, `tools/qfn/speed.py`).
- **No paths outside the repo, no secrets:** the report contains no absolute paths (`/data`, `/home`, `/tmp`,
  `/opt`) and no credentials; only relative source references.
- **Commit hygiene:** the single commit message carries no `Co-Authored-By` / `Claude-Session` / `Assisted-by`
  trailers.
- **Citation audit:** ~35 `file:line` references in the report were checked against the sources; all confirmed
  except the three documented below (all in docs, none in code). Representative sample:
  `engines/qfn/CMakeLists.txt:245-284` (flag needed for archs 60..74, < 60 refused), top-level
  `CMakeLists.txt:1816-1843` (all-<75 arch list picks the experimental build and builds `strata_kq`/`strata_kq_tab`),
  `dp4a.hpp` (native `__dp4a` from 610, four-`vmad` exact emulation below), `iq_kernels.cu:82`/`:5557-5561`
  (dp4a macro, P40 expert mode 8 on by default, `SAGUARO_SM61_TABLE=0` off-switch), `native_mmvq.cu:3319`/`:3380`/
  `:3399`/`:3511-3521` (`kIlRows_61`/`kIl1Rows_61`, cc-6.1 gate), `:1937-1951` (`SAGUARO_Q8_SM60` opt-in),
  `:1162`, `:1276-1278`, `nv_defaults.cpp:33-34,47,52-63` (no `mn == 1` entry anywhere - task 1's premise holds),
  `qsa_prompt_attn.cu:53-55,2367`, `prefill.cpp:4144-4152`, `qsa_pattn.hpp:19` (pattn default off, `qsa_pattn.cu:35`),
  `moe_mmq.cu:434-452` (upstream `ggml_cuda_mmq_get_config(type, J, fallback, cc)`), `moe_fused.cu:652,675`
  (fused experts `cc >= 75`), `gemm.cu:824-835,847-874,1186` (cc<70 BF16->Sgemm; `SAGUARO_DENSE_F32` Pascal-only
  opt-in, measured numbers match), `prefill/kernels.cu:2700-2718` + `gdn_chunk.cu:531-579,553` (chunked default
  cc==7.0; on sm_61 both `SAGUARO_GDN_CHUNK=1/2` land on the FP32 FMA path - `use_wmma` is false below cc 70,
  so the "selectable on any arch" claim holds), `verify_kernels.cu:985-995` (argmax rows: major 8 default,
  7 opt-in, 6 excluded), `sampler.cu:205` (cluster argmax sm_90+ only), `fused_gr.cu:912-918` (cp.async >= 800),
  `:1192-1207` (GR_UP75 gate sm_75/sm_120), `native_rope.cu:108-127`, `mtp.cpp:85-90,370-386`,
  `bf16_gemv.cu:17-40` + `bf16_bits.hpp:51` (shift widen), `sm75_series.hpp:14`,
  `TRIAGE-upstream-prs-20261124.md:24,177`, `docs/BENCHMARKS.md:188` (17.8 / 228/411), `README.md:114`,
  `tools/qfn_fit.py:29,36,57,104,105,106,255,431-436`, `saguaro.py:1406-1411`, `layer.cpp:3231-3239`,
  `third_party/ggml/VERSION.txt` pin `3cf03257f`.

## Findings (by severity - all are report-text nits; none blocks a merge)

1. **(Low, report:21)** The decode-attention row names `attn_merge_v2_kernel` as the sm_61 merge. On a P40 with
   the default env the merge is upstream's `attn_merge_kernel`: `attn_merge_v2()` follows `SAGUARO_ATTN_DAILY`
   when `SAGUARO_ATTN_MERGE_V2` is unset (`engines/qfn/src/kernels/cuda/qsa_decode_attn.cu:925-933`), the sm_60
   defaults stack that contains `SAGUARO_ATTN_DAILY` keys on `mj == 6 && mn == 0` only and so never fires on 6.1
   (`engines/qfn/src/core/nv_defaults.cpp:52-63`), and neither `tools/qfn_fit.py` nor the sm_61 table writes the
   switch. The report's own source agrees (`engines/qfn/include/strata/kernels/qsa_pattn.hpp:2-3`:
   "attn_merge_kernel or attn_merge_v2_kernel"). Both merges are bitwise the same (`qsa_decode_attn.cu:935`), so
   the cost column and every tuning conclusion are unaffected; fix the kernel name.
2. **(Low, report:33)** The "KV write / quant / streaming window - plain kernels, no arch gate" row is wrong for
   the Q8 KV pool: `kv_append_q8` takes `pre75_q8_gather()` - a cc < 75 wide-gather variant, compiled in the
   experimental build and **on by default** below sm_75 unless `SAGUARO_Q8_GATHER_WIDE=0`
   (`engines/qfn/src/kernels/cuda/kv_q8.cu:158-177`). So sm_61 already has a Pascal-specific KV-write path the
   table omits (worth a row in its own right, and a drop-one candidate for the task-1/5 measurement window).
   `kv_q4.cu` / `kv_stream.cu` indeed carry no arch gate, as the row says.
3. **(Low, report:118-119)** "the engine auto-sizes `prefill_chunk` from VRAM (`generate.cpp:3120-3131`)" - the
   cited lines size `--prefill auto` from the argument / `SAGUARO_PREFILL_AUTO_MAX` / the context ceiling
   (`engines/qfn/src/program/generate.cpp:3117-3119,8773`); the memory-dependent part is the expert-pool lend
   ceiling and its RAM guard (`generate.cpp:8765-8815`) on top of the VRAM-sized `--expert-cache auto`
   (`saguaro.py:4129-4131`: "the largest its expert pool can lend, up to 8192"). The summary is roughly right;
   the line reference points at the argument parsing, not the sizing.
4. **(Info, report:106)** PR #952 is triaged for engine column "GLM/Pascal"
   (`docs/triage/TRIAGE-upstream-prs-20261124.md:24`), the report renders it "the **GLM** engine" - fine, but
   the queue note loses that the row is the Pascal-scoped entry.

## Observations (not findings)

- The header says the P40 box has 31 GB host RAM (the plan's number); the benchmark line the report itself cites
  records "32 GB RAM" (`docs/BENCHMARKS.md:188`). The ~11 GiB resident-budget arithmetic just follows the plan's
  31 - the manager should pin the real figure in the same breath as the ECC/power-cap ask in open question 5.
- The llama.cpp flash-attention comparison (`report:54-56`: upstream quantizes q to q8_1 and scores with dp4a)
  cannot be re-checked against the pin from this tree - `third_party/ggml/` holds only `VERSION.txt`,
  `ggml-common.h` and patches - it is a statement about upstream source at `3cf03257f`, consistent with
  upstream's published Pascal fattn template.
- The `qsa_select.cu` gate cites `:1864-1882` cover the sm_75-only `scores_thread_on`/`scores_halve_on`
  defaults; the reason sm_61 lands on `block_scores_multi_kernel` at all is `SAGUARO_SCORES_MULTI` defaulting on
  (`qsa_select.cu:1725-1728`) - consistent with the row, just worth knowing where the "picked automatically"
  default actually sits.
- No test modules were run by me either: the plan names none, so the brief's "run the plan's test modules"
  reduces to running none.

## Bottom line

The audit is unusually well cited - every load-bearing claim checked here holds, the ranked tuning queue's
premises (no sm_61 defaults table, pattn off, GDN chain default, argmax/Q8ROWS1/ATTN_V3 exclusions,
`PASCAL_ENV`/`PASCAL_ENV_QUANT` scope) are all true in the source. The three nits are table-wording/citation
fixes in the report itself; none changes a task, its files, or what to measure. **MERGE-WITH-NITS.**
