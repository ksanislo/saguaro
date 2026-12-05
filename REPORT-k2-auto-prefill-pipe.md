# REPORT — k2: the engine measures `--prefill-pipe` itself (`--prefill-pipe auto`)

Plan: `PLAN-k2-auto-prefill-pipe.md` (continue branch `saguaro/auto-prefill-pipe`, finish it: the engine
estimates b/a from its first real prompt reads, uses it for later reads, logs, saves it beside the expert
profile, re-estimates slowly; single card unchanged; the setup writes `auto` on splits). Run unattended on
mangonel, no GPU touched (mangonel has none — the plan says so; every GPU-dependent test below failed at
device detection or skipped cleanly, none could have loaded a card).

## 1. What changed

One commit carries the work: **`bab47620a` — Merge auto-prefill-pipe** into this branch
(`saguaro/q1-k2-auto-prefill-pipe`, cut from `saguaro/dev` @ `542e56794`). The branch
`saguaro/auto-prefill-pipe` (checked out in a sibling worktree, untouched) held the Opus agent's four
commits on `b2b2f7157`:

- `34384e6fd` qfn: `--prefill-pipe auto[:SEED]` — each stage times its chunks (host wall from the chunk's
  start to the hand-off / chunk-end sync it waits for anyway; no new syncs), fits `ms = b + a C + e C D`
  per stage robustly (relative residuals, Huber then Tukey — a chunk slowed by a decode beside it is
  dropped), sums the stages' fits for b/a at the segment's depth, plans by it once the chunks span enough
  sizes (until then SEED, default 1, or the value saved for this pack + split), logs
  `prefill-pipe auto: b/a N tokens from M reads` once, saves `prefill-pipe.txt` beside the expert profile
  and refines it by a slow EWMA (the value in force moves only when 15 % off). `pipeline_chunk`'s b/a rule
  moved verbatim into `pipe_auto.hpp` (`chunk_for_ratio`); `plan_chunk` takes the segment's first position.
  Explicit numbers unchanged; one card records nothing.
- `f749786c4` setup: `--prefill-pipe auto` on every layer split (4 x T4: `auto:<its measured rate>`, else
  plain `auto`, seeded by 1); `qfn_fit.pipe_arg`; docs (TUNING/SETTINGS/FEATURES), CHANGELOG, tests.
- `3e8ef98bf` `qfn_fit.pipe_seed`: a config's `--prefill-pipe` read back (`auto[:N]` or a number) — for
  issue4-round2's `--calibrate` pipe sweep to measure against the seed and keep `auto`.
- `c8b68e96c` `pipe_auto_test`: issue #4's measured 2 x P40 sweep — the pipeline model fitted to his 1-
  and 2-chunk reads (b 147 ms = his gather timer, a 0.72 ms/token a card, b/a ~205) predicts his other
  three reads within 4 %; the estimator on that rig.

The merge auto-resolved with no conflicts (this branch had not touched `prefill.cpp`, `generate.cpp`,
`prefill.hpp`, `qfn_fit.py` or the engine tests since the base; the only overlap, `engines/qfn/CMakeLists.txt`,
merged the agent's +5 test-registration lines past this branch's dsv41 deletions). Verified after: every
merged file is byte-identical to the branch's version except that CMakeLists (the dsv41 deletion, ours).

**No further code changes were owed**: the build passed first try and every plan-named test passed (the two
pre-existing Python failure sets aside, §4.2). Files the merge touched (15): `CHANGELOG.md`,
`docs/FEATURES.md`, `docs/SETTINGS.md`, `docs/TUNING.md`, `engines/qfn/CMakeLists.txt`,
`engines/qfn/include/strata/prefill/pipe_auto.hpp` (new), `engines/qfn/include/strata/prefill/prefill.hpp`,
`engines/qfn/src/prefill/pipe_auto_test.cpp` (new), `engines/qfn/src/prefill/prefill.cpp`,
`engines/qfn/src/program/generate.cpp`, `saguaro.py`, `tools/qfn_fit.py`, `tools/test_qfn_fit.py`,
`tools/test_setup_qfn.py`, `tools/test_setup_qwen4.py`. `serve/qfn_engine.py` and
`engines/qfn/serve/server.py` are untouched by the change — no re-extract owed.

## 2. The build the branch was waiting for (mangonel, nice -n 19, compile only)

The agent stopped at "wait for the mangonel build". Run here, on mangonel (no GPU — nothing below touches
a card; nvcc never runs one):

    nice -n 19 python3 tools/build.py scratch/build-qwen4 --geo qwen4

- fetched llama.cpp at the pin (`3cf03257`, 8.4 MB) into `third_party/llama.cpp` (gitignored);
- configured + built the setup's own compiled path: `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DSAGUARO_QFN=ON -DSAGUARO_GEO_QWEN4=ON`, target `saguaro-qfn-qwen4`, nvcc 13.1
  (`/usr/local/cuda/bin/nvcc`, V13.1.115 — its lowest arch is compute_75, so sm_75 is native here), host
  g++ 14.2 (default), `-j 20` under nice 19;
- **`[ok] engine compiled: scratch/build-qwen4/qfn-qwen4/saguaro-qfn-qwen4`** — 8 files, 13:10 min, no
  warning-as-error stops. Log: `scratch/build-engine-qwen4.log` (the tool writes it at the repo root,
  gitignored; moved under `scratch/` per this run's rules). Stamp: `scratch/build-qwen4/QFN-BUILD.json`
  (archs [75], target `saguaro-qfn-qwen4`).
- the setup's BUILD_COMMAND builds only `strata strata_kq strata_kq_tab`, so the test binaries were built
  separately for the ctest below: `nice -n 19 cmake --build scratch/build-qwen4/qfn-qwen4 -j 20` —
  438/438 targets, log `scratch/build-qwen4-tests.log`.

The merged engine code (`prefill.cpp`'s timers/recorder, `generate.cpp`'s `--prefill-pipe auto[:SEED]`
parsing and `set_pipe_auto` wiring, `pipe_auto.hpp`) compiles clean for sm_75 in the qwen4 geometry.

## 3. Compatibility with `saguaro/issue4-round2` (read, stayed compatible — auto supersedes)

Round2 (`75d003a56` etc., not merged into this branch) sets the interim split default `RESIDENT_PREFILL_PIPE
= "500"` and a `--calibrate` pipe sweep on the same `saguaro.py` line. Checked, no code change owed:

- `qfn_fit.pipe_arg` wraps any seed string: `pipe_arg("500")` = `auto:500`, `pipe_arg("1536")` =
  `auto:1536`, `pipe_arg("1")` = `auto` — verified interactively (the same assertions as
  `test_qfn_fit.PipeArg`). When round2 merges later, the shared hunk resolves as
  `pipe_arg(<round2's MEASURED…/RESIDENT…/"1" expression>)`: auto supersedes, round2's 500 becomes the
  all-VRAM split's seed.
- `qfn_fit.pipe_seed` reads the config value back (`auto` → (True, 1.0), `auto:500` → (True, 500.0),
  `1536` → (False, 1536.0)) — the hook round2's sweep needs to measure against the seed and keep `auto`.
- The engine side composes: a `pipe=` strata_tune request (round2's sweep) wins over auto in
  `Prefill::pipe_value()` and `plan_chunk`'s auto ratio is gated on `g_pipe_req < 0`, so calibration reads
  candidates through the request key while auto keeps planning the rest.

## 4. Tests run and results (the plan's modules, one at a time, CPU only)

Python: `/opt/llm/saguaro/.venv/bin/python` (3.13.5 — the system python3 lacks jinja2, which
`serve/frontend.py` imports; three `test_setup_qfn` tests errored on it before the switch),
`TMPDIR=scratch/tmp`.

### 4.1 Estimator unit tests — `pipe_auto_test` (the plan's named test)

Built into the engine build and run twice: standalone (`g++ -std=c++17`, as a merge sanity check) and under
ctest (`#207`, **Passed**, 0.29 s). Results, matching the plan's acceptance:

- **P40-like synthetic → ~500**: rig b 150 ms + a 0.30 ms/token (true b/a 500): fitted 561 (+12.3 %),
  **in force 473** (within 5.4 % of 500), worst plan loss 0.00 % over 712 chunks / 65 reads.
- **T4 live values → near 1536 / 6144**: 4 x T4 Q4-like (true 1536): in force **1525**, worst plan loss
  0.51 %; Q8-like (true 6154): in force **6004**, worst plan loss 3.45 % (one 4096-token deep read; the
  rule's 3 % keep-today margin).
- **issue #4's measured sweep**: the model fitted to his 1- and 2-chunk reads (b 147 ms, a 0.719 ms/token,
  b/a ~204) predicts his other three reads within 4 % (2048: 1013 vs 984 measured, …, 8192: 678 vs 678);
  the rule plans his 8K read in 1024-token chunks at ~1033 tok/s (his best measured: 984 at `--prefill-pipe
  500`).
- anchors and guards: the live 4 x T4 logs' chunk plans reproduce (4860→1792, 4096→2048, 6369→2304/3328);
  one stage plans nothing; exact data recovers b/a/e; sizes too alike refuse a fit; a slowed chunk (decode
  beside) is dropped; the EWMA follows drift ("saved 1536 -> 593 after 8 reads in 4 moves of the value in
  force").

### 4.2 `tools/test_setup_*.py` — all 18 modules, one invocation each

| module | result | | module | result |
|---|---|---|---|---|
| test_setup_qfn | 178 OK (1 skip: the ref/live-ud-q4.json check) | | test_setup_memlock | 9 OK |
| test_setup_qwen4 | 94 OK | | test_setup_server_settings | 11 OK |
| test_setup_ds4 | 84 OK | | test_setup_tui | 25 OK |
| test_setup_ik2 | 69 OK | | test_setup_vswhere | 10 OK |
| test_setup_mm3 | 31 OK | | test_setup_dash | 45, **3 fail (pre-existing)** |
| test_setup_hy4 | 35 OK | | test_setup_ling | 37, **1 fail (pre-existing)** |
| test_setup_all_gpus | 4 OK | | | |
| test_setup_amd | 37 OK | | | |
| test_setup_buildlog | 6 OK | | | |
| test_setup_data_folder | 14 OK | | | |
| test_setup_download | 5 OK | | | |
| test_setup_intel | 14 OK | | | |

The two failure sets are the ones the U2 review documented and A/B'd at base — neither intersects this
change's diff (dash's graph modes, ling's sha256 step):

- dash: `GraphModes.test_the_dots_come_from_graphs_braille`, `.test_the_tall_form_is_two_rows_of_eight_levels`,
  `.test_the_two_forms_are_pinned` (the U2 review's braille goldens; its fourth, the maya-tabs Start test,
  passed this run — consistent with the documented flakiness).
- ling: `Steps.test_model_step_checks_the_sha256` (the ZFS mtime flake).

The setup behaviour the plan names is pinned by the passing tests: `--prefill-pipe auto` on every split
(2 x P40 Qwen4 → `auto`; 4 x T4 → `auto:1536` / `auto:6144`; `QF.plan`'s live-parity and 1-to-4-T4 layout
tests; one card writes no `--prefill-pipe` at all).

Not run (not in the plan's module list): `tools/test_qfn_fit.py` — its `pipe_arg`/`pipe_seed` assertions
were verified interactively (§3) and its `auto:1536` plan assertions are covered end to end by
`test_setup_qfn`/`test_setup_qwen4` above. `tools/test_calibrate.py` likewise (round2's sweep is not in
this tree).

### 4.3 Engine ctest — `ctest --test-dir scratch/build-qwen4/qfn-qwen4 --timeout 300`

211 tests: **102 passed, 24 skipped (exit 77, "no CUDA device"), 85 failed** — log
`scratch/ctest-qwen4.log`, per-test output in the build's `Testing/Temporary/LastTest.log`. Every failure
was triaged (lists in `scratch/ctest-*.txt`); none is caused by the change:

- **76 GPU** (no CUDA-capable device on mangonel — they failed at device detection; one,
  `q2_bitplane_parity`, segfaults without a device): the parity/bench/device set, listed for the manager
  in §5.
- **4 GEO** — `model_family_test`, `gguf_geometry_test`, `expert_layout_test`,
  `file_expert_source_test`: these pin Flash-Next's geometry as "the compiled defaults"
  (`kCompiledGeometry`); under `-DSAGUARO_GEO_QWEN4=ON` the compiled geometry is Qwen4-35B-A3B's, so they
  fail under **any** `--geo qwen4` build. Pre-existing for this configuration (the merge touches none of
  `strata_artifact`, the geometry tables or these tests — they link none of the merged code).
- **4 ENV** — `platform_memory_test` (mangonel's memlock ulimit is 8 MiB), `platform_numa_test`,
  `pool_cores_test`, `pool_tasks_test` (2-socket NUMA topology, no AVX512 on this CPU): machine-specific,
  pre-existing here.
- **1 FIXTURE** — `ple_parity` (the maintainer's PLE-table fixture `../../Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-
  Q2_0-00002-of-00002.gguf` is absent; documented in `docs/DGX_SPARK_BUILD.md`).

The change's own neighbourhood passed: `pipe_auto_test`, `prefill_plan_test`, `split_rules_test`,
`short_reads_test`, `share_rules_test`, `warm_policy_test`, `kv_prefix_keep_test`, `split_ring_test`,
`split_lend_complement_test`, `pool_stress`, `pool_test`, `pool_plan_test`, `pool_affinity_test`,
`numa_pool_test`, `draft_kv_plan_test`, `gdn_chunk_arch_gate_test`, `gguf_split_test`,
`conversation_split_failure_test`.

## 5. Left to the manager (GPU — nothing here touched a card)

**Engine GPU ctest on a real card** (the 76 that failed for want of a device + the 24 that skipped):
`batch_rows_parity bf16_gemv_parity cuda_device_selftest cvec_parity decode_cluster_parity
dequant_s2_parity dequant_wide_parity dma_batch_parity elementwise_parity fusions_parity gdn_parity
gdn_rec_parity gemm_bf16_parity gr_multi_parity gr_parity hc_persist_default_off hc_persist_parity
host_graph_launch_test iq_multi_parity iq_multi_parity_kq_nosub16 iq_multi_parity_kq_nov2k
iq_multi_parity_kq_swiglu kv_hybrid_parity kv_q4_parity kv_q8_parity kv_steps_parity kv_stream_parity
kv_window_parity mmq_qwen4_parity mmvf_rows_parity mmvq_il_parity mmvq_multi_parity
native_expert_parity_bf16_embd native_expert_parity_q4_0_q4_0 native_expert_parity_q4_0_q4_1
native_expert_parity_q4_K_q5_0 native_expert_parity_q4_K_q5_1 native_expert_parity_q4_K_q8_0
native_expert_parity_q5_0_q8_0 native_expert_parity_q5_1_min native_expert_parity_q5_K_q8_0
native_expert_parity_q6_K_q8_0 native_expert_parity_q8_0_q8_0 native_grouped_parity native_multi_parity
pdl_parity prefill_mmq_kquant_test prefill_mmq_scatter_test q2_bitplane_parity qsa_parity qsa_select_bench
qsa_select_bench_fp32_tiled qsa_select_bench_sm75 qsa_topk_parity qsa_topk_parity_reg_always
quantize_act_parity qwen4_quant_exact resident_plan_parity rope_parity route_resident_parity
router_top10_parity route_window_parity s2_expert_grouped_parity s2_gemv_parity s2_gemv_q8_parity
sampler_parity sampler_parity_old sampler_parity_one_block s_gemv_parity s_gemv_q8k_parity
shared_expert_parity spec_verify_parity tq_pascal_bench turbo_skip_parity verify_batch_parity verify_parity`
(skipped: `conversation_copy_streams_test conversation_snapshot_test expert_cache_per_layer_test
expert_cache_segmented_test expert_cache_slot_guard_test expert_multi_test gdn_chunk_parity gr_upmix_parity
iq_parity iq_parity_fixtures native_dense_ple_key_test native_hadamard_test pf_wmma_parity
prefill_fused_iq_test prefill_fused_moe_test prefill_mmq_tab_test qsa_merge_daily_parity_daily
qsa_merge_daily_parity_default qsa_scores_parity qsa_slots_parity qsa_slots_parity_lanecell
qsa_topk_active_parity tq_cpu_parity tq_cpu_parity_avx2`.)

**Live runs of the feature itself** (no card, no model here):

1. 2 x P40 (issue #4's rig), Qwen4 Q8_0 with the setup's `--prefill-pipe auto`: the
   `prefill-pipe auto: b/a N tokens from M reads` line appears once the chunks span enough sizes; b/a
   settles near the ~205-500 the test's rigs predict; the 8K read improves as issue #4 measured (678 →
   984 tok/s at 500, +45 %).
2. 4 x T4, Qwen3.8-Flash-Next Q4/Q8: `auto:1536` / `auto:6144` seed, the engine settles near its measured
   rate; the live configs' chunk plans reproduce.
3. Save/load: `prefill-pipe.txt` appears beside `var/expert-profile.bin` (one line per pack + split
   layout); a restart logs "saved by an earlier run" and plans by it from the first read; the EWMA moves
   the value only on drift.
4. One card: no `--prefill-pipe` written, nothing recorded (the setup tests pin the config side).
5. issue4-round2's `--calibrate` pipe sweep on an `auto` config once that branch merges (`pipe_seed` keeps
   `auto`, measures against the seed).

## 6. Open questions

1. **The plan says "6 commits" on `saguaro/auto-prefill-pipe`; the branch holds 4** (`34384e6fd`,
   `f749786c4`, `3e8ef98bf`, `c8b68e96c`, local and `remotes/saguaro` alike) on `b2b2f7157`. The agent
   stopped at "wait for the mangonel build" — that build was the pending step and is done (§2). If the
   agent had two more commits somewhere (e.g. unpushed, in the sibling worktree
   `/data/llm/saguaro-auto-prefill-pipe`, which this run may not read), they are in no ref visible here;
   worth a look before the branch is considered complete.
2. **The four GEO ctest failures under `--geo qwen4`** (§4.3): the tests assume the default compiled
   geometry. Make them geo-aware, or exclude them from the qwen4-geo build? Pre-existing, out of k2's
   scope, but it will bite every `--geo qwen4` ctest run until decided.
3. **Saved-key quirk** (cosmetic, left as the agent wrote it): with an explicit `--split-devices 0,1,…`
   the layout key reads `on 0,0,1` (the `"on 0"` prefix assumes `split_devs` starts at 1, true for auto
   splits). Deterministic and stable per layout, so save/load is unaffected.
4. **`test_qfn_fit.py` is not in the plan's test glob** (`tools/test_setup_*.py`) although the change
   modifies it; covered interactively + end to end (§4.2). Worth adding to the list for future rounds.
5. The ENV/FIXTURE ctest failures (§4.3) are mangonel-specific (NUMA, memlock ulimit, no AVX512, missing
   fixture); the manager's card box may or may not share them — the lists above let it tell.

## 7. Run notes

- Stayed inside the worktree; temp files and logs under `scratch/` (`build-qwen4.log`,
  `build-engine-qwen4.log`, `build-qwen4-tests.log`, `ctest-qwen4.log`, `ctest-*.txt` lists); the build
  tool's own root-level `build-engine.log` (gitignored) was moved under `scratch/`.
- No GPU use: mangonel has no card; nvcc compiled only; the engine binary was never run; `nvidia-smi`
  never ran. The ctest suite ran on this GPU-less box per the plan's "engine ctests" — the GPU tests
  failed/skipped at device detection and are listed for the manager above.
- Commits: `bab47620a` (the merge) + this report. No attribution lines; each commit staged only its files.
- The branch was merged, not rebased, so the agent's four commits and their messages ride along verbatim.