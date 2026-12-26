# REPORT-merge-142c

Base: `saguaro/q1-merge-142b` (d4bdf7d066, HEAD before this run). Merged in plan order with
`git merge --no-ff`, one merge commit each, no push. CPU only: no GPU test binary, engine, or
nvidia-smi was run. HIP was compile-only (`-fsyntax-only` through `compile_commands.json`,
configured once via `tools/hip_syntax_check.py`'s own `prepare`/`run_configure` with
--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
--arch gfx1201, 676 entries; the full sweep was not run). CUDA builds were compile-only
(nvcc 13.1, sm_75, at most 6 jobs). No unmeasured switch was turned on by default
(`--root-doc`, `NEMOCHONK_LANE_SPLIT`, `SAGUARO_METAL_UNIFIED_DRAIN` etc. stay as their
branches left them, off/default as before).

## Skipped (plan step 1)

- `saguaro/q1-gate-disk-full-142` — skipped. No `REVIEW-RESULT.md` at the tip, so it does not say
  MERGE or MERGE-WITH-NITS.
- `saguaro/q1-relief-reader-fence-142` — skipped. No `REVIEW-RESULT.md` at the tip, so it does not
  say MERGE or MERGE-WITH-NITS.
- `saguaro/q1-shared-openings-142` (plan name without `-gl`) — already contained in HEAD; the
  eligible branch is `saguaro/q1-shared-openings-gl-142` (MERGE-WITH-NITS), merged below.

## Per-branch outcome

- `saguaro/q1-host-logprobs-142` — merged (f08e80e4fa) with conflicts in `host_loop.cpp` and
  `host_loop_test.cpp`: both intents kept — HEAD's `pic_place`/`restore_pics` (gl-pictures) plus
  the incoming `emit(..., lp)` signature, and HEAD's quit/piece/beside-read cases plus the
  incoming `lp_cases` (both called from `main()`). `REVIEW-RESULT.md` add/add resolved by keeping
  the incoming review. No HIP/CUDA part of its own (host-only C++), but the HIP entries for
  `host_loop.cpp`/`host_main.cpp`/`engine_server.cpp` pass `-fsyntax-only`. Tests:
  `sample_logprobs_test` ok; `host_loop_test` OK (both seats); `scheduler_replay_test` OK
  (50 checks); `host_pictures_test` OK; `serve.test_model_host` 60 OK (53 skipped);
  `serve.test_logprobs` 19 OK; wire 18 OK (tools.test_wire_cpp_codec 1, serve.test_wire_codec 11,
  serve.test_wire_replay 6).
- `saguaro/q1-gl-tool-name-142` — merged (cb9aeb0f9d), `REVIEW-RESULT.md` add/add resolved as
  above. Python-only, no HIP/CUDA part. `serve.test_glimmer_encoding` 38 OK;
  `serve.test_mistral5_encoding` 34 OK.
- `saguaro/q1-glimmer-docs-142` — merged (acfaea9047), `REVIEW-RESULT.md` add/add resolved as
  above. Docs-only, no HIP/CUDA part. `tools.test_models_doc` 6 OK;
  `tools.test_docs_new_engines` 7 OK; `tools.test_setup_quant_choices` 8 OK.
- `saguaro/q1-shared-openings-gl-142` — merged (a507f2c2b6) with a conflict in
  `host_loop_test.cpp`: both intents kept — `Rig::submit` unified to take both `lp_top`/penalty
  params (host-logprobs) and `root_doc` (this branch, appended last), the root_doc call sites
  updated to pass through, and both `lp_cases` and `root_doc_cases` called from `main()`.
  `REVIEW-RESULT.md` add/add resolved as above. No `.cu`/`.hip` file changed (no HIP part of its
  own); the HIP entries for `host_loop.cpp`/`host_main.cpp` pass `-fsyntax-only`, and CUDA
  `saguaro_host` built rc 0. `--root-doc` stays off by default. Tests: `host_loop_test` OK (both
  seats, incl. `root_doc_cases`); `serve.test_model_host.HostArgsTest` + `OlderHostTest` 3 OK;
  `tools.test_cfg7_completeness` 15 OK.
- `saguaro/q1-nc-ram-experts-142` — merged (a917507f21), `REVIEW-RESULT.md` add/add resolved as
  above. `NEMOCHONK_LANE_SPLIT` stays off by default. Host C++ only (no `.cu` file), but
  `nc_model.cpp` has a HIP entry, which passes `-fsyntax-only`; CUDA `nemochonk_model` rc 0.
  Tests: ctest `nemochonk_fixtures`, `nemochonk_moe_cpu_lane_test`,
  `nemochonk_model_place_fake_test` and its pooled/split/split_1/split_2/split_pooled variants —
  8/8 passed; `nemochonk_lane_pool_test` 81 checks ok.
- `saguaro/q1-mac-both-review-142` — merged (4ed621612a) cleanly except root `FIX-REPORT.md` /
  `REVIEW-RESULT.md` add/add, resolved by keeping the incoming records. Tests: `kv_grow_test`
  29 checks OK; `broker_test` 104 checks OK; `unified_drain_test` 283 checks OK;
  `mac_facts_test` all passed; `slot_persist_test` ok (header-only, direct g++ build);
  Python: `tools.test_arena_regrow` 7, `serve.test_paul_kv_180k_2` 16, `serve.test_paul_kv_giveway`
  16, `tools.test_hang_2111_give_wait` 5, `tools.test_planner_metal_lines` 8,
  `tools.test_gen_region_map` 26, `tools.test_delete_engine_refusals` 14,
  `serve.test_dashboard` 109, `tools.test_crash_trace_page_parity` 8 — all OK. CUDA:
  `saguaro-qfn` (qfn standalone, nvcc 13.1, sm_75, -j 6) rc 0. HIP `-fsyntax-only`:
  `engines/qfn/src/program/generate.cpp` OK (957 warning lines, none errors); the other changed
  files have no HIP entry (headers, Metal-only sources, tests — MAYA_BUILD_TESTS=OFF in the HIP
  configure), so no HIP check applies to them.
- Merge fixes: (c2137f0ac9) `tools/card_tests/rc2_window/switches.json` evidence pins drifted by
  the nc-ram-experts insertion (NEMOCHONK_GDP_ROLLBACK 2312→2456) and the pre-existing
  GLM_TP_FUSE pin (411→256, already failing on base 142b); the switch-table test now passes.
  (4be1763fc9) `runtime/sample/tests/sample_logprobs_test.cpp` used `near` as an identifier,
  failing `tools.test_check_win_macros.test_the_tree_is_clean`; renamed to `lp_near`,
  `sample_logprobs_test` still ok, win-macros 16 OK.

## Final verification (merged tree)

- serve/ Python tests, 6 alphabetical parts (159 modules, one part at a time): 2923 tests,
  2823 passed, 91 skipped, 15 failed (12 failures + 3 errors) — all 15 in `serve.test_stop`,
  the same set as in merge-142b; no merged branch touched `serve/test_stop.py`.
- tools/ Python tests, `tools/run_tests.py` (parallel default, one module at a time per worker):
  5269 tests, 5170 ok, 94 skipped, 5 failed before the merge fixes. After the fixes and the
  cleanup commit: remaining failures are (a) `tools.test_setup_preview` 2 sub-failures
  (`test_every_model_over_its_own_folder`, glimmer `model_dir`/`gguf_dir` — the same 2 reported
  as pre-existing on base in merge-142b, verified failing identically there), and
  (b) `tools.test_repo_tidy.test_no_task_files_tracked`, which flags the merge REPORT files
  themselves (`REPORT-merge-142a.md`, `REPORT-merge-142b.md`, and now this one) by design.
  The switch-table and win-macros failures are fixed by the merge-fix commits above.
- CPU ctest set (`scratch/build-cpu`, CUDA/HIP off, MAYA_BUILD_TESTS=ON, all targets plus the
  CPU-only EXCLUDE_FROM_ALL test targets built): 244/244 passed (142b had 239; +5 are the
  nc-ram-experts split ctest entries).

## What still needs a card (manager)

One list, from every merged branch's report plus the merge-142b carry-over:

- host-logprobs: a real Glimmer and NemoChonk run on a card with `"logprobs": true` (values sane
  over real logits, device-backed row copy correct and cheap, asked vs not asked); the unasked
  path bit-identical on a card; the picker's last-bit note observed (host-picked when logprobs
  are asked); the standard gate over `runtime/sched` host_loop and `runtime/serve`.
- gl-tool-name: none owed — CPU-only parsers; no engine, kernel or device code changed.
- glimmer-docs: confirm on a card that the 16,384 `max_tokens` / 8,192 `thinking_budget`
  guidance still gives complete answers on puzzle-like prompts; NemoChonk UD-Q3_K_XL and
  UD-Q8_K_XL speeds (untested) and any NemoChonk speed after the current performance work;
  pictures by hand for NemoChonk (CPU reader's speed) and any Glimmer picture serving.
- shared-openings-gl: `--root-doc` card test — Glimmer, greedy, one card, four chats each
  beginning with the same 20,000-token document and a different short question, off vs on;
  later chats read only their questions and answer identically. Stays off until it passes.
  A driver that sets `_root_doc` is still needed (no shipped path sets it yet).
- nc-ram-experts: A/B `NEMOCHONK_LANE_SPLIT=1` vs off on the P40 (UD-IQ2_XXS, 4,246 experts in
  RAM): decode step ms, a 2,000-token read, logits unchanged on the first steps; same A/B on
  RX 9070 XT (gfx1201), single card then two chats; with `NEMOCHONK_LANE_POOL=1` + split, same
  measurements; `NEMOCHONK_LANE_THREADS` sweep (1, 2, 4, all) on the P40 host.
- mac-both-review: CUDA + HIP full builds and the 668-file HIP syntax sweep (integration);
  Metal (M2 Max 32 GB): a 446-token chat taking a slot after a 100K one with the arena short
  (K/V trims, drain regrows in steps, no bulk refill while macOS warns); Metal: busy engine at a
  takeover waits, failed save logs once and the new chat runs, turns of a standing chat log
  nothing; a card soak (CUDA/HIP) with two chats ping-ponging one slot under `--session-dir`.
- From merge-142b (carried): host-sigterm P40/fast-card SIGTERM mid-read and Glimmer beside
  reads; longctx-needle-words live gate run with a genuine needle miss; turn-reuse-stop real
  engine (stop-token/tool-call answers, held-stream `turn_reuse.hits`/`reused`, client
  disconnect mid-answer, `_bdone_after_eos` 2 s under load); nc-speed2-review F1/F2/F4 fixes
  first then `speed_ab --stage` on 4xT4/2xT4/P40/RX 9070 XT; nc-split-review F16 fix first then
  off/on/on/off `speed_ab` KL/ms on 2xT4 and 4xT4; nc-paths-prep `tools/card_tests/nc_paths.py`
  per card; gl-pictures-port park/CPU order, measured `kVisionLoanEstimate`, F32 KL, real mmproj,
  two chats + saved picture chat; gate-only `--only soak` and full gate; graphs-ling capture-failure
  injection; graphs-ds4-static `SAGUARO_DS4_GRAPHS=1` checks; locked-ram-audit HIP give-backs;
  mmproj-reserve real mmproj and multi-picture runs.

## Open questions

Carried from the branch reports, plus merge decisions made here:

- host-logprobs: the picker's last bit — with logprobs asked the rows are host-picked, tokens may
  swap where two close candidates differ at the last bit of a float (documented in picker.hpp);
  a new server + old host answers without logprobs (no capability line), an old server + new host
  is refused at the handshake schema hash.
- gl-tool-name: none blocking. The leaf rule also resolves a stray prefix (`x.light` ->
  `home.light`) when the leaf is unique; restricting it to the offered namespace (or a repeat of
  it) would be a one-line change in both `_resolve_name` helpers.
- glimmer-docs: none blocking; every speed kept has a source, the one unsourced generalisation
  was narrowed to the single UD file measured.
- shared-openings-gl: who names N (no shipped path sets `_root_doc` yet); the "do not re-park the
  mounted prefix" rule is still missing; `kMaxRoots = 8` vs following `keep_bytes`.
- nc-ram-experts: `NEMOCHONK_LANE_SPLIT` default-on only after the card A/B; the remaining
  lane wins (vector IQ/K-quant rows, NUMA binding, pool-by-default, parallel `stream_in`) are
  listed in its report's step 5.
- mac-both-review: none blocking; drain-off (`SAGUARO_METAL_UNIFIED_DRAIN=0`) arena-regrow after
  a taken trim stays the regrow-start review's open question 3; the busy-wait's `room_ram` label
  is cosmetic.
- Merge decisions: gate-disk-full and relief-reader-fence skipped for lack of a MERGE /
  MERGE-WITH-NITS verdict; the `Rig::submit` unification keeps both `lp_top` and `root_doc`;
  `sample_logprobs_test`'s `near`→`lp_near` rename is a merge fix, not a test weakening.
- From merge-142a: 61/64 MiB NUMA split (capture which pages moved and whether balancing was
  enabled); `--only` + `--skip-steps` both present; ling's ik2 capture gap (five sites) listed,
  not fixed; picture-cache key is a 128-bit FNV fold, not a cryptographic hash.
