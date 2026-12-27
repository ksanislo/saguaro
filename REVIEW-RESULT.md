# Review: host-config-143

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 93367efb0d09a27d868b7b77d0283f697d48ec53..HEAD` (12 commits, 24 files) against PLAN-host-config-143.md and REPORT-host-config-143.md, plus ref/REPORT-hotfix-look-143.md (F1-F6). No code edited; only this file written.

Rules checked: none touched (no plans/arch-next/SPEC-saguaro.md in this worktree; no D-069 product-name decision — no card is named by product anywhere in the diff, and generation/memory are read via the existing helpers).

## Plan conformance

| Plan item | Status |
|---|---|
| 1. F2 Models page + `/models/load`: both host models listed good and switchable | done (941261e7d9, 12b4c9127a) — `serve/models.py:1150` host branch in `missing()`, `host_missing()` in tools/config_values.py:183; `test_both_are_listed_as_good_and_named`, `test_switch` in tools/test_host_config.py |
| 1. F3 Context slider + Engine settings write host keys, never `args` | done (941261e7d9) — `serve/admin.py:92` via `CV.set_context`, `ModelHostEngine.set_context` serve/model_host.py:340, `HostCopies.set_context` serve/host_copies.py:450, `_apply_host` serve/models.py:1014 |
| 1. F4 `--gpu`/`--gpus` over a 1.4.1 config renumbers `devices` | done (12b4c9127a, edea2c1343) — `CV.set_gpus` tools/config_values.py:135, used serve/server.py:13268 and serve/models.py:692 |
| 1. F5 "copies" validated against engine numbers | done (12b4c9127a) — `seen_devices` in serve/host_copies.py:89 and tools/copies_plan.py:105 |
| 1. F6 numa/p2p looked at | done — report lines 18, 134-140; `set_gpus` follows them while known for every card, else drops (tools/config_values.py:161-172, tested tools/test_host_config.py:Cards.test_what_belongs_to_the_cards_follows_them) |
| 2. F1: `--plan` gets cards as start numbers them | done (edea2c1343) — saguaro.py:4903-4907 passes `--devices` from `CV.seen_devices` for host configs |
| 2. NemoChonk plan answer on 1.4.1 config found out | done — REPORT lines 25-27 (`valid: false`, exit 0 on CPU; Glimmer CUDA/HIP aborts), pinned by `test_the_real_plan` tools/test_host_config.py:280 |
| 2. Engine must not abort on unseen card: plain line + exit code, CPU test | done (cc77a3a3c2, 3d349fd0ee) — invisibility checked before `describe()` in app/model_host/host_main.cpp:735-740, `~Member()` guarded in models/glimmer/glm_model.cpp:478-482; changed test serve/test_model_host.py:1172 now asserts rc 1, empty stdout, one stderr line |
| 3. Every reader of `cfg["args"]`, `--max-context`, `--parallel`, `gpu`, `devices` in saguaro.py, serve/, tools/ listed as right/fixed/not reachable | done — REPORT lines 43-73 (three sections, per-function) |
| 4. One helper, used by all, no second copy | done (12b4c9127a, fa7af008b4) — tools/config_values.py; `seen_devices`/`is_model_host`/`flag`/`set_flag` de-duplicated from serve/model_host.py, serve/models.py, tools/card_tests/draft_measure.py |
| Tests for each point on the configs the setups really write | done (7706bb3c7c) — tools/test_host_config.py (27 tests) built on tools/test_host_start.py's writer; one page test serve/test_new_engines_ui.py:Page.test_the_model_hosts_settings_card |
| Commit per piece; finish with REPORT-host-config-143.md | done (9928172474) |
| Push | not a blocker — manager's job (REVIEW-BRIEF 12-20) |

No required item is missing or deferred. `serve/qfn_engine.py` untouched (its generator is gone since 12-05; no direct edit needed). No paths outside the repo and no secrets in the diff.

## Findings

None blocking.

- (Nit, tools/config_values.py:146-148) `set_gpus` with no pre-existing `devices` and a changed `gpu` leaves `devices` unset rather than writing `range(len(now))`. This is correct (host defaults to every visible card, and the numa/p2p remap uses `range(len(old))`), but the asymmetry vs the `devices`-present case is only visible in the code. Leave as is.
- (Nit, serve/server.py:13270) the `"copies"` note re-reads the config from disk instead of using the already-loaded `cfg`. Same file, same contents; harmless, but the reload exists only for this message.
- Behaviour change, as the plan required and the report states (REPORT lines 31-32): `--plan` on an invisible card was exit 0 + `valid: false` JSON, now exit 1 with no JSON. `plan_verdict` (saguaro.py:4928-4930) returns `None` for that, so the updater goes on rather than blocking — verified by the CPU tests below. The test changed for this asserts strictly more (rc, stdout, exact stderr), not a weakening.

Feature-OFF check: non-host paths go through the same `flag`/`set_flag`/`qfn_yarn_follow` code previously duplicated in serve/models.py (tools/config_values.py:22-56); `set_parallel`/`set_context` for non-host engines write `args` as before, and `check_parallel` (saguaro.py:2820) is now skipped for host configs instead of falling through to the GLM-era refusal. The one acknowledged non-host behaviour change is `parallel_of` now also seeing `--parallel` in `args` (tools/config_values.py:88-95) where ram_growth.py and release_gate.py previously took 1 — reported, and arguably a fix.

Locks/threads: `_restart_with` (serve/admin.py:55-60) closes before `set_context`, then restarts — no nested acquire; `HostCopies.set_context` (serve/host_copies.py:450) runs only after `close()` and mutates `c.cfg` before any rebuild. No new stdout interleaving (engine errors still one `fprintf` line).

## Verification run here (CPU only; no GPU, no engine run)

- `tools.test_host_config` — 27 run, OK, with `MODEL_HOST_TEST_FAKE*`/`_GLM_PACK` set against the rebuilt build-cpu binaries (so `test_the_real_plan` actually ran, not skipped).
- `serve.test_model_host.HostFakeCardsTest/HostGlimmerCardsTest/HostGlimmerConfigTest` — 22 run, OK (includes the changed invisible-card test); full module without the fake env: 54 run, 51 skipped.
- `serve.test_new_engines_ui.Page.test_the_model_hosts_settings_card` — OK.
- `tools.test_cfg7_completeness` — 15 run, OK.
- CUDA build: configured `scratch/cuda` with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DMAYA_ENABLE_CUDA=ON`, built `saguaro-model` at `-j6` — clean, including `app/model_host/host_main.cpp.o` and `models/glimmer/glm_model.cpp.o`. Not run.
- HIP: configured once via `tools/hip_syntax_check.py`'s `prepare`/`run_configure` (`--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`, 673 entries); then `-fsyntax-only` only on the two changed files from `compile_commands.json` — both rc 0. Full 673-file sweep not run (integration's job, per brief).
- CPU build of `saguaro-model`/`saguaro-model-fake` in `build-cpu` rebuilt clean before the fake-card tests.

## GPU tests left to the manager (from REPORT lines 99-104)

1. Tesla P40, Glimmer/NemoChonk `"gpu": [1], "devices": [1]`: `./saguaro.sh --update` prints a real verdict, no exit 134; also cards 2,3 and AMD.
2. CUDA and HIP build: `CUDA_VISIBLE_DEVICES=1 saguaro-model --plan --json --settings-file <config> --devices 1` prints the one line and exits 1 (the destructor half of the Glimmer fix is unreachable on the CPU build).
3. `./saguaro.sh --gpus 0` over a 1.4.1 config of card 1 loads on card 0.
4. Models page: switch Qwen → Glimmer → NemoChonk → Qwen; Context slider on both; answers-at-once and drafting off/on, each after restart.
