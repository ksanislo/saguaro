# Review: hotfix-look-143

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 64fb02ddbb55ebc2a3662e2268734be0ebc33fd4..HEAD`: one commit, `d737571641`, adding only `REPORT-hotfix-look-143.md` (219 lines). No code, no generated file, no test changed. The underlying 1.4.2 diff `c0df1c3fa5..64fb02ddbb` was read to check the report's claims.

Rules checked: none touched (no SPEC rule / D-069 product-name decision introduced; the diff is a report only; SPEC-saguaro.md is not present in this worktree).

## Plan conformance

| Plan item | Status |
|---|---|
| 1. Every start path for Glimmer/NemoChonk configs; which still reads old "args" | done (`d737571641`: F1-F5, "What was checked and found right") |
| 2. `serve/model_host.py:seen_devices()` across list/scalar/string/absent/order/copies/numa/p2p, AMD too | done (`d737571641`: F4, F5, F6; probe output quoted) |
| 3. Plan check reading the config file itself on a 1.4.1 `"gpu": [1], "devices": [1]` config | done (`d737571641`: F1) |
| 4. What the existing test does not cover that a user would hit | done (`d737571641`: "What the test does not cover", 6 items) |
| 8. Write `REPORT-hotfix-look-143.md` and commit it | done (`d737571641`) |

No required item is missing or deferred. The GPU tests in the report's "GPU tests left to the manager" section are follow-ups for the fix, not plan items: the plan is CPU-only, no engine, no build. Push is the manager's job and is not a blocker.

## Verified independently (CPU only, no GPU)

- Re-ran the three `scratch/` probes: `check_seen_devices.py` (15/16 as expected; the scalar-`"gpu": 1` case correctly shows the non-remap F4 reports), `check_models_page.py` (`missing: its engine or pack is not set`, `describe ok: False`, settings context 32768/parallel 1, `_save_context` and `apply` both writing `args: ['--max-context', '131072']` while `max_context` stays 262144), and `check_copies.py` (1.4.1-style configs raise the F5 `ValueError`s; 1.4.2 config passes).
- Ran `tools.test_host_start` (the module the 1.4.2 diff adds): 4 tests, OK.
- F1 chain traced at the cited lines: `plan_verdict` passes only `--plan --settings-file <config> --json` with `plan_engine_env` (`saguaro.py:4900-4906`, `4874-4885`); `settings_seed` reads `"devices"` as written (`app/model_host/host_main.cpp:316-318`) with argv applied only after (`host_main.cpp:702-722`); an invisible card forces `valid = false` (`host_main.cpp:789-792`); `do_update` stops unattended on any non-overallocated invalid verdict (`saguaro.py:5598-5634`). Choice 1 writes `args` only (`saguaro.py:5052`).
- F2/F3 traced: `pack_of`/`missing` read only `args` (`serve/models.py:226-229`, `1119-1143`); Switch refuses on `missing` (`serve/admin.py:276-278`); `ModelHostEngine` (`serve/model_host.py:258-695`) has no `set_context`, so `admin._restart_with` takes the in-memory-only mock branch (`serve/admin.py:55-62`), then `_save_context` writes `args` (`serve/admin.py:93-114`).
- F4/F5 traced: `--gpu` override replaces `cfg["gpu"]` (`serve/server.py:13273-13274`) which breaks the `devs == gpu` remap condition (`serve/model_host.py:51`); `copy_configs` validates against raw `cfg.get("devices")` (`serve/host_copies.py:89-96`).
- CUDA/HIP: not run, correctly — the reviewed diff touches no CUDA/HIP/C++ code (report only), so there is no changed target or file to build/check. No GPU, engine, or `nvidia-smi` was used.

## Findings (nits only)

1. **Nit — F1's engine half is inferred, not executed.** The report presents the unattended `update_blocked` outcome as observed fact (REPORT line 29-35), but the `--plan` verdict on a `"gpu": [1], "devices": [1]` config was never run (the plan forbids the engine). The code chain above supports it, and the report does list the real `--plan`/`--update` runs as GPU tests for the manager, but the finding would be cleaner labelled as traced/inferred rather than observed.
2. **Nit — `/models/load` not named explicitly.** Plan item 1 lists it; the report covers it only via the Models page. Verified it goes through the same path: `serve/server.py:10050` -> `svc.switch_model` (`serve/server.py:5777-5778`) -> `admin.switch_model` -> `models.missing`, so F2 applies. No gap in substance.
3. **Nit — trailing whitespace** at REPORT line 66 (`git diff --check`).

No correctness bugs, weakened tests, secrets, out-of-repo paths, lock/threading, or feature-OFF behaviour issues in the diff itself: it is a report, and its F1-F6 claims were reproduced or traced above. F1-F6 are findings about 1.4.2's code for follow-up fixes, not defects in this review-only branch.
