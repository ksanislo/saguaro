VERDICT: MERGE-WITH-NITS
Rules checked: VER-6 (plan conformance + rules-checked line); no SPEC-saguaro code rules touched - the diff `f396d4532c2611f0bb9b10e2fb04e86094830ccb..HEAD` is docs-only.

## Findings

High - none in this diff. The coder's review correctly gives the underlying `saguaro/q1-nc-split` commit `673cfdd619` a fix-first verdict, and I re-verified its two faults against the branch:
- F16 crash confirmed: `models/nemochonk/model/nc_place.hpp:76-78` allows F16, `models/nemochonk/model/nc_model.cpp:966-980` cuts it, `models/nemochonk/model/nc_split.hpp:161-166` runs it via `ops::matmul`, and `models/nemochonk/model/nc_ops_gpu.cu:129,368,396-398` has no F16 route (F16 is not in the MMVQ accepted set either). `shared_half` at `nc_model.cpp:585` does no `mat_supported` check, so bind succeeds and the first `moe_finish` throws. CPU `matmul` (`nc_ops_cpu.cpp:58-67`) falls back to `moe::dense_mm`, which is why the fake test passes.
- Residency-off booking confirmed: `nc_place.hpp:329-346` books `split_far` on the switch alone, `nc_model.cpp:964-967` splits only when `res && !b.mtp && shared_split_on()`, and `nc_place.hpp:1023-1029` (`stage_need`) applies `split_far` when a pair partner exists. Matches the disclosed known limit at `ref/SHARED-SPLIT.md:23-24`.

Medium - none.

Low / nits (precision only; the fix-first verdict for `q1-nc-split` stands):
- `docs/research/NC-SPLIT-REVIEW-142.md:31` says `stage_need` applies `split_far` "whenever `c.pair_split`" - it also requires `pair_partner(p, s) >= 0` (`nc_place.hpp:1023-1025`).
- `docs/research/NC-SPLIT-REVIEW-142.md:45-47` states the test-would-fail case conditionally (price kept, bind removed). As written the new test also fails via `CHECK(bytes[0][0] > bytes[1][0], "halves moved")` at `models/nemochonk/tests/model_place_fake_test.cpp:664` if the whole change is reverted.
- `docs/research/NC-SPLIT-REVIEW-142.md:3-5` excludes the other four commits in the merge-base range. Disclosed, and they are the `q1-nc-speed2` base, already reviewed (`d1fd475680`); no action needed here.

## Checked and clean

- Switch off: `nc_place.hpp:329` skips the booking loop, `nc_model.cpp:966` leaves `fsh = -1`, `moe_make` gets `shared_on_card=true` (`nc_model.cpp:968`), and `moe_back` / `moe_read_finish` take the `nullptr` paths. Only the `SHARED_SPLIT` log line changes (`nc_model.cpp:727-728`).
- Other card classes / D-069: no decision is made by product name in the split code; `pair_split_on()` gates on `dev::on_device()` (`nc_model.cpp:2332-2335`), so single P40 and Metal never split. No HIP-specific code was added.
- Memory / recorded steps: `NcShared::init` pool sizes (`nc_split.hpp:132-135`) match `sp_in` / `sp_far_rows` / `sp_own_rows` (`nc_place.hpp:341-343`); pools are grow-only (`nc_split.hpp:96-104`); every `moe_finish` exit calls `finish()` once (`nc_model.cpp:2059,2080` and `back()` at `2083-2098`); `can_capture()` still returns `false` (`nc_model.cpp:2587-2603`).
- Locks / threads / stdout: no new lock, thread, or stdout line in the split commit; the only new log output is the existing speed-paths line. `serve/qfn_engine.py` is untouched by both diffs.
- Secrets / outside paths: none in `git diff f396d4532c2611f0bb9b10e2fb04e86094830ccb..HEAD`.
- New test: `models/nemochonk/tests/model_place_fake_test.cpp:614-668` is BF16-only (author note `ref/SHARED-SPLIT.md:29`), pins greedy argmax only (`greedy_same`, `model_place_fake_test.cpp:210-222`), and never checks `stage_split_pool_bytes` against `NcShared::init` - the coder's F3 is accurate.

## Builds and tests

No CUDA build and no HIP syntax check: the diff under review changes only `docs/research/NC-SPLIT-REVIEW-142.md` and `REPORT-nc-split-review-142.md`, and the plan is reading-only (no build, no card run). No `compile_commands.json` exists in the worktree. GPU tests left to the manager, as listed in `REPORT-nc-split-review-142.md:8`: `speed_ab --step-out/--step-in` off/on/on/off on 2xT4 and 4xT4 (KL, 1- and 3-row ms, read), plus any HIP-pair run if ever claimed. Do not default the switch on until F1/F2 are fixed and the Q8_0 + pool-bytes + KL tests exist.

## Plan conformance

| # | Plan item | Status |
|---|---|---|
| 1 | Read the diff `merge-base saguaro/q1-nc-split saguaro/q1-int-141k..saguaro/q1-nc-split` as a new reviewer | done (commit `86dfed9363`) |
| 2 | Every fault with file:line and a concrete failure case; check switch-off, other card classes (sm_61, HIP, Metal), memory freed/lent during a recorded step, and whether each test would fail without the change | done (commit `86dfed9363`) |
| 3 | Say what remains before the switch can be on by default | done (commit `86dfed9363`) |
| 4 | Write `docs/research/NC-SPLIT-REVIEW-142.md`, at most 100 lines, verdict first, faults next | done (commit `86dfed9363`, 93 lines) |
| 5 | Then `REPORT-nc-split-review-142.md`, 10 lines | done (commit `17ce699af6`, 10 lines) |
