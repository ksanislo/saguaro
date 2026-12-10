# REVIEW-RESULT - qfn-ram-tier-overcommit

**Verdict: MERGE-WITH-NITS**

The brief's range `015264ca..HEAD` carries 728 commits, but the task's work is `0f8aac4cf1..HEAD` (the v1.3.6-rc1
base `0f8aac4cf1`) - five commits, nine files: the three plan parts, the CHANGELOG, and the report. All three plan
parts are present and correct; the CPU tests the plan names pass; no blocking bug found. Two low-severity notes and
the report's own open questions are below.

## Scope

- Part 1 (engine, `0c3e45edb5`): `tier_room` + the K/V-aware `clamp_resident_budget` / `expert_tier_want` /
  `pin_cache_complement` (engines/qfn/include/strata/core/expert_source.hpp:111/126/151,
  engines/qfn/src/core/expert_source.cpp:4078/4177) and the stock-shape fallback
  (engines/qfn/src/program/generate.cpp:7361-7406).
- Part 2 (setup RAM, `2090497ab4`): `qwen4_expert_gib` (saguaro.py:1338) and `set_up_qwen4` asking with the expert
  set (saguaro.py:12008/12014).
- Part 3 (setup GPU, `b8d28458f5`): `keep_config_gpus` (saguaro.py:2270) shared by `set_up_qfn` (saguaro.py:11298)
  and `set_up_qwen4` (saguaro.py:11968).

## Checks run (CPU only, one at a time)

- `ple_auto_test` rebuilt (`g++ -std=c++20 -Wall -Wextra -Werror -O2`, rc 0, no warnings) and run
  `CUDA_VISIBLE_DEVICES= nice -n 19`: 61 checks, rc 0. The Paul-box line reads "14.75 GiB expert tier, 1.00 GiB of
  committed K/V ... 0.25 GiB of room ... direct", matching the report.
- `tools.test_setup_qwen4`: 110 tests OK.
- `tools.test_setup_qfn`: 219 tests OK, 1 skipped (pre-existing, `ref/` not in the checkout).
- The committed `file_expert_source_test.cpp` `test_resident_memory_budget` pins re-run verbatim through the coder's
  scratch TU (`scratch/ram-tier/clamp_pins.cpp`, rebuilt here): OK. The full `file_expert_source_test` needs the CUDA
  toolkit, so it stays on the manager's list.
- Signature-change sweep: every caller of `clamp_resident_budget` / `expert_tier_want` / `pin_cache_complement` /
  `tier_room` in the tree passes the new `kv` argument. The maya engine's `include/maya/core/expert_source.hpp:336` /
  `src/core/expert_source.cpp:560` `pin_cache_complement` is a separate, unchanged 4-arg function - out of scope (the
  plan is engines/qfn only).
- `serve/qfn_engine.py` untouched by the range; in this tree it self-identifies as the source ("This file is the
  source: edit it directly") and the `extract_qfn_engine.py` / `engines/qfn/serve/server.py` generator pair does not
  exist, so the generated-file rule is moot (as in the prior reviews).
- No added line carries an outside path or a secret (grep over the diff).
- Feature-OFF: the fallback is gated on `!mmap_experts && !resident_cpu_experts && resident_budget == 0 &&
  shared_expert_arena.empty()` AND `want > room` (generate.cpp:7361/7374), so a box whose arena fits, or any named
  flag, keeps the old shape; the stock arm of `expert_tier_want` ignores `kv`, so the stock shape's `pf.tier` is
  unchanged; the `kv = 0` paths are byte-identical to the old headroom-only room. No locks/threads added; the one new
  log line goes to stderr, once, at start.

## Findings

LOW-1 - the `pin_cache_complement` / generate.cpp fallback changes have no CPU test runnable in this worktree. The
sizing rule (`tier_room` / `clamp_resident_budget` / `expert_tier_want`) is covered by `ple_auto_test` (61 checks) and
the committed clamp/tier_room pins pass through the coder's scratch TU, but `pin_cache_complement`'s new `kv_bytes`
path (expert_source.cpp:4078, 4177) and the generate.cpp stock-shape fallback (generate.cpp:7361-7406) are only
exercised by the CUDA-toolkit `file_expert_source_test` and the engine build, both on the manager's list. Disclosed in
the report; not a defect, a coverage note.

LOW-2 - the fallback's budget is not subject to the P124x cap. generate.cpp:7380 assigns `o.resident_budget = room`
after the P124x budget cap (generate.cpp:7307-7345) has already run, so the fallback's budget bypasses that cap. This
matches the plan's rule ("the RAM tier must fit available - K/V - the 4 GiB headroom"), and on a box where the
fallback fires the budget sits below the cap anyway (Paul's box: room 15.97 GiB < cap 21.52 GiB), but on a host with
most RAM free the fallback budget could exceed the cap's margin. Not a blocking bug; the plan specifies the rule the
fallback follows. Worth a manager's nod.

INFO-1 - the report's three open questions (empty-rank fallback on profile-less configs, the QFN path also fixed in
part 3, the named-budget clamp unchanged) are design points for the manager, not defects. The QFN path sharing
`keep_config_gpus` is correct (the identical `len(prev["gpu"]) > 1` condition was in both).

## GPU tests left to the manager

1. Engine build - `generate.cpp` and `expert_source.cpp` full syntax-check / build (the CPU-only `ple_auto_test` and
   the scratch-TU pins cover the sizing rule).
2. `file_expert_source_test` ctest - the full test needs the CUDA toolkit; its clamp/tier_room pins were verified
   verbatim through a scratch TU here.
3. Gate re-run on a Paul-like box - the end-to-end proof: `./saguaro.sh --setup --yes --no-start --ram-budget-gib 12`
   on a 31 GB RAM + P40 box with Qwen4-35B-A3B UD-Q4_K_XL, then start and confirm the engine loads the shrunk tier
   (not 19.92), keeps `"gpu": [1]`, and does not OOM.