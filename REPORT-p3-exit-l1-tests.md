# REPORT-p3-exit-l1-tests - 1.4.0's P3 exit: the L1 tests (gpu::fake / CPU only)

Base: int-14j (saguaro/q1-int-14j = v1.4.0-beta.10, commit 28355857e). Plan: PLAN-p3-exit-l1-tests.md.
Rules read from ref/PLAN-migration.md's P3 "Exit", ref/SPEC-saguaro.md (CTX/MEM/LIFE/SCHED/VER), and
ref/DESIGN-metal-unify.md section 4 (the Mac's L1 cases). No GPU was used: every test here is CPU-only
on gpu::fake (and the fake unified device for the Mac cases). No card time spent, no engine run.

## What changed

The P3 exit names twelve L1 scenarios plus DESIGN-metal-unify 4's four Mac cases. An inventory (below)
found every one of the twelve already pinned, and two of the four Mac cases already pinned; two of the
four were MISSING. This change writes those two, in the suite the existing Mac/unified cases live in.

Two new L1 cases, both on gpu::fake's unified pool ("as a Mac", MU-4) in
runtime/mem/tests/unified_drain_test.cpp (MU-2's CPU test - the suite the other Mac/unified arena cases
live in):

1. **DESIGN-metal-unify 4 case 1** - two conversations; one grows to its end (the case's 100K tokens,
   at the test's scale the pool bytes they hold) and ends: the arena is back at its target after ONE
   regrow, with the bytes checked in the fake Ledger. The real Ledger (the mem:: backend,
   runtime/mem/src/backend_cuda.cpp, compiled against the fake's compat shim - gpu_fake_unified_test's
   seat) is where the conversations' K/V is charged (Owner::kv, tagged with the conversation, MEM-6)
   and checked; the arena is the table's rank-7 Evictable (UnifiedArenaEvictable) over the same one
   pool. Pins MEM-14 (the arena gives way to K/V and regrows when the bytes return), MEM-6 (K/V charged
   once, to the conversation), MEM-7 (7) (the give is logged with the arena's rank), and the P3 exit's
   "regrow, which fixes the live bug" (DESIGN 4: a claim released / bytes returned runs regrow).

2. **DESIGN-metal-unify 4 case 2** - an idle conversation's 262K K/V parks BEFORE the arena gives. A
   rank-3 Evictable (the idle conversation's K/V, MEM-7 (3)) whose release() IS the park to disk (D-045:
   on one pool "move to RAM" frees nothing, so the parts are freed from the one pool; the save-if-not-
   clean half is LIFE-11's, park_policy_test's) stands beside the rank-7 arena; a foreign ask runs
   through Broker::external_pressure and the order is pinned: the idle conversation parks first, the
   arena gives only what the park left wanting, the give log carries the rank-3 line before the
   rank-7 line, and the whole ask is answered (never refused, MEM-9). Both ranks are READ from the
   compiled give-way table (D-002: never retyped). Pins MEM-7's unified wording (D-045).

Files:

- runtime/mem/tests/unified_drain_test.cpp - the two new case blocks, plus the helpers they need
  (table_rank(): the compiled table's rank of a step id; a shared give-order log; IdleConvEvictable:
  the idle conversation's K/V as the rank-3 holder whose release() parks). @rule tags added at the top
  (MEM-7, MEM-9, MEM-14). 30 new checks (the file went 63 -> 93).
- CMakeLists.txt - the unified_drain_test target now also compiles runtime/mem/src/backend_cuda.cpp
  (the Ledger's backend over the fake's compat shim, exactly as gpu_fake_unified_test already does), so
  the real Ledger runs over the fake's one pool in this test. No other target touched.
- spec.lock - one line: `MEM-14: runtime/mem/tests/unified_drain_test.cpp`. MEM-14 (the Metal expert
  arena, D-046) was a DECIDED rule with no spec.lock line - a pre-existing spec.trace gap (it failed
  `tools/spec/trace.py --check` before this change). The new test pins it, so the line records that.

Committed as d3acc52fa (the three files above).

## Inventory: the P3 exit's L1 items

Status: **covered** = an existing test already pins it; **added** = this change writes it. The
"cannot-be-L1" note, where an item's hardware-performance half is card work, points to the L3-owed
section below - every named L1 item has an L1 pin (that is why it is on ARCH 15's L1 list); what a fake
cannot show (real tok/s, real Metal wiring, a real game or vision tower) is the card gate's job.

| # | Exit item | Rule(s) | Status | Where (file: test) |
|---|-----------|---------|--------|--------------------|
| 1 | Paul 164K (restored, then a second admitted beside it; answered) | CTX-1, MEM-6 | covered | runtime/tests/p3_scenarios_test.cpp: scenario_paul_164k |
| 2 | two conversations growing to exhaustion (a wait, never a refusal; the only end is max_context) | MEM-5, MEM-6, MEM-7, CTX-2 | covered | runtime/tests/p3_scenarios_test.cpp: scenario_two_growing_to_exhaustion |
| 3 | the equal-rank break, forced and unforced | SCHED-9a, D-030 | covered | runtime/tests/p3_scenarios_test.cpp: scenario_equal_rank_break; runtime/sched/tests/displace_test.cpp; engines/qfn/tests/core/pause_path_test.cpp |
| 4 | parked resume with no duplicate token | LIFE-8, LIFE-9, DET-4 | covered | runtime/tests/p3_scenarios_test.cpp: scenario_paused_resume_no_duplicate_token; engines/qfn/tests/core/pause_path_test.cpp |
| 5 | no refusal path (the outcome sets pinned at compile time) | CTX-1, MEM-5 | covered | runtime/tests/p3_scenarios_test.cpp: scenario_no_refusal_outcome; serve/test_delete_qe_refusals.py; serve/test_batch_admit_fallback.py |
| 6 | impossible config rejected (numbers + a suggestion; over-allocation warns, never refuses) | CTX-3, PLAT-5, D-041 | covered | runtime/tests/p3_scenarios_test.cpp: scenario_impossible_config; tests/mem_planner_test.cpp; engines/qfn/src/core/load_plan_test.cpp; tools/test_setup_plan.py |
| 7 | dedicated pin failure (continues shared, loudly) | MEM-11, D-041 | covered | runtime/tests/p3_scenarios_test.cpp: scenario_dedicated_pin_failure; engines/qfn/src/core/memory_modes_test.cpp; runtime/platform/tests/lock_test.cpp (the real VmLck/VmPin check) |
| 8 | forced continues shared | CTX-7, D-041 | covered | runtime/tests/p3_scenarios_test.cpp: scenario_forced_continues_shared; tests/mem_planner_test.cpp; engines/qfn/src/core/memory_modes_test.cpp |
| 9 | game pressure with continuous heartbeats (a fake foreign process; the reason; regrow K/V-first) | MEM-9, SCHED-11, D-038, D-008 | covered | runtime/tests/p3_scenarios_test.cpp: scenario_game_pressure_heartbeats; serve/test_p3_scenarios.py (the reason-string tie); serve/test_line_pause.py: test_the_reason_reaches_the_heartbeat |
| 10 | unloaded-model wait (waits with the reason; the load starts when memory frees) | MEM-9, SCHED-11, ERR-8, D-038 | covered | serve/test_unloaded_wait.py: UnloadedWait.test_a_request_waits_with_the_reason_and_the_load_starts_when_the_memory_frees |
| 11 | vision wait + overrun + >2x | MEM-5, MEM-12, MEM-13, D-026, D-031 | covered | engine half: runtime/tests/p3_scenarios_test.cpp: scenario_vision_wait_and_overrun; server half (>2x flag): serve/test_vision_scale_server.py: OverrunLogic.test_more_than_double_is_flagged_without_raising / test_exactly_double_is_not_flagged. (A real vision encode is the vision suite / card - cannot-be-L1.) |
| 12 | CTX-8's three branches (valid / invalid+terminal / invalid+unattended) | CTX-8, D-033 | covered | tools/test_update_check.py: UpdatePlanCheck.test_a_valid_config_updates_as_before / test_an_invalid_config_at_a_terminal_offers_the_three_choices_and_cancel_restores / test_an_invalid_config_unattended_stops_without_asking (referenced by serve/test_p3_scenarios.py) |
| M1 | DESIGN-metal-unify 4 case 1: two conversations, one grows to 100K and ends, arena back at target after one regrow, bytes in the fake Ledger | MEM-14, MEM-6, MEM-7 | **added** | runtime/mem/tests/unified_drain_test.cpp: case 1 (this change) |
| M2 | DESIGN-metal-unify 4 case 2: an idle conversation's 262K K/V parks before the arena gives | MEM-7 (unified, D-045) | **added** | runtime/mem/tests/unified_drain_test.cpp: case 2 (this change) |
| M3 | DESIGN-metal-unify 4 case 3: warn, then critical, then 10 s normal - give 1.5 GB, give half, regrow only above the floor | MEM-9, MEM-14, D-046 | covered | runtime/mem/tests/mac_pressure_test.cpp (the pressure_step table: warn 1.5 GB, critical half, the 10 s hold, the hysteresis regrow room); runtime/mem/tests/unified_drain_test.cpp (warn -> give, clear -> regrow on the fake) |
| M4 | DESIGN-metal-unify 4 case 4: a forced over-allocated config on a 32 GB fake Mac - grows past the cap and logs, no refusal | MEM-14, D-041 | covered | runtime/mem/tests/mac_facts_test.cpp (SAGUARO_METAL_ARENA_GB kept + footprint_plan().over() flagged); tests/gpu_fake_unified_test.cpp (the planner reports kOverAllocated - reported, never refused) |

Notes on the inventory:

- Items 1-11 are pinned by runtime/tests/p3_scenarios_test.cpp (the P3 L1 scenario suite, Q9's answer:
  the libraries on gpu::fake, since generate.cpp's main() runs on the fakes only after P4 splits it)
  and the serve-side suites; item 12 by tools/test_update_check.py. All were already in place at the
  base; this change adds nothing to them.
- Of DESIGN-metal-unify 4's four cases, M3 and M4 were already pinned (mac_pressure_test + the drain's
  warn/clear blocks; mac_facts_test + gpu_fake_unified_test). M1 and M2 were MISSING and are the two
  this change writes. (The drain's existing "K/V growth beside the arena" block is close to M1 - it
  regrows the arena after K/V bytes return - but it is triggered by a pressure CLEAR, has no second
  conversation, and checks the fake pool rather than the Ledger; M1 pins the case's actual shape.)
- The give-way order itself (MEM-7's nine steps) is pinned separately by
  runtime/mem/tests/giveway_order_test.cpp against the SPEC; M2 pins the unified ordering consequence
  (the idle conversation's rank 3 before the arena's rank 7) on the fake unified pool.

## Tests run and their results

All CPU-only; no GPU, no card time. Build: cmake -DMAYA_BUILD_TESTS=ON -DMAYA_ENABLE_CUDA=OFF
-DMAYA_ENABLE_HIP=OFF -DMAYA_ENABLE_METAL=OFF (scratch/build, Ninja, g++ 14.2).

C++ (ctest), the new tests and the suite they live in (runtime/mem + the fakes):

- unified_drain_test - 93 checks OK (63 before this change; the 30 new are the two Mac cases). Passed.
- The 18-test runtime/mem + fake suite, all Passed: unified_drain_test, broker_test, giveway_order_test,
  mem_ledger_test, pressure_test, host_arena_test, mem_worker_test, mac_pressure_test, mac_facts_test,
  gpu_fake_test, gpu_fake_unified_test, p3_scenarios_test, claims_test, displace_test, mem_overheads_test,
  mem_reconcile_test, host_signals_test, mem_binding_test. (100% passed, 0 failed.)

Python (serve / tools), the modules backing the inventory's "covered" claims for the exit items - run
with the permitted venv interpreter (/opt/llm/saguaro/.venv/bin/python; the system python3 lacks jinja2,
which serve.server imports):

- serve.test_p3_scenarios - 5 tests OK: the reason-string tie (exit item 9), the unloaded-model wait
  (item 10), and CTX-8's three branches (item 12, pulled in through load_tests).
- serve.test_vision_scale_server.OverrunLogic - 6 tests OK, including the two >2x flags
  (test_more_than_double_is_flagged_without_raising, test_exactly_double_is_not_flagged) - exit item 11's
  server half.

Spec trace:

- tools/spec/trace.py --check - MEM-14 is now covered (runtime/mem/tests/unified_drain_test.cpp carries
  the @rule MEM-14 tag and the spec.lock line). One failure remains, pre-existing and unrelated to this
  plan: PERF-7a (D-049, Metal K/V growth by copy + pre-grow) has no spec.lock line - see Open questions.

Not run, per the plan ("Do NOT run the full serve/tools suites (slow on this host)") and the no-GPU
rule: the full serve/tools suites; any GPU/HIP test binary; the engine. The serve modules above are the
specific ones the inventory names for the exit items, run one at a time.

HIP syntax check: not triggered. tools/hip_syntax_check.py scans the `*.cu` sources under src/ and
models/; this change touches no `.cu`/`.cuh` file (the new test is CPU-only C++ on gpu::fake, and the
`*.cpp` backend_cuda.cpp it now compiles is unmodified and already HIP-checked in the main build). The
CUDA configure note (-DCMAKE_CUDA_COMPILER=.../nvcc) does not apply either: the build is CUDA/HIP-off.

## L3 (card) items the exit still owes, per host

The L1 work above is the CPU-only half of the P3 exit. The exit also owes the card gates (ref/
PLAN-migration.md's P3 exit; ref/ARCH-saguaro.md 15.1). These need the cards and are left to the
manager. Hosts: mangonel (4xT4, sm_75, CUDA 13.x), mortar (9070 XT, HIP), paulish (P40, sm_61, CUDA
12.x, idle only), the Mac (QFN Metal). Each card gate first passes GS (stamp).

Every host (mangonel, mortar, paulish, the Mac):

- GM (VER-4 memory step, per production engine on that host's config): one conversation to 200K and one
  to the configured max_context, a restore of each from disk, two long at once, plus an impossible
  config rejected at load; the 1M conversation restored from the per-release saved file; reconcile
  within D-007 bounds at load / after 1M / after give-way / after drop.
- G1 (greedy-identical): the fixed prompt set (short, 32K, 120K, picture), tokens identical; from P2 on
  the ledger's per-card table equal.
- G3 (speed): the host + model's PERF-3 row - 1/2/4 conversations, 8K/32K reads, TTFT under load,
  **decode during a 65K read**, lone chat after a neighbour (and a lone chat at solo speed from every
  origin, per the exit), resume, edits; nothing slower beyond same-build noise (~3-5%).
- G4 (feature): save -> restart -> restore, exit within budget, 1M smoke, pictures, drafting, give-way
  to apps, ranks, Turbo per chat.
- step_overhead within budget (the CI micro, tests/perf/step_overhead, against the budget) and
  saguaro_grow_stall_total == 0 in G3.

The Mac, additionally:

- GM including MU-1's reconcile: the Ledger vs phys_footprint within 256 MiB at load, after a 100K
  conversation, after a give-way, after a drop.
- The arena-regrow scenario passes (MU-2's card acceptance): two conversations, one to 100K then
  idle/parked; the arena GB timeline back to target; a lone chat >= 38 tok/s (today 10-15); the
  park/restore seconds (DESIGN-metal-unify 8.10: a 262K park over ~10 s on the SSD goes to Ken, rank 6).
- MU-3's pressure card test: `memory_pressure -S -l warn` and `-l critical` during a 2-chat decode -
  the give amounts, the heartbeats continue, regrow after 10 s normal, no warn storm over 10 min.
- DESIGN-metal-unify 4's L1 cases green on **macOS CI**: the Linux half is now green (this change's
  tests run on Linux CI); the same L1 cases must run green on the macOS CI (the CI line builds Metal +
  runs the CPU suites incl. L1 on a unified gpu::fake, ref/PLAN-migration.md's CI row). This is a CI
  run, not card time, but it is the Mac exit's remaining L1 confirmation.

mortar (HIP) note: the exit's G1 is scoped to E0 (QFN/Qwen4 on CUDA); mortar is HIP. Whether mortar
also owes G2 (KL) for the P3 memory change - G2's scope is "E1 engines, HIP QFN, any math change" - is
a manager call; the exit list (GM, G1, G3, G4) does not name G2, so it is not listed as owed here.

## Open questions

1. **PERF-7a has no spec.lock line (pre-existing).** `tools/spec/trace.py --check` fails on PERF-7a
   (D-049, Ken 12-18: Metal K/V growth by copy + the `mem`-thread pre-grow) because the rule is DECIDED
   but spec.lock carries neither a pin nor a `pending:` line. This failed before this change and is not
   one of the plan's L1 exit items, so it was left alone rather than fixed with a speculative line. The
   mechanism's prescribed state would be `PERF-7a: pending: P3` (its implementing phase is P3's MU-2/MU-7a
   copy-binding work, and its parent PERF-7 is already `pending: P3`); mem_worker_test / host_arena_test
   pin the pre-grow watermark for PERF-9 but no test carries a PERF-7a tag. The manager should decide:
   pin it to a test, or add the pending line. (This change fixed the sibling gap, MEM-14, because the new
   test pins that rule directly.)
2. **Suite placement of the two new cases.** M1 and M2 were written into runtime/mem/tests/unified_drain_test.cpp
   (MU-2's CPU test), on the reasoning that DESIGN-metal-unify 4's cases are MU-2's acceptance L1 cases
   and that file already carries the other Mac/unified arena cases (warn -> give, clear -> regrow, the
   gates, K/V-beside). If the manager would rather they lived in their own target (e.g. a
   unified_arena_l1_test) or in tests/gpu_fake_unified_test.cpp (which already has the Ledger seat), that
   is a move-only change; the cases themselves are self-contained blocks.
3. **The macOS CI run of DESIGN-metal-unify 4's cases** is the Mac exit's remaining L1 confirmation
   (above). The tests exist and are green on Linux; they need to run green on macOS CI.

No BLOCKED items: every step of the plan was carried out here. Nothing was pushed.