# REVIEW-RESULT - hang-2111-stall-followups (re-review after the coder's fixes)

VERDICT: MERGE-WITH-NITS

This re-review follows the commits that answered the prior review (d5f8c2340, FIX-FIRST). The prior
fix-first ground is resolved: the diff's new engine read getenv("SAGUARO_KV_HOST_PIN_STEP_MIB")
(engines/qfn/src/core/layer.cpp's host_pin_step_pages) is now reflected in the generated table
serve/env_switches.py - 1682ced80 regenerates it via tools/gen_env_switch_table.py, and at HEAD
`gen_env_switch_table.py --check` is rc 0 and serve/test_legacy_env_warn.py is 13/13 (both re-run
here). The prior review's nits are resolved too: N1 (the pieces-mode bounded trim is implemented
inline in qsa_host_trim rather than via kv_host_bounded_trim_pages) is now documented in code
(0f2b1ebc3) and the equivalence argument holds; N2 (host_give_wait.hpp's header pointed at the absent
REPORT-hang-2111-stall-followups) is fixed (f640fc67e) and the new BLOCKED.md pointer is accurate -
BLOCKED.md item 3 does name the cross-slot re-pin the comment describes; N3 (two files without a
trailing newline) is fixed (089da8891). Steps 1-2 implement the plan as written; every plan-named
check re-runs green first-hand at HEAD; the plan's own MANAGER NOTE 12-20 rules step 3 out of this
batch. No correctness bug, no test changed answered->refused, no weakened assertion, no
coder-deferred required item. The notes below are minor / informational / for the manager.

## Findings by severity

No FIX-FIRST ground. No proven correctness bug.

F2 (carried from the prior review; for the manager's card check - not coder-fixable here, not a
proven code bug): the bounded-step contract. qsa_host_grow can now return true with the host copy
covering fewer cells than asked (the prefix target is capped; the pieces ask is capped), and
qsa_host_trim gives back at most one step per call; the give-back paths (eidle_tick, ram_reclaim) trim
once per pass with no completion loop in the diff. The remainder rides the scheduler's later refits -
the read's per-chunk fit, the slot fit's coverage check, the per-step slot_fit - or later trim passes,
and host writes past backed are suppressed with a latched ring event. This is the plan's own design
("the scheduler interleaves them (no new thread)", PLAN:8-9) and the plan defers card time (PLAN:12).
The card check must cover: (a) a large re-pin under decode at the default 256 MiB step (watchdog
silent, answers keep streaming); (b) give-back completion + host-RAM accounting under the bounded
trim, in both elastic modes; (c) the SAGUARO_KV_HOST_PIN_STEP_MIB=0 control reproducing the pre-fix
one-long-call path.

N-obs (minor / informational - no code change required before merge):
- host_pin_step_pages reads SAGUARO_KV_HOST_PIN_STEP_MIB with atoll, so a non-numeric value reads as
  0 = unbounded and silently disables the bounded step on a typo. House atoll posture (the prior
  review noted it as such); noted only.
- The task names the coder's report ./REPORT-hang-2111-stall-followups.md; no such file is in the
  tree. The coder's report substance is in the committed BLOCKED.md (ffe3295e9), which summarises
  steps 1-2 and the step-3 block; this review proceeded against the plan + code + BLOCKED.md.
- The pieces-mode bounded trim re-implements the tested helper inline; 0f2b1ebc3 documents why the
  inline form is equivalent (host_pieces' step-up rounding absorbs the whole-unit difference), so the
  unpin target lands where kv_host_bounded_trim_pages's answer lands. Documented; not an open nit.

## Checks re-run first-hand at HEAD (all green)

- HIP syntax check as the task names it (--arch gfx1201 -j 16, with the named --rocm/--ggml
  toolchains): src/ 101 of 101, engines/qfn 82 of 82 (183 total) HIP compiles clean for gfx1201, rc 0.
- CUDA build: scratch/build-t4 (CMAKE_CUDA_ARCHITECTURES=75, nvcc 13.1 per the plan), saguaro-qfn
  target - layer.cpp and generate.cpp (which includes the N2/N3-touched host_give_wait.hpp) recompiled
  at HEAD, saguaro-qfn linked, and a confirming re-run reports "ninja: no work to do" (rc 0). These
  are compilations - no GPU was used (the cards serve other work). The plan names "Build sm_75 + HIP
  syntax check"; these are those two.
- ctest host_give_wait_test + kv_host_growth_test: rebuilt at HEAD, passed (run one at a time; both
  are CPU-only header tests).
- tools.test_hang_2111_give_wait 5/5 OK; tools.test_hang_2111_bounded_steps 9/9 OK (one module at a
  time, against the current source).
- serve/env_switches.py: gen_env_switch_table.py --check rc 0; serve/test_legacy_env_warn 13/13 (the
  prior F1's contract).
- Pick equivalence (step 1): host_give_pick reproduces the old idle_vram_pick(cc, keep, -1,
  AdmitGive::Never) minus the queued exclusion - same skip set, same coldest-first strict-< order,
  same keep exclusion (prior review verified; re-confirmed against generate.cpp's ram_reclaim +
  host_give_wait.hpp).
- Feature-OFF byte-identity (step 2): SAGUARO_KV_HOST_PIN_STEP_MIB=0 makes the bounded helpers return
  the pre-fix answers verbatim (kv_host_growth.hpp), pinned by the byte-for-byte checks.
- No new locks/threads/nested acquires; the new stderr lines are single complete lines; the eidle
  re-check cannot spam (a queued slot never re-enters due).
- serve/qfn_engine.py untouched; no test changed answered->refused, no assertion weakened (the test
  diff only adds); no out-of-repo path or secret in any code hunk; commits named-path, plain messages,
  no attribution trailers; branch local-only (push is the manager's job per the 12-20 brief).
- NOT run (per the no-GPU rule, left to the manager): any CUDA/HIP test binaries, the engine,
  nvidia-smi. The GPU card checks are listed below.

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | give-way picks another victim or waits while a host-room request is queued (own commit + test) | done - 86ed17e28; host_give_wait_test (ctest) + tools/test_hang_2111_give_wait.py green at HEAD |
| 2 | pin/release in bounded steps (e.g. 256 MiB), scheduler interleaves, no new thread (own commit + test) | done - 8985501f2; kv_host_growth_test (ctest) + tools/test_hang_2111_bounded_steps.py green at HEAD |
| 3 | re-use pinned host pages across conversations (free list) | ruled out of this batch by the plan's OWN MANAGER NOTE 12-20 (a manager decision recorded in the plan itself); goes to a follow-up; BLOCKED.md committed (ffe3295e9) with the arena-invariant / adopt-shape / cross-slot / trim-contradiction reasons |
| 4 | build sm_75 + HIP syntax check | done - re-run first-hand at HEAD (CUDA build rc 0, confirming re-run "no work to do"; HIP 183/183 gfx1201 rc 0) |
| 5 | CPU tests with gpu::fake; no card time (short card check next batch) | done for the plan-named CPU tests (all green at HEAD); the card checks are the manager's per the plan - listed below |
| 6 | named paths, plain messages, no attribution lines | done - the commits verified (no trailers) |
| 7 | push | the manager's job (REVIEW-BRIEF 12-20): the local branch carries the commits |
| 8 | repo generated-file consistency (house rule: generated tables change only via their generator) | met - 1682ced80 regenerates serve/env_switches.py via tools/gen_env_switch_table.py; --check rc 0 and serve/test_legacy_env_warn 13/13 at HEAD |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent - no plans/ directory; the diff is
engine give-way / host K/V code. The rules the diff itself cites were verified directly: D-002's
coldest-first order preserved by host_give_pick, the host reserve / give-way machinery untouched,
write-before-drop (LIFE-11) untouched, the gate/epoch mechanism untouched, no card time honoured,
named-path plain commits. The prior review's generated-table consistency ground (F1) is now met.)

## GPU / card work owed to the manager (next batch's short card check, per the plan)

- elastic host K/V grow/trim under load in BOTH modes (SAGUARO_KV_HOST_ELASTIC: prefix and pieces).
- bounded-step behaviour, SAGUARO_KV_HOST_PIN_STEP_MIB default 256 vs 0, covering F2's (a)-(c): the
  large re-pin interleaving with decode, give-back completion + host-RAM accounting under the bounded
  trim, and the =0 control.
- the step-3 follow-up per BLOCKED.md (an epoch/refcount design for safe page re-hand-out, OR a ruling
  that a per-conversation free list may keep a bounded registered window, OR card time to validate a
  bounded per-pool free list against the expert tier's RAM give-back).

## Process

REVIEW-RESULT.md is this review's deliverable, committed by named path (git add -f past the shared
exclude, the house pattern); the verification ran against the committed tree. Compliance: relative
paths only; no cd ..; no git stash; no pkill -f / pgrep -f; no sub-agents; no questions asked; no
Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A; no GPU/engine/nvidia-smi (the
CUDA build + HIP check are the plan's named compilations; no GPU test/engine was run - the cards serve
other work); the plan-named test modules ran one at a time; tools/review_lint.py run on this file.