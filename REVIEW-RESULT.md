# REVIEW-RESULT - hang-2111-stall-followups

VERDICT: FIX-FIRST

Fix-first ground (one, coder-fixable, no BLOCKED.md owed): the diff adds a new engine env read
(`getenv("SAGUARO_KV_HOST_PIN_STEP_MIB")`, engines/qfn/src/core/layer.cpp:877) without regenerating the
generated table `serve/env_switches.py` that is scanned from exactly those reads - the branch as it stands
fails the repo's own generated-file consistency check (F1 below). Everything else in the diff is sound:
steps 1-2 implement the plan as written, every plan-named check re-runs green first-hand, and the plan's
own MANAGER NOTE 12-20 rules step 3 out of this batch.

Ground detail (F1, FIX-FIRST):

- `serve/env_switches.py` is GENERATED ("GENERATED - do not edit by hand: python3
  tools/gen_env_switch_table.py", serve/env_switches.py:3) from every `getenv("SAGUARO_<X>")` in src/ and
  engines/; serve/test_legacy_env_warn.py:33-35 asserts the table equals the scan, and serve/server.py:3987-3996
  + tools/migrate_env_names.py:29-36 work from the table (a config's old-name warning / migration keys on
  membership).
- Commit 8985501f2 adds the read at layer.cpp:875-887 (`host_pin_step_pages`) but does not regenerate the
  table. First-hand at HEAD: `python3 tools/gen_env_switch_table.py --check` prints "serve/env_switches.py is
  not what the scan gives"; regenerating to scratch and diffing shows the ONLY divergence is the one missing
  entry `"SAGUARO_KV_HOST_PIN_STEP_MIB"` (table position after SAGUARO_KV_HOST_MIB, serve/env_switches.py:1362-1364)
  - the base b782e8616 was in sync, so this diff introduced the skew. The file was restored afterwards; the
  worktree is clean (only REVIEW-RESULT.md is written here).
- Consequence: `serve/test_legacy_env_warn.py::test_file_is_what_the_scan_gives` fails at HEAD (the same
  comparison the generator's --check makes; the test module was not run here - not plan-named), and a config
  key `KV_HOST_PIN_STEP_MIB` (unprefixed) would not be recognised by the server's start warning /
  migrate_env_names until regenerated.
- Fix (coder): run `python3 tools/gen_env_switch_table.py` (never hand-edit) and commit the one-line table
  addition on this branch, named-path.

## Findings by severity

F1 - FIX-FIRST, above: the generated env table is stale; the branch fails the generator check and the
documented test_legacy_env_warn contract.

F2 - for the manager's card check (not coder-fixable here, not a proven code bug): the bounded-step contract.
`qsa_host_grow` can now return true with the host copy covering FEWER cells than asked (prefix target capped,
layer.cpp:1609-1610; pieces ask capped, layer.cpp:1672-1675), and `qsa_host_trim` gives back at most one step
per call (prefix keep capped, layer.cpp:1795-1796; pieces give-back capped, layer.cpp:1823-1826). Callers that
treat `true` as "covered" proceed (session.cpp:343-346 session_slot_fit / session_host_fit; generate.cpp:6928
the MTP drafter's grow), and the give-back paths trim once per pass with no completion loop in the diff
(generate.cpp:24261 eidle and :24352 ram_reclaim, both via session_slot_fit(u, 1, true)): the remainder rides
the scheduler's later refits - the coverage early-return at session.cpp:309-313, the read's per-chunk fit, the
per-step slot_fit (generate.cpp:17063-17090) - or later trim passes. Host writes past backed are suppressed
with a latched ring event (layer.cpp:1571-1582 qsa_host_write_covers; the append site layer.cpp:4370,
4379, 4390-4391). This is the plan's own design ("the scheduler interleaves them (no new thread)",
PLAN:8-9) and the plan defers card time (PLAN:12); BLOCKED.md already leaves the grow/trim-under-load and
bounded-step checks to the manager. Reading alone proves no bug (the refit paths exist, the suppressed-write
machinery is pre-existing and latched/recorded), but the card check must cover: (a) a large re-pin under decode
with the default 256 MiB step (no watchdog fire, answers keep streaming, the ring's kBoundFail events tell the
suppression story); (b) give-back completion and host-RAM accounting under the bounded trim (one 256 MiB step
per pass - confirm the residual does not sit pinned longer than the expert tier's needs allow, in both modes);
(c) the SAGUARO_KV_HOST_PIN_STEP_MIB=0 control reproduces the pre-fix path.

N1 - the pieces-mode bounded trim re-implements `kv_host_bounded_trim_pages` inline (layer.cpp:1823-1826)
instead of calling the tested helper (the prefix path calls it, layer.cpp:1795-1796). The inline form does not
round the give-back to whole growth units; `host_pieces`' step-up rounding (kv_host_growth.hpp:33-37) makes
the effect equivalent, but the tested helper is not what the pieces path runs. Nit: call the helper or note
the divergence.

N2 - engines/qfn/include/strata/program/host_give_wait.hpp:21-22 references "REPORT-hang-2111-stall-followups";
no such file exists in the tree (the report's substance is in the committed BLOCKED.md, ffe3295e9; the plan and
the task name ./REPORT-hang-2111-stall-followups.md). Dangling reference - the manager may want the report
file for the record.

N3 - host_give_wait.hpp and host_give_wait_test.cpp end without a trailing newline ("\ No newline at end of
file" in the diff). Cosmetic.

## Checks re-run first-hand (all green unless noted)

- CUDA sm_75 build at HEAD (scratch/build-t4, nvcc 13.1 per the plan, layer.cpp + generate.cpp + both new
  headers force-recompiled): rc 0; the six warnings in the log are all pre-existing and outside the changed
  hunks (layer.cpp:623, :4288, :4359, :4651, :4801; generate.cpp:18725). Compile-only; no GPU used.
- HIP syntax check as the task names it (--arch gfx1201 -j 16): 183/183 clean (src 101/101, engines/qfn
  82/82), rc 0 - matches BLOCKED.md's 183/183 claim.
- ctest host_give_wait_test + kv_host_growth_test: 2/2 passed (the plan-named CPU tests).
- tools.test_hang_2111_give_wait: 5/5 OK; tools.test_hang_2111_bounded_steps: 9/9 OK (one module at a time).
- Pick equivalence (step 1): host_give_pick (host_give_wait.hpp:46-56) reproduces the old
  idle_vram_pick(cc, keep, -1, AdmitGive::Never) (evict_conversations.hpp:101-109 over vram_park_pick.hpp:37-46)
  minus the queued exclusion - same skip set (busy OR queued), same coldest-first strict-< order (first index
  wins ties), same keep exclusion. The dropped turn_end fill was dead weight: idle_vram_pick passes only
  busy/holds/t0 to the pick.
- eidle re-check (generate.cpp:24228-24241): mirrors the persist_slot-refusal bookkeeping (since = now); a
  queued slot cannot re-enter `due` (idle_reclaim.hpp:48-55 returns None for a moving slot), so the new stderr
  line fires at most once per mid-tick race - no log spam loop.
- Feature OFF byte-identity (step 2): SAGUARO_KV_HOST_PIN_STEP_MIB=0 -> the bounded helpers return the pre-fix
  answers verbatim (kv_host_growth.hpp:72, :95) and both pieces paths take the raw ask (layer.cpp:1672-1675,
  1823-1826); pinned by kv_host_growth_test's "byte for byte" checks. host_pin_step_pages: thread-safe static
  init, negative -> 256, 0 -> unbounded (layer.cpp:875-887); a non-numeric env reads as 0 = unbounded (the fix
  silently off on a typo - house atoll posture, noted only).
- Bounded arithmetic: progress floors hold (a capped grow never lands below backed+unit, kv_host_growth.hpp:77-78;
  a capped trim never gives below max(step, unit), :96-97; both convergence-tested, green).
- Locks/threads/stdout: no new locks, no nested acquire, no new thread; the one new state is the function-local
  static (C++11 thread-safe init); the new log lines are single complete stderr lines.
- serve/qfn_engine.py untouched (the diff touches no serve/ file - which is exactly F1's gap for the OTHER
  generated table); no test changed answered->refused, no assertion weakened (the test diff only adds); no
  out-of-repo path or secret in any code hunk (the toolchain paths appear only in the task's own named
  commands); the three commits are named-path, plain messages, no attribution trailers; branch local-only
  (push is the manager's job per the 12-20 brief, never a ground here).
- NOT run (per the no-GPU rule, left to the manager): any CUDA/HIP test binary, the engine, nvidia-smi.

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | give-way picks another victim or waits while a host-room request is queued (own commit + test) | done - 86ed17e28; host_give_wait_test (ctest) + tools/test_hang_2111_give_wait.py green here; pick equivalence verified above |
| 2 | pin/release in bounded steps (e.g. 256 MiB), scheduler interleaves, no new thread (own commit + test) | done - 8985501f2; kv_host_growth_test (ctest) + tools/test_hang_2111_bounded_steps.py green here; wiring carries F1 (stale generated env table) and the F2 card-verification items |
| 3 | re-use pinned host pages across conversations (free list) | ruled out of this batch by the plan's OWN MANAGER NOTE 12-20 (a manager decision recorded in the plan itself, not a coder deferral); goes to a follow-up; BLOCKED.md committed (ffe3295e9) with the four reasons and the unblock conditions - its arena-invariant / adopt-shape / cross-slot arguments check out against runtime/mem/include/saguaro/mem/host_arena.hpp and layer.cpp:923's adopt_range shape |
| 4 | build sm_75 + HIP syntax check | done - re-run first-hand at HEAD (build rc 0 forced-recompile; HIP 183/183 gfx1201 rc 0) |
| 5 | CPU tests with gpu::fake; no card time (short card check next batch) | done for the plan-named CPU tests (all green here); the card checks are the manager's per the plan - listed below |
| 6 | named paths, plain messages, no attribution lines | done - the three commits verified (git show: no trailers) |
| 7 | push | the manager's job (REVIEW-BRIEF 12-20): the local branch carries 86ed17e28, 8985501f2, ffe3295e9 |
| 8 | repo generated-file consistency (house rule: generated tables change only via their generator) | NOT met - F1 is the fix-first driver: serve/env_switches.py stale by exactly the new switch's entry |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent - no plans/ directory; the diff is engine
give-way / host K/V code. The rules the diff itself cites were verified directly: D-002's coldest-first order
preserved by host_give_pick, the host reserve / give-way machinery untouched (the room checks and reliefs are
unchanged), write-before-drop (LIFE-11) untouched, the gate/epoch mechanism untouched, no card time honoured,
named-path plain commits. The one repo rule the diff breaks is the generated-table consistency rule - F1.)

## GPU / card work owed to the manager (next batch's short card check, per the plan)

- elastic host K/V grow/trim under load in BOTH modes (SAGUARO_KV_HOST_ELASTIC: prefix and pieces).
- bounded-step behaviour, SAGUARO_KV_HOST_PIN_STEP_MIB default 256 vs 0, covering F2's (a)-(c): the large
  re-pin interleaving with decode (watchdog silent, answers streaming, kBoundFail ring events), give-back
  completion + host-RAM accounting under the bounded trim, and the =0 control.
- the step-3 decision per BLOCKED.md: an epoch/refcount design for safe page re-hand-out, OR a ruling that a
  per-conversation (same-pool) free list may keep a bounded registered window, OR card time to validate a
  bounded per-pool free list against the expert tier's RAM give-back.
- after F1's regeneration: re-run serve/test_legacy_env_warn.py (CPU) on the fixed branch.

## Process

REVIEW-RESULT.md is the only file written and committed (named-path `git add -f` past the shared exclude, the
house pattern); no code/plan/config/test/generated file edited (the generator's probe of serve/env_switches.py
was restored at once - worktree clean before the commit); scratch output only under the gitignored scratch/
(review-build.log, review-hip-check.log); relative paths only; no cd .., no git stash, no pkill -f/pgrep -f;
no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A; no
GPU/engine/nvidia-smi (the CUDA build + HIP check compile-only as the plan names them); the plan-named test
modules ran one at a time; tools/review_lint.py run on this file (result in the commit message).