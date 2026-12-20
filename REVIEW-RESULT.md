# REVIEW-RESULT - hang-2111-stall-followups (re-review of the fixes)

VERDICT: MERGE-WITH-NITS

Re-review of the full diff b782e8616..HEAD (13 files) against PLAN-hang-2111-stall-followups.md and its
binding MANAGER NOTE 12-20, after the prior FIX-FIRST (d5f8c2340, restored to this file by 2828783e6). The
coder fixed all four findings - F1 (1682ced80), N1 (0f2b1ebc3), N2 (f640fc67e), N3 (089da8891) - and mapped
them finding-by-finding in FIX-REPORT.md (40864029f). F1's ground is resolved at HEAD (the generator check
re-run green first-hand); the nits are resolved or noted; no new correctness finding on any path; every
plan-named check re-run first-hand at HEAD and green; every plan-required item is done. Nothing blocks the
merge: the nits below are informational, and F2 is the plan's own next-batch card check, not a code finding.

## Findings by severity

F1 (prior, was the FIX-FIRST ground) - RESOLVED: the branch's one new engine read
(getenv("SAGUARO_KV_HOST_PIN_STEP_MIB"), host_pin_step_pages, layer.cpp:875) is now in the generated table
via the generator - 1682ced80 runs tools/gen_env_switch_table.py (never hand-edit) and adds the one line
"SAGUARO_KV_HOST_PIN_STEP_MIB" at serve/env_switches.py:1363, after SAGUARO_KV_HOST_MIB. Re-run first-hand
at HEAD: `python3 tools/gen_env_switch_table.py --check` rc 0 - the table equals the scan of the getenv
reads, which is the same comparison serve/test_legacy_env_warn.py::test_file_is_what_the_scan_gives makes
(that module not run here - not plan-named; the --check IS the comparison). A config's KV_HOST_PIN_STEP_MIB
key is recognised again by serve/server.py's start warning and tools/migrate_env_names.py.

F2 - carried to the manager's card check (not coder-fixable here, not a proven code bug): the bounded-step
contract. Re-derived the arithmetic first-hand at HEAD: the progress floors hold - a capped grow never lands
below backed+unit (kv_host_growth.hpp:75-79) and a capped trim gives back max(step, unit) floored to whole
units (:96-98); in the prefix path backed and keep are whole multiples of the unit, so the ask is always a
whole multiple of it and give=0 is unreachable when the cap binds (no stall); the unbounded path
(step_pages <= 0) returns kv_host_grow_pages's / kv_host_trim_pages's answers verbatim (:72, :95) - feature
OFF is byte-identical, pinned by kv_host_growth_test's "byte for byte" checks. The contract itself is the
plan's design (PLAN:8-9, "the scheduler interleaves them (no new thread)"): qsa_host_grow may return true
under-covered (prefix target capped, layer.cpp:1609; pieces ask capped, :1672-1675), qsa_host_trim gives one
step per call (:1795; pieces give-back capped, :1828-1830), and the give-back paths trim once per pass with
no completion loop in the diff (generate.cpp:24261, :24352 - session_slot_fit(u, 1, true)); the remainder
rides the scheduler's later refits (the read's per-chunk fit, the slot fit's coverage check) and host writes
past backed stay suppressed with the pre-existing latched ring events. The plan puts card time in the next
batch (PLAN:12), so the card check must cover: (a) a large re-pin under decode with the default 256 MiB step
(no watchdog fire, answers keep streaming, the ring's kBoundFail events tell the suppression story);
(b) give-back completion and host-RAM accounting under the bounded trim in BOTH modes; (c) the
SAGUARO_KV_HOST_PIN_STEP_MIB=0 control reproducing the pre-fix path.

N1 (prior nit) - RESOLVED by the "note the divergence" option (0f2b1ebc3, comment-only, layer.cpp:1821-1827).
The equivalence re-derived independently: the pieces trim's inline cap (pin_pages = max(pages,
backed - max(step, unit)), layer.cpp:1829-1830) and kv_host_bounded_trim_pages's whole-unit floor land on
the same final unpin target, because host_pieces's step-up rounding (kv_host_growth.hpp:33-37 ->
layer.cpp:947-949) absorbs it - backed is a whole multiple of the unit, and step_up(k*u - s) = k*u -
floor(s/u)*u is exactly the helper's floor; the inline form bounds the per-piece unpin loop
(host_unpin_locked, layer.cpp:962-982) directly. The wiring is pinned as-is by
tools/test_hang_2111_bounded_steps.py:110-115. Equivalent - correctly left untouched.

N2 (prior nit) - RESOLVED (f640fc67e): host_give_wait.hpp:22-23 now points at BLOCKED.md; the pointer is
accurate - BLOCKED.md item 3 names the cross-slot re-pin the comment describes.

N3 (prior nit) - RESOLVED (089da8891): trailing newlines added to host_give_wait.hpp and
host_give_wait_test.cpp (diff verified: newline only, no content change).

N-obs (informational, non-blocking):
- The task-named ./REPORT-hang-2111-stall-followups.md is absent from the tree; the report's substance is
  committed as BLOCKED.md (ffe3295e9) + FIX-REPORT.md (40864029f) + the commit messages. The manager may
  want the named file for the record.
- host_pin_step_pages (layer.cpp:875-887): atoll reads a non-numeric SAGUARO_KV_HOST_PIN_STEP_MIB as
  0 = unbounded (a typo'd value silently disables the bound; negative reads as the 256 default). House
  atoll posture (cf. host_step_pages above it), noted only.
- Cap-rounding asymmetry: the pieces grow cap rounds the step UP to whole growth units via host_pieces (one
  call can pin up to unit-1 pages over the nominal step), the prefix cap rounds DOWN
  (kv_host_growth.hpp:75-79). Inherent to piece boundaries ending on step boundaries; the room check uses
  the same rounded number (layer.cpp:1676-1680), so accounting is consistent, and the plan's "e.g. 256
  MiB" is approximate by design.
- The pieces grow log line reports the capped ask (min(pin_pages, p.pages) * page_size cells,
  layer.cpp:1736), under-reporting the actual step-up-rounded coverage by under one unit. Cosmetic.

## Step 1 re-verified first-hand (this review)

- Pick equivalence: host_give_pick (host_give_wait.hpp:53-60) reproduces the base's
  idle_vram_pick(cc, keep, -1, AdmitGive::Never) - same skip set (the old single busy set splits into busy
  = active||reading||partial plus queued = adm_queued||adm_paused||adm_reading||adm_stop_of; the union is
  identical) and the same coldest-first strict-< order (first index wins ties); the dropped turn_end fill
  was dead weight for the pick (the base's idle_vram_pick copies only busy/holds/t0 into ParkCand -
  evict_conversations.hpp's idle_vram_pick over vram_park_pick.hpp:37-46).
- eidle re-check (generate.cpp:24234-24241) cannot spam: `due` holds only slots whose `kept` held at tick
  start (generate.cpp:24191-24194 excludes the queued/paused/reading/stopping states), a kept slot's
  since=now makes it fail `kept` next tick, and idle_reclaim returns None while the slot moves
  (idle_reclaim.hpp:52-58) - the new stderr line fires at most once per mid-tick race.
- All-holders-queued (j = -1) falls through to the conversation-cache path and returns 1 unchanged
  (generate.cpp:24377-24402) - the pressure re-asks at the next tick, as the header promises.

## Checks re-run first-hand at HEAD (all green; no GPU used - the cards serve other work)

- CUDA sm_75 build (scratch/build-t4, nvcc 13.1, as the plan names it): layer.cpp + generate.cpp + both new
  headers force-recompiled - rc 0; the six warnings are all pre-existing and outside the changed hunks
  (layer.cpp:623, :4293, :4364, :4656, :4806; generate.cpp:18725); the confirming re-run reports
  "ninja: no work to do", rc 0. Compile-only.
- HIP syntax check as the task names it (--arch gfx1201 -j 16): src 101/101 + engines/qfn 82/82 = 183/183
  clean, rc 0.
- ctest host_give_wait_test: passed (the binaries rebuilt first - the test includes the touched header).
- ctest kv_host_growth_test: passed.
- tools.test_hang_2111_give_wait: 5/5 OK; tools.test_hang_2111_bounded_steps: 9/9 OK (one module at a
  time, venv python).
- tools/gen_env_switch_table.py --check: rc 0 (F1's table==scan contract).
- NOT run (no-GPU rule, left to the manager): any CUDA/HIP test binary, the engine, nvidia-smi.
  serve/test_legacy_env_warn was not run either (not plan-named; the generator's --check above is the same
  comparison).

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | give-way picks another victim or waits while a request that will need host room is queued (own commit + test) | done - 86ed17e28; host_give_wait_test (ctest) + tools/test_hang_2111_give_wait.py 5/5 green here; pick equivalence and the no-spam re-check re-derived above |
| 2 | pin/release in bounded steps (e.g. 256 MiB) between decode steps, scheduler interleaves, no new thread (own commit + test) | done - 8985501f2; kv_host_growth_test (ctest) + tools/test_hang_2111_bounded_steps.py 9/9 green here; arithmetic re-derived - progress floors hold, the OFF path is byte-identical; F2's card verification is the plan's next-batch item |
| 3 | re-use pinned host pages across conversations (a free list of pinned chunks in the host arena) | ruled out of this batch by the plan's OWN MANAGER NOTE 12-20 ("review steps 1-2 on their own; step 3 goes to a follow-up") - a manager decision recorded in the plan itself, not a coder choice; BLOCKED.md (ffe3295e9) carries the four reasons + the unblock conditions, spot-checked accurate this round (the arena's release-never-reuses invariant, the adopt-range shape at layer.cpp:923, the incident's cross-slot re-pin) |
| 4 | build sm_75 + HIP syntax check | done - re-run first-hand at HEAD: CUDA sm_75 build rc 0 (changed units force-recompiled), HIP 183/183 gfx1201 rc 0 |
| 5 | CPU tests with gpu::fake; no card time (a short card check goes in the next batch) | done - the plan-named CPU tests all green here; the card checks are the plan's next-batch item, listed for the manager below |
| 6 | named paths, plain messages, no attribution lines | done - every commit on the branch verified via git show (each fix commit touches only its named file(s); no Co-Authored-By / Claude-Session / Assisted-by trailers anywhere) |
| 7 | push | the manager's job (REVIEW-BRIEF 12-20: the harness denies git push by design, and a plan's push step is satisfied by the commits on the local branch) - branch saguaro/q1-hang-2111-stall-followups carries 86ed17e28, 8985501f2, ffe3295e9, 1682ced80, 0f2b1ebc3, f640fc67e, 089da8891 (+ the review/fix-report docs) |
| 8 | house rule (REVIEW-BRIEF): a generated file changes only via its source + generator | met - serve/env_switches.py regenerated via tools/gen_env_switch_table.py (1682ced80), --check rc 0 at HEAD; serve/qfn_engine.py untouched by the diff |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent - no plans/ directory; the diff is
engine give-way / host K/V code. The rules the diff itself cites were verified directly: D-002's
coldest-first order preserved by host_give_pick, the host reserve / give-way machinery untouched,
write-before-drop (LIFE-11) untouched (generate.cpp:24356-24360), the gate/epoch mechanism untouched, no
card time honoured, named-path plain commits.)

## GPU / card work owed to the manager (next batch's short card check, per the plan)

- F2(a)-(c) above: the large re-pin under decode with the default step (watchdog silent, answers streaming,
  kBoundFail ring events); give-back completion + host-RAM accounting under the bounded trim in BOTH modes
  (SAGUARO_KV_HOST_ELASTIC: prefix and pieces); the SAGUARO_KV_HOST_PIN_STEP_MIB=0 control.
- the step-3 decision per BLOCKED.md: an epoch/refcount design for safe page re-hand-out, OR a ruling that
  a per-conversation (same-pool) free list may keep a bounded registered window, OR card time to validate a
  bounded per-pool free list against the expert tier's RAM give-back.

## Process

REVIEW-RESULT.md is the only file written and committed (named-path `git add -f` past the shared exclude,
the house pattern); no code/plan/config/test/generated file edited by this review (the four source files
were `touch`ed for the forced recompile - mtime only, content unchanged; git status clean before the
commit); scratch output only under the gitignored scratch/ (review3-build2.log, review3-build3.log,
review3-hip-check.log, review3-testbuild.log); relative paths only; no cd .., no git stash, no pkill -f /
pgrep -f; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session / Assisted-by lines; no
git add -A; no GPU/engine/nvidia-smi (the CUDA build + HIP check are compile-only, as the plan names
them); the plan-named test modules ran one at a time; tools/review_lint.py run on this file (result
recorded in the commit message).