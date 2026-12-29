# REVIEW-RESULT-place-wait-cancel-144

Verdict: MERGE

Reviewed `git diff 2be18c7dea79f1e0bbc8fda68b6847318d83da9b..HEAD` (4 commits: e4fa1e5e0d step 1, 969ea1a709 step 2,
b2306af963 step 3, 74e5b44fc6 report) against PLAN-place-wait-cancel-144.md and REPORT-place-wait-cancel-144.md.

## Findings

No correctness bugs, no FIX-FIRST item, no nit that needs a change. What I checked and why it holds:

- **The wait's close path** (serve/model_host.py:672-719): `GeneratorExit` is caught only at the heartbeat `yield`
  (:677-691); after it, `left` suppresses every further yield, so the closing generator never yields again (a yield
  after GeneratorExit would raise RuntimeError). The wait then runs to the place and the request stops through the
  main loop's own `_stop` (:706, serve/model_host.py:836-842) plus a drain to the slot's bdone (:709-718) - the same
  "STOP + drain to this slice's DONE" rule as the main loop's finally (:808-834). A refusal (`ok` false) or a bad
  handle (`q is None`) placed nothing, so nothing is stopped (:704) - correct, and the non-closed path raises on the
  same shapes (:720-723). The `dead` and `client.ended` branches return quietly when `closed` (:656-657, :696-697) -
  the request went with the host, nothing left to tell.
- **The cancel path** (:672-674): `left` ends the heartbeats; the request is stopped by the main loop's first turn
  (:741-746), `stopped` then suppresses the main loop's own heartbeats (:752-753), and a bdone "cancel" with
  `stopped` is booked, not raised (:798-800). `_remember_turn` skips on cancel (:587), so the chat's record stands.
- **Locks/threads**: no nested acquire - `_stop` -> `cancel_slot` -> send takes no lock; `_stop_host` takes none.
  The close path's stop+drain runs inside `_intake` (held from the send, :630), bounded by DRAIN_S (60 s) and broken
  early when the host dies (:714-715). The report's open question 2 owns this: releasing the lock before the drain
  would let a later bplace answer out of step (the F14 comment, :693-694), and the main loop's equivalent drain sits
  outside the lock only because it runs after the whole intake. Noted, not a defect.
- **Feature-OFF behaviour**: there is no toggle; the only behaviour changes are on the cancel/close-during-the-wait
  paths the plan targets. A request that is neither cancelled nor closed takes the byte-identical path (the new
  checks are `cancel.is_set()` / GeneratorExit-gated). The two comment-only files (models/ds4/ds4_runtime.hpp,
  serve/server.py) change no code.
- **stdout interleaving**: no new print in the change.
- **The plan's QFN quote**: verified - serve/qfn_engine.py:2987-2988 (`if cancel.is_set(): return False` in
  `_take_control`), :3227-3228 (the room wait's `if cancel.is_set(): return`), :3142-3144 (`ok = yield from
  self._take_control(...)` / `if not ok: return`). The code comment at the catch site (model_host.py:683-686) quotes
  it as the plan asks.
- **The host-side claims**: verified - runtime/sched/src/host_loop.cpp:559-566 (the queued-cancel branch: bdone
  "cancel", erased from `queue_`, never admitted), :1035 area (`gone` -> `yield_` for a lone reading call), :1155-1179
  (`read_ended`: a stopped call with done 0 and no parts is a cancel). engine_client.py:318-324 (bstop names the
  slot), host_loop.hpp:129-131 (the slot is the host's at intake, D-003) - all as the report says.
- **Step 3's comments match the code**: ds4_runtime.hpp:43-47 now says what ds4_runtime.cpp:465-473 says - the
  host's own ordering (reads_yield) is the fix; `set_yield` is wired to the stop flag alone at bind
  (ds4_runtime.cpp:233); the missing Ling ReadFeed "blk > 0" guard is real (src/ling/ling_host_seam.hpp:51); the
  host reads a stopped call with done 0 and no parts as a cancel (host_loop.cpp read_ended). server.py:101-106: the
  stale ds4 half is gone and the table two lines below does carry `"ds4": ds4_pictures` (:112); hy4 is indeed absent.
- **Generated file**: serve/qfn_engine.py untouched by the diff - nothing to check against its generator.
- **Tests exercise the change**: the four new tests (serve/test_model_host.py HostPlaceWaitCancelTest) drive a wire
  stand-in whose waiting-request branch drops a bstop'd request unread ("dropped 1") and answers an uncancelled one
  ("answered 1", record updated) - the assertions `assertNotIn("answered 1")` and `reused == 0` fail on the pre-fix
  code, where the closed generator leaves the request running and answered into the unread queue. The close-at-the-
  place test is deterministic via the mark file (wait for "placed 1", then close). I re-ran the class alone: 4 tests
  OK.
- **No paths outside the repo, no secrets**: the diff adds none; the tests' folders are `tempfile.mkdtemp()` under
  the system temp with `addCleanup(shutil.rmtree)`, the file's existing pattern.
- **D-069**: no decision by a card's product name anywhere in the diff. (The report's two manager card sightings
  name "two T4" describing a prior card test's shape - a test suggestion for the manager, not code deciding on a
  card name.)

## What I ran myself (CPU only, no GPU command of any kind)

- HIP: the branch's only C++ change is the comment in models/ds4/ds4_runtime.hpp, included by
  models/ds4/ds4_runtime.cpp and models/ds4/register.cpp only (no .cu includes it - grep over the tree). I ran all
  three of their compile_commands.json entries (scratch/hip-syntax/configure/compile_commands.json, the coder's
  one-time configure) with `-fsyntax-only`: **rc 0, no output** (scratch/review-hip.log). The Python files have no
  HIP part - said, not deferred.
- CUDA: no target touched - no .cu file changed and the changed header is in two .cpp TUs only; there is no CUDA
  build to run. Said, not deferred.
- The plan-named test module, once: `MODEL_HOST_TEST_TOY=$PWD/scratch/build-cpu/saguaro-model-toy
  /opt/llm/saguaro/.venv/bin/python -m unittest serve.test_model_host` - **Ran 76 tests, OK (skipped=24)**
  (scratch/review-test.log), matching the report: the 24 skips are the fake-card / Glimmer / card gates, and the four
  new HostPlaceWaitCancelTest tests ran and passed (I re-ran that class alone to confirm: 4 OK - same module, not a
  second module).

## GPU tests left to the manager (none run here; the report lists the same two)

1. The fix's card sighting (REPORT-int-review3-144 open question 2): DS4 on a slow drive, a wide prompt reading for
   minutes, a second request mid-read whose client leaves during the wait - dropped unread (host log shows the
   cancel, no read), the chat's next request reads only its own new tokens, slot free again, no -9, no 140 GB reload.
   And the same with a cancel during the wait.
2. Two chats and a leave under load (REPORT-host-late-prompt-144's card test's shape): the two-waiting case on a real
   pair with the late prompt behind a 6K read, the first leaver's request gone unread, the second's tokens identical
   to an alone run.

## Plan conformance

| # | PLAN item | State |
|---|-----------|-------|
| 1 | L2: a close or a cancel during the place wait stops the request at the host through the `_stop` path, at once where the host can drop it else right after the place; slot free, record as before; QFN's wait quoted first | done (e4fa1e5e0d; quote verified at qfn_engine.py:2987-2988, :3227-3228, :3142-3144, quoted in the code comment and the report) |
| 2 | Toy tests: close during the wait; cancel during the wait; close at the very moment the place comes; the next request of the same chat after each reads only its new tokens; two waiting and the first leaves | done (969ea1a709; four tests, all five scenarios covered - the next-request check rides tests 1-3 with `reused == 0`, test 4 is the two-waiting case; I ran them: OK) |
| 3 | L1: the ds4_runtime.hpp:43-45 comment told as the code is (ds4_runtime.cpp:466-472); N1: server.py's comment above FAMILY_PICTURES | done (b2306af963; both comments verified against the code they describe) |
| - | REPORT-place-wait-cancel-144.md | done (74e5b44fc6) |

No item missing or deferred; no test changed from answered to refused/fails; no weakened assertion (the diff adds
tests only).

Rules checked: none touched (the diff is Python driver + comments; D-069 checked against the brief - no
card-product-name decision in the code).