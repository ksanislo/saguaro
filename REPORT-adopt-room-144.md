# REPORT-adopt-room-144: the start's size check never drops a chat file the server is about to take in

Base `saguaro/q1-int-144`, branch `saguaro/q1-adopt-room-144`. Plan `./PLAN-adopt-room-144.md`. `ref/RULES.md` binds. CPU and Python only, no card.

**Verdict: DONE.** Finding L2 of `ref/REPORT-int-review4-144.md` fixed at its root, nits N1 and N2 folded in, the plan's four scenarios plus a store pin added, all green on CPU. Two commits (`117dd60a2a` fix and tests; `aafa3ae5ac` nits). No GPU test owed: the fix is CPU-side session-folder ordering.

## The window (L2) and its confirmation

`Store::start_room` (runtime/conv/src/store.cpp, run once on `HostLoop::run`'s first turn, runtime/sched/src/host_loop.cpp) sheds the oldest saved chats to bring a folder over `--session-dir-gib` back under it. `serve/host_copies.py adopt_strays` globs the session folders no running engine owns and hands each stray to a starting engine with `take_in` (serve/model_host.py) -> `conv_in` -> a `Move` the loop's `drain()` turns into `Store::adopt`. The start's check ran before those Moves were taken in, so a stray that is a record in the engine's own folder could be shed between the glob and the adoption; the adoption then fails and the chat a recovery was bringing back is gone.

Confirmed on CPU first (plan step 1): `host_loop_test`'s `adopt_room_cases` case 1 - a session dir over its cap with a stray file, its record pinned oldest (the check sheds first), `take_in` queued, the loop's first turn - failed against the unmodified code: `fs::exists(stray)` false (host_loop_test.cpp:2577), the adoption's record absent (:2586). The chat was lost. Case 4 (two copies of the host) failed the same way pre-fix (:2676, :2681, :2686 - the folder left over cap and the second copy's file gone).

## The fix (plan step 2) - which, and why

**The start's check runs only after the start-up adoptions are done** - the plan's first option - not "leaves alone every file the store does not own" - the second. Why: `dir_room` already leaves alone every file that is not a record (its `may` list is built from `recs_`; the old files it drops are the older program's `.session`/`.sessionlog` in `--session-old`, never a `.sgcv`). The second option would change nothing for the stray, because the stray is shed precisely because it *is* a record (the folder indexed it at `load_dir`). The ordering is the root. `HostLoop::run`'s `start_check` waits while a hand-over the server queued is still in flight (`in_moves_` non-empty), so every `conv_in` is taken in - or fails - before the check runs. A stray taken in carries the newest stamp (`Store::adopt` touches the record), so the check's oldest-first pass leaves it last; the older chats bring the folder under the cap.

The second option's kernel is kept where it bites: `Store::adopt` is now idempotent for a file a record already holds (the same path handed over again - the folder it stands in was listed among the strays, or the file is sent twice): it marks the record used instead of making a second record for one file, which the check's drop would delete from under the record that stays (runtime/conv/src/store.cpp).

The cap still holds soon after the start in all three cases the plan names, and each is pinned by a test: the server hands over nothing (`in_moves_` empty at the first turn, the check runs at once - case 2), a hand-over fails (the failed `adopt` logs and empties the queue, the check runs - case 3), and a stray plus an over-cap folder (case 1). A chat adopted into an over-limit folder follows the normal rule - oldest first, by its stamp (step 3, case 5: a taken-in chat with no room leaves like any other; the adoption gives it no exception).

One window remains and is left: a `conv_in` arriving *during* the check's own file work (after `room_done_` is set) is not waited for. It needs the stray to be a record in the engine's own folder *and* to be the oldest *and* the folder over - the same narrow own-mismatch the fix otherwise closes; noted for the manager.

## Reachability note (honest)

In the current `adopt_strays` flow a stray stands in a folder no running engine owns, and `dir_room` reaches only the engine's own folder - so the literal "stale .sgcv from a stopped copy" in a *different* folder is not shed by the check. The window bites when the stray is a record in the engine's own folder: a folder the server listed as a stray (a copy down at `adopt_strays` whose folder is now the engine's own, or a process that started but was marked failed and still runs `start_room`), or a `send_out` file whose engine restarts while another engine's adoption is in flight. The ordering fix closes all of these at the root, as the plan asks; case 1 pins the mechanism.

## The nits (plan step 4)

- N1: serve/server.py's families import comment now names DeepSeek's and Hy4's picture facts (both imported and in `FAMILY_PICTURES`).
- N2: serve/families/hy4_pictures.py and serve/families/ds4_pictures.py end with a trailing newline.

## Files changed

| file | change |
|---|---|
| runtime/sched/src/host_loop.cpp | `start_check` lambda; called before the loop and after each `step()`; waits while `in_moves_` is non-empty |
| runtime/sched/include/saguaro/sched/host_loop.hpp | comments for `start_room` and `room_done_` |
| runtime/conv/src/store.cpp | `Store::adopt` idempotent for a record already holding the exact path |
| app/model_host/tests/host_loop_test.cpp | `adopt_room_cases` (5 scenarios) + helpers `saved_chat`, `first_turn` |
| runtime/conv/tests/store_test.cpp | idempotent-adopt pin |
| serve/server.py | nit N1 (import comment) |
| serve/families/hy4_pictures.py, serve/families/ds4_pictures.py | nit N2 (trailing newline) |

## Tests run (all CPU, one at a time; TMPDIR inside the worktree)

Build: `cmake -S . -B scratch/build -DMAYA_BUILD_TESTS=ON` (no CUDA/HIP) plus the targets, `-j 6`, `nice -n 10`; rc 0. `serve.test_host_copies` ran with `MODEL_HOST_TEST_TOY=$PWD/scratch/build/saguaro-model-toy` and `/opt/llm/saguaro/.venv/bin/python`.

| check | result |
|---|---|
| host_loop_test `adopt_room_cases` case 1 (stray + over the cap) against the unmodified code | FAIL: `fs::exists(stray)` false - window confirmed, chat lost |
| host_loop_test (5 adopt-room cases on the host and the device seat, plus every existing case) | `host_loop_test: OK`, 0 failed |
| store_test (the idempotent-adopt pin, plus every existing case) | `store_test: ok`, 0 failed |
| serve.test_host_copies (the toy engine - the real C++ host - runs the copies flow; 61 tests) | `Ran 61 tests`, `OK`, 0 skipped, 0 failed |

## HIP and CUDA

No changed file has a HIP or CUDA part, so no HIP syntax check and no CUDA build is owed. runtime/sched/src/host_loop.cpp, runtime/conv/src/store.cpp and the two test files are CPU runtime (compiled into `saguaro_host`, a static library, with the host C++ compiler); the only header changed (host_loop.hpp) is comments only, and no `.cu`/`.hip` translation unit includes it; the serve changes are a comment and two trailing newlines. No `.cu` was compiled and no card ran: no engine start, no nvidia-smi/rocm-smi load.

## GPU tests left to the manager

None owed from this change: the fix is CPU-side session-folder ordering (the model host's file handling), exercised fully on CPU (`host_loop_test`, `store_test`) and end to end by the toy engine (`serve.test_host_copies`). A card run has nothing new to show here; the standing lists of the range's branches (`ref/REPORT-int-review4-144.md`'s) are unaffected by this change.

## Open questions

1. The remaining window (a `conv_in` landing during the check's own file work) - leave, or have `take_in` defer behind a running start check? It needs the stray to be a record in the engine's own folder, the oldest, and the folder over; the manager's call.
2. Unowned files and the cap (observation, not L2): a `.sgcv` in the folder that is no record - a `send_out` file the server has not taken back, a file longer than the context (kept, not indexed) - counts toward `dir_room`'s `used` but is not in its `may` list, so it can never leave for room. A folder whose over-cap bytes are such a file is refused ("leaves no room") at the start instead of being brought under the cap. Pre-existing, unchanged here; whether the start's check should count or shed those is the manager's.

## Constraints honoured

No GPU ran (no card test, no engine, no nvidia-smi/rocm-smi load); worktree-contained (the sanctioned venv python for `serve.test_host_copies` was the only absolute path, and no HIP/CUDA toolchain was needed as no HIP/CUDA part exists); every log and the build under `scratch/`; relative paths only; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; the test modules run one at a time; no Co-Authored-By/Claude-Session/Assisted-by lines; no `git add -A`; nothing pushed (the manager's job). This report is committed with `-f` per the standing pattern (`REPORT-*.md` matches the repo's local exclude, ref/RULES.md line 14, and the plan names it the deliverable).