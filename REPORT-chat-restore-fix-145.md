# REPORT-chat-restore-fix-145: the direct restore's two faults and the accounting nit

Branch `saguaro/q1-chat-restore-fix-145`, base `d3715530ef` (tip of `saguaro/q1-int-145-prep` at the task's
start). The three fixes are behind `SAGUARO_RESTORE_DIRECT`, which stays OFF by default - nothing about the
switch's arming or its default changed. No card of any kind was used: no GPU test binary, no engine start, no
`nvidia-smi`/`rocm-smi` load. Every build, test and log is under `./scratch/`; relative paths only; no `cd`
out, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; nothing pushed.

## What changed - one commit per step

- `82249a3ce6` step 1 - Finding 1.1 (host_loop.cpp: the root-mount wait that never holds). `open_with_root`
  answered the queued fetch with a bare `return true`: the row waited WITHOUT holding, so hold()'s runs check
  counted it running and reset every other held row's StuckClock on every retry - with a permanent shortage
  neither chat ever ends (grow_wait.hpp's one-held-answer escape never fires). The queued branch now holds
  ("no memory for the shared opening"), as open()'s does (host_loop.cpp:786), and the row is flagged
  `root_held` (host_loop.hpp's Row). hold()'s stuck path gains the root fallback after D-060's: a `root_held`
  victim reads its prompt without the opening instead of ending with an error - the opening is a cache, as
  D-060's save is. Files: `runtime/sched/src/host_loop.cpp`,
  `runtime/sched/include/saguaro/sched/host_loop.hpp`, `app/model_host/tests/host_loop_test.cpp`.
- `bf7af19f6c` step 2 - Finding 2.1 (store.cpp: the eviction that frees a reader's places). A direct read's
  lambda holds a RAW `Record*` and writes into `rec->views`; `forget` freed those regions and deleted the
  record under it, and save_root's root eviction was the one drop/forget caller with no busy/fetch exemption.
  Two fixes: the eviction loop carries the exemption the other five callers carry (`q->fetch || q->busy`
  skipped as victims, breaking when every root is exempt so the count stands over until a read ends), and
  `forget()` itself refuses a record whose direct read is queued or running - the last line, so no later
  caller can bring the use-after-free back. Files: `runtime/conv/src/store.cpp`,
  `runtime/conv/tests/store_test.cpp`.
- `fe97c4a964` step 3 - Nit 2.2 (the RAM bound under a direct read's taken places). A file-tier record was
  counted by `fetch->bytes` (the file's size) while its direct read ran, but the read holds no copy of the
  file - it fills the places `take_places` took, and the windowed restore's host tier (taken before the read)
  counted nowhere, so keep_bytes was under by up to that tier until service() moved the record. A new
  `fetch_held()` counts a direct read's taken places (`host_held`) and a staged read's file bytes, in
  host_bytes() and settle's two bounds. Files: `runtime/conv/src/store.cpp`,
  `runtime/conv/include/saguaro/conv/store.hpp`, `runtime/conv/tests/store_test.cpp`.

## Tests - red before, green after, one module at a time

- Step 1 (`host_loop_test`, shared-opening case): a chat over the opening whose `take_places` is refused
  (`alloc_budget = 4` - the toy state's four allocations are the last room) beside a chat whose create is
  refused, both under a permanent shortage; bounded `run(20000)`, both chats end, `memory_ends == 2`.
  RED before the fix on both seats (neither chat ends - `scratch/host-loop-red2.log`, six FAILs), green
  after (`scratch/host-loop-green.log`, rc 0; the fallback line printed once per seat). Note on the shape:
  the finding's windowed/keep_bytes shape does not produce `queued` deterministically - host_room's `over_`
  gate passes a reserve while any idle non-file record stands, and the record mid-`take_places` itself
  qualifies (alloc_views flips its tier, its fixed host part gives it held bytes) - so the test uses the
  allocation budget, which refuses on both seats identically.
- Step 2 (`store_test`, `direct_root_eviction`, ASan build): eight saved openings, a slow reader (io_tap)
  keeps the oldest root's direct read under way while the ninth root's eviction runs; a second block drops a
  fetching record bare, exercising the forget() backstop. RED before the fix under ASan: heap-use-after-free
  - freed by `Store::forget` via `drop` via `save_root`'s eviction, then the record is read
  (`scratch/store-asan-red.log`). GREEN after, ASan clean (`scratch/store-asan-green2.log`, "store_test: ok").
- Step 3 (`store_test`, `direct_fetch_counts`): a windowed restore with a slow reader under way - the taken
  host tier (4096 B, past the file's 818) must count in host_bytes(). RED before the fix ("818 of 4096",
  `scratch/store-plain-red2.log`), green after (`scratch/store-plain-green.log`, "store_test: ok").
- Final CPU gates (after all three commits): `host_loop_test` rc 0, zero FAILs; `store_test` ok (plain and
  ASan); `store_stress_test` ok (4 seeds, 17.7 s); `qfn_store_test` OK - compiled standalone (its CMake home
  is the QFN sub-build, not configured here) from the same sources and include dirs its target lists, with
  the same figures the mechanism's report recorded (one copy 72831040 B, the chat holds 78172288 B, the
  bound 97715360 B). Logs: `scratch/final-*.log`, `scratch/store-asan-green2.log`.

## HIP and CUDA

- HIP (`tools/hip_syntax_check.py`, the one-time configure with
  `--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch
  gfx1201`, build dir `scratch/hip-syntax`): the configure wrote the 755-entry database and the full sweep
  was stopped at once (the process group killed the moment the database appeared - the integration runs the
  sweep once). The branch's two changed sources were checked through the database's own commands with
  `-fsyntax-only`: 3 entries (store.cpp in two targets, host_loop.cpp in one), all rc 0, the only warning
  the pre-existing `points_fit` unused parameter (store.cpp:1538, present at the base). The changed test
  programs are absent from the database (MAYA_BUILD_TESTS=OFF) and carry no HIP part; the changed headers
  (store.hpp, host_loop.hpp) are reached through those TUs.
- CUDA (`nvcc 13.1` at `/usr/local/cuda-13.1/bin/nvcc`, `-DCMAKE_CUDA_ARCHITECTURES=75`,
  `-DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`, tests off, `nice -n 10` `-j 6`): `saguaro-model`
  built rc 0 (159 targets), compiling both changed sources into `saguaro_host`
  (`scratch/build-cuda-model.log`); the one warning is the same pre-existing `points_fit`.

## tools/check_env_ban.py

rc 0: "env ban: 3195 reads, all in the allowlist (2349 pairs)" - the branch reads no new `SAGUARO_*`
setting (the switch's read and its log line predate it), so no allowlist, switch-table or SETTINGS.md change
is owed (ref/RULES.md 12-28's procedure not triggered).

## What a card run must show (the manager's)

Nothing new is owed FROM a card to confirm these three fixes - all three are CPU-harness shapes, proven
above. The branches' owed card runs stand as their reports list them (slow-read-chat's small-ram (c);
chat-restore-direct's P40 330K chat, a windowed family's windowed restore, mortar 1M first word;
pause-logprobs' Qwen4 measurement; ds4's give-way arena run; the full HIP sweep and the CUDA builds). If
`SAGUARO_RESTORE_DIRECT` is turned on after measurement, a card run should additionally show: a
root-mounting chat under a permanent card shortage ends or holds visibly (never spins), and nine roots with
a direct fetch under way survive the eviction.

## Open questions

1. The step 1 test's shape note above: host_room's `over_` gate passes a host reserve while any idle
   non-file record stands - including the record mid-`take_places` itself. It is the designed soft gate
   ("a little of the reserve, while an idle chat's memory is there to follow"), and with a real `host_free()`
   a truly short machine still refuses at `alloc_pinned`; but the mid-`take_places` record qualifying for
   its own exemption is incidental - worth a look if the switch's measurement ever leans on the bound.
2. Step 2's eviction leaves the root count over `kMaxRoots` while every root is busy or fetching (the next
   `save_root` evicts again). Bounded and transient, as the other exemptions' are; disclosed here so the
   record is straight.
3. Finding 1.1's fix shape was the plan's ("hold like open()'s does" plus a read-again end), made here; the
   review had left the two shapes (hold vs. exempt the spinner from the runs count) to the scheduler - this
   branch took the plan's word.

## Housekeeping

Three commits, one per step, each with its red-before/green-after test; nothing deferred; no test weakened
(the test diffs are additive). The report is committed named-path `-f` past the shared git-dir exclude (the
standing pattern per ref/RULES.md 12-28's in-tree note and the tree's history). No code outside the plan's
three findings touched; no paths outside the repo except the two toolchain pins the brief names; no secrets.