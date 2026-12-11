# REPORT-stall-disk-wait - the "no progress for 60 s" watchdog killed an engine that was only waiting for a slow disk

Base: `saguaro/q1-stall-disk-wait` at 303dcafa5e (the int-136d base). Plan: PLAN-stall-disk-wait.md (with its
12-10 20:22 addendum). QFN only (`engines/qfn/`); the other engines carrying the same watchdog are listed in
section 4. No GPU was run of any kind: no card test, no engine run, no nvidia-smi, no CUDA/HIP test binary.
The two changes are pinned by CPU tests (`session_dir_test`, `watchdog_test`), run one at a time with
`CUDA_VISIBLE_DEVICES=` hidden. The incident log
(`/data/llm/bench/onemode2-1210/4-A/engine.log`) is outside this worktree, so the analysis below works from
the plan's and addendum's text plus the code.

## 1. What a request waits on there (plan step 1)

### 1.1 "request -1" means the wait is DURING a request, not between requests (proven)

The stage string is `"<where> <detail>"` (`stage_text`, engines/qfn/src/program/generate.cpp:2067-2078). The
serve loop wraps every request iteration in a `BusyScope` (generate.cpp:23364-23375): its constructor sets
`busy=true` and `progress_at("request")` (detail defaults to -1), its destructor sets `busy=false` and
`progress_at("idle")`. The watchdog only weighs a sample while a request is in flight - `WatchdogState::tick`
returns `Keep` for `!s.busy` (engines/qfn/include/strata/core/progress.hpp:135) - and the Fire line prints
`stage_text()` (generate.cpp:15491-15495). So the printed stage `request -1` can only appear while
`busy==true`: **the wait was inside a request, not between requests.** The addendum's "they sat 'reading the
prompt'" describes the request's state (a new chat reading its prompt from token 0); the stage string the
watchdog actually printed was `request -1`, because the prompt-read stage (`progress_at("reading the prompt,
from token", ...)`, generate.cpp:25181) is set only after the fetch site below.

### 1.2 Where the request touches the session directory (proven)

With `--session-dir`, the request's only session-directory work is at its fetch site
(generate.cpp:24295-24324), inside `if (sdir && o.prompt_cache > 0)`:

1. `sdir->take_preloaded()` (24299) - takes the preloader's finished images into the RAM cache. Takes the
   folder lock `mu_`; no disk read of its own (the images are already in RAM).
2. `conversations.best(...)` (24300) - the RAM conversation cache; no I/O.
3. `sdir->take_fetch_job(ids32, want_cvec)` (24310) - F10: takes the request's own pre-read job off the
   folder's reader pool (session_dir.cpp:932-965). Takes `mu_`.
4. `job->wait()` (24313) - blocks on the job's future (`FetchJob::wait`, session_dir.hpp:102) until a reader-pool
   thread settles it.
5. `sdir->fetch(ids32, req_imgs, want_cvec, beat, ...)` (24322) - `fetch_run` (session_dir.cpp:1082-1212) with
   `beat = max(resume, slot_tokens, held_best.tokens)`: matches the ids against the folder's files, and reads
   the best file deeper than `beat` inline (`read_file`, session_dir.cpp:1214-1263).

The reader pool is `fetch_threads` threads (generate.cpp:19448: `min(4, batch)`, else 4), started in
`SessionDir::open()` (session_dir.cpp:276-284), each running `fetch_loop` (session_dir.cpp:972-1004): one job
at a time, `fetch_run` per job. The stdin reader queues a job for every `GEN`/`BGEN` line as it arrives
(generate.cpp:15097-15098, `submit_fetch`), so a request's own job is usually already queued by the time the
serve loop reaches it.

### 1.3 What blocks a request that needs none of it (proven + inferred)

**Proven from the code:**

- For a prompt that matches no saved conversation (a new chat), `fetch_run` finds no entry with `t > beat` and
  returns false at session_dir.cpp:1139 **without reading any file**. So the inline `fetch()` (step 5) does no
  disk I/O for a new chat, and `best_tokens` (session_dir.cpp:866-874) - the same match, in memory, no I/O -
  returns 0 for it.
- But steps 3-4 still run for a new chat: `take_fetch_job` claims the request's own queued job (the pending-job
  case, session_dir.cpp:947-964) and `job->wait()` blocks until a reader-pool thread picks that job up off
  `fetch_jobs_` and settles it. A job whose file matches nothing settles fast **once a thread reaches it** -
  but it waits in the queue while every pool thread is busy. With `fetch_threads` small (1 when `batch==1`) and
  a large read occupying the thread(s) - the incident's 288 MB file took 66.8 s (~4.3 MiB/s) - a new chat's job
  sits behind it and the request sits behind the job. `read_file` releases `mu_` during the read
  (session_dir.cpp:1165-1174), so this is thread/queue saturation, not lock-hold-during-read.
- A second, shorter window is folder-lock (`mu_`) contention: background threads hold `mu_` around slow
  filesystem work on a busy pool - `usage_locked()` iterates the directory and stats every file
  (session_dir.cpp:1372-1389), `cap_locked()` does a statfs (1391-1411), `drop_entry_locked()` removes files
  (1265-1273), `touch_locked()` sets an mtime (1361-1366), all reached from `state_locked`/`make_room_locked`/
  `enforce_caps_locked` after every read, write and preload. The request's `take_fetch_job`/`best_tokens`/
  `fetch` block on `mu_` there. This window is short next to a full read, so it is the less likely primary
  cause, but it adds to the wait.
- The watchdog's file-tier allowance (#1407) refreshes `active_ms` only when `s.activity >= activity + 16`
  (progress.hpp:145) - 16 or more major faults or MiB read in the second - and holds only while
  `s.now_ms - active_ms < 10000` (progress.hpp:148). A disk reading slower than 16 MiB/s (the incident's
  ~4.3 MiB/s) never refreshes `active_ms`, so 10 s after the last "busy" second the allowance expires and the
  watchdog fires at the 60 s limit **even though the disk is moving bytes**.
- `disk_wait_threads` (generate.cpp:2102-2128) already counts the engine's state-D threads (uninterruptible
  sleep, "almost always waiting for the disk") for the stall report, but that signal is **not** fed to the
  watchdog: `WatchdogSample` has no field for it (progress.hpp:110-117).

**Inferred from the incident text (not observable from the code alone):**

- The hung requests were new 56-58 token chats (addendum). The most likely blocking point is the F10
  `job->wait()` above: each new chat's own pre-read job sat in `fetch_jobs_` behind large reads while the
  reader pool was saturated, so the request waited for a pool thread instead of proceeding. The addendum's
  "a background pre-read on the reader pool blocks unrelated new requests" matches this.
- The pool was busy (addendum: "read wait ~940 ms", 8-16 threads in ZFS waits), consistent with the queue
  saturation above; how many pool threads were busy, and whether `fetch_threads` was 1, is not observable from
  the code.
- The watchdog fired at 60 s because the allowance did not recognise the slow disk: the ~4.3 MiB/s read is
  below the 16/s "busy" threshold, and the state-D threads were not a signal the watchdog reads. So the engine
  aborted a request that was only waiting for a slow drive.

### 1.4 Why the gate in step 2 is sound (proven)

`best_tokens` (session_dir.cpp:866-874) matches over exactly the set `fetch_run` selects from - `entries_` via
`match`, `jobs_` and `writing_img_` via `match_image` - and reads nothing (the index and the images' tokens
only). `fetch_run` only ever picks an entry/job whose match `t` is `> beat` (session_dir.cpp:1090-1094,
1102-1112), so `best_tokens(ids) > beat` is true exactly when `fetch_run` would do work, and false when
`fetch_run` would return false at 1139. Gating steps 3-5 on `best_tokens(ids32, req_imgs, want_cvec) > beat`
therefore skips the queue wait and the read for a request that needs no saved conversation, and changes
nothing for one that does. `best_tokens` is already used to decide where a request goes (generate.cpp:19974),
so this is the same predicate, not a new one.

## 2. What step 2 changes

Two changes, both in QFN, both pinned by CPU tests (section 3). Line numbers below are in the current tree (after
both changes); section 1's line numbers are the base commit's, which the changes shift by ~24 lines at the fetch
site.

### 2a. A request that needs no saved conversation never waits for the folder's I/O

The fetch site (generate.cpp:24319, `if (sdir && o.prompt_cache > 0)`) used to run the F10 pre-read take and the
inline `fetch` for every request. For a new chat that matches no saved conversation, `fetch_run` returns false
without reading a file (session_dir.cpp:1139), but the request still blocked on `job->wait()` behind the reader
pool's queue and on `mu_` around the folder's slow filesystem work (section 1.3).

The change hoists the beat and gates the whole F10 block on it (generate.cpp:24327-24328):

```cpp
const int64_t beat = std::max({resume, slot_tokens, held_best.tokens});
if (sdir->best_tokens(ids32, req_imgs, want_cvec) > beat) {
    ... take_fetch_job / job->wait() / sdir->fetch(...) ...
}
```

`best_tokens` is the same in-memory match `fetch_run` selects from and reads nothing (section 1.4), so
`best_tokens > beat` is true exactly when `fetch_run` would do work. A new chat (`best_tokens == 0 <= beat`)
skips the queue wait and the read entirely; a returning conversation (`best_tokens > beat`) still fetches. The
`fetch` call now passes the hoisted `beat` (generate.cpp:24349) instead of recomputing `std::max(...)`.

Pinned by `session_dir_test`'s new "gate" block (5 checks): a new chat's `best_tokens == 0` and `fetch` returns
nothing; a returning conversation matches and `fetch` below its beat returns it; `fetch` at `beat ==
best_tokens` returns nothing.

### 2b. The watchdog reads state-D threads, not just the tier counters

The file-tier allowance (#1407) refreshed `active_ms` only when the tier's activity counter moved by 16 or more
in a second (progress.hpp:148) - 16 major faults or MiB read. A drive reading a saved conversation back at the
incident's ~4.3 MiB/s never moved the counter that far, so the allowance expired 10 s after the last "busy"
second and the watchdog fired at the 60 s limit even though the disk was moving bytes (section 1.3).

The change adds a `d_threads` field to `WatchdogSample` (progress.hpp:118) - the engine's threads in state D
(uninterruptible sleep, almost always a disk wait), the same count `disk_wait_threads()` prints for the stall
report - and `tick()` now treats a thread in D like tier activity (progress.hpp:148):

```cpp
if (s.activity >= activity + 16 || s.d_threads > 0) active_ms = s.now_ms;
```

So a slow drive holding threads in D keeps the IO allowance alive (NoteSlow once, then Keep), while the `io_ms`
window still bounds it and `Fire` happens at `io_limit_ms`. A real hang (no D threads, tier quiet) still fires at
the limit. `generate.cpp` adds `disk_wait_thread_count()` (generate.cpp:2070, the same count
`disk_wait_threads()` prints, 0 where `/proc` is unavailable) and feeds it into the serve watchdog's sample
(generate.cpp:15481).

Pinned by `watchdog_test`'s new block: 8 threads in D at ~4 MiB/s (below the 16/s busy threshold) are NoteSlow
once then Keep to the allowance's end, and Fire at the end; the existing no-D-threads tests still pass.

## 3. Tests run and their results

All CPU-only, run one at a time with `CUDA_VISIBLE_DEVICES=` hidden, per the plan's "no GPU runs". No engine was
run; the sm_75 engine was compiled but not launched.

### 3.1 session_dir_test (pins 2a)

Built standalone (no CMake configure needed), workdir `engines/qfn`:

```
g++ -std=c++20 -Iinclude -O1 src/core/session_dir_test.cpp src/core/session_dir.cpp src/core/session_log.cpp \
    src/core/conversation_file.cpp -pthread -o <worktree>/scratch/session_dir_test
```

Run: `CUDA_VISIBLE_DEVICES= TMPDIR=<worktree>/scratch/tmp nice -n 19 <worktree>/scratch/session_dir_test`
(`TMPDIR` under `scratch/` because the tests use `fs::temp_directory_path()`).
Result: `session_dir_test: 191 checks passed` - 186 before the gate block, the 5 new gate checks are the delta.

### 3.2 watchdog_test (pins 2b)

Header-only (`progress.hpp`). Built standalone, workdir `engines/qfn`:

```
g++ -std=c++20 -Iinclude tests/core/watchdog_test.cpp -pthread -o <worktree>/scratch/watchdog_test
```

Run: `CUDA_VISIBLE_DEVICES= nice -n 19 <worktree>/scratch/watchdog_test`.
Result: `watchdog_test: ok` - all checks, including the new D-threads block.

### 3.3 generate.cpp compiles

`g++ -fsyntax-only -std=c++20 -DSTRATA_VERSION='"0.1.49.2"' -Iinclude -I/usr/local/cuda-13.1/include \
    src/program/generate.cpp` -> rc=0 (`STRATA_VERSION` is the only build-time define it needs beyond the include
paths; CMakeLists.txt:33).

### 3.4 Full sm_75 engine build

`/opt/llm/saguaro/.venv/bin/python tools/build.py scratch/build-t4 --arch 75` ->
`engine compiled: scratch/build-t4/qfn/saguaro-qfn` (7:43 min; llama.cpp fetched at the pin 3cf03257). The build
log's only warnings in the changed files are pre-existing: an `unused variable 'w'` in generate.cpp's batch-timing
code (present in the base commit at line 19008) and two `-Wmissing-field-initializers` in conversation_file.cpp.
No new warnings or errors from the two changes.

## 4. Other engines with the same watchdog (plan: "list other engines with the same watchdog in the report")

The same "no progress for N s during a request" watchdog (issue #29's shape) exists outside QFN; this plan
changes QFN only:

- `src/program/generate.cpp:625` - the main strata engine's serve watchdog ("saguaro serve: no progress for %d
  s during a request (%s %lld)").
- `src/ik2/ik2_main.cu:8712,8715` - ik2's serve watchdog ("saguaro ik2 serve: no progress for %d s during a
  request, stuck in %s").
- `src/ds4/ds4_main.cpp:862` - ds4's serve watchdog ("saguaro ds4 serve: no progress for %d s during a request").

These carry the same 60 s limit and the same file-tier allowance shape; they would need the same two changes
(a fetch-site gate where they have a session directory, and the `d_threads` signal) to get the same fix. They
are listed, not changed, per the plan's "QFN only".

## 5. GPU work left to the manager

This plan ran no GPU work of any kind (no card test, no engine run, no nvidia-smi, no CUDA/HIP test binary). The
sm_75 engine binary was compiled (`scratch/build-t4/qfn/saguaro-qfn`) but never launched. Left to the manager:

1. **First card launch of the sm_75 binary** - confirm the engine starts and serves on a real card (the build is
   the only gate this plan could run).
2. **The incident's scenario on slow storage** - run `--session-dir` on a slow pool (the incident's ZFS HDD,
   ~4 MiB/s) with a large saved conversation, then send new 56-58 token chats. Before the fix these hung and the
   watchdog fired; after 2a the new chats should not wait for the folder's I/O, and after 2b the watchdog should
   not fire while the disk is moving bytes (threads in D).
3. **Watchdog soak** - exercise `SAGUARO_WATCHDOG_S` / `SAGUARO_WATCHDOG_IO_S` (the 60 s limit and the IO
   allowance) under a real slow-disk read, to confirm the `d_threads` signal holds the allowance without masking
   a real hang.
4. **The other engines** (section 4) - if the same fix is wanted there, the same two changes and the same CPU
   tests would need porting, then a card test.