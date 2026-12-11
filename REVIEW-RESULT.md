# REVIEW-RESULT-stall-disk-wait

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 303dcafa5e..HEAD` (4 commits: step 1 analysis, step 2a fetch-site gate, step 2b watchdog
D-thread signal, report) against PLAN-stall-disk-wait.md (with its 12-10 20:22 addendum) and
REPORT-stall-disk-wait.md. QFN only. No GPU of any kind was run for this review: the two CPU test modules the
plan names were built and run with `CUDA_VISIBLE_DEVICES=` hidden, plus a `-fsyntax-only` compile of
generate.cpp. GPU work is left to the manager (listed at the end).

## What was verified

- **Step 2a gate is sound in the safe direction.** `best_tokens` (engines/qfn/src/core/session_dir.cpp:866)
  is the max of the same `match`/`match_image` over the same sets `fetch_run` selects from (entries_, jobs_,
  writing_img_), and reads nothing. `fetch_run` only takes an entry/job whose match `t > beat`
  (session_dir.cpp:1090-1094, 1102-1112), so `best_tokens <= beat` is exactly when `fetch_run` would do no
  work. The gate (engines/qfn/src/program/generate.cpp:24327-24328) can only over-admit (let a request through
  when fetch does nothing — e.g. a refused entry or a writer-held image that `best_tokens` still counts), never
  under-admit. A new chat (`best_tokens == 0 <= beat`) skips the reader-pool queue wait and the read; a
  returning conversation still fetches. The hoisted `beat` (generate.cpp:24327) is the same value the base
  computed inline at the `fetch` call, now passed at generate.cpp:24349.
- **Feature OFF is unchanged.** The whole gate block sits inside `if (sdir && o.prompt_cache > 0)`
  (generate.cpp:24319); with no `--session-dir` the path is byte-identical to the base.
- **No lock nesting / no leak from skipping the job.** `best_tokens`, `take_fetch_job` and `fetch` each take
  `mu_` sequentially, never nested; `fetch_run` releases `mu_` during `read_file`. A job the gate skips stays
  unclaimed, is settled by a pool thread, and lands in the bounded `fetch_ready_` (cap 32, oldest dropped,
  session_dir.cpp:995-999) — no unbounded growth.
- **Step 2b signal is the same count the stall report prints.** `disk_wait_thread_count()`
  (generate.cpp:2070) uses the identical `rfind(')')` / `line[rp+2] != 'D'` parse as `disk_wait_threads()`
  (generate.cpp:2123), returns 0 off Linux, and is fed into the serve watchdog's sample
  (generate.cpp:15481).
- **Generated file untouched.** `serve/qfn_engine.py` is not in the diff; the change is in
  `engines/qfn/src/program/generate.cpp` only.
- **Tests really exercise the change.** `session_dir_test`'s new gate block (session_dir_test.cpp:1174) pins
  the contract the gate relies on (new chat `best_tokens == 0` + `fetch` returns nothing; returning
  conversation matches and `fetch` below its beat returns it; `fetch` at `beat == best_tokens` returns
  nothing). `watchdog_test`'s new block (watchdog_test.cpp:78) pins that 8 threads in D at ~4 MiB/s (below the
  16/s busy threshold) are NoteSlow once then Keep to the allowance's end, and Fire at the end.
- **No paths outside the repo, no secrets** in the diff.

## Findings by severity

### MEDIUM — the D-thread signal alone delays a real hang's abort from 60 s to the IO allowance (600 s default)

`engines/qfn/include/strata/core/progress.hpp:148`:

```cpp
if (s.activity >= activity + 16 || s.d_threads > 0) active_ms = s.now_ms;
```

The plan (step 2) asks the watchdog to "tell a disk wait that is moving bytes (/proc/self/io read_bytes
growing, threads in D) from a hang: ... do not abort while bytes move; **a real hang still aborts at 60 s**."
The implementation treats *any* thread in state D as "moving bytes" and refreshes `active_ms` every tick, so
the 10 s activity window (progress.hpp:149) never expires and the IO allowance runs to its full
`io_limit_ms` — `limit * 10` = **600 s** by default (generate.cpp:15469) — before `Fire`.

A genuinely hung disk (threads piled in D on a dead NFS/ZFS mount, `read_bytes` flat) is exactly the case the
plan says must still abort at 60 s, but here it aborts at 600 s instead. The incident's own signature was
"8 of 85 threads in state D in ZFS waits," so D threads are present in both the slow-disk case (fix wanted)
and the hung-disk case (abort wanted); `d_threads > 0` alone cannot tell them apart. The report acknowledges
the narrower reading ("a real hang (no D threads, tier quiet) still fires at the limit", REPORT §2b), but the
plan's wording is broader.

This is bounded (the IO window still fires) and the fix does achieve the plan's primary goal (a slow drive
moving bytes is no longer aborted), so it is not FIX-FIRST — but it is a real deviation worth closing. The
plan already names the missing signal: `file_tier_activity()` on Linux sums `read_bytes` from `/proc/self/io`
(generate.cpp:2040-2043), so requiring *some* byte movement alongside the D threads distinguishes the two
cases with a one-line change, e.g.:

```cpp
if (s.activity >= activity + 16 || (s.d_threads > 0 && s.activity > activity)) active_ms = s.now_ms;
```

(a hung disk's `read_bytes` does not advance, so `s.activity > activity` is false and the 60 s limit stands;
the incident's ~4 MiB/s drive does advance it). Alternatively, document the deviation in the report and the
`tick` comment.

### NIT — the NoteSlow line names only the file tier, but now also fires for D threads

`engines/qfn/src/program/generate.cpp:15507`:

```
"saguaro serve: no step finished for %d s, but the file tier is still being read (slow storage or low RAM): ..."
```

With step 2b, `NoteSlow` can now be reached with the tier counters below the busy threshold and the allowance
held purely by `d_threads > 0` — the message then says "the file tier is still being read" when it is threads
in D that hold it. The plan asked to "log it"; it is logged, but the text is slightly misleading for the new
cause. Suggest mentioning the disk wait (e.g. "... the file tier is still being read or threads are waiting on
the disk ...").

### LOW — the serve loop's gate itself is not directly exercised by a CPU test

The gate condition `if (sdir->best_tokens(ids32, req_imgs, want_cvec) > beat)` (generate.cpp:24328) is pinned
only through its contract in `session_dir_test` (session_dir_test.cpp:1174), not through the serve loop. The
gate is a one-line comparison on an already-tested predicate and the surrounding block is unchanged, so the
risk is low; a serve-loop-level test would be stronger but is not warranted for this change.

## Pre-existing flake observed (not a finding against this change)

The first `session_dir_test` run printed one `FAIL: cap: an append crossing the cap evicts the least recently
used conversation` (session_dir_test.cpp:846); five subsequent runs (and the run that produced the reported
"191 checks passed") all passed. That check is LRU/mtime-ordering dependent and the diff touches no
cap/eviction logic, so it is a pre-existing flake unrelated to step 2a/2b. Noted for the manager's awareness.

## Test results (this review, CPU-only)

- `session_dir_test` (built standalone, `CUDA_VISIBLE_DEVICES=` hidden, `TMPDIR` under scratch/):
  **191 checks passed** (186 base + the 5 new gate checks). One transient pre-existing cap/LRU FAIL on the
  first run, clean on 5 reruns.
- `watchdog_test` (header-only, `CUDA_VISIBLE_DEVICES=` hidden): **ok**, including the new D-threads block;
  3 reruns clean.
- `generate.cpp` `-fsyntax-only -std=c++20 -DSTRATA_VERSION='"0.1.49.2"'`: **rc=0, 0 errors**, no warnings on
  the changed code. (Full sm_75 build not re-run here; the report's build claim stands.)

## GPU work left to the manager (none run here)

Per the report §5, no GPU of any kind was run for this plan or this review. Left to the manager:

1. **First card launch of the sm_75 binary** (`scratch/build-t4/qfn/saguaro-qfn`) — confirm it starts and
   serves on a real card.
2. **The incident's scenario on slow storage** — `--session-dir` on a slow pool (~4 MiB/s) with a large saved
   conversation, then new 56-58 token chats: after 2a the new chats should not wait for the folder's I/O, and
   after 2b the watchdog should not fire while the disk is moving bytes.
3. **Watchdog soak** — exercise `SAGUARO_WATCHDOG_S` / `SAGUARO_WATCHDOG_IO_S` under a real slow-disk read to
   confirm the `d_threads` signal holds the allowance without masking a real hang (this is also where the
   MEDIUM finding above would be observed).
4. **The other engines carrying the same watchdog** (listed in REPORT §4, not changed here):
   `src/program/generate.cpp:625`, `src/ik2/ik2_main.cu:8712,8715`, `src/ds4/ds4_main.cpp:862` — if the same
   fix is wanted there, the same two changes and CPU tests would need porting, then a card test.