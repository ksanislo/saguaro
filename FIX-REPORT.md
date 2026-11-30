# FIX-REPORT - addressing REVIEW-RESULT.md, 2nd pass (S7, MiniMax parks/restores off the serve thread)

The one FIX-FIRST finding (H1, the `park_jobs` data race) is fixed, and the MEDIUM that shares its root
cause (M1, the per-Dev CUDA events/streams) is fixed with it; both cheap nits (L1, L2) are fixed in code.
M2 is environment-bound (no GPU on this box) and is recorded, as in the first round. Each fix is its own
commit, on top of the review's baseline `871328f44`.

Commits (newest first):

| commit | finding | file(s) |
|--------|---------|---------|
| `0118eed75` | H1 / M1 / L1 (report) | `REPORT-s7-mm3-park-offthread.md` |
| `c7cbf13d3` | L2 | `src/mm3/mm3_main.cpp` |
| `7f2774f3f` | L1 | `src/mm3/mm3_main.cpp` |
| `dd8d0e172` | M1 | `src/mm3/mm3_model.cu` |
| `b634d11f1` | H1 | `src/mm3/mm3_model.cu` |

## H1 (HIGH, FIX-FIRST) - `park_jobs` raced between the serve thread and the park workers - FIXED

`src/mm3/mm3_model.cu`: `ParkJob::live` is a `std::atomic<bool>` and it is the **last** word written at
both ends of a job's life, exactly the review's second option:

- `park_begin` (serve thread) scans the slots with acquire loads, fills `n` / `dst` / `bytes` / `plans`,
  records the gate, and only then stores `live = true` (release) - a CUDA failure before that leaves the
  slot nobody's (`bail` just drops the plans).
- `park_end` (worker, from the write lambda) empties `n` / `dst` / `bytes` / `plans` first and stores
  `live = false` (release) **last**.

So the window the review described - `park_begin` taking a slot whose `park_end` had set `live = false`
but had not finished clearing, then having its fresh `plans` wiped to `n = 0` / `dst = nullptr` beside it,
`park_capture` copying nothing and `park_write` writing `j.bytes` stale or 0 into the `.bin` that
`commit()` stores - is closed: a slot reads free to the scan only once it is wholly empty, and
`park_end`'s field writes happen-before the next `park_begin`'s read of the slot (release store /
acquire load). The three job-validity checks (`park_capture` / `park_write` / `park_end`) read `live`
with acquire too. `ParkJob` gained a move constructor (the atomic makes it non-copyable; only the
vector's first sizing needs it - the slots never move after).

Why the atomic and not a mutex: a lock over the whole `park_*` API would have to be held across
`park_end`'s `cudaStreamSynchronize` (or `park_capture`'s gate wait) to be worth anything, which puts
the serve thread back to waiting for a copy - the very thing this branch moved off it. The only word two
threads ever touch about a job is `live`: `park_begin` is serve-thread-only, and a job's fields are read
by exactly one worker, reached through `ParkQueue`'s mutex (which already orders the handoff). A comment
at the struct says this. No protocol line, file byte, or `mm3_main.cpp` call changed.

Not pinned by a runnable test here: `park_*` is CUDA-only (`mm3_model.cu`), and this box has no GPU -
see M2. The review's own card test (a park/restore beside a decoding chat, `SAGUARO_MM3_PARK_MB` small,
several conversations) is what exercises it; the fix is compile-verified for sm_75.

## M1 (MEDIUM) - the per-Dev CUDA events/streams were shared across threads - FIXED

Same root cause, same file. `park_s` / `park_gate` / `park_done` move off `Dev` into `ParkJob` as
per-device vectors (`ParkJob::park_s`, `gate`, `done`, `mm3_model.cu:511-512`): one entry per GPU, made
at the slot's first park and kept for the next, so still no CUDA object is created per park. Now:

- the serve thread (`park_begin`) touches only `d.s` - its own decode queue - recording the *job's* gate
  on it;
- one worker owns the job's stream and both its events end to end (`park_capture` waits the gate,
  enqueues the D2H on the job's stream, records and waits the job's `done`; `park_end` synchronizes the
  job's stream);
- two parks in flight beside a decoding chat share no event handle, and one job's stream sync no longer
  drains another job's copies - the coupling the review noted is gone, not just the race.

`~Impl` destroys each slot's stream and events per device, in the loop where it destroyed the GPU's
before (`mm3_model.cu:1278-1291`); `SlotStore::finish()` has already drained every park by then, as the
report's host-memory bullet says. The bytes a park writes are unchanged (same gate semantics: the gate
is recorded at the same point in `d.s`'s queue; a job's `done` covers exactly its own copies).

## L1 (LOW / NIT) - `SlotStore` member order was a latent UAF if `finish()` is bypassed - FIXED

`src/mm3/mm3_main.cpp`: the members are now `pool`, `parks`, `queue` (was `pool`, `queue`, `parks`).
Members destruct in reverse, so `~ParkQueue` - which joins the park threads, and whose `stop()` drains
their queues, running the copy/write lambdas that hold a raw `Park*` and use `pool` and `fmt` - now runs
while all of those are still alive. Normal runs are unaffected (`finish()` still flushes, reaps and
erases `parks` first); the order is the review's cheap half of the fix, and a comment at the members
says why it is load-bearing.

## L2 (LOW / NIT) - `load()`'s parking-conversation loop dereferenced `toks(pool)` unchecked - FIXED

`src/mm3/mm3_main.cpp`: the loop now does `if (t == nullptr) continue;`, the same guard `save()`'s
duplicate-park check makes. Unreachable today (a park in the map holds a valid lease), but the two loops
that read a parking conversation's tokens now read alike.

## M2 (MEDIUM) - the CUDA park path is exercised by no runnable test here - NOT FIXABLE IN THIS WORKTREE

No GPU (and no ROCm) on this box, so the gate, the one wait, the D2H on the job's stream and the
byte-equality vs `state_save` stay review + compile evidence, as the review itself accepts ("acceptable
per the plan"). What was re-done after these fixes, which *do* touch `mm3_model.cu` this time:

- `ninja maya-mm3` for CUDA sm_75 in a NEW dir `scratch/c-sm75` (same configure line as `b-sm75`:
  `-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON`): 60/60 steps, no errors,
  `scratch/build-sm75-c.log`; `build.ninja` passes `compute_75,code=[compute_75,sm_75]` (161 CUDA
  compiles).
- `tools/check_hip_compat.py` re-run: still passes ("every CUDA name and header ... has a mapping, and
  no inline PTX") - the fix uses only CUDA calls already in these files (`cudaStreamCreateWithFlags`,
  `cudaEventCreateWithFlags`, `cudaEventRecord`, `cudaEventSynchronize`, `cudaStreamWaitEvent`,
  `cudaMemcpyAsync`, `cudaStreamSynchronize`, `cudaStreamDestroy`, `cudaEventDestroy`).
  `tools/hip_syntax_check.py` still needs a ROCm install this box does not have, so the HIP compile
  stays the ROCm box's job (report open question 1).

The manager's card test remains the thing that closes H1/M1/M2 together; the review's recipe (a
park/restore beside a decoding chat, `SAGUARO_MM3_PARK_MB` small, several conversations, ideally
`--parallel`) is exactly the interleaving this round fixed.

## Tests run (the plan's modules, one at a time, `ctest --test-dir scratch/c-sm75 -R '^<name>$'`)

`mm3_park_test` Passed, `mm3_slots_test` Passed, `mm3_lane_plan_test` Passed, `mm3_kv_host_growth_test`
Passed, `mm3_sampler_test` Passed (40.5 s). `mm3_lane_test` not run (SIGILL on this AVX2-less box; its
sources are untouched); GPU tests not run (no GPU). `serve/` is untouched (`git diff 998bbb4d5..HEAD --
serve/` is empty), so `serve/qfn_engine.py` owes no re-extract. Everything stayed inside the worktree;
the new build dir and the logs are under `scratch/` (`c-sm75/`, `cfg-c-sm75.log`, `build-sm75-c.log`,
`build-h1-cu.log`, `build-m1-cu.log`, `build-l12-main.log`, `build-l2-main.log`, `build-tests-c.log`).
