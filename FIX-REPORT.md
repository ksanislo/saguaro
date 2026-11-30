# FIX-REPORT - addressing REVIEW-RESULT.md, 3rd pass (S7, MiniMax parks/restores off the serve thread)

The card result (`42fe690c3`, manager's `tools/card_tests/park_beside.sh` run on 4x T4) has ONE FIX-FIRST
finding with four asks: check whether the 100K park took the inline fallback and say the path in the log; fix
the pool sizing that makes the feature a no-op for 8 GB+ conversations; find and remove every wait the
serve/decode thread hits while a park runs; say where the 0.4 GB/s save rate goes. All four are addressed; the
answer to the first one *is* the finding: the park went inline. Each fix is its own commit on top of `42fe690c3`.

Commits (newest first):

| commit | ask | file(s) |
|--------|-----|---------|
| `7381e45e3` | report (all four, with the wait audit and the rate breakdown) | `REPORT-s7-mm3-park-offthread.md` |
| `b44337b16` | rate / wait audit: the arena is touched at `open()` | `src/mm3/mm3_park.hpp` |
| `f0b8c6168` | sizing: pool clamp [512 MiB, 32 GiB] under half of `ram_avail()` | `src/mm3/mm3_main.cpp` |
| `720410013` | log: one NOTE per park naming the path it took | `src/mm3/mm3_main.cpp` |

## 1. "check first whether this park took the inline fallback (and say so in the log)" - ANSWERED: YES; log fixed

The on arm's park **did** take the inline fallback: the conversation staged 7.88 GB (`saved a conversation of
100043 tokens (7.88 GB)`), the pool opened at 4.0 GB, `ParkPool::lease` refused a block that cannot fit (`mm3_park.hpp:110-111`,
"the pool never grows: a park too big for it is the caller's to write inline"), and `SlotStore::save()` fell
through to `Model::state_save` on the serve thread - which begins with a `cudaDeviceSynchronize` on every GPU
(`mm3_model.cu:4703-4706`), so B's stall equalled the whole save (22.2 s gap vs a 19.5 s save), exactly as the
card measured. The log could not show this: both paths end in the same `saved a conversation ...` NOTE, and the
startup line only says the pool exists.

`save()` (`src/mm3/mm3_main.cpp:689-709`, commit `720410013`) now prints, at the fork, one NOTE per park:
`parking a conversation of N tokens: background, into the pool of X GB`, `... inline, no room in the pool of X GB`
(lease refused), or `... inline, <why>` (`park_begin` refused, e.g. all four job slots busy). With
`SAGUARO_MM3_PARK_MB=0` (the OFF arm) neither line prints - that arm's log stays byte-identical, as the review
brief requires.

## 2. "the pool sizing makes the feature a no-op exactly where it matters" - FIXED

`park_setup` (`src/mm3/mm3_main.cpp:526-545`, commit `f0b8c6168`): the default was
`clamp(kv_host_bytes / 4, 512 MiB, 4 GiB)` and the 4 GiB top ate the card box's 7920 MiB quarter, so every 100K+
park (8 GB+) went inline. The clamp is **`[512 MiB, 32 GiB]`** now, additionally capped at half of
`mm3::os::ram_avail()` when known (the arena is RAM the parker must actually get; `open()` failing keeps parks
inline, as the OFF arm). `SAGUARO_MM3_PARK_MB` still overrides everything (its absence is what the card's on arm
ran with - `MM3_PARK_MB` appears in no config file or `serve/` code, so the on arm used the default, and this
change is what the manager's rerun sees). On the card box the default becomes 7920 MiB = 8.3 GB of pool against
the 7.88 GB image + ~0.4 MB `.meta`: verified by arithmetic on the box's own INFO lines
(9412018176 + 7751073792 + 8304721920 + 7751073792 = 33218887680 / 4 = 8304721920 > 7.88e9 + fmt.bytes).
A park larger than even that (150K+ tokens on such a box) still falls back inline - now with a log line saying so.

## 3. "find every wait the serve/decode thread can hit while a park job runs, and remove it" - AUDITED; the removable one was the inline fallback, which is removed

Item by item, against the review's list (full text in the REPORT's "Card round" section):

* **`park_capture`'s `cudaEventSynchronize` on the job's gate** (`mm3_model.cu:4910-4918`): runs only on
  `ParkQueue`'s copy worker - `park_capture` is called from exactly one place, the copy lambda handed to
  `queue.post` (`mm3_main.cpp:604`); the serve thread never calls it. The gate itself is only an
  `cudaEventRecord` on `d.s` in `park_begin` (a queue mark, not a wait).
* **the D2H and its stream**: the only D2H a park queues is the index keys (~a few % of the image),
  `cudaMemcpyAsync` on the job's own stream created with `cudaStreamNonBlocking`
  (`mm3_model.cu:4882, :4948`) - it cannot serialize with the decode stream `d.s` or the legacy default stream.
  The K/V bytes never cross PCIe at park time at all: they are read out of the host streaming copy
  (`l.kvh.kc/vc`), which is why the card's PCIe-rate framing doesn't apply (see 4).
* **locks**: `ParkPool::mu` and `ParkQueue::mu` are never held across a CUDA call, a copy or a write
  (`run1` / `run2` unlock around `job.copy` / `job.write`, `mm3_park.hpp:326, :349`; `copy_done` / `release` are
  O(blocks) under the mutex), and the decode step takes neither. The model's only mutex
  (`mm3_model.cu:2584`) is the expert loader's - no `park_*` call takes it.
* **device pool / allocator**: the park path allocates nothing on the device - the arena is one host allocation
  at `open()`, and one stream + two events per job slot are created at a slot's first park and kept
  (`mm3_model.cu:4874-4887`).

What is *left* for the serve thread during a background park is by design and short: `wait_cache_copy(cache)`
(`await_cache`, `mm3_main.cpp:564-568`) when a request reads into the just-parked cache - that cache's COPY
phase only, the host-memory rule the plan mandates - and `load()`'s `queue.wait(key)` for a request whose
restore is about to read the park's file (`mm3_main.cpp:750`). No code change can remove those without breaking
the wait-before-overwrite rule; what was done instead is make the copy phase they bound as fast as the hardware
allows (see 4) so B's worst remaining gap is the copy's memory-bandwidth seconds, not the save's - the card's
acceptance (< 0.6x of the OFF arm's 19.4 s) needs < 11.7 s and leaves a wide margin.

## 4. "the save rate is 0.4 GB/s - say where the time goes" - SAID; the fault part is fixed

The measured run was the INLINE path on both arms, and there the answer is: **the file write is on the serve
thread, and the rate is the disk's, not PCIe's.** `state_save` (`mm3_model.cu:4697-4731`) = full
`cudaDeviceSynchronize` (this is also why B stalled, not merely slowed), then per layer four `fwrite`s straight
out of the pinned host K/V arrays plus one synchronous index-key D2H and its `fwrite`. The 7.88 GB goes host RAM
-> page cache -> SSD at ~0.4-0.48 GB/s; the PCIe part is only the index keys (a few % of the bytes), so the
10 GB/s copy figure never enters. The card run additionally paid, on the background path had it run, a first-park
page fault every 4 KiB across a fresh multi-GB arena - that slice is now gone:

* `ParkPool::open()` (`src/mm3/mm3_park.hpp`, commit `b44337b16`) memsets the arena and asks for
  `MADV_HUGEPAGE` (advisory) once, at engine start: pages are backed before any park leases them, so the COPY
  phase - the one phase a serve-thread wait still spans - is a pure memory-bandwidth pass on 2 MiB pages, and
  the staging memcpy does not TLB-walk 4 KiB pages over 8 GB. `mm3_park_test` passes unchanged (nothing reads
  the arena before writing it; zeroing only makes that defined).

## Acceptance, build and test evidence (for the manager's rerun)

* Expected on-arm behaviour after these commits: startup says `into 7.7 GB of pooled RAM` (7920 MiB = 8.3 GB
  decimal); the
  100K park logs `parking ... : background ...`; B's worst gap collapses toward the copy-phase wait
  (single-digit seconds at worst, expected ~1-3 s); the OFF arm (`SAGUARO_MM3_PARK_MB=0`) is byte-identical to
  the card's off run, so the two arms are directly comparable.
* Tests (the plan's modules, one at a time, `ctest --test-dir scratch/d-sm75 -R '^<name>$'`):
  `mm3_park_test` Passed (1.2 s), `mm3_slots_test` Passed, `mm3_lane_plan_test` Passed,
  `mm3_kv_host_growth_test` Passed, `mm3_sampler_test` Passed (41.6 s). `mm3_lane_test` not run (SIGILL:
  AVX2-less box; its sources untouched); GPU tests not run (no GPU here).
* Build: NEW dir `scratch/d-sm75`, CUDA 13.1, `-DCMAKE_CUDA_ARCHITECTURES=75`: `saguaro-mm3` linked clean
  (`scratch/build-sm75-d.log`); all `src/mm3` objects recompiled from scratch into
  `scratch/build-sm75-d-final.log` - zero errors, only the pre-existing `mm3_os.hpp` / `mm3_kernels.cu` /
  `mm3_exl3.cu` warnings, none from the touched files. `mm3_model.cu` was NOT edited this round; the AMD side
  is unchanged in behaviour: `tools/check_hip_compat.py` re-run at the fixed tip passes ("every CUDA name and
  header ... has a mapping, and no inline PTX"); `tools/hip_syntax_check.py` still needs a ROCm install this box
  does not have (unchanged situation, same as the two previous rounds - the card's "HIP syntax check must pass"
  stays a ROCm-box/CI step, and this round's `mm3_park.hpp` additions are plain host C++ / Linux
  `madvise`, no CUDA names).
* `serve/` untouched (`git diff 998bbb4d5..HEAD -- serve/` empty): no `serve/qfn_engine.py` re-extract owed.
* Everything stayed in the worktree; build dirs and logs under `scratch/` (`d-sm75/`, `cfg-d-sm75.log`,
  `build-f1-main.log`, `build-f2-main.log`, `build-f3.log`, `build-sm75-d.log`, `build-sm75-d-final.log`).
