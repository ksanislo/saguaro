# S7 review (local agent, read-only, round 3 - the tip after the card round) - MERGE-WITH-NITS

MERGE-WITH-NITS

Reviewed `git diff 998bbb4d5..HEAD` (da4d8c995) against PLAN-s7-mm3-park-offthread.md and
REPORT-s7-mm3-park-offthread.md. Files: src/mm3/{mm3_park.hpp,mm3_meta.hpp,mm3_model.cu/.hpp,mm3_main.cpp},
tests/mm3_park_test.cpp, CMakeLists.txt, docs/DIVERGENCE.md, the reports and the checked-in card logs.
No MEDIUM or above; round 1/2's findings (the .meta offset, the job-slot race, the per-job CUDA objects, the
member order, the null-guard, the path notes, the sizing, the touched arena) all hold at the tip.

## What was verified

- **Feature OFF stays byte-identical.** `SAGUARO_MM3_PARK_MB=0` -> `park_setup` returns at mm3_main.cpp:535 and
  `park_on` stays false: `save()`'s park branch is gated at :664, `await_cache` at :564-566 no-ops, the `reap()`
  and `parks` scans (:652, :739-754) are silent no-ops, `finish()` (:570) flushes/stop/close an untouched queue
  without printing. The inline write is the old code: the .meta bytes come from `MetaFmt::image`
  (mm3_meta.hpp:34-46) and are the six writes the base wrote, field for field, and `state_save`/`state_load` swap
  their per-call vectors for the grown-once `ic_scratch`/`tag_scratch` (mm3_model.cu:4708, :4744, :4775) - same
  zero-fill, same bytes, same files. The serve loops' split around `await_cache` (:886-894 solo, :1612-1619
  admit) preserves the base's statement order when the wait no-ops; the re-indent at the `T` print is format only.
- **Locks.** `ParkPool::mu` and `ParkQueue::mu` are never held at the same time and never nested; the queue's
  waits are cv waits; the job bodies run with `queue.mu` unlocked (mm3_park.hpp:326, :349), so no CUDA wait and no
  copy body runs under a mutex, and no `park_*` call takes the model's only mutex (the expert loader's,
  mm3_model.cu:2584). The job-slot handshake is lock-free by design and correct:   `live` is acquire'd/released and
  the last word at both ends (mm3_model.cu:4891 claim-after-plan, :5003 clear-after-empty).
- **Threads and stdout.** The workers print nothing (no printf in mm3_park.hpp or in the park_* functions); every
  NOTE, including a finished park's `saved a conversation`, comes from the serve thread at `reap()`
  (mm3_main.cpp:547-560) - one writer, protocol lines untouched; the ON arm's new `parking ... background/inline`
  and startup lines are additive, and with the pool OFF neither prints.
- **The park protocol's one wait.** `park_capture`'s `cudaEventSynchronize` on the job's gate runs only on the
  copy worker (mm3_model.cu:4912, reached only from the copy lambda at mm3_main.cpp:604-612); the only D2H rides
  the job's own non-blocking stream (:4882, :4948), never `d.s`; the serve thread records the gate on `d.s` and
  waits only `wait_cache_copy(cache)` before rows are written over (admit: save :1614 -> await :1618 -> load
  :1621 -> ctx_fit :1644, so no elastic trim or restore runs under a pending copy of that cache), and
  `load()`'s named `queue.wait` (:750) for a file a restore is about to read.
- **The P125z2 host-memory rule holds.** `copy_pending` is set before the gate is recorded (mm3_main.cpp:668-675),
  `release` refuses while it is set (mm3_park.hpp:159-166) and an unreleased block is by construction never a hole,
  `copy_done` runs only after `park_capture`'s done-event waits (:4958-4966), `reap` frees blocks only of terminal
  jobs, the arena has no free/unregister path at all, `finish()` flushes before `stop()` before `close()` before
  the Model dies, and SlotStore's member order (pool, parks, then queue, mm3_main.cpp:433-438) keeps a skipped
  `finish()`'s destructor drain pointed at a live pool and Parks.
- **Generated file.** `serve/` is not in the range (`git diff --name-only` - no serve or qfn file): the extractor
  owed nothing, as the report says.
- **Tests really exercise it.** `tests/mm3_park_test.cpp` drives the shipped `ParkPool`/`ParkQueue`/`MetaFmt`:
  reuse-at-same-address, cap refusals, alignment, hole merging, release-refused-while-pending with the next park
  getting the other half, per-park waits with faked gates, copy-before-write order, the failed-write report, and
  the .meta bytes with `toks_off() == 24 + ident` (red against the old 32). Ran the plan's modules at HEAD, one at
  a time, in the tip-current scratch/d-sm75 (`ninja -n`: no work): mm3_park_test 1.2 s, mm3_slots_test,
  mm3_lane_plan_test, mm3_kv_host_growth_test pass; mm3_sampler_test 41.1 s; `mm3_lane_test` SIGILLs (exit 132 -
  -mavx2 build, AVX2-less box, and `mm3_cpu.cpp`/`src/kernels/cpu` are untouched by the diff); GPU modules not
  runnable (no GPU, per the plan). `tools/check_hip_compat.py` passes; `hip_syntax_check.py` needs ROCm this box
  lacks, as the report states.
- **Hygiene.** No added line reads or writes a path outside the repo and none carries a secret (the ref/card logs
  from the manager's own evidence commit quote the card box's run paths; nothing credential-shaped). All commits
  per step, code commits touch only src/mm3 + tests + CMake + docs.

## Findings (all Low / nits)

1. **Low - docs/DIVERGENCE.md:307 still says the pool is "clamped to [512 MiB, 4 GiB]"** while the card round moved
   the clamp to [512 MiB, 32 GiB] (mm3_main.cpp:533, and its own comment at :519). The doc that exists precisely to
   record this switch now under-states it; one word to fix.
2. **Low - `Park::toks`'s null guard guards nothing** (mm3_main.cpp:429-430): it returns `(int*)(pool.at(lease) +
   toks_off)`, so a null `at()` yields address `toks_off` - UB by construction and never `nullptr` - and the
   round-2 guards (`t != nullptr`, :658, :745) can never fire. Unreachable today (a parked Park always holds its
   lease until `reap`), but the guard should test `pool.at(lease)` before adding the offset.
3. **Low - `ParkPool::lease`'s fit test `he - off < bytes` (mm3_park.hpp:118) relies on an unenforced
   invariant.** Hole ends are 64-aligned (open's cap, block starts, and both split runs keep that true), so
   `off = roundup(hs) <= he` and the subtraction cannot wrap; but `open(cap)` accepts any cap, and with a
   cap not a multiple of 64 a last hole could give `he < off`, wrap `he - off`, and lease an overlapping or
   past-the-arena block. All real callers pass `mb << 20`; pin it anyway with `if (off >= he || he - off < bytes)`
   or by rounding the cap down at open.
4. **Low - `load()` waits the first matching park, not the longest** (mm3_main.cpp:742-754): `parks` is scanned in
   key order and the loop breaks on the first park whose tokens prefix the request past `from + 256`, so with two
   parks of the same conversation in flight (a 500-token one parked before a 900-token one - `save`'s dup check
   only blocks the shorter) a restore can wait for and commit the shorter file and re-read the rest cold. Correct,
   just not what the wait was for; take the longest match before waiting.
5. **Nit - `Park::toks` reads tokens through a possibly-unaligned `(const int*)`** (mm3_main.cpp:430):
   `img + 24 + ident.size()` need not be 4-aligned; fine on the x86/ARM hosts, formally UB - a memcpy or a byte
   read would close it.
6. **Nit - `ParkQueue::run1`/`run2` call the job bodies without try/catch** (mm3_park.hpp:327, :350): the shipped
   bodies do not throw, but a throw would `std::terminate` the process where the inline path would only fail the
   save; a catch into `e->ok = false` would match the pool's own failure style.
7. **Info - nothing here covers the CUDA side of the park** (mm3_model.cu:4808-4997) or the SlotStore wiring:
   `park_begin/capture/write/end` need a GPU and the serve loops need the model, so the honest coverage is the
   pool/queue/meta unit test plus the manager's card run as acceptance (report open question 1; no ROCm here for
   the HIP syntax check either, and `mm3_model.cu` did change this round).
8. **Info - the pool defaults ON wherever `SAGUARO_MM3_SLOT_DIR` is set** and `ParkPool::open` memsets the whole
   arena at start (mm3_park.hpp:61-67; at least 512 MiB even when `kv_host_bytes` is 0): a deliberate, documented,
   startup-noted cost (~1 s/GB) whose OFF switch is `SAGUARO_MM3_PARK_MB=0`; the OFF arm stays byte-identical as
   verified above.
