# Code review - M2 mm3 saves (branch saguaro/q1-m2-mm3-saves, 9637c63de..HEAD)

MERGE-WITH-NITS

Reviewed `git diff 9637c63de552ad06494e9248d01445403a515bdf..HEAD` (5 commits: 9170db947 ref,
441d8b6d6 gate header, 990513daf mm3_model.cu, b27f8d2b6 serve/docs, 4c99cc698 report) against
PLAN-m2-mm3-saves.md and REPORT-m2-mm3-saves.md. No code edited. CPU-only tests run, one at a time;
no GPU touched; everything stayed in the worktree.

## Medium

1. **The park's staging arena is pageable host memory, but the resident park now DMAs into it.**
   `ParkPool::open` allocates the arena with plain `new uint8_t[cap]` (src/mm3/mm3_park.hpp:61) -
   no `cudaHostRegister`/`cudaHostAlloc` anywhere in mm3_park.hpp (the experts pool registers its
   pool, mm3_model.cu:441-450; the park pool never did because its fills were host `std::memcpy`,
   mm3_model.cu:5325-5335). For the resident layout park_capture enqueues
   `cudaMemcpyAsync(..., cudaMemcpyDeviceToHost, j.park_s[di])` into that pageable buffer
   (mm3_model.cu:5344-5345). On CUDA (and HIP), async copies involving pageable host memory are
   effectively host-synchronous per call and cannot reliably overlap with concurrent device work -
   so the "resident rows ride out on the park's stream" path is correct but may be no faster than
   the old inline path, and a big resident park can hold its pool block pending longer
   (`wait_cache_copy` at mm3_main.cpp:568-572 then charges it to the returning request).
   Not a correctness bug - the done-event wait (mm3_model.cu:5359, 5368-5376) and the
   copy_pending/copy_done protocol still guarantee no block is reused while a copy writes it, and
   the serve thread is never the one copying, so decode keeps running. Flagged for the manager's
   card test 4 (tok/s during a resident park, `--parallel 2`): if the park measurably costs the
   others, the fix is registering the arena like the experts pool (`pool_register`,
   mm3_model.cu:447), not restructuring the flow.

## Low / nits

2. **CMakeLists.txt:263-265 - gratuitous re-indent of three unrelated lines.** The commit 441d8b6d6
   re-indents the existing `hy4_plan_test` block from 2 to 3 spaces while adding the new entry.
   Functionally inert, but it is diff noise in the exact file/region where the report promises only
   "adjacent, trivially mergeable" contact with m1-mm3-pause (REPORT "Lines m1-mm3-pause ..."); it
   adds one avoidable conflict hunk. Drop the whitespace change when merging or in a follow-up.

3. **A refusal can print an empty note.** `Model::state_ok()` can be false for a third reason -
   `p->L.empty()` (mm3_model.cu:4986) - and `Model::state_refusal()` (mm3_model.cu:4988) then
   returns "", so `SlotStore::note(m.state_refusal())` at mm3_main.cpp:798 and :1273 prints an
   empty "mm3 sessions: " / "NOTE sessions: " line. Unreachable after a successful load
   (serve/serve_multi never run with zero layers), so this is a wording nit against the step-3
   promise "a note in the log, not silence": one fallback sentence would close it.

4. **The "one byte rule" is shared through a wrapper, and the test pins only the header's side.**
   `state_layer_bytes` / `state_file_bytes` (mm3_state_gate.hpp:47-52) are used only by
   tests/mm3_state_gate_test.cpp; the engine sizes the .bin through `kv_row_all()` =
   `state_rows().per_pos()` (mm3_model.cu:566-571, park_bytes :5184-5185) while park_begin keeps
   its own per-plan stride arithmetic (:5243). They agree today (per_pos is the same sum), but the
   test's walk (mm3_state_gate_test.cpp:57-70) validates the header's arithmetic against itself,
   not against park_bytes' product or park_begin's stride - a drift there stays unpinned on CPU.

## Checked clean (with the reasoning, for the record)

- **Feature OFF unchanged, byte for byte.** With `SAGUARO_MM3_SLOT_DIR` unset, `slots.on` is false
  and none of the touched code runs (mm3_main.cpp:793-799, 1268-1274 - gates only read the env;
  `state_ok()` is called nowhere else except inside state_save/state_load/park_begin). With the
  slot dir on and KV streaming on (every existing deployment): state_save/state_load keep the
  identical file-operation sequence per layer - K codes, K scales, V codes, V scales, index keys
  (mm3_model.cu:5045-5054 / 5103-5113 vs the old lines; the `fread(ic...)` moved out of the `||`
  chain into :5129 but runs at the same file position); the ring fill reads the same host pointers
  it always did (:5151-5158, `hc`/`hv` equal the old `kc`/`vc`). In park_capture the moved
  `cudaStreamWaitEvent` (:5316-5317, now before the host memcpys) changes no stream operation of
  the streamed layout (host memcpys are not stream ops; the wait still precedes the async index
  copy exactly as before) - only an error-path message differs (:5319 vs the old
  "index keys did not copy"). `state_id()` untouched (:4991-4996), `kv_row_all()` algebraically
  identical to the old expression, `park_bytes` unchanged, `.meta`/mm3_meta.hpp untouched.
- **Layout dispatch is per layer and the bytes cross.** Resident rows use the same per-position
  strides as the ring fill (`l.kc`/`l.vc`/`l.kvq.*`, :5059-5060 = :5151-5152), and `bind(s)` points
  exactly those at sequence s's arrays (mm3_model.cu:5593-5602); `l.kvh.ring > 0` iff --kv-streaming
  gave the layer a host copy (:110 comment, and bind only touches kvh for ringed layers). A
  resident load skips the ring fill (:5144) after filling caches + index keys; `ctx_ensure` runs
  before any row is written (:5088), so `rows_io_dev` (:5009-5023) cannot run past the bound
  sequence's allocation; `scratch` sizing (:5040-5041, :5098-5099) bounds every chunk's
  `m*rb`. `rows_io_dev`'s skip semantics match `rows_io`'s (read n, seek sk) so cross-layout
  reads of longer files skip identically.
- **Park ordering / memory rule.** park_begin records the gate on each d.s (:5264-5273) with the
  plan's device pointers captured while the conversation is bound (serve_multi binds first:
  mm3_main.cpp:1617-1618, :1783-1784); park_capture host-syncs the gate before enqueuing (:5295-5303),
  enqueues each plan behind `cudaStreamWaitEvent` on the job's own park stream (:5315-5322), and
  waits its own done events before returning (:5368-5376) - so the pool block's `copy_done`
  (:562, mm3_main.cpp:611) and a cache's reuse through `await_cache` (:568-572, mm3_main.cpp:1622)
  happen only after every queued copy landed: the QFN-fault rule holds unchanged. Per-job-slot
  events (:5259-5272) keep concurrent parks of different conversations from sharing gate/done
  state; failure paths still go through `park_end`'s stream syncs (:5404-5407).
- **Locks/threads/stdout.** No new mutexes; the job `live` atomic protocol is untouched
  (:5202-5208, :5276, :5413). `kv_scratch`/`ic_scratch` are serve-thread-only (park_capture
  touches neither). No worker-thread stdout: notes/reap stay on the serve thread
  (mm3_main.cpp:548-551 comment honoured); the new refusal note prints at startup before the
  Lines reader starts. `cudaSetDevice` per-thread current-device calls, save/restore of prev, as
  before.
- **Generated file / scope.** serve/qfn_engine.py, serve/server.py, saguaro.py, mm3_slots.hpp,
  mm3_park.hpp, mm3_meta.hpp not touched (diff stat); no other generated file involved. ref/ file
  re-extracted from this repo's history (ea56ad97d), no secrets; commits are per plan step with
  only the expected files each. READY words unchanged (`keepread` at mm3_main.cpp:817, :1279),
  PAUSE wiring untouched - the report's overlap map with m1-mm3-pause (:794-798/:817, :1269-1273/:1279,
  CMake 248 vs 263-271) matches the tree.
- **Docs claims verified.** DIVERGENCE item 6's new clamp text [512 MiB, 32 GiB] matches
  park_setup (mm3_main.cpp:537), the old "4 GiB" text was indeed wrong; the CHANGELOG line and the
  SlotStore header comment describe what the code does.

## CPU runs I did (no GPU, one at a time)

- `g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -Isrc/mm3` + run:
  `tests/mm3_state_gate_test.cpp` **ok**, `tests/mm3_slots_test.cpp` **ok**,
  `tests/mm3_park_test.cpp` (-pthread) **ok** (binaries in ./scratch/).
- `tools/check_hip_compat.py` **ok** (no new CUDA API entered).
- `python -m unittest discover -s tools -p "test_*.py"`: **1668 tests, 1 failure, 84 skipped** -
  the failure is `test_maya_metal.test_server_environment_for_metal` asserting CUDA/HIP_VISIBLE_DEVICES
  are absent while this session exports them empty (tools/test_maya_metal.py:304); re-ran that
  module with those unset: **OK**. Same result the coder's report claims; environment, not the diff.
- Not runnable here (no CUDA/HIP toolchain in this worktree): the maya-mm3 build and the ctest
  entries themselves; the .cu change is only compile-checked by the manager.

## GPU tests left to the manager (I ran none)

1. CUDA and HIP builds of `maya-mm3`; `ctest -R 'mm3_state_gate_test|mm3_slots_test|mm3_park_test'`.
2. Solo resident (`--kv-streaming off` + `SAGUARO_MM3_SLOT_DIR`): 100K+ conversation, QUIT, restart,
   "N saved conversation(s)", tail-only PP, identical greedy answer after restore; streaming-on regression.
3. Cross-layout save/restore both directions (the .bin interchangeability claim).
4. `--parallel 2` resident: two chats, QUIT, restart, both continue; QUIT parks every idle
   conversation; **watch tok/s of the decoding one during a park** (finding 1).
5. Refusals: `--tp`, and a loaded DSpark drafter + slot dir - note printed, no files touched.
6. Park pool clamp unchanged at [512 MiB, 32 GiB] for a >4 GB conversation (finding 1's timing too).

## Merge care

As the report says: expect textual conflicts with m1-mm3-pause in mm3_main.cpp's two gate hunks
(~15 lines above the READY printfs it rewrites) and an adjacent-but-clean CMake merge; nit 2 adds
one avoidable hunk there. The report's three open questions (no SAGUARO_MM3_SLOT_DIR written for
mm3 configs yet; drafter saves would need a format change; no new READY word needed) read true to
the code.
