# REPORT - bl3: GLM background slot saves (SAGUARO_GLM_SLOT_FAST) on by default

Branch `saguaro/q1-bl3-glm-slot-fast-on` off `saguaro/dev` (base d9c95b3bc). Plan:
PLAN-bl3-glm-slot-fast-on.md. All three steps done and committed; nothing GPU-run - the build compiled the
engine, the only binary run is the new CPU-only test. (This report is force-added past the shared
info/exclude, the house way - the plan's "never commit REPORT/PLAN" reads as a guard on the step commits;
the run instruction names this file as the deliverable.)

## What changed

### Step 1 - the default flipped, with the audit (0b27e805c)

`slot_fast_on()` (src/core/glm_fast_path.cu) is on unless `SAGUARO_GLM_SLOT_FAST=0` (the house default-on
spelling: `v == nullptr || std::atoi(v) != 0`, as SAGUARO_GLM_ELASTIC_POOL's). The stock setup never wrote the
key, so every user's saves/takes blocked the serve thread (generate.cpp's `slot_put` ran `slot_save` inline);
mangonel's hand config has run it on since 11-10. Before the flip, the three paths that changed since the
feature was last judged were audited (the reasoning is in the commit message and kept in DIVERGENCE item 10):

- **(a) the elastic release** (glm_multi.cu's `seq_release`; contexts on by default since 1.2.5) is safe because
  the slot's image is taken before any release can run: `slot_save_bg`'s `slot_image` builds the whole host image
  synchronously - `slot_copy_run` synchronizes each part's compute stream, copies, and joins every part's thread -
  and only then pushes the job, so the background writer touches nothing but the host image, the file and
  `after()` (the .meta, filesystem). Every detached `slot_put` is followed by `seq_release` (release_idle,
  idle_trim) or ends the run (shutdown), and the detach's `kv_pinned_release` - which gives back the pinned host
  K/V copies the image reads for the streamed layers - runs after `slot_save_bg` has returned. A first try was
  rolled back for breaking the elastic release; this shape leaves the release nothing in flight from the slot
  path.
- **(b) the pinned-memory fallback**: confirmed - `hostbuf_get` falls back to `malloc` where `cudaHostAlloc`
  fails (WSL's ~1 GB cap, HIP) or the image is past the `SAGUARO_GLM_SLOT_FAST_PIN_MB` (4096) budget, and a
  pageable image copies through the part's 2 x 32 MB double buffer, or a plain blocking copy where even the
  stage's pin fails. It stays silent and is now counted: `g_pin_fb`, named in the fast save's line once any image
  has fallen back ("N malloc'd where the pin failed").
- **(c) the exit**: `SlotFlush` -> `slot_flush` drains what is queued before the scope's locals go; the queue
  holds at most `SAGUARO_GLM_SLOT_FAST_QUEUE_MB` (8192) plus the image in flight - ~8 s at ~1 GB/s, inside the
  server's 50 s quit (`SAGUARO_ENGINE_QUIT_S`, serve/server.py:2784). A failed write is reported (generate.cpp's
  `slot_reap`). The comment at the queue cap says so.

Files: src/core/glm_fast_path.cu (the flip, `g_pin_fb` + the fast save line, the exit comment),
include/maya/core/glm_model.hpp (the `slot_save_bg` doc names the new default).

### Step 2 - the writer's queue in its own header, host-tested (4f93fb577)

The `SlotWriter` struct in glm_fast_path.cu moves to **src/core/glm_slot_writer.hpp** (new): host-only,
templated on the job's image (`Buf`) and the hand that gives it back (`Release`); the engine's instantiation is
`SlotWriterQ<HostBuf, &hostbuf_put>` - the default write step is the same open/write/close, `done()` the same
`hostbuf_put`, every queue member moved over unchanged (same bytes, same ordering). The write step is the member
`write`: the engine leaves it at the default, a test replaces it to hold a job in flight.

**tests/glm_slot_writer_test.cpp** (new) drives it without CUDA, the files under TMPDIR, seven scenarios:
push/flush in order with the files whole and renamed (`after()` on the writer's thread, in order; flush says
(jobs, bytes)); `wait(path)` until a job is no longer pending; cancel of a queued job (gone at once, its buffer
given back, its file never written, not a failure); cancel of a job being written (its temporary file removed
when the write ends, `after()` not run, not a failure); a failed write and a failed commit (the path leaves the
list once through `failures()`); and `admit` under the queue cap (a pending image past the cap waits for the
writer; an empty queue always admits one). Registered beside glm_memory_test (host only, no GPU, no engine
link; TIMEOUT 120).

Files: src/core/glm_slot_writer.hpp (new), tests/glm_slot_writer_test.cpp (new), src/core/glm_fast_path.cu
(the struct out, the alias in, the include), CMakeLists.txt (the registration).

### Step 3 - the docs (3d307f848)

- **docs/SETTINGS.md**: the `SAGUARO_GLM_SLOT_FAST` row beside `SAGUARO_GLM_SLOTS` - on by default, what the
  background write does, the gain (115-168 ms -> 7 ms warm, ~0.9 s/GB), `0` = the inline save as before.
- **docs/DIVERGENCE.md** item 10: the default now on (`=0` opts out; before 1.3.4 off by default, on in the live
  config), the writer's queue named at its new home, the flip's audit kept with it.
- **CHANGELOG.md**: the 1.3.4 bullet - saves written in the background by default, the same bytes, `=0` keeps
  the inline save.

Left as-is on purpose: docs/FEATURES.md's "Dev state of the shutdown and persistence contract" table still says
"partial: opt-in `SAGUARO_GLM_SLOT_FAST`" for GLM - that table is an audit record pinned to base 4d9f70d28 (it
says so above it), so the cell is a fact about that base, not about now; the owner may want the table refreshed
after the merge (open question 1).

## Tests run and their results (all CPU-only, one at a time)

| Check | Result |
|---|---|
| `nvcc 13.1 -std=c++20 -c -arch=sm_75 src/core/glm_fast_path.cu` (step 1 and again after step 2's refactor; the real ggml.h from the fetched pin) | clean - the two warnings (w_rq :5551, unused g :10388) are pre-existing at the base |
| `g++ -std=c++20 -Wall -Wextra` standalone build of tests/glm_slot_writer_test.cpp, then 5 runs (TMPDIR=scratch/tmp) | clean, 5/5 ok - stable before the ctest run |
| Full build: `cmake -S . -B scratch/build-bl3 -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda -DMAYA_GGML_DIR=<worktree>/third_party/llama.cpp`, then `nice -n 19 cmake --build ... --target maya glm_slot_writer_test -j 20`, `CUDA_VISIBLE_DEVICES=""` | 132/132 steps, ok: scratch/build-bl3/saguaro-glm (97.8 MB, sm_75 only) + the test; the only warnings are the two pre-existing ones above. The llama.cpp pin (3cf0325, gitignored third_party/llama.cpp) was fetched for ggml 0.24.0 - the build's own recipe (saguaro.py's compile_engine line, minus the stamp) |
| `ctest -R glm_slot_writer_test --output-on-failure` (scratch/build-bl3, TMPDIR=scratch/tmp) | **Passed** (0.22 s), 1/1 |
| `python3 tools/check_hip_compat.py` | ok (exit 0; the script's own pre-existing SyntaxWarning aside) |

Not run (the plan names none of these; the flip's blast radius is the engine's slot path, which only a card can
exercise): the serve/ tools test modules, test_settings_doc (the new SETTINGS row documents a setting the engine
really reads - the test's invariants are about serve/saguaro.py reads and its ENGINE_CHECKED list, which the row
does not touch), the engine itself.

## Open questions / notes for the owner

1. **FEATURES.md's contract table** (above): the GLM cell "partial: opt-in `SAGUARO_GLM_SLOT_FAST`" is stale
   after this merge, but the table is a pinned audit record - refresh it (or let the next audit supersede it) at
   the owner's say.
2. **The int-133 (a2) branch carries unmerged SLOT_FAST-adjacent commits** (464934749 the exit's estimate reads
   the background write's rate, 38b50aff5 the post-save room check, e2888935c the shutdown's whole-context
   saves, 61fbb9785 a restore racing its own save, 049f5bc94 the session cap). None is in this branch's base;
   when int-133 merges, the default-on flip changes which of those paths a stock run takes (the exit estimate
   especially: with the flip, a stock GLM exit save IS a background write). Worth one look at that merge.
3. **REPORT-a2.md was not readable** (the plan's source: a copy under the logs tree outside this worktree, and
   the run rule keeps this run inside it), so the audit was done from the code and the in-repo records
   (DIVERGENCE item 10, the commit history of 208ac79/df4159655). The plan's line cites
   (generate.cpp:1673-1686, :1487-1488, :1595) had drifted; the audit used the current positions
   (slot_put's bg branch ~1719-1730, SlotFlush ~1506-1510, slot_reap ~1638-1646).
4. **scratch/build-bl3 and third_party/llama.cpp are left in place** (both gitignored): the manager can reuse
   the build tree for the card batch's rebuild, or delete both.
5. The engine binary was compiled but **not run** (the run rule: no engine, no GPU). The flip's runtime paths
   (the fast save/take lines, the exit's flush, the pin fallback's count) are unexercised until the card batch.

## GPU batch left to the manager (the plan's CARD BATCH; can ride with bl2's)

Stock-setup GLM config **without** the key (SAGUARO_GLM_SLOT_FAST unset - that is the point of the flip):

1. Three conversations swapped in and out (saves + takes): the "glm slots" lines should read as the fast path
   now - "fast save ... parts copied at once in X ms ... the file is written in the background", "fast save
   written in the background: X GB in Y s", "fast take ..." - with no inline-save stall between conversations;
   a save's ".meta" and the take's wait behave as before.
2. A restart with SAGUARO_GLM_SLOT_KEEP=1 and a restore: the kept conversation comes back from its slot and its
   greedy answer equals the unbroken run's (the plan's "greedy equality of a restored conversation").
3. The exit: a quit with a save queued logs "glm slots: waited X s at exit for N background write(s), Y GB"
   (or nothing when the queue was empty) and the files are whole after the restart.
4. While at it, on a WSL or HIP rig if one is to hand: the pin fallback - the fast save's line should read
   "pageable image, double-buffered; N malloc'd where the pin failed" where cudaHostAlloc fails (WSL's ~1 GB
   cap), and the saves still come back exact.