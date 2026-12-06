# REPORT-bl1-glm-beside-stream - a long prompt read BESIDE running answers also under --kv-streaming, step 1 of 2 (engine, behind a switch)

Branch: `saguaro/q1-bl1-glm-beside-stream` (the worktree's; the plan names `saguaro/bl1-glm-beside-stream`, which
does not exist in this repo - see Open questions). Base: `291dcf36b` (dev, after 787351163). Four commits, one per
plan step:

| step | commit | what |
|---|---|---|
| 1 | `d047aa5e3` | the prompt path reads the read sequence's own KV stream (`PrefillState::View::kv`), not `kv_` |
| 2 | `508796b09` | nothing gives back a sequence a prompt read holds: `seq_release` refuses it; the choosers' existing busy-flag protection documented |
| 3 | `34e2426df` | `prefill_beside_ok()` allows a streamed model's read beside the decode under `SAGUARO_GLM_BESIDE_STREAM=1` (default 0); comments; SETTINGS.md row |
| 4 | `dc732ab3e` | the gate's decision as one pure rule (`include/maya/core/glm_beside_stream.hpp`) with its host test (`tests/glm_beside_stream_test.cpp`) |

The problem (PLAN-bl1-glm-beside-stream.md): the setup writes `--kv-streaming on` for every GLM config, and the
background Reader (a prompt read on its own thread while other conversations decode) is refused whenever any part
streams K/V - the streamed layout's host copy + residency maps live in `kv_` for the BOUND sequence only
(`seq_bind` swaps them, src/core/glm_multi.cu:1098/1125), and the prompt path read `kv_` directly, so a read would
write into whichever stream the decode bound mid-read. Every long-context GLM user's chats freeze during a long
read. This step makes the read carry the sequence's own stream and lifts the refusal behind a switch (default off;
bl2 turns it on after the card proof).

## What changed, per step

### Step 1 - the read's own stream (d047aa5e3)

- `src/core/glm_prefill.cu`: `PrefillState::View` takes `KvStream* kv` - the read sequence's own stream, captured
  in `prefill_begin` from `m->kv_` while that sequence is bound (the decode binds others mid-read). Every
  prompt-path use of `kv_` now reads the View's:
  - `prefill_half`: the per-chunk `kv_pin`, the staging copy of the host rows (`kv_stage_bytes` lambda,
    `kv_prefetch`, `kv_host`), the `dsa_prep` targets (`lat_host` / `lat_table` / `lat_page`), the NextN block's
    cache fill, and the chunk stage line's pinned figure;
  - `prefill_begin`: the whole-prompt `kv_pin` (via `v.kv`, captured just above);
  - the load's pricing - `prefill_setup`'s log line, `prefill_bytes_for`'s default, `prefill_carve`'s stage - reads
    the new `pf_kv()`: the View's kv while a read is in flight, the bound sequence's before any read (the View is
    not filled at the load; `row_bytes` is the model's, `kv_stage_bytes_` the first sequence's ceiling).
    See Open questions for why `pf_kv()` and not a bare `pf_->v.kv` there.
- `include/maya/core/glm_model.hpp`: `const KvStream* pf_kv() const;` declared.

A foreground read keeps working: the View's kv equals `kv_` there. With the switch off (step 3's gate) no
background read runs under streaming yet, so nothing changes in behaviour - the foreground path reads the same
stream it did before.

#### The `kv_` hit list (the plan's step-1 requirement; pre-change line numbers in glm_prefill.cu)

| line | what | verdict |
|---|---|---|
| 1479 | `prefill_setup`: creates the staging side stream (`kv_ss`) | **stays** - the setup's/decode's: whether this part's prompt path gets a side stream is decided once at the load, from the bound sequence's stream saying whether the model streams at all (all-or-nothing per config); the View is not filled then |
| 1525 | `prefill_setup`: the load line's stage pricing (`row_bytes`) | **switched** to `pf_kv()` (at the load that is `kv_`; the View is not filled then) |
| 1636-1639 | `prefill_bytes_for`'s default stage price | **switched** to `pf_kv()` |
| 1685-1688 | `prefill_carve`: the stage's pages / rows | **switched** to `pf_kv()` - during a read the read's own `n_blocks` / `page` / `row_bytes` size it (a background read of a sequence with another context no longer sizes its stage by the bound one's) |
| 2172 | `prefill_half`: the per-chunk `kv_pin` | **switched** to `V.kv` |
| 2594-2604 | `prefill_half`: the staging copy of the host rows | **switched** to `V.kv` |
| 2678 | `prefill_half`: `kv_host` | **switched** to `V.kv` |
| 2788-2789 | `prefill_half`: the `dsa_prep` targets (`lat_table` / `lat_page`) | **switched** to `V.kv` (the `kv_host` branch's own map - the plan's list did not name it; it is the same read's stream) |
| 4236-4241 | `prefill_half`: the NextN block's cache fill | **switched** to `V.kv` (same reason - not in the plan's list; the read writes the read's stream) |
| 4364 | `prefill_half`: the chunk stage line's `pinned_now` figure | **switched** to `V.kv` (the read's own stream's pinned bytes - same reason) |
| 4530 | `prefill_begin`: the whole-prompt `kv_pin` | **switched** to `v.kv` (captured just above) |

No other `kv_` hits remain in glm_prefill.cu: the grep's rest are the two above that stay (1479's setup decision
and `pf_kv()`'s own fallback - the switch mechanism), the View's capture (`v.kv = m->kv_`), and comments.

### Step 2 - safety while the read runs (508796b09)

- `include/maya/core/glm_model.hpp` + `src/core/glm_prefill.cu`: `int pf_hold_seq() const;` - the sequence
  prefill_begin's View holds while a read is in flight (`pf_->v.state != nullptr ? pf_->v.seq : -1`; a failed begin
  resets every part's View, prefill_finish clears it).
- `src/core/glm_multi.cu`: `seq_release` refuses to release the sequence a read holds (the guard walks the split's
  parts). The give-back - `kv_unpin` of the stream's pinned granules and the unbacking of its elastic regions -
  would unmap memory under the read otherwise. A refusal leaves the caller's room unfound: it falls through to its
  next answer (another context's memory, the expert pool's slots, or the request ends).
- `src/program/generate.cpp`: comments only - the two park/evict choosers (`release_idle`, `idle_trim`) already
  skip a reading request's context: **the flag the non-streamed Reader has always used is the context's `busy`** -
  set at the request's admission (`ctxs[best].busy = true`, gen_admit) and cleared only at its end (gen_finish);
  both choosers pick among `!busy` contexts, so they never `seq_release` (or detaching-park, which
  `kv_pinned_release`s) the sequence the Reader holds. A request paused inside a read keeps its context busy until
  its snapshot is taken (deferred_pauses); the failure paths (multi_fail, gap_reset) `reader_abort()` - join the
  read, `prefill_finish` - before they reset any context; shutdown parks after `reader_abort()`. The new
  `seq_release` guard is the same rule at the engine's door, for any caller that bypasses the choosers.

Confirmed, as the plan asks, that the decode's resolve of OTHER sequences shares no per-part scratch with the read:

- `kv_stage_bytes_` (glm_model.hpp): sizing only - written once at the load (glm_model.cu:1152), read-only after.
- `S->kv_stage`: the read's own buffer, carved from the pool tail the read lent (prefill_carve); the decode never
  touches a PrefillState.
- The residency maps, host copies and VRAM slots are per stream (each `KvStream` owns its `map`, `host`, arena);
  the decode's `kv_prep_targets` / `glm_kv_resolve` of another sequence name that sequence's own.
- The indexer's score rows: the decode's are the model's `sc_` scratch, the read's are its own carve.
- The host copies' granule arenas are per stream and mutex-guarded (P125g), and `seq_grow` (which both threads
  call - the read's per chunk, the decode's per step) takes `el_mu_` (glm_multi.cu:852).

Nothing left unsafe found by reading; the card-level proof is bl2's (below).

### Step 3 - the switch (34e2426df)

- `include/maya/core/glm_model.hpp`: `prefill_beside_ok()` - a part without a stream is beside-ok as always; a
  streamed part is beside-ok only with `SAGUARO_GLM_BESIDE_STREAM=1` (read once via `maya::glmenv::env_flag`,
  default 0). The comment above the gate now says what changed.
- `src/program/generate.cpp`: the Reader's comment no longer says a streamed model never reads beside.
- `docs/SETTINGS.md`: the `SAGUARO_GLM_PREFILL_FG` row updated; a `SAGUARO_GLM_BESIDE_STREAM` row added beside it
  (what the read takes into its View, what keeps the sequence safe while it reads, the default and why).

### Step 4 - the pure rule + its host test (dc732ab3e)

- `include/maya/core/glm_beside_stream.hpp` (new): the decision core, pure - no CUDA, no engine, no environment:
  `beside_part_ok(streamed, beside_stream)` (the part's truth table) and `beside_model_ok(part_streamed, n_parts,
  beside_stream)` (the split's walk: every part beside-ok). The switch's reading stays at the gate.
- `include/maya/core/glm_model.hpp`: the gate's loop asks `beside_part_ok` per part (the linked-list walk stays).
- `tests/glm_beside_stream_test.cpp` (new) + `CMakeLists.txt`: registered beside `mm3_state_gate_test` (the
  pattern the plan names, under `MAYA_BUILD_TESTS`), no GPU.

## Tests run and their results

Build (no GPU touched): `cmake -S . -B build-bl1 -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=ON
-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`, then
`nice -n 19 cmake --build build-bl1 --target maya glm_model_test glm_beside_stream_test -j 16` - **rc 0**, no new
warnings (the glm_fast_path.cu 549-D/177-D pair is pre-existing). `MAYA_BUILD_TESTS=ON` is needed for the new test
(see Open questions); the docs' HIP/AMD build lines pass it too.

- `ctest --test-dir build-bl1 -R "glm_beside_stream_test"` - **1/1 passed** (0.01 s); the binary alone: `ok`, rc 0.
- `python3 tools/check_hip_compat.py` - **rc 0** after every step (every CUDA name the HIP build compiles has a
  mapping; the new header adds none).
- `python3 tools/test_settings_doc.py` - **5 tests OK** (the new SETTINGS.md row and the PREFILL_FG row read true).
- Not run - GPU (the manager's): `glm_model_test --selftest` (built; loads the synthetic GGUF and forwards - the
  plan's "stays green" bar for the card batch).

Logs under `scratch/`: configure*.log, build-step1.log ... build-step4.log, hip_compat*.log.

## Left for the manager (GPU / card steps - none run here)

1. `glm_model_test --selftest` (build-bl1, from the repo root) - stays green.
2. The bl2 card-proof batch (the plan defers the card step to it): with `SAGUARO_GLM_BESIDE_STREAM=1`,
   `--kv-streaming` and several conversations, a long prompt arriving while others decode is read beside them -
   the read's answer matches the switch-off (foreground) read's, the others' chats do not freeze during the read,
   and on a budget-tight card the reading conversation's context is never released/parked mid-read (no
   "glm elastic: context N released" for it; the seq_release guard and the busy flag). Also the switch OFF:
   behaviour byte-identical to before this work (the gate still refuses a streamed model's background read).
3. HIP: the real gfx1201 build and `python3 tools/hip_syntax_check.py` on the touched files
   (glm_prefill.cu, glm_multi.cu, glm_model.cu-adjacent headers, generate.cpp) - `tools/hip_syntax_check.py`
   needs ROCm's clang++ (`/opt/rocm/llvm/bin/clang++`), which is not on this host (as in earlier commits;
   check_hip_compat.py, which needs no ROCm, passes).

## Open questions

1. **REPORT-a2.md not copied in.** The plan names its source
   (/data/llm/logs/opencode-dev/plans/q1/a2-engine-parity-refresh/REPORT-a2.md, GLM item 3 / order item 5) as
   something to copy into the worktree; that path is outside the worktree and this run never reads outside it, so
   the copy was not made. The plan's own text carried the item's substance; nothing in the steps needed the report.
2. **The branch.** The plan says `saguaro/bl1-glm-beside-stream`; the worktree is on
   `saguaro/q1-bl1-glm-beside-stream` and no such `bl1-` branch exists in the repo - the commits are on the
   worktree's branch.
3. **`pf_kv()` instead of a bare `pf_->v.kv` at the pricing sites.** The plan lists 1525 / 1636-1639 / 1685-1688
   as reading `pf_->v.kv`. Those run at the load too (prefill_setup, prefill_bind -> prefill_carve with end < 0),
   when no View is filled - a bare `pf_->v.kv` would price the stage at 0 (the load line would say "one layer
   stages 0 MB" and the chunk would be priced without its staging). `pf_kv()` reads the View's kv while a read is
   in flight and falls back to the bound sequence's before any read: identical to the old behaviour at the load,
   the read's stream during a read. During a read the fallback never fires (prefill_begin fills `v.kv` on every
   part before the carve loop runs).
4. **MAYA_BUILD_TESTS.** It defaults OFF in this tree (the default wants `tests/CMakeLists.txt`, which does not
   exist here), so the plan's build line as written would not build the new test target. It was configured ON (as
   the docs' build lines do); the test is registered in the mm3 pattern the plan names, under that flag.
5. **The plan's line numbers drift** (it names e.g. glm_prefill.cu:582/4466/3532 against this tree's 582/4489/3596
   and glm_multi.cu ~945-963 against 994) - the base moved; every site was located by content, and the step-1
   commit carries the hit list against the pre-change lines.
6. **The seq_release guard is defence in depth.** Today's choosers never pick the reading context (busy), so the
   guard cannot fire from them; it protects future/other callers. If it ever does fire, the caller's room stays
   unfound and it falls through - no hang (the chooser loops over candidates, each released or skipped once).