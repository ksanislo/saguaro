# REPORT-qfn-saves-145 - S1: the engine's session files out of the host's build

Branch `saguaro/q1-qfn-saves-145`, base `saguaro/q1-chat-restore-direct-145` (2cc1569953).
Plan `PLAN-qfn-saves-145.md`; map `ref/MAP-qfn.md` S1 / D2. No GPU of any kind was used - every
build here is an arch-75 cross-compile (nvcc 13.1) or analysis; the card runs are owed and listed below.

## Where the branch stands
- **Step 1** (cut the host's wires to the engine's session files): **DONE**, committed `60196f077c`, CUDA build green.
- **Step 2** (the five session files leave `saguaro-model`'s inputs; `strata` keeps them to S10): **ATTEMPTED,
  BLOCKED** on a step-1 wire gap. The mechanism is built and the failure is exactly the informative kind (a
  host-reachable engine TU still calling one of the five). The change is preserved at
  `scratch/step2-cmake-session.diff`; the tree is reverted to the clean step-1 state, not left broken.
- **Steps 3-4**: NOT STARTED (blocked on step 2).

## Step 1 - done (`60196f077c`)
The host's saves, checkpoints, park and shared openings are `runtime/conv`'s Store's (the map's D2, proven by
`qfn_store_test`). Step 1 cut the last wires that reached the engine's own session machinery, each onto the
Store call that does the work:
- `conversation_memory` (the RAM sampler) -> **header-only**; `conversation_memory.cpp` left every build's inputs.
  The host's telemetry and give-way read `available_host_bytes()` / `sample_host_memory()` through the header. The
  give-way it fed is `Store::give_saved_copies()` / `StoreConfig::host_free`.
- `step_cuda.cpp`'s `window_checkpoint_save/restore` (which called `conversation_snapshot`'s
  `conversation_checkpoint_save/restore`) -> refuse as the file's other seats (`kSeat`). The host's checkpoints are
  `Store::checkpoint()` / `restore_checkpoint()` / `keep_point()`.
- `SessionHasher` / `SessionIdentityBuilder` + the identity hash's constants and rounds -> `conversation_file.hpp`
  inline; `control_vectors.cpp`'s session digest reads them from the header, its value unchanged.
- `qfn_engine.cpp` -> dropped the seven session includes it never called (`session_identity`,
  `conversation_snapshot`, `conversation_file`, `session_save_reclaim`, `session_dir`, `checkpoint`, `read_beat`).
  `--session-dir*` stays (strata's `generate.cpp` parses it; `o.session_dir` is the gemm-autotune table's home).
- `conversation_memory_test`, `memory_guard_test`, `relief_fence_test`'s `expert_source` seat -> read the sampler
  through the header.

Old lines: `git show 60196f077c` (10 files, +489/-483; `conversation_memory.cpp` deleted, -378).
Verified, no GPU: the CUDA build (nvcc 13.1, arch 75, ggml pin 3cf03257) of `saguaro-model` and `strata`
(`saguaro-qfn`) is green, 0 errors - `qfn_engine.cpp` into both `saguaro_qfn_host` and `strata`;
`conversation_file.cpp`, `step_cuda.cpp`, `control_vectors.cpp` compile and link.

## Step 2 - attempted, blocked
**Mechanism** (built; preserved at `scratch/step2-cmake-session.diff`):
- `qfn_host_sources.cmake`: a new `SAGUARO_QFN_SRC_SESSION` = the five (`conversation_snapshot`,
  `conversation_state`, `conversation_file`, `session_dir`, `session_log`); the five removed from
  `SAGUARO_QFN_SRC_ENGINE`, so `strata_engine` (CUDA/HIP) and `strata_metal_host` (Metal) lose them.
- The five ride `strata`'s **SOURCES** (`engines/qfn/CMakeLists.txt:1639`, `backend_metal.cmake:236`), **not** its
  LINK_LIBRARIES: `saguaro_qfn_host` assembles `SAGUARO_QFN_SRC_PROGRAM` minus `generate.cpp` and takes strata's
  LINK_LIBRARIES as `_qfn_program_libs` (`CMakeLists.txt:1678`), so it never sees the SESSION list.
  `session_identity.cpp` stays in `strata_conv` (`SAGUARO_QFN_SRC_CONV`) - it leaves at S5, and the host never pulls
  its object in (only `generate.cpp`, not compiled into the host, references it).
- The three conversation tests (`conversation_snapshot_test`, `conversation_validation_test`,
  `conversation_transfer_test` - `CMakeLists.txt:1492/1496/1501`) compile the SESSION list directly (they link
  `strata_engine`, which no longer carries the five). The engine's other nine session tests
  (`conversation_file_test`, `session_dir_test`, `session_log_test`, `session_log_hash_test`, `turn_save_test`,
  `idle_host_ram_test`, `write_pacer_test`, `stop_save_backlog_test`, `loop_adapter_test` - `CMakeLists.txt:320-482`)
  compile the files they exercise directly as their own sources and never linked `strata_engine`, so this list's
  change does not reach them.

**The blocker - the exact dependency.** The CUDA build of `saguaro-model` failed to link:

    read_run.cpp:(.text+0x...): undefined reference to
      strata::core::conversation_checkpoint_save(...) / conversation_checkpoint_restore(...)

Those two are **defined in `conversation_state.cpp:220/256`** (one of the five). They are wrapped in inline
functions in `src/conv/checkpoint.hpp:227/245/250`, and `src/sched/read_run.cpp`
(`SAGUARO_QFN_SRC_SCHED_GPU` -> `strata_sched`) pulls those inline wrappers into `read_run.o`. `strata_sched` is
linked into the host - it is in strata's LINK_LIBRARIES (`CMakeLists.txt:1660`), carried to `saguaro_qfn_host` as
`_qfn_program_libs`. So the host still needs `conversation_state.o`.

This is a **step-1 wire gap**, not a step-2 mechanism error: step 1 cut `step_cuda.cpp`'s window-checkpoint call on
the assumption that `conversation_state.cpp`'s Metal arm was the only caller of `conversation_checkpoint_save/
restore`. `read_run.cpp`'s checkpoint path (through `checkpoint.hpp`) is a second caller, compiled into the host,
and was not cut. (The exact include chain `read_run.cpp` -> ... -> `checkpoint.hpp` was not traced to the line
before the budget ended; `checkpoint.hpp` is the header that wraps the checkpoint chain and is the include the
read/sched side reaches.)

**What unblocks step 2 - the decision this branch did not get to make:**
- Determine whether `read_run.cpp`'s `conversation_checkpoint_save/restore` path is reached in the host. If it is
  dead in the host (the host's checkpoints are the Store's), cut it the way step_cuda's was cut - refuse, or drop
  the `checkpoint.hpp` wrapper use from the `read_run` seat - and then `conversation_state.cpp` can leave
  `strata_engine` and all five go.
- If it is live, route it to `Store::checkpoint()` / `restore_checkpoint()` (the D2 replacement) before
  `conversation_state.cpp` leaves.
- Before moving `conversation_state.cpp` out either way, confirm `conversation_state.o` itself does not reference
  the other four. The failed link stopped at `read_run.o`'s references and `conversation_state.o` was not in the
  host to report its own, so that is unverified. **The linker reported ONLY `conversation_state`'s two checkpoint
  symbols as undefined** - the other four (`conversation_snapshot`, `conversation_file`, `session_dir`,
  `session_log`) are NOT referenced by the host's link - so once the `conversation_state` wire is resolved, the
  other four can leave with confidence.

A partial step 2 (keep `conversation_state.cpp` in `strata_engine`, move the other four) was considered but **not
taken**: it is unverified whether `conversation_state.o`, pulled into the host for `read_run`, references the other
four, and the remaining budget did not allow a build to check. The tree was reverted to the clean step-1 state.

## Steps 3-4 - not started
Blocked on step 2. Step 3 (the old save files - `.sessionlog` and the earlier whole-file host saves - still read
once and carried over, a test per format) and step 4 (CPU build + ctest, the CUDA build of `saguaro-model` and the
old program, HIP `-fsyntax-only` of the changed files, `tools/check_env_ban.py`, settings docs regenerated) follow
once the five leave the host.

## Card runs owed (G4 and the 200K chat) - none run here
No GPU of any kind was used. Still owed by the manager, restated:
- **G4**: save a conversation, restart, restore it whole - on a card, for the Qwen host.
- A **200K-token** chat through the host's save/restore path.
- The full HIP sweep and any CUDA builds beyond the arch-75 one done here.

The host's save/restore is the Store's (proven CPU-side by `qfn_store_test`), but the card runs are the manager's
to schedule; nothing here substitutes for them.

## Gates
- **CUDA build** of `saguaro-model` + `strata` (arch 75, nvcc 13.1, ggml pin 3cf03257): step 1 **GREEN** (0 errors).
  Step 2 **RED** at the `saguaro-model` link (the `read_run` wire above); reverted.
- **CPU build + ctest**: NOT RUN (budget). The nine direct-compile session tests and the three conversation tests
  were reasoned about but not built here.
- **HIP `-fsyntax-only`** of the changed files: NOT RUN.
- **`tools/check_env_ban.py`**: NOT RUN.
- **settings docs regenerated**: NOT RUN.

## Rules checked
Worktree-relative paths only; `scratch/` for every log and the saved diff; no `cd` out, no `git stash`, no
`pkill -f`/`pgrep -f`; no sub-agents; one commit per step (step 1: `60196f077c`, named paths); no
Co-Authored-By/Claude-Session/Assisted-by lines; no `git add -A`; nothing pushed (the manager's job). No GPU used;
no card runs. The step-2 attempt was reverted to leave the tree at the committed step-1 state, not broken.