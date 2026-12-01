# MP4 (Metal P1+P2, round 2) review-fixes — the findings of REVIEW-RESULT.md, worked one per commit

Branch `saguaro/q1-mp4-metal-parallel-p1p2`, on top of the round-2 review commit `4c3b189e2`.
Every finding: what was changed (or why not), and how it was checked here (no Mac, per the plan).
Round 1's report (F1..F6) is unchanged in history at `176538227`; this file now covers round 2.

## F-A (high, Metal build) — `conversation_state.cpp` did not compile with SAGUARO_GPU_METAL: `tokens` twice — FIXED (`15a61870d`)

What changed:
- `engines/qfn/src/core/conversation_state.cpp:293-299` — the new Metal arm of `conversation_checkpoint_copy`
  declared `const size_t tokens = ids.size();` in the **function's** scope (`#if` opens none), and the shared tail
  declares the same name again; on CUDA the preprocessor removes the first, on Metal both survived and the Mac
  build stops at `strata_metal_host`'s first file with `redeclaration of 'const size_t tokens'`.  The arm's three
  lines now sit in braces of their own (the review's first option — a rename would have had to chase the two uses
  for the same effect, and the braces say *why* they are there).

Why nothing else moves: nothing in the function reads the arm's `tokens` after `#endif`, so this is pure scoping —
the Metal path computes the same two `ple_prev` entries from the same `ids`, and the CUDA view is untouched (the arm
preprocesses away, so no CUDA-side re-check was needed; there is no CUDA toolchain in this worktree either way).

Checked the way round 2 found it: `g++ -std=c++20 -fsyntax-only -DSAGUARO_GPU_METAL=1 -I engines/qfn/metal/include/metal_compat
-I engines/qfn/metal/include -I engines/qfn/include -I engines/qfn/src/core …` on the file — the review's error
reproduced word for word on `4c3b189e2`, and the file is **clean** after the commit.

## F-B (high, Metal build; pre-existing at the base) — the shim had no `cudaGetErrorName` — FIXED (`b0c4c2b8d`)

What changed:
- `engines/qfn/metal/include/metal_compat/cuda_runtime.h:65-77` — one `inline const char* cudaGetErrorName(cudaError_t)`
  beside `cudaGetErrorString`, switching over the same six `strata::gpu` errors as `runtime.cpp`'s `error_string` and
  returning the name of the CUDA constant each one aliases in this header (`kErrorUnsupported` → the
  `cudaErrorStreamCaptureUnsupported` alias declared above it, and `cudaErrorUnknown` for anything else).

Not this diff's finding (the review said so, and proved it: `6118d904e`'s own `generate.cpp` fails this exact name in
the Metal view), but Ken meets it in the same first `cmake --build`, one file after F-A, and MP4's Mac test cannot
start until both are gone — so it lands with these fixes.  Header-inline, in the Metal-build-only shim: the CUDA/HIP
objects stay byte-identical by construction and HIP keeps its `hipGetErrorName` mapping
(`engines/qfn/include/strata/platform/hip_compat/strata_hip.h:81`).  The shim's rule ("a host file that uses another
name fails to compile on Metal, which is the point") is not weakened: this is a name the shared host code *does* use,
in a file Metal builds.

Checked here without the review's scratch prologue: the same syntax-only Metal compile now passes on `generate.cpp`
(it failed on `cudaGetErrorName` before this commit) and on `session.cpp`, `verify.cpp` and `conversation_state.cpp`.

## F-C (low, behaviour note) — the refused conversation's solo lane can wait a long time under continuous load — DOC ONLY (`990d82a61`)

What changed: `docs/METAL.md` — after the "A refused conversation still answers IN FULL" sentence, the wait is said
to be patient by design: a new request admitted the moment a slot frees re-arms the drain, the refusal repeats one
token per cycle until the chats quiet, so a picture request sitting beside two busy chats is that and not a hang
(a cancel returns what streamed).

Why no code change: the review itself concluded the behaviour is the agreed one (it terminates when the chats quiet,
cancels escape it, the engine stays consistent) and the note exists so the Mac test reads the picture correctly —
which is a doc's job.  A starvation-avoidance rule (a drain that stops admitting, or a solo lane that preempts a
slot) is a policy change to the serial engine that P1+P2 deliberately kept, with the engine's own serial wait at
`generate.cpp:20357-20371` the same shape; that is MP4-v2/P4 work, not a fix round.  `server.py` untouched, so
`serve/qfn_engine.py` needed no re-extract.

## F-D (nit) — per-conversation dead state (`ConvState::last_norm_`) — LEFT, on purpose

`engines/qfn/metal/src/engine/window.cpp:129, 1261-1304`: `last_norm_` is written only by `ple_cpu`, which nothing
calls — the dead path is the **base's** (the GPU PLE commits from the shared `normW_`), and MP4 P1 moved it into
`ConvState` as consistently as everything else.  The review's own words: "Fine to leave."  Deleting it would mean
cutting `ple_cpu` (declaration, definition, the per-set allocation) out of the one file that cannot be compiled in
this worktree — the biggest risk-per-byte available to a fix round whose whole method is "compile what you touch".
Cost of leaving it: ~0.8 MB of host RAM per state set, which `arena_budget` math does not count against the GPU
arena.  Left, and said here rather than silently.

## What was run here (one at a time, per the plan)

- The F-A reproduction, then the fix: Metal-view syntax compile of `conversation_state.cpp` — fails at `4c3b189e2`,
  clean after `15a61870d`.
- Metal-view syntax compiles (`-DSAGUARO_GPU_METAL=1`, through `metal_compat`, no prologue) of all four changed
  shared files: `conversation_state.cpp`, `generate.cpp`, `session.cpp`, `verify.cpp` — **all clean** (F-A's file and
  F-B's file each failed their own name before their commits; output under `scratch/fix2/`).
- `engines/qfn/tests/program/batch_gate_test.cpp` (the Mac gate rule): **16 checks OK**.
- `engines/qfn/tests/program/batch_read_test.cpp`: **ok**.  `engines/qfn/tests/core/batch_rows_test.cpp`: **ok**.
- `engines/qfn/metal/tests/arena_budget_test.cpp` (GPU-free, the P2 memory math): **all passed**.
- `py_compile` of `engines/qfn/serve/server.py` + `serve/qfn_engine.py`: OK; `tools/saguaro/extract_qfn_engine.py`
  re-run afterwards leaves `serve/qfn_engine.py` **byte-identical** (153 definitions) — nothing here touched the server.

## What still cannot be run in this worktree (unchanged from both prior rounds)

- The full `tools/qfn/build.sh` CUDA build + ctest: the pinned `third_party/llama.cpp` checkout is absent
  (`tools/qfn/build.sh:10-12`), and there is no CUDA toolchain here, so the CUDA-view compiles stay the review's
  (they were clean, and no commit here touches a CUDA-visible line: F-A's block preprocesses away, F-B's header is
  Metal-only, F-C/F-D change no code the CUDA build sees).
- `engines/qfn/serve/test_parallel.py`: cannot import (`serve/server.py:85` imports `serve.turbo_live`, absent in
  this tree, pre-existing at the base), so the scripted BADM/solo tests remain unread-and-unrun here.
- `engines/qfn/metal/src/engine/window.cpp` / `prompt_chain.inc`: no Metal-C++ headers exist here, so they remain
  uncompiled — and none of this round's three commits touch them (F-D was deliberately left for that reason).

## For Ken's Mac run

The build should now get past both early stops (`strata_metal_host`'s `conversation_state.cpp`, `strata`'s
`generate.cpp`).  Then METAL.md's steps as written (`--parallel 2`, the two `curl`s, the four log lines, `--bench`'s
2-chat row, the `--parallel 1` fallback), plus the three carried checks: a picture request while both chats run
(refusal line, drain, the answer **in full** on the solo lane — patient under load, see F-C); `--mtp/--spec` drafting
beside slots (no drift); a RAM-pressure park (the slot zeroes its own set).
