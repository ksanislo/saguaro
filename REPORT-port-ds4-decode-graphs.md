# REPORT: port of project-maya#1590 - DS4 decode windows as CUDA graphs

Branch `saguaro/q1-port-ds4-decode-graphs`, from dev @ `ec20e9978` (Saguaro 1.3.4 merge).
Commits: `d2e72e25a` (the port), `0cf289395` (the build fix), and this report's own commit.

## What was ported

Upstream mw00/project-maya#1590, head `6722598b0` on base v1.2.1 (`6c46c34f4`), five commits:
`c3fdf86f6` (the feature), `ade938646` (HIP's `cudaLaunchKernel` mapping), `428427bac`
(recap/audit), `43c6ab4b3` (per-member re-feed), `6722598b0` (late-path ring slot).
Intake item 9 (T10-9), superseding #1548; risk med-high ("graph capture on a diverged
DS4") - the design is fail-closed, see below.

The feature, behind `SAGUARO_DS4_GRAPHS=1` (opt-in, off by default): a decode step's whole
window - every kernel, copy and event of the layer chain, one conversation a window, the
async decode path - captured into a CUDA graph and replayed as a single launch.  One GPU or
the threads form (every member's stream its own capture, its own journal, its own graph; the
members' hand-offs and all-reduces flag spins the kernels resolve at execution).  Each graphs
window runs ONE traversal in capture mode; a bucket holds one window shape; replays are
re-fed from that traversal's journal (dynamic sites - a position, a ring slot, a sequence, a
row count - re-fed with the window's own values; a static site's shape must hold).  The same
kernels in the same order with the same values: the outputs are the eager path's, bit for
bit.  Anything that refuses - a capture error, a journal that cannot hold, an orphan node -
disarms graphs for the run (one line on stderr) and decode runs as before.  The shapes the
cut does not cover (a prompt, `--parallel`'s multi-conversation windows, HIP) run as before
whether it is set or not.

## Files changed (10, +1372/-34)

- `src/ds4/ds4_pdl.cuh` (+141): the graphs' mechanism - `Mode` (eager/capture/fill), the
  thread-local hook state, `Journal`/`Entry`, `Dyn` (a dynamic site's scope), the staging
  (`staged`: every argument into its 32-aligned slot, journalled and - on a capture -
  launched from those very bytes, so the node and the journal agree by construction),
  `hook`, and `raw_launch` (a plain `<<<>>>` site brought under the journal).
- `src/ds4/ds4_kernels.cu` (+122): the journal's storage (`note`, the limits), the weak
  `glmf_launch_hook` install for glm_fast's `moe_win_group`, `graphs::Dyn` marks on the
  window's dynamic sites (routing, attention, KV, hand-offs, all-reduce, finish), and the
  plain in-window launch sites converted to `raw_launch` (route_pair, publish, project_out,
  hc_split_pre_norm, gemv_f32_pair x2, swiglu_q8, copy_regions, ar2 x2) - plus `xp_clear`
  (below).
- `src/ds4/ds4_model.cu` (+991): the model's half - `graphs_env/debug/max_win/fuse`,
  `graphs_gate` (the shapes the cut covers, and the one-line reason it stays off otherwise),
  `graphs_phase`, `GraphSnap`/`GraphWin`/`GraphMem`, capture/match/fill/refill/disarm,
  `graphs_run`, `graphs_arm`, the forward() dispatch and its tail sync, the wait_seed change
  (a captured window waits no uncaptured record; the host syncs the seeding's streams once a
  window instead), and the step/verify `graphs_step` marks.
- `src/ds4/ds4_main.cpp` (+109): `--graphs-check N` (the same-state check: warmup,
  `slot_save`, N greedy steps eager, `slot_load` back, N replayed, the two token streams
  compared - `GC IDENTICAL`/`DIVERGED`), its `SAGUARO_DS4_CACHE_MARGIN=1e9` guard, and the
  usage line.
- `src/ds4/ds4_gguf.cu` (+3): `graphs::Dyn` on `moe_gate_up` / `moe_down` / `win_experts`.
- `src/ds4/ds4_pcie.cuh` (+12/-6): the lane's pulls (`stream_fetch_kernel` x2) under
  `raw_launch` + `Dyn`.
- `src/ds4/ds4_model.hpp` (+6): `graphs_arm` and its comment.
- `src/kernels/cuda/glm_fast.cu` (+18/-2): the weak `glmf_launch_hook` declaration and
  `moe_win_group`'s two launches through it (a null hook - the GLM engines - launches as
  before).
- `include/maya/hip_compat/cuda_runtime.h` (+1): `cudaLaunchKernel` -> `hipLaunchKernel`
  (upstream `ade938646`; the HIP build journals through the same hooks).
- `docs/SETTINGS.md` (+3): the `SAGUARO_DS4_GRAPHS` / `_DEBUG` / `_FUSE` rows.

## House adaptations (this tree is not v1.2.1)

- `MAYA_DS4_GRAPHS` -> `SAGUARO_DS4_GRAPHS` (and `_DEBUG` / `_FUSE` / `_MAX_WIN`), read
  through `saguaro_env`; log prefix `"ds4: "` -> `"saguaro ds4: "`; upstream's
  `setenv("DS4_CACHE_MARGIN", ...)` -> `SAGUARO_DS4_CACHE_MARGIN` with the tree's Windows
  `_putenv_s` guard (this tree reads the SAGUARO_ name; the bare literal would also fail
  `tools/test_engine_env_names.py`).
- The v1.2.1-only features the upstream context carried are stripped - none exists here:
  `part_link`/`part_window_out`/`part_failed` (no partition feature), `ds4_env()`,
  `q_fin*` (DS4_FIN_FOLD), `pf_tok` (DS4_ATTN_PF), `abl_on`, `acc_dump`, `lane_par`/
  `lane_picks`, `x_early`, `kv_one`/`kv_rows`, `wait_seq_pf`, `late_post`, `add_part_rows`,
  `hc_msn`/`HcPost`, `allreduce_post`.  The gate's branches for them went with them; the
  branches this tree does have stayed (`ln_win`, `ln_zc_nowait`, `abl_r`, `dump_h`/`dump_l`,
  `sync_decode`, `topk_check`/`index_check`, `prof_on`, `helper_n`).
- The failure paths keep this tree's `ep_release(wplan)` (DS4_EP's unreached-layer takes -
  upstream had no such feature).
- `xp_clear` (DS4_PREFETCH's slot release) is a plain launch inside the window's span only
  on this tree; it is journalled via `raw_launch` like the PR's other plain in-window sites
  (a static site - its parameters do not move), so a PREFETCH configuration captures whole
  instead of orphaning and disarming.  `xp_map` runs on the prefetch thread's own stream,
  outside any capture, and stays plain.
- The debug dot file writes `graph_dbg.dot` relative to the run's directory (upstream
  hardcoded an absolute build path of the author's).

## License

The ported code is Project Maya's main tree (`src/`, `include/`), which the intake report
checked per file as MIT - "portable with NOTICE credit" (§2; the Attribution License block
covers only the qwen4moe engine, which this port does not touch).  NOTICE.md's blanket
credit ("Project Maya (Peasant Smith and the Project Maya contributors) - their MIT License
and copyright notices are kept unchanged in LICENSE ... and apply to this code") covers the
ported code; the commits cite the upstream PR and head (`6722598b0`).  No CHANGELOG line at
port time (the house's: at the merge).  The port went through the house procedure's rename
layer: `tools/saguaro/rename_upstream.py --check` on all ten touched files - "nothing to
rename", CHECK OK.

## Tests

CPU gates, all on the ported tree (no GPU used):

- `tools/test_engine_env_names.py` - 8 tests OK.
- `tools/test_settings_doc.py` - 5 tests OK.
- `tools/test_rename_upstream.py` - 37 tests OK.
- `tools/check_pre75.py` - OK (181 CUDA sources; every sm_70+ intrinsic in an sm_61-excluded
  guard).
- `tools/check_hip_compat.py` - OK (every CUDA name/header the HIP build compiles mapped).
- `tools/saguaro/rename_log_prefixes.py --check` and `rename_env.py --check` on the touched
  files - no renameable name left.

Build (compilation only; no GPU run, per the plan): nvcc 13.1
(`/usr/local/cuda/bin/nvcc`), gcc/g++ 14.2, `-DCMAKE_CUDA_ARCHITECTURES=75` (the T4's),
Release, `nice -n 19`, into the new dir `scratch/port-ds4-decode-graphs/build-cuda75`
(the tree's own configure recipe: `-DMAYA_ENABLE_CUDA=ON -DMAYA_NATIVE_EXPERTS=ON
-DMAYA_BUILD_TESTS=OFF -DCUDAToolkit_ROOT=/usr/local/cuda`; ggml via the pinned
FetchContent commit).  The `maya-ds4` target builds and links: `saguaro-ds4`, 56 MB.

The build's only error was the port's own: glm_fast.cu's `std::memcpy` in the hook install
with this tree's `<cstring>` inside the `MAYA_USE_HIP` guard - fixed by moving the include
out of the guard (`0cf289395`).  Warnings: one new, cosmetic - the PR's own line's
extern-init note on `glmf_launch_hook`'s strong definition (ds4_kernels.cu:104; the weak
symbol's override is the point of the line, and it is verified in the binary's symbol
table: `glmf_launch_hook` D/defined, `glmf_hook` T).  The rest are the base's (per-arch
guards: the attn kernels' unused `NW`, the unused `mma_ldsm_x4`/`mma_bf16`/`split_bf16x2`
helpers, glm_fast's `prof_h`) - none in a touched hunk.  The CPU gates above were re-run
after the fix and stay green.

## GPU tests - left to the manager

The card script is `scratch/port-ds4-decode-graphs/run.sh` (scratch, not committed; the
manager copies it with the branch).  Per host class it builds `saguaro-ds4`, runs the
same-state exactness check (`--graphs-check`), then the A/B (`SAGUARO_DS4_GRAPHS` unset
against `=1`, N greedy tokens), and prints the graphs' state (the engine's own line), the
exactness verdict and eager-against-graphs tok/s:

- T4 (sm_75, CUDA): the graphs' home class - expect GC IDENTICAL and a speed gain.
- P40 (sm_61, CUDA): same, but a CUDA 12.x toolkit is required (CUDA 13 dropped Pascal;
  the script refuses an sm_61 build with CUDA 13 and says why).
- RX 9070 XT (gfx1201, HIP): the graphs' model half stays OFF by design (`graphs_env`
  returns false on HIP - hipGraph untested; the hooks journal on HIP as on CUDA).  The
  honest result for this class: identical tokens, no speed change.
- Mac (Metal): N/A - DS4 is a CUDA/HIP engine; the script says so and exits 0.

The caveat the script prints with its verdict: this base's prompt path is not deterministic
across runs (measured, eager against eager, the FP16 GEMM experts of a multi-row prompt),
so on a multi-row prompt an A/B token-stream mismatch is NOT a graphs verdict - the GC line
(same state, same prompt) is.  On a one-row prompt the A/B streams should be one.

Bring-up hooks if a class misbehaves: `SAGUARO_DS4_GRAPHS_DEBUG=1` (the match's, the fill's
and every window's findings on stderr), `SAGUARO_DS4_GRAPHS_FUSE=N` (a static site's shape
bent from the Nth refill on - proves the refusal-disarm machinery live),
`SAGUARO_DS4_GRAPHS_MAX_WIN=` (the bucket's window cap).

## Open questions / risks

1. Divergence risk (the intake's med-high): the capture runs on a tree whose kernels differ
   from v1.2.1's.  The design contains it - every launch in the window is journalled or the
   capture disarms - but the first GPU run per class is the real test.  The fail-closed path
   was exercised by construction (an unhooked launch on the captured stream leaves an orphan
   node; a journal that cannot hold marks `bad`; a shape the bucket will not hold recaptures
   within the recap budget, then disarms).
2. `xp_clear`'s `raw_launch` conversion goes one launch beyond the PR's literal text - the
   site exists only on this tree (DS4_PREFETCH).  Without it a PREFETCH configuration
   orphans and disarms on the first captured window; with it the configuration captures
   whole.  Flagged here because it is an adaptation, not a port.
3. The thread-formation path needs `SAGUARO_DS4_COPY_IDLE=0` (the copy-idle events would
   become records inside the graphs, their outside waiters not always between executions);
   the gate says so in its one line.
4. `SAGUARO_DS4_GRAPHS_MAX_WIN` is not in docs/SETTINGS.md - as upstream (the PR documents
   only GRAPHS / _DEBUG / _FUSE).  Added here if the manager wants it documented.
5. Windows: the graphs' dlopen sites are guarded `#if !defined(_WIN32)` (they return null
   elsewhere) - a Windows build compiles the feature off; untested here, as everywhere in
   this port (no Windows box in the loop).