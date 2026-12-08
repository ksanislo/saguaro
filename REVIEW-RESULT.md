# REVIEW-RESULT: port-ds4-decode-graphs (project-maya#1590, DS4 decode windows as CUDA graphs)

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff ec20e9978..HEAD` (the port `d2e72e25a` + build fix `0cf289395` + the report commit) against
PLAN-port-ds4-decode-graphs.md and REPORT-port-ds4-decode-graphs.md. Read-only, in-worktree; no code edited.
The port is opt-in (`SAGUARO_DS4_GRAPHS`, default off) and fail-closed (every refusal disarms to eager with one
stderr line). Nothing blocks the merge: the default (off) configuration is behaviour-preserving, and the one
medium residual (M1) is opt-in and gated by the manager's `--graphs-check`. Findings by severity below, then
what was verified correct, then the GPU tests left to the manager.

---

## M1 (MEDIUM - residual correctness, opt-in + GPU-gated): a static site's parameter BYTES are not verified in production

The graphs' correctness rests on the static/dynamic split: dynamic sites (`graphs::Dyn`) are re-fed every replay
from the window's own fill journal; static sites must "journal the same values every replay" and are checked for
SHAPE only.

- `graphs_refill` (src/ds4/ds4_model.cu:24963 `if (c.dyn)`) re-feeds only the dynamic nodes
  (`cudaGraphExecKernelNodeSetParams`). For a static site it compares grid/block/smem and refuses on a move
  (:24985-24997), but the parameter-BYTE comparison is debug-only and report-only -
  `if (graphs_debug() && f.n > 0)` at src/ds4/ds4_model.cu:25001, with the comment at :24998 "only reported,
  never refused".
- `graphs_audit` (the recap's safety net) compares dynamic sites' bytes but skips static ones:
  `if (!a.dyn) continue;` (src/ds4/ds4_model.cu, in graphs_audit's per-entry loop). It checks a static site's
  k/n/dyn/smem/grid/block/sz, never its argument bytes.

Consequence: a site MISJUDGED as static - one whose read values move with the window (a position, a row count)
but whose grid/block/smem stay put - is replayed with the capture's baked (stale) bytes. Neither the refill nor
the audit refuses it in a production run; the only thing that catches it is the `--graphs-check` token-stream
comparison (a second-and-later window of the bucket diverges). The design's defence is the completeness of the
`Dyn` marking (thorough here: routing, attention, KV, hand-offs, all-reduce, finish, ring_to_ext/ext_to_ring,
compress_win, index_score, topk, cand_blocks, sparse_attn, xfer_put/get, wait_flags, set_flag, allreduce,
moe_gate_up/moe_down/win_experts, route_publish/ahead/pair, wait_seq, signal_seq, route, stream_fetch[_win]),
plus `kGraphFirstPos = 64` (the churn window the buckets wait out) and the `graphs_phase` topology hash. That
completeness is asserted, not machine-checked off-debug.

Not FIX-FIRST because: the feature is off by default; a misjudged static site is a narrow case the marking
appears to cover; everything else is fail-closed; and `--graphs-check` (which the card script runs) is the gate.
Recommendation: the manager treat `--graphs-check` as the acceptance gate for this, and consider hardening -
compare a static site's READ bytes (excluding the inert lazy tails) in `graphs_refill` by default, not only
under `SAGUARO_DS4_GRAPHS_DEBUG`.

---

## Nits (LOW, none blocking)

**N1 - non-gated touches to the eager path.** The brief requires the feature-OFF behaviour to be unchanged
("byte-identical paths"). Four changes are NOT gated on graphs being on. All are semantically inert when off,
so the observable off behaviour holds; flagged only because the rule is strict:
- `wait_seed`'s new `&& e.st != s` (src/ds4/ds4_model.cu:8494) is ungated. `ev_seed` is recorded on `d.st` at
  both sites (src/ds4/ds4_model.cu:5358, :19708), so a same-stream wait is a no-op the stream's own ordering
  already gives - dropping it is behaviour-identical. (The `graphs_armed && graphs_on` early return at :8492 IS
  gated, and is backstopped by the tail sync at :24646.)
- `Rows lim{}` / `cl{}` / `tr{}` / `cr{}` / `AttnRows ar{}` (src/ds4/ds4_model.cu:25865, :25911, :25922,
  :25935, :26027) are ungated zero-initialisations. The rows past the count are never read (inert), so the
  kernels' outputs are unchanged; the change makes the staged bytes deterministic for the graphs audit (and
  deterministic rather than garbage is strictly safer for the eager path too).
- The `graphs::Dyn dyn;` markers (many sites) are no-ops when off (`Dyn()` only sets `t_dyn` when
  `t_mode != kEager`, src/ds4/ds4_pdl.cuh). They cost one thread-local read per call - the acknowledged
  "one thread-local read a launch" (src/ds4/ds4_pdl.cuh:34) - a small perf overhead on the default path, not a
  behaviour change.
- `moe_win_group` (src/kernels/cuda/glm_fast.cu:7430) routes through the installed hook even when graphs are
  off: in the ds4 engine `glmf_launch_hook` is the strong non-null `glmf_hook`, so the launch goes
  `glmf_hook -> graphs::note` (returns false, `t_mode == kEager`) `-> cudaLaunchKernel` with the same
  kernel/grid/block/args/smem, and `launch_check("moe_win_group")` still runs. Functionally identical to the
  old `<<<>>>`. The GLM engines (which do not link ds4_kernels.cu) keep the weak-null `<<<>>>` path unchanged.

**N2 - `cuKernelGetName` argument order (debug-only).** `kernel_name` (src/ds4/ds4_model.cu:24880-24894) and the
orphan dump (:25088-25099) dlsym `cuKernelGetName` and call it `kname(&nm, kf)` - (name-out, kernel-handle). The
driver API's name getters are not uniform on argument order; if `cuKernelGetName` is `(CUkernel, const char**)`
(handle first), the arguments are reversed and the lookup either returns "?" or passes a bad pointer. Reachable
only under `SAGUARO_DS4_GRAPHS_DEBUG=1` on a match/refill finding - no production impact. Worth a one-line
confirmation against the driver header; the `?` fallback already contains a wrong order.

**N3 - duplicated comment.** The glmf_hook explanation appears twice in src/ds4/ds4_kernels.cu - :85-88 (before
`namespace {`) and :89-92 (inside it). Cosmetic.

**N4 - `SAGUARO_DS4_GRAPHS_MAX_WIN` undocumented.** Not in docs/SETTINGS.md (the report's open question 4;
upstream documents only GRAPHS/_DEBUG/_FUSE). The two documented rows (SETTINGS.md, the +3 hunk) are correct and
`test_settings_doc.py` passes. Minor; add if the manager wants the toggle discoverable.

---

## Observations (not defects)

**O1 - the HIP build of the hook code is unverified.** The graphs hook layer is guarded `!MAYA_DS4_IQ_ONLY`, not
`!MAYA_USE_HIP` (src/ds4/ds4_pdl.cuh:44, :168), and `glmf_hook`/`note` in src/ds4/ds4_kernels.cu are not
HIP-guarded. So on HIP they compile, `moe_win_group` routes through `glmf_hook -> cudaLaunchKernel`, which
`include/maya/hip_compat/cuda_runtime.h:104` maps to `hipLaunchKernel`. The coder built CUDA sm_75 only (no
hipcc on this host). The CUDA 13.1 signature is `cudaLaunchKernel(const void*, dim3, dim3, void** args, size_t
sharedMem, cudaStream_t)` - args FOURTH (verified: the port's order compiles, the smem-before-args order does
not). If `hipLaunchKernel`'s parameter order differs, the HIP build of `staged`/`glmf_hook` breaks at compile
time (or mislaunches). `check_hip_compat.py` checks the name mapping, not the signature. The manager's RX 9070
XT (gfx1201) HIP compile is the gate; a build break there would be immediate. The model half is off by design on
HIP (`graphs_env` returns false, src/ds4/ds4_model.cu), so only the hook layer is exposed.

**O2 - the core graphs logic has no CPU test.** capture/match/refill/audit/disarm are inherently GPU-only. The
CPU gates that exist (and that I re-ran) are naming/lint sanity, not graphs logic: `test_engine_env_names.py`
8 OK, `test_settings_doc.py` 5 OK (both match the report). The real verification is the manager's per-class
`--graphs-check`. Inherent and acceptable; the GPU run is the true gate, and the fail-closed design means an
untested corner degrades to eager rather than to wrong output.

**O3 - the fill-journal clear before launch is load-bearing and subtle.** On a bucket hit, `graphs_run` clears
the fill journal (`gfill.mem[di].jr.a.clear()`) after `graphs_refill` and before `cudaGraphLaunch`, while the
re-feed's `kernelParams` pointed into that arena. This is safe under the documented `cudaGraphExecKernelNodeSetParams`
semantics (the argument VALUES are copied into the exec at SetParams time, so the arena is not referenced after);
the ordering is also safe even under reference-holding semantics because `gfill`'s buffer is not freed until the
next window's `gfill = GraphWin()`. Noted only because correctness here depends on a CUDA detail the code does
not comment.

---

## Verified correct (no finding)

- **`cudaLaunchKernel` argument order** (src/ds4/ds4_pdl.cuh:146, src/ds4/ds4_kernels.cu:99):
  `(func, grid, block, void** args, size_t smem, stream)` - args fourth. Verified empirically against the real
  CUDA 13.1 header: the port's order compiles clean (exit 0); the `(func, grid, block, smem, stream, args)`
  order I first recalled fails to compile ("argument #4 does not match"). The port is right.
- **Locks/threads/stdout**: no new lock. The graphs code reuses the existing `Worker` submit/wait
  (src/ds4/ds4_model.cu:1141, mutex+cv) strictly sequentially - the lead submits all members then waits, then
  submits the re-feeds then waits; `run_dev` is the leaf and takes no Worker mutex (the only `->submit` inside
  it, :26306, is an unrelated `rx_api->submit`). No nested acquire of the non-reentrant `mu`. Per-member
  `graphs::t_journal`/`t_mode`/`t_dyn` are `thread_local`, set and reset on each member's own worker thread
  (par) or on the calling thread (single-GPU traverse). New engine output is single complete `fprintf(stderr)`
  lines (the disarm line, the gate line, the check verdict); no stdout interleaving introduced.
- **Generated file**: serve/qfn_engine.py is NOT in the diff (`git diff --name-only` clean of serve/); no
  generator run needed. The brief's "changed only via source + generator" rule is moot here.
- **No paths outside the repo, no secrets**: scanned every added line; the only `/data`-shaped string is the
  REPORT's own upstream attribution prose (`mw00/project-maya#1590`), not a code path. No credentials, tokens,
  or absolute build paths in committed code (the debug dot file is the relative `graph_dbg.dot`,
  src/ds4/ds4_model.cu, replacing upstream's hardcoded author path - a sound house adaptation).
- **Feature-OFF default**: `graphs_gate` latches off silently when the env is unset ("not even asked: silence",
  src/ds4/ds4_model.cu); `graphs_want` short-circuits on `graphs_armed && graphs_step && ... && graphs_gate()`.
  With the switch unset, decode runs the eager path exactly as before (modulo the inert N1 touches).
- **Fail-closed**: a capture error, a journal past `kMaxEntries`/`kMaxArena`/`kMaxArgs` (src/ds4/ds4_kernels.cu),
  an orphan node (`graphs_match`), a shape that leaves the bucket, an audit mismatch, or an instantiate failure
  each disarms graphs for the run with one stderr line and runs the window eager from a restored start
  (`GraphSnap`/`restore`). The `SAGUARO_DS4_GRAPHS_FUSE` hook bends a static grid to prove the disarm live, and
  un-bends before the audit reads the journal.
- **House adaptations** are sound and disclosed: `SAGUARO_`-prefixed env names read through `saguaro_env`
  (the bare `DS4_CACHE_MARGIN` literal would fail `test_engine_env_names.py`); the `ep_release(wplan)` kept on
  the failure paths (this tree's DS4_EP); `xp_clear` journalled via `raw_launch` (a site only this tree has -
  flagged in the report as beyond the PR's letter, and correct: a plain in-window launch would orphan and disarm
  a PREFETCH configuration); the v1.2.1-only features stripped with their gate branches.
- **Build**: the `saguaro-ds4` binary is present (56 MB) in the new scratch build dir; the report's build
  claims (nvcc 13.1, sm_75, the one port error fixed in `0cf289395` by moving `<cstring>` out of the HIP guard,
  the one cosmetic extern-init warning on `glmf_launch_hook`'s strong definition) are consistent with the tree.
- **CPU gates re-run here, one at a time, CPU-only, no GPU**: `tools/test_engine_env_names.py` 8 OK,
  `tools/test_settings_doc.py` 5 OK - both match the report. (The plan names no test module explicitly; these
  are the report's gates most directly tied to this port's new env names and SETTINGS.md rows.)
- **Commit hygiene**: the two code commits (`d2e72e25a`, `0cf289395`) touch only their named paths; no
  Co-Authored-By / Claude-Session / Assisted-by trailers; REPORT force-added past the shared exclude (the house
  way), PLAN and scratch/ uncommitted.

---

## GPU tests left to the manager (none run here - no GPU, no engine, no nvidia-smi)

The card script is `scratch/port-ds4-decode-graphs/run.sh` (scratch, uncommitted; the manager copies it with
the branch). Per host class, build `saguaro-ds4`, run the same-state exactness check (`--graphs-check`) and the
A/B, print the graphs' state + the GC verdict + eager-against-graphs tok/s:

1. **T4 (sm_75, CUDA)** - the graphs' home class: expect `GC IDENTICAL` and a speed gain.
2. **P40 (sm_61, CUDA)** - same, but needs a CUDA 12.x toolkit (CUDA 13 dropped Pascal; the script refuses an
   sm_61 build with CUDA 13 and says why).
3. **RX 9070 XT (gfx1201, HIP)** - **the HIP compile is the first gate (O1)**: the hook layer
   (`staged`/`glmf_hook` through `hipLaunchKernel`) is untested here. The model half stays off by design
   (`graphs_env` false on HIP), so the honest result is identical tokens, no speed change.
4. **Mac (Metal)** - N/A (DS4 is CUDA/HIP); the script says so and exits 0.

`--graphs-check` is also the gate for **M1** (a misjudged static site diverges on the second-and-later window of
a bucket). Caveat the script prints: this base's prompt path is not deterministic across runs (the FP16 GEMM
experts of a multi-row prompt), so on a multi-row prompt an A/B token-stream mismatch is NOT a graphs verdict -
the `GC` line (same state, same prompt) is. On a one-row prompt the A/B streams should be one.

Bring-up hooks if a class misbehaves: `SAGUARO_DS4_GRAPHS_DEBUG=1` (match/fill/window findings on stderr - note
N2's `cuKernelGetName` order lives on this path), `SAGUARO_DS4_GRAPHS_FUSE=N` (proves the refusal-disarm
machinery live), `SAGUARO_DS4_GRAPHS_MAX_WIN=N` (graphs for the first N decode windows, then eager - the
one-process same-state A/B).

---

*Review ran read-only in-worktree: git reads, source reads, greps, and two CPU-only Python gates run one at a
time; one compile-only `nvcc -fsyntax-only`-class check of a scratch signature probe under scratch/ (no GPU, no
binary run). Relative paths only in shell; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents;
scratch files under scratch/review-ds4-graphs/ only. The shared info/exclude was confirmed only via
`git check-ignore`, never read directly. No GPU run of any kind. REVIEW-RESULT.md is force-added past the
exclude that names it (:42), the house way per the sibling reviews; nothing else committed; no attribution
lines.*