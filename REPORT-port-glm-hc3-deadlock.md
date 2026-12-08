# REPORT-port-glm-hc3-deadlock — the GLM hc3 cooperative-launch deadlock fix, ported (upstream PR #1545)

Task: PLAN-port-glm-hc3-deadlock.md — port the cited intake item (REPORT-up-maya-1207.md top-10 item 4, #1545,
"GLM hc3 cooperative-launch deadlock fix") onto saguaro/dev (base ec20e9978), exactly what the upstream
commit(s)/PR do, behind a switch per the plan's rule, built into a new dir under nice -n 19, CPU/syntax tests
only, a card script for the manager per the 12-07 per-host-class rule. No GPU runs here: nothing was executed on
any card, no engine run, no nvidia-smi. Target 1.3.6 (VERSION says 1.3.5-dev; the CHANGELOG line is the merger's,
house practice — see open questions).

## 0. What the fix is, and why it applies

Upstream mw00/project-maya PR **#1545** ("GLM: prevent hc3 grid-barrier deadlock with cooperative launch",
author salty-solnet, **OPEN** at fetch time, two commits): `303c5e839` "hc: run the grid spin barrier only via
cooperative launch (freeze 1447)" (a cherry-pick of `0843f5fa7`) + `7dfbda196` "hip_compat: map
cudaLaunchCooperativeKernel to hipLaunchCooperativeKernel". It fixes upstream #1447: the hc2/hc3/hc3_rows kernels
spin on a grid-wide barrier (`grid_barrier`, src/kernels/cuda/glm_fast.cu:2457) that is only sound when the whole
grid is coresident; a normal launch guarantees nothing about block scheduling order or SM availability (the
boot-time occupancy check in `hc_mode` runs once per process and cannot see kernels co-resident at launch time —
measured upstream at a live freeze: 29 of 32 hc3 blocks resident on 11 SMs, the other 3 never scheduled, the
barrier spun forever → the card pinned at 100% and the host wedged in `draft_finish`'s stream sync). The fix
launches the barrier kernels through `cudaLaunchCooperativeKernel`, which brings the grid up only when every block
is coresident; a refused launch says so once and falls through to the barrier-free `hc_kernel` reference path
(`hc_rows` falls to one launch a row).

Applicability (the plan's evaluate gate): the survey grades #1545 **PORT**, not evaluate/conditional — "hc3_kernel/
grid_barrier are ours (src/kernels/cuda/glm_fast.cu)", "GLM DFlash2 ON is our config (4x T4 + Mac CUDA side)".
Verified in this tree: `grid_barrier` at src/kernels/cuda/glm_fast.cu:2457, the barrier kernels `hc2_kernel`
(:2470), `hc3_kernel` (:2705), `hc3_rows_kernel` (:2714), the launch sites in `hc_rows`/`hc` (:6090-6124 pre-port)
— all present, all now behind the cooperative launch. The fix is CUDA/HIP sources only: **Mac Metal is unaffected**
(the survey says so; Metal's own gridbar is engines/qfn's, untouched). The callers (`gf::hc`/`gf::hc_rows` in
glm_fast_path.cu:8164/8237, glm_rows.cu:383/399/487, glm_window.cu:961) are plain stream calls — none is inside a
CUDA-graph capture (the only capture in the GLM path, glm_dflash.cu:1660's 3-part draft graph, captures the
drafter's own kernels, not the hc family), so no capture-mode interaction exists.

## 1. License and credit

The main tree (`src/`, `include/`) is MIT (REPORT-up-maya-1207.md §2); the PR is an external contributor's work on
upstream Project Maya, whose contributors NOTICE.md already credits ("Project Maya (Peasant Smith and the Project
Maya contributors) and Strata ... their MIT License and copyright notices are kept unchanged"). No separate NOTICE
paragraph was added — the same reasoning the #7884 port recorded ("NOTICE.md already credits it"). The citation
lives in the commit messages per the house procedure ("(upstream <hash>, ported)"): the code itself is ported
**byte-identical** — the `+`/`-` lines of this port's diff were diffed against the PR's diff fetched with `gh`
(scratch/port-glm-hc3-deadlock/pr1545.diff): identical, zero deviations. No env var, no name, no string needed the
SAGUARO_ rename layer (the PR adds none).

## 2. What changed (three named-path commits)

1. **6cdaac926** — `include/maya/hip_compat/cuda_runtime.h`: +1 line, `#define cudaLaunchCooperativeKernel
   hipLaunchCooperativeKernel` (upstream 7dfbda196), in the PR's exact spot (after `cudaLaunchHostFunc`, before
   `cudaMalloc`). Without it the AMD build dies on the unmapped name — upstream's own commit 1 broke it that way
   and commit 2 fixed it; **here the mapping goes in FIRST**, so every commit passes the repo's own gates. That
   order swap is the only deviation from upstream's sequence; the content is identical.
2. **92af4d4d3** — `src/kernels/cuda/glm_fast.cu`: +29/-11 (upstream 303c5e839). `coop_barrier_launch()` after
   `hc_mode` (the helper: the cooperative launch, the error cleared with `cudaGetLastError()`, the refusal said
   once on stderr, `false` on refusal); `hc_rows`' one-launch branch and `hc()`'s mode-3 and mode-2 branches take
   it, falling through to the existing barrier-free `hc_kernel` path on refusal. The kernel bodies, `hc_mode`'s
   checks and the fallback are untouched. One context difference between the trees, disclosed: upstream's `hc()`
   carries an `n_embd > 4096` `shape_refused` guard our tree does not — not part of this port, left as ours.
3. **fe9e3a7a6** — `scratch/port-glm-hc3-deadlock/run.sh` (force-added past the gitignored scratch/, the house way
   for scratch card scripts, mode 644): the manager's card script, five modes — see §5.

Nothing else moved: no new env read (tools/test_repeatable_switches.py is unaffected — the port adds no switch to
classify), no CHANGELOG line (the merger's, house practice), serve/ untouched (serve/qfn_engine.py not engaged, no
server.py change, nothing owed to tools/saguaro/extract_qfn_engine.py), no docs change (no user-visible knob).

## 3. The switch decision: none — ON unconditionally as upstream has it

The plan's rule: "Behind a switch default OFF if numerics change, else ON only if bit-identical (prove with the
repo's exact tests)." No arithmetic moves: a successful cooperative launch runs the **identical kernel on the
identical grid with the identical arguments** — only the launch API differs — so the result is bit-identical to the
old path **by construction**. The refusal fallback (`hc_kernel`) only ever replaces a situation where the old code
would have deadlocked or spun forever (the bug being fixed); the survey's own grading is "correctness fix (same
intended tokens)". Upstream ships no switch. Precedent: the ple-reader-lock port ("none - no arithmetic touched,
bit-identity proven with the repo's exact tests, ON unconditionally as upstream has it"). The bit-identity proof
the plan wants is the repo's exact tests — `glm_rows_kernels_test` (hc_rows' one-launch rows vs `hc()` a row,
bitwise, GPU) and the before/after decode A/B — which need a card: they are items 2-3 of the manager's list (§5).
The card script's ab mode falsifies the claim with exit 2 if any answer differs. One honest caveat (§6 Q2): if a
launch is REFUSED on the card (contention), the fallback's bits can differ from hc3's — the script greps the
engine log for "cooperative launch refused" so a token diff and its cause are distinguishable; on an idle card the
count should be 0.

## 4. Tests run (CPU-only, one at a time; results)

The plan names no test module; the two gates below are the repo's own CPU checks for the changed header (the PR's
own commit message names them), and the builds are the plan's "build into a NEW dir (nice -n 19)" — GPU code
compiled, never run.

- **tools/check_hip_compat.py** (venv python, CUDA_VISIBLE_DEVICES=): rc 0 — "every CUDA name and header the HIP
  build compiles has a mapping, no inline PTX, and no void* arithmetic". (The SyntaxWarning is the known box noise
  the reviews classed; rc 0 as always.)
- **tools.test_hip_compat** (venv python): Ran 5 tests, OK (16.4 s) — includes the mapping test over the whole
  tree; the ROCm-clang syntax half skips (no ROCm on this box, SAGUARO_HIP_SYNTAX_ROCM unset).
- **CUDA build, new dir scratch/build-port-glm-hc3, nice -n 19**: nvcc is not on this box's PATH; the repo's own
  toolchain probe (saguaro.toolchain_for) found /usr/local/cuda/bin/nvcc (CUDA 13.1.115) working with the default
  g++ 14.2. Configure (Release, sm_75): first pass MAYA_NATIVE_EXPERTS=OFF/TESTS=OFF → **maya_kernels 46/46 rc 0**
  (the changed TU included); then the pinned llama.cpp fetched via the repo's own getter (setup.get_llama_cpp, the
  3cf03257f zip — a network read into the worktree) and reconfigured MAYA_NATIVE_EXPERTS=ON +
  -DMAYA_GGML_DIR=third_party/llama.cpp → **maya target 84/84 rc 0, saguaro-glm linked** (98,086,128 B). The
  binary references `cudaLaunchCooperativeKernel@libcudart.so.13` (nm) — the symbol resolves.
- **Zero new warnings, proven**: the whole maya_kernels build's 40 warnings and the engine build's 8 (all in
  glm_fast_path.cu, a file this port does not touch) were compared against the PRE-port file: glm_fast.cu from
  HEAD~2 extracted to scratch and compiled with the identical flags (build.ninja's own command line) → rc 0 with
  the **same 7 warnings** (6x #177-D unused + 2x #549-D prof_h), identical text modulo the 18-line shift the
  +29/-11 causes. No warning lands on any line this port touched.
- **run.sh off-card**: bash -n clean; MODE=dry prints the five modes' commands and writes nothing; the four error
  paths (missing BINs, unknown MODE, unknown BUILD_KIND, the production port 5812) fail with their messages;
  write_test_config exercised on a synthetic config (exe replaced, api_key dropped, SAGUARO_GLM_SLOT_DIR added
  under OUT, the card's own args kept); the DONE-line tok/s parser exercised on a synthetic log (the warm-up's
  line skipped, q1/q2's printed).
- **Not run** (GPU, the manager's): every ctest GPU test (glm_rows_kernels_test et al), every engine run, the
  HIP compile (no ROCm here), the sm_61 compile (needs a CUDA 12.x toolkit). No nvcc device code was executed;
  compilation only.

## 5. The manager's card script — per host class (the 12-07 rule)

`scratch/port-glm-hc3-deadlock/run.sh` (committed, fe9e3a7a6), five modes. Which classes apply and what each
prints (exactness = the greedy answers identical across the pre-port and post-port binaries — the port has no
switch, so "on vs off" is before vs after; speed = the DONE lines' decode tok/s per arm):

- **T4 sm_75 (4x) — the primary class; GLM DFlash2 is served here** (docs/SPEEDS.md 17.3/364 row):
  1. build before (saguaro/dev ec20e9978) and after (this branch) saguaro-glm — compiles proven here, rc 0;
  2. `MODE=test` — `ctest -R glm_rows_kernels_test` from a `-DMAYA_BUILD_TESTS=ON` build: the repo's own bitwise
     test (hc_rows' one-launch rows vs hc() a row) — **exactness on the card**;
  3. `MODE=ab` — REPEATS (2) alternating arms, warm-up + the dflash_vs_mtp question pair greedy: **exactness
     (identical answers, exit 2 if any differs) + speed (tok/s per arm)**; prints the "cooperative launch refused"
     count (expect 0 on an idle card);
  4. `MODE=stress` — the survey's S8 recipe (DFlash2 ON per the config, ROUNDS x PAR concurrent
     STRESS_MAXNEW-token requests, the first half's clients cut mid-stream, then /health + a final question): the
     deadlock scenario; the post-port engine must survive. `ALLOW_BEFORE_STRESS=1` also runs the pre-port binary —
     the manager's explicit choice, it is exactly the one that can pin the card (#1447).
- **RX 9070 XT gfx1201 (HIP) — build only**: GLM is not served there (SPEEDS.md's GLM column is empty), so no
  exactness/speed applies; `MODE=build BUILD_KIND=hip BUILD_ARCH=gfx1201` proves the hip_compat mapping compiles
  under ROCm's clang — the break upstream's commit 1 had, and upstream's own note says the mapping was "NOT yet
  compile-tested on a real HIP toolchain". (This box has no ROCm; tools/hip_syntax_check.py is the lighter gate on
  any ROCm box.)
- **P40 sm_61 — build only**: GLM is not served there either; the change is arch-neutral (cooperative launch is
  sm_60+). `MODE=build BUILD_KIND=cuda BUILD_ARCH=61` with a CUDA 12.x toolkit (CUDA 13 refuses sm_61).
- **Mac Metal — NOT APPLICABLE**: the port is CUDA/HIP sources only; nothing to run or build there for this change.

The script refuses the production port (PROD_PORT 5812) and an occupied port, reads the production config
read-only (test copies under OUT, api_key dropped, the card's own args kept), and writes only under OUT.

## 6. Open questions

1. **PR #1545 is OPEN upstream** (fetched 2026-12-07 with gh): if upstream amends or supersedes it before merge,
   re-diff against this port (the +/- lines are byte-identical today; scratch/port-glm-hc3-deadlock/pr1545.diff
   is the reference).
2. **The refusal fallback's bits**: on contention the coop launch can be refused and `hc_kernel` runs — the only
   case where the post-port tokens could differ from a completed pre-port run (whose old code would have deadlocked
   or gotten lucky there). The script's refusal grep discriminates the case; whether the T4's DFlash2 concurrency
   ever triggers a refusal is a card measurement (the ab/stress refusal counts).
3. **The CHANGELOG 1.3.6 line is owed at merge** (house practice: the merger writes it — 89f6d6ffc's shape; the
   port branches leave it). Suggested substance: GLM's hc2/hc3 hyper-connection kernels now launch their grid
   barrier only via cooperative launch, refusing a partly resident grid and taking the barrier-free path instead —
   the 100%-card deadlock (upstream #1447) cannot recur; no switch, no knob.
4. **The survey pairs #1545 with #1474** (the GLM role-token stop, merged upstream in-range) "as one GLM
   correctness batch" — #1474 is NOT in this task's scope (the plan names #1545 only); noted for the manager.
5. **The first real HIP compile of this change is the manager's** (no ROCm on this box): run.sh's build mode, or
   tools/hip_syntax_check.py --rocm on any ROCm box, before the AMD side trusts it.
6. **hc_rows' "glm rows:" log line** prints "in one launch"/"one launch a row" decided BEFORE the cooperative
   attempt; on a refusal the line can say "in one launch" while the run actually fell back per row — the
   per-call "cooperative launch refused" line (said once) is the accurate evidence. Upstream ships the same
   behaviour; not "fixed" (port EXACTLY).

## 7. Disclosures

- The plan's source report (/data/llm/saguaro-q1-up-maya-1207/REPORT-up-maya-1207.md) is outside the worktree:
  regenerated from this repo's git history (the survey's final state, f39bb5dcd) into
  scratch/port-glm-hc3-deadlock/REPORT-up-maya-1207.md — the plan's "copy the report into your worktree" done
  from git, not from the off-limits path. The upstream PR diff was fetched with `gh` (a network read into the
  worktree); the pinned llama.cpp via the repo's own getter (same).
- nvcc is not on this box's PATH; the toolkit was located through the repo's own toolchain probe
  (saguaro.toolchain_for → /usr/local/cuda/bin/nvcc), and CMake was given -DCMAKE_CUDA_COMPILER for it (CMake's
  own search does not look in /usr/local/cuda/bin). One early `ls /usr/local/` (the toolchain hunt) listed a path
  outside the worktree — disclosed; nothing outside the worktree was read, listed or written after it, and no
  data path was touched.
- The build dir scratch/build-port-glm-hc3 is configured MAYA_BUILD_TESTS=OFF (the engine build needed no test
  targets); run.sh's test mode says so and the manager's build configures -DMAYA_BUILD_TESTS=ON.
- No GPU run of any kind: no CUDA/HIP binary executed, no engine run, no nvidia-smi; the builds compile GPU code
  only (the plan's "build GPU code" allowance). No sub-agents. Relative paths throughout (the one absolute-path
  exception is the allowed /opt/llm/saguaro/.venv/bin/python). scratch/ holds the evidence (the recovered report,
  pr1545.diff, mine.diff, the base file + its warnings log, the build logs, the synthetic-config exercises) and
  stays uncommitted under scratch/, the house way. The PLAN file stays uncommitted per the plan's rule; this
  REPORT is committed with -f past the shared info/exclude that names REPORT-*.md, per the run's operator
  instruction (the precedence the ple-reader-lock and qwen4-toolcall reports recorded).