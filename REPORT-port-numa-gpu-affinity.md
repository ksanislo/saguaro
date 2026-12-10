# REPORT-port-numa-gpu-affinity — bind the engine's host threads to the active GPU's NUMA node

Task: `PLAN-port-numa-gpu-affinity.md` (PolyStrata PR 607 port; up-poly-1209 top #1). Date: 2026-12-10.
Role: coder, unattended. Base: `saguaro/q1-port-numa-gpu-affinity` @ `39e2655b4` (dev, 1.3.6-dev; the plan's
"Base: saguaro/release/1.3.5" rides in as dev's `4e48ba287` merge — the worktree was already cut here, and the
CHANGELOG's 1.3.6 section the plan names exists on this base). Four commits: `1e62182a3` (step 1, the pure
helpers + test), `fa6d2fcb4` (step 2, the runtime + wiring), `cd650b42e` (step 3, the docs + credit),
`9883db8df` (a comment nit in the step-2 block).

## 0. What the plan asked, and the one deviation

Port PolyStrata PR 607's GPU-node NUMA bind into engines/qfn behind a `SAGUARO_*` switch, default OFF, credit the
source (NOTICE.md + commit body, MIT), say whether output bits change, CPU tests + compile checks only, CHANGELOG
one line under 1.3.6, commit per step.

The plan's Source line names `/data/llm/ref/polystrata` (outside this worktree — not read) **and** the `gh` command
(`gh pr diff 607 -R simplexai-labs/PolyStrata`); the diff was taken with the named `gh` command into
`scratch/pr607.diff` (1319 lines; a public-repo read, the same kind the 1209 survey used) — no deviation from the
plan's own instruction. `REPORT-up-poly-1209.md` §3 #1 was read with `git show saguaro/q1-up-poly-1209:...` (the
branch is in this repo's history). Nothing outside the worktree was read or written except the run's own
`/opt/llm/saguaro/.venv/bin/python` (the allowed interpreter, for `tools/test_settings_doc.py`); `scratch/`
(gitignored) holds the diff, the logs and the probe programs.

## 1. What was already in the tree (the plan's "check what ... already pin")

- `SAGUARO_NUMA_PLACE` (engines/qfn/src/core/numa_place.cpp, generate.cpp:6215-6227): per-stage HOST MEMORY on each
  card's node for a layer split whose cards sit on different nodes (mbind/move_pages, platform/numa.cpp), and the
  pinned staging buffers follow it (pin_budget.hpp:82 `numa_host_alloc(..., numa_place_current_node())`).
- `SAGUARO_NUMA_POOL` / `SAGUARO_NUMA_SPLIT` (kernels/cpu/pool.cpp:757-915): the CPU expert pool splits its workers
  across the nodes by itself from 2 on; workers pin themselves to their own cores (pool.cpp:960).
- `SAGUARO_PARALLEL_LOAD` (generate.cpp:7493-7502, expert_source.cpp:6300+): a node's load threads read that node's
  layers, pinned to the node's CPUs (first touch).
- `SAGUARO_STAGE_SERVE` (generate.cpp:17485+, include/strata/program/stage_cores.hpp): each split stage's own pool on
  its GPU's node's cores.
- `SAGUARO_PARK_NUMA` (generate.cpp:6228+), device→node lookup `strata::core::device_numa_node`
  (numa_place.cpp:18: `cudaDeviceGetPCIBusId` + `platform::numa_node_of_pci`, CUDA and HIP through hip_compat).
- src/* engines: ds4 has `DS4_NUMA_STAGE` (a card's pinned hand-off/staging buffers on its node,
  src/ds4/ds4_model.cu:3156-3169) and `SAGUARO_DS4_NUMA_BALANCE` (ds4_main.cpp:5099); mm3 names the DS4_NUMA_STAGE
  lesson (src/mm3/mm3_model.cu:388). Neither has a driving-thread bind — the 1209 report scopes PR 607's port to
  "QFN host side", so this port does too (open question 3).

**The missing piece** (the plan's words): the engine's own driving/launching thread — and the threads it starts —
bound to the card's node. That is what this port adds; the memory half above is untouched.

## 2. What changed

### Step 1 — `1e62182a3`: the pure decision half

- **NEW `engines/qfn/include/strata/platform/gpu_numa.hpp`** (header-only, `strata::platform`): PR 607's
  `cpu_topology.hpp` helpers ported — `is_gpu_numa_card_on` (the switch: on only for exactly "1", whitespace
  ignored; upstream's `STRATA_NUMA_CARD=0` off-switch inverted because ours is default-OFF opt-in),
  `normalize_pci_sysfs_bdf` (strict: 8-digit domains cut to four, lowercase, function kept, malformed → ""),
  `parse_linux_numa_node`, `parse_linux_id_list`, `parse_proc_status_mems_allowed`, and
  `decide_gpu_numa_bind` = upstream's `decide_linux_numa_node` **minus its page-cache branch** (this tree has no
  `stay_near`'s expert spans to sample — the plan asks for the GPU-node piece only). `kGpuNode` only when every
  participating card sits on ONE node (`gpu_nodes` all ≥ 0 and equal), the node is allowed by
  `Mems_allowed_list` when readable, holds ≥ `max(1, threads)` of the process's CPUs, and ≥ 2 nodes are active
  (a single-node box, or a process an external taskset/cpuset already holds to one node, is a no-op).
- **NEW `engines/qfn/src/platform/gpu_numa_test.cpp`** + CMake registration (`gpu_numa_test`): PR 607's test matrix
  (`test_linux_numa_helpers` / `test_decide_linux_numa_node`, 21 scenarios) minus the page-cache rows, plus a live
  section (the machine's own nodes, the decision on them, a pin read back and the mask restored — the shape
  `numa_test.cpp`'s bound-mapping readback uses).
- Files name their source at the top (the house way; NOTICE.md paragraph in step 3).

### Step 2 — `fa6d2fcb4` (+ nit `9883db8df`): the runtime

- **`engines/qfn/src/platform/numa_cpus.cpp` / `.hpp`**: `numa_allowed_cpus_by_node()` — PR 607's
  `read_linux_numa_allowed_cpus`: per node id, the node's cpulist ∩ the process's own affinity mask (an external
  taskset shows up as the other nodes' lists coming up short); EMPTY on a single-node host (< 2 `node<N>` folders)
  and off Linux — the no-op shape.
- **`engines/qfn/src/program/generate.cpp`** (after the SAGUARO_NUMA_PLACE block, generate.cpp:6228-6285, before
  the expert arena, the CPU pool, the callback warm-up and every later thread exists): with
  `SAGUARO_NUMA_CARD=1`, the participating cards are gathered — the primary (`SAGUARO_PRIMARY_DEVICE`), a layer
  split's stage devices, the helper-cache devices (`--expert-cache-remote`), the P2P peer (`--peer-device`) — each
  one's node read with the existing `strata::core::device_numa_node` (PCI bus id → `/sys/bus/pci/devices/<bdf>/numa_node`,
  CUDA and HIP through the one helper), `/proc/self/status`'s `Mems_allowed_list` parsed, `decide_gpu_numa_bind`
  runs, and on `kGpuNode` `platform::pin_this_thread` binds THIS thread to the node's CPUs. The threads it starts
  later inherit the mask: the arena's loaders first-touch their pages on the card's node, the 0.1.43.1 callback
  warm-up and the driver's lazily-created threads land beside the card, the adapt threads (which only pin themselves
  under `--aux-cpus`) stay under it. The pool's workers still pin themselves to their own cores —
  `SAGUARO_NUMA_POOL`/`SAGUARO_NUMA_SPLIT` and the split decision are untouched, so `threads` is 1 (the one thread
  being bound; open question 2). One stderr line says the bind (with each card's node) or why not (the refusal
  facts: card nodes, node count, active count, mems readability); off Linux with the switch on, one off-line.
  Windows/Metal take the `#else`/non-Linux path: no behaviour, one line if the switch is explicitly set.
- **No serve change**: `serve/qfn_engine.py`'s `child_env` fills from `os.environ` plus the config's `env`
  (qfn_engine.py:4321-4334), so the switch reaches the engine as set — and `serve/qfn_engine.py` was NOT touched
  (the run's "never edit by hand" rule: the extractor paths the rule names, `engines/qfn/serve/server.py` and
  `tools/saguaro/extract_qfn_engine.py`, were deleted in `3b064de7d9` — the file's own header says "This file is
  the source: edit it directly"; no edit was needed anyway).

### Step 3 — `cd650b42e`: the docs and the credit

- **CHANGELOG.md**: one bullet under the first `### Saguaro 1.3.6 (unreleased)` (what it does, the refusals, the
  pool's pins unchanged, thread placement only, upstream's measurements: decode +10.9% Qwen4-35B-A3B UD-Q4_K_XL /
  +27.3% Inkling-2-Mini UD-Q3_K_XS, prefill +18.7%, dual-socket Xeon 8473C + 4x RTX PRO 6000).
- **docs/SETTINGS.md**: a `SAGUARO_NUMA_CARD` row beside `SAGUARO_NUMA_PLACE` (the house anchor for engine env
  switches).
- **tools/test_settings_doc.py**: `SAGUARO_NUMA_CARD` joins the Qwen `ENGINE_CHECKED` list beside its NUMA
  siblings (the test's own rule: a checked setting the docs carry).
- **NOTICE.md**: the PolyStrata credit paragraph (MIT License, Copyright (c) the PolyStrata contributors,
  https://github.com/simplexai-labs/PolyStrata — PR 607's `cpu_topology.hpp` decision helpers + `engine.cpp`'s
  stay_near GPU-node half; the page-cache branch not ported; the files name their source at the top; contributing
  branch named). This branch's base carries no PolyStrata credit yet (the 1.3.6 batch's consolidation `f7377e596`
  is not an ancestor of HEAD), so the paragraph is added here in that commit's shape — see open question 6.

## 3. Exactness — do the output bits change?

**No.** Thread placement only: the same bytes, the same kernels, the same order — upstream's own matrix is
bit-exact (64/64 and 32/32 greedy parity, PR 607's body) and its measurements are decode-speed gains. With the
switch unset (the default) nothing changes at all: no env read takes effect, the engine runs today's path. The
manager's on-card A/B should still confirm token parity (listed below).

## 4. Tests run and results (all CPU-only; no GPU, no engine run, no nvidia-smi)

This box is dual-node (2 nodes x 20 CPUs), so the live shapes were exercised here:

| Test | How | Result |
|---|---|---|
| `gpu_numa_test` (new) | `g++ -std=c++20 -Wall -Wextra` direct: clean compile | ok |
| `gpu_numa_test` | cmake target + `ctest -R ^gpu_numa_test$` | Passed (1/1) |
| `gpu_numa_test` live | direct run on this box | "2 node(s), 2 with the process's CPUs"; "pinned to node 1's 20 CPU(s), read back, mask restored"; ok |
| `gpu_numa_test` opt-out | `taskset -c 0-9` and `taskset -c 0-9,20-29` runs | "1 with the process's CPUs" → the decision's no-op shape; ok both |
| `numa_cpus_test` (touched file's module) | `ctest -R ^numa_cpus_test$` (rebuilt after the numa_cpus.cpp change) | Passed (1/1) |
| `tools/test_settings_doc.py` (edited) | `/opt/llm/saguaro/.venv/bin/python tools/test_settings_doc.py` | Ran 5 tests ... OK |
| generate.cpp compile | `make -f CMakeFiles/strata.dir/build.make .../generate.cpp.o` (nvcc 13.1 + g++ 14.2 via the cmake flags), before and after | rc 0 both; the only warning is the pre-existing unused `w` at generate.cpp:18479 |
| `strata_core` library (numa_cpus.cpp's library target, incl. its .cu files) | `cmake --build --target strata_core` | rc 0 |

Compile matrix note: the plan's "sm_75, sm_61, HIP syntax" applies to GPU-code changes; **this port touches no
`.cu`/`.metal` file** — the change is host C++ (the CUDA/HIP lookup rides the existing, already-HIP-compiled
`device_numa_node`). The HIP compile of generate.cpp is therefore left to the manager (no ROCm on this box — the
same deferral the qsa-tc-sm86 FIX-REPORT made); the block is plain host code with no CUDA-specific calls.

## 5. GPU tests for the manager (none run here)

1. **mangonel (2 sockets, cards 2+2), CUDA**: rebuild the engine; single-card run with `SAGUARO_NUMA_CARD=1` —
   expect the start line "SAGUARO_NUMA_CARD: the engine's thread is bound to NUMA node N (CUDA0 node N; ...)" and
   the A/B against off: decode tok/s (upstream: +10.9% Qwen4-35B-A3B UD-Q4_K_XL, +27.3% Inkling-2-Mini
   UD-Q3_K_XS), prefill +18.7%; greedy parity bit-exact (the plan's exactness gate).
2. **Card on each node**: a run on a node-1 card must bind to node 1 (the line names it) — the bind follows the
   card, not device 0.
3. **Single-socket box (T4/P40 hosts)**: `SAGUARO_NUMA_CARD=1` → the no-bind line (0/1 NUMA nodes with the
   process's CPUs), engine otherwise identical.
4. **Layer split across nodes** (`--layer-split` with stages on both sockets): the bind must refuse (cards across
   nodes stay unbound — one line says so); same-node split: binds to the shared node.
5. **Helper caches / P2P peer across sockets** (`--expert-cache-remote`, `--peer-device` on the other socket):
   refuse (the conservative shape; open question 4 if the manager wants otherwise).
6. **HIP (RX 9070 XT gfx1201)**: the HIP compile (qfn-hip-compile / build_hip.sh — no ROCm here) and, if it
   compiles, a `SAGUARO_NUMA_CARD=1` run: `device_numa_node`'s `hipDeviceGetPCIBusId` path is the one upstream's
   code also carries; verify the bind line and parity as in 1.
7. **External constraint**: under `taskset -c <one node's cpus>` the engine must NOT rebind (the decision's no-op
   shape); under a cpuset whose `Mems_allowed_list` excludes the GPU's node, refuse.
8. **Windows**: the switch set → the one off-line ("off - the GPU-node bind is Linux only"); unset → silence
   (the Windows compile of the `#else` branch is trivial but untested here).
9. **ctest sweep** of the engines' CPU test suite on the build box (the new module is registered; nothing else
   moved).

## 6. Open questions

1. **The page-cache branch is not ported.** PR 607 also upgraded the EXISTING `stay_near` (page-cache ≥ 60% →
   bind there, GPU node as fallback) with mincore-guarded sampling; this tree has no `stay_near` at all, and the
   plan names the GPU-node piece only ("add the missing piece: each GPU's driving/launch threads + its host
   staging on that GPU's node"). Porting the page-cache half would need the engine's mmap expert spans fed from
   expert_source — a larger port; the 1207 report's Q6 (thread cap) context is untouched by it.
2. **`threads` is 1.** Upstream passes the pool's thread count because its workers inherit the bind; ours pin
   themselves to their own cores (SAGUARO_NUMA_POOL/SPLIT), so the eligibility check only guards against an empty
   node here. If the manager wants the node to hold the arena's 6 loaders + the host as a hard requirement, it is
   one line in generate.cpp's block (`in.threads`).
3. **ds4/mm3 keep their staging halves only** (`DS4_NUMA_STAGE`, `SAGUARO_DS4_NUMA_BALANCE`); a ds4 driving-thread
   bind would be a separate port (the 1209 report scopes PR 607 to QFN).
4. **Helper-cache/P2P-peer cards join the one-node check** (upstream's `expert_gpu` does the same): a config whose
   helper cards sit on the other socket will not bind at all. If the manager would rather bind the primary's node
   regardless, drop the two `push_back`s (remote_dev / peer_device) in generate.cpp's block.
5. **CHANGELOG.md carries two `### Saguaro 1.3.6 (unreleased)` headings** (lines 22 and 26 — a pre-existing
   duplicate on this base); the bullet went under the first (the one with content).
6. **NOTICE.md credit duplication at merge time**: the 1.3.6 batch's consolidation commit `f7377e596` (not an
   ancestor of this base) adds its own PolyStrata paragraph; merging both will conflict/duplicate there — the same
   caveat that commit's own body recorded. This branch's paragraph names the contributing branch.
7. **The base**: the plan says "Base: saguaro/release/1.3.5"; the worktree was cut on dev (`39e2655b4`, 1.3.6-dev,
   which contains the 1.3.5 merge) — the CHANGELOG's 1.3.6 section the plan names exists only on dev, so the port
   landed here and the manager merges onto whichever release base it chooses.

## 7. Housekeeping

- `scratch/` (gitignored): `pr607.diff` (the `gh pr diff 607` capture), configure/build/test logs, `msg*.txt`
  (commit messages), the cmake build tree. No scratch file is committed; the PLAN stays uncommitted (excluded).
- This report is force-added past the shared `info/exclude` that names `REPORT-*.md` (the house way, as the
  docs-win-rtx30 and qsa-tc-sm86 reports were); named-path commit of this file only.
- No attribution lines in any commit (no Co-Authored-By / Claude-Session / Assisted-by); the source credit lives
  in NOTICE.md, the file headers, and the commit bodies, per the plan.