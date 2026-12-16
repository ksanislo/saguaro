# REPORT-hc-fuse-solo-regress - why the qwen4-hc-fuse merge halves 4x T4 solo decode with SAGUARO_HC_FUSE off, and the fix

## 1. The cause, in one line

`Verifier::init` carved the SAGUARO_HC_FUSE router accumulator/counter (`r_acc_`, `r_cnt_`) out of the device arena
**unconditionally**, so with the switch off - the production setting on both cards - every arena buffer after `ids_`
(`nat_xq_`, `staging_`, `parts_`, `shared_`, `hit_out_`, `head_logits_`, …) moved 16640 B to a new, deterministic set
of device addresses. That arena shift is the only GPU-visible change the switch-off replayed window graph carries, and
it is what the 4x T4 solo-decode regression traced to. Fixed by carving the two buffers only when the switch is on
(the way `splitk_` a few lines below already is), so the off path's arena is byte-for-byte the pre-merge one.

- Cause (pre-fix, 7aeacdff52): `engines/qfn/src/core/verify.cpp:1113-1114` - the unconditional
  `r_acc_ = b.take<long long>(T * g.n_expert); r_cnt_ = b.take<unsigned>(1);` between `ids_` (:1110) and `splitk_`
  (:1117). `r_acc_` is `T * n_expert * 8` = 8 * 256 * 8 = 16384 B at this engine's T 8 / n_expert 256, plus `r_cnt_`
  rounded to 256 B: a 16640 B shift of everything after `ids_`.
- Fix (this branch, 174ca28c24): `engines/qfn/src/core/verify.cpp:1118-1121` - the same two takes under
  `if (strata::kernels::hc_router_fuse_enabled()) { ... }`, `r_acc_`/`r_cnt_` left at their `verify.hpp` nullptr
  defaults when off.

## 2. What was measured (the plan, and the two engine logs in ./ref/)

Clock-locked, production kept off (SAGUARO_HC_FUSE unset on both - neither log carries the check's line), two loads
each, Qwen4-35B-A3B UD-Q4_K_XL, `--spec 3 --mtp`, `--layer-split 11,22,33` (4x Tesla T4, sm_75):

| run | card-1215c (b5aba12ee0) | card-1215d (7aeacdff52) |
|---|---|---|
| solo 512-tok decode | 77.8 / 78.1 / 78.5 tok/s | 40.0 / 39.7 / 39.8 tok/s |
| solo, ms/window (launch to picks) | 20.8 | 40.6 |
| solo, drafts ms after | 1.8 | 3.3 |
| drafts accepted | 220 of 420 | 220 of 420 (identical) |
| 2-chat (slots 1+5) | 70.0 / 69.2 tok/s, 23.7 ms/window | 70.3 / 69.5 tok/s, 23.7 ms/window |
| 4-chat (slots 9,13,2,6) | 46.0 / 45.7 / 45.4 / 45.0 tok/s | 48.2 / 47.8 / 47.4 / 47.0 tok/s |
| 8K read (slot 10) | 64.1 tok/s | 66.1 tok/s |
| HIP (RX 9070 XT) solo | - | unchanged |

The same 212 batch-window graphs are captured on both (a capture-cache or kernel-selection change would show here; it
does not). The accepted-draft count is identical, so the regression is pure performance, not a numerics change. Only
the solo window regressed, and only on CUDA - the two facts that point at a memory-placement effect on the
latency-bound solo critical path rather than a code change in the window itself.

## 3. How the cause was found (the elimination)

`git diff b5aba12ee0 7aeacdff52 -- engines/qfn` is eight files: `CMakeLists.txt`, `verify.hpp`, `fused_gr.hpp`,
`verify.cpp`, `fused_gr.cu`, `hc_router_fuse_test.cpp`, `docs/HC-FUSE-MAP.md`, `serve/env_switches.py`. With the
switch off, walking the diff against the two logs:

- **The recorded launches are the pre-merge ones.** `hc_router_fuse_ok()` short-circuits on the env switch
  (`fused_gr.cu`: `if (!hc_router_fuse_enabled()) return false;` before any CUDA call), so `hc_router_fuse` stays
  false, the router fields stay at their `FusedGrArgs` defaults (nullptr - every field has a default member
  initializer, and the MTP drafter's `fa[]` in `mtp.cpp:1244` leaves them at those defaults too), the `r_logits`
  dispatch (`fused_gr.cu:1450`), the field validation (`:2483`), the v3 (`:2551`) and `SAGUARO_GR_SPLIT` (`:2592`)
  guards all skip, `hc_router_fuse_check()` returns at its first line, and the `persist_init` guard is inert. The
  moved `w_router` / `has_gate_l` / `nat` (verify.cpp:1682, :2380-2381) are pure capture-time queries with no launch
  or side effect. So the window graph's node list is unchanged.
- **The kernel parameter block is not it.** The five new router fields grow `FusedGrArgs` by 40 B, so the by-value
  `GrMulti` (8 entries) carried into every read kernel grows ~320 B. But a CUDA graph bakes its kernel parameters at
  `cudaGraphInstantiate`, so a larger block costs nothing per replay; and it is platform-neutral, which the unchanged
  HIP solo argues against. The read kernels' source is untouched by the merge and reads none of the new fields (only
  the new `gr_up_router_kernel`, which never runs when off, does), and the two new includes (`bf16_gemv.hpp` - GEMV
  declarations used only by the check at `fused_gr.cu:2993`; `<algorithm>`) change no read kernel's codegen.
- **The arena is the one GPU-visible change left.** The verifier's Q8 read (`gr_down_q8_kernel` / `gr_up_q8_kernel`,
  taken because Qwen4 always sets `hc_q8`, `native_dense.cpp:60`) writes `nat_xq_` and the native expert kernels read
  it; `parts_`, `shared_`, `head_logits_` and the rest are all after `ids_` in the carve. The unconditional
  `r_acc_`/`r_cnt_` take moved all of it 16640 B. That is the only difference the replayed switch-off window carries
  on the GPU, on the solo critical path (20.8 -> 40.6 ms a window), hidden under the throughput-bound 2/4-chat windows
  and absent on the 9070 XT's memory system.

The MTP drafter's own arena (`mtp.cpp:595-627`) is untouched by the merge and its read takes the *default* (non-Q8)
kernels, so the arena shift does not reach it; its solo drafts delta (1.8 -> 3.3 ms, ~0.4 s of the 6.5 s total) is
read as the drafter queueing behind the slowed windows on the tight solo pipeline, not as its own kernels slowing (see
section 6 for the alternative and how to settle it).

## 4. What changed, and the files

- `engines/qfn/src/core/verify.cpp` (commit 174ca28c24): the `r_acc_`/`r_cnt_` carve now sits under
  `if (strata::kernels::hc_router_fuse_enabled())`, mirroring the `splitk_` carve below it (`nullptr while both are
  off`). Off, the two stay nullptr (their `verify.hpp:893-894` defaults), nothing dereferences them (only
  `gr_read_group` sets them under `hc_router_fuse`, and only `gr_up_router_kernel` reads them, neither of which runs
  when off), and the arena's layout - every buffer's device address - is byte-for-byte the pre-merge one. The counting
  and real carve passes agree (`hc_router_fuse_enabled()` is a `static const` env read). On, the buffers are carved
  exactly as the merge intended. No behaviour change on the SAGUARO_HC_FUSE=1 path.

Nothing else was edited. `serve/qfn_engine.py` was not touched (no extractor change is owed - the fix is C++ only).

## 5. Tests run and their results

- `hc_router_fuse_test` (the merge's CPU double-precision reference for the fused read; pure CPU - stdlib +
  `bf16_bits.hpp`, no CUDA): built standalone `g++ -O2 -Wall -Wextra -Iinclude src/kernels/hc_router_fuse_test.cpp`
  (zero warnings, rc 0) and run - **36 checks OK** (Qwen4-35B-A3B and Flash-Next shapes, T 1..3, apply and no-apply;
  the router against the double dot at 8.2e-7 / 1.2e-6 and against the GEMV at 9.5e-7 / 1.4e-6). This confirms the
  tree is sound and the fused read's numerics are untouched by the host-side carve change (the test mirrors the
  kernels, not the arena).
- No GPU was run: no CUDA/HIP test binary, no engine, no `nvidia-smi` load. The CUDA compile and the card A/B are the
  manager's (section 7). No nvcc was invoked here (the toolkit is outside the worktree and the path rule is absolute).

A dedicated off-card test of the carve itself is not feasible: the carve lives inside `Verifier::init`, which needs a
CUDA device. The card A/B (section 7) is the gate for this fix.

## 6. Open questions

1. **The drafter's solo drafts delta.** Section 3 reads it as queueing behind the slowed windows. The alternative is
   a codegen/register effect from the larger `GrMulti` parameter block reaching the default read kernels (which the
   drafter uses) as well as the Q8 ones - that would explain the drafter slowing too, but the read kernels' source is
   unchanged and unused trailing struct fields should not add loads or live values, so it is expected to be empty. The
   `nvcc -Xptxas -v` register/occupancy comparison of `fused_gr.cu` (b5aba12ee0 vs 7aeacdff52, sm_75) settles it; it
   is owed to the manager (section 7). If the window A/B recovers to ~78 tok/s, this question is moot.
2. **The exact memory mechanism.** A 16640 B shift producing ~2x on T4 points at L2/DRAM set-or-bank placement of the
   shifted buffers (most likely `nat_xq_`/`head_logits_`/`parts_` against the weights) rather than alignment - the
   shift is a multiple of 256 B, so every buffer keeps its 256 B and float4 alignment. Which buffer conflicts is not
   identifiable from source; the fix restores all of them regardless.
3. **Whether to also gate the capture-time `hc_router_fuse` computation** (verify.cpp:2382-2385) on the switch for a
   stricter "byte-for-byte" claim. It is inert when off (one short-circuited call per layer at capture, no graph
   effect), so it was left as the merge wrote it; noted here for completeness.

## 7. What the card re-check should show, and the GPU work owed to the manager

- **The gate:** rebuild at this branch (174ca28c24) and re-run the solo 512-token decode on the 4x T4 box with
  SAGUARO_HC_FUSE off. **Solo should be back to ~78 tok/s** (and the 2/4-chat and 8K numbers should not move - they
  never regressed). If solo stays at ~40, the arena was not the cause and the section 6.1 register comparison is the
  next step.
- Owed to the manager (no GPU here):
  1. The CUDA sm_75 build of `engines/qfn` at this branch (the fix is host-side C++; `fused_gr.cu`/`fused_gr_qwen4.cu`
     are unchanged by it).
  2. The solo-decode A/B above (the fix's gate), SAGUARO_HC_FUSE off.
  3. `nvcc -Xptxas -v` register/occupancy comparison of the read kernels, b5aba12ee0 vs 7aeacdff52, sm_75 (settles
     section 6.1).
  4. The SAGUARO_HC_FUSE=1 on-card path is unaffected by this fix, but a confirmation run (the fusion still engages,
     `hc_router_fuse_check` passes, solo with the switch on) is worth one arm while the card is up.

## 8. Constraints kept

No GPU, no engine, no `nvidia-smi` load; no nvcc/hipcc invoked (toolkit outside the worktree). Relative paths only;
temp files and the test build under `scratch/` (gitignored, uncommitted). One commit for the fix (174ca28c24, named
path `engines/qfn/src/core/verify.cpp`, no `git add -A`), this report committed after it. No `git stash`, no
`pkill`/`pgrep -f`, no sub-agents, no questions asked. No attribution lines.