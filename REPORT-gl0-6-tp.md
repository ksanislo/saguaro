# REPORT-gl0-6-tp - Muse Glimmer 1.5 30B, job GL0.6 (tensor parallel)

Job: tensor parallel for TP2 and TP4 (binding Q7: a family-local Comm behind runtime/exec/comm.hpp's
exec::Comm). Base rel-140b9; per the plan's manager note, saguaro/q1-gl0-4-linear and
saguaro/q1-gl0-3a-attn-decode were merged first (merge commit 49059a080). No GPU runs, no card time, no
engine runs - CPU tests and the fake backend only; the card checks are the manager's and are listed at the
end. No SAGUARO_* env knobs (CFG-2). Commits are named-path, plain, no attribution, not pushed.

Commits on this branch (oldest first):
- 49059a080  merge saguaro/q1-gl0-4-linear (CMakeLists conflict resolved; REVIEW-RESULT.md / BLOCKED.md
             accumulate the two merged reviews, each standing complete)
- 84b02a314  the two coder-fixable review findings from the merged reviews (gl0-3a F2 scale floor -> 2^-24;
             gl0-4 C1 null post_w/pre_w guard in the GPU sandwich_kernel) - carried, not this job's scope
- 73d32be45  GL0.6 step 1: the TP split + group Comm + the three CPU tests + CMake
- 09afa9417  the CUDA sm_75 build fix in glm_tp.cu (a const predicate then assigned; found by the plan's
             required build check, which the CPU build never exercises)

## What was built

The split and the Comm, family-local under models/glimmer/ behind the runtime's exec::Comm (Q7). P9 later
replaces the Comm's implementation, not the family.

**The split - models/glimmer/kernels/glm_tp.hpp.** One layer's weights cut over a TP group of 2 or 4:
column-split q / gate / k / v and the FFN gate / up, row-split o / down, two all-reduces a layer (after
o_proj, after ffn_down). `GlmTpGeom` (the model's geometry) + `GlmTpPlan` (one member's cut) + `glm_tp_plan`
(the cut, refusing a non-whole one - rank or tp out of range, a zero geometry field, n_heads % tp,
tp % n_kv_heads or n_ff % tp nonzero, or n_kv_heads > n_heads). TP2 gives each card one K/V head; TP4 gives
each card 8 Q heads with each K/V head whole on 2 cards (cards_per_kv = tp / n_kv_heads) - a K/V head is
never cut, only replicated, so nothing assumes llama.cpp's shared-head layout (the #28777 split assert this
family's TP must not repeat). `glm_tp_vocab_rows` gives the head's vocab split (GL0.5) and the drafter
(GL0.7) their contiguous row ranges off the same group. `glm_tp_split_{rows,cols}_{f32,f16}` are the block
copy / strided gather for the column / row splits. Glimmer 30B (32 Q / 2 KV of 128, n_embd 6,656, n_ff
19,968) passes all three divisibility conditions at TP2 and TP4; the tiny fixture (2 / 1 of 64, 128, 256)
replicates its one K/V head at TP2 and is refused at TP4.

**The Comm - models/glimmer/kernels/glm_tp_comm.hpp.** `GlmTpComm` behind `saguaro::exec::Comm`, the plan's
two link shapes per pair: PeerComm's peer copy within a socket pair, HostBounce's chunked pinned-ring
staging across sockets or without P2P (mangonel's 2+2 mixed group included). The protocol is ik2's `--tp`
and DS4's host-mapped all-reduce fused: push the partial into every peer's per-source slot (two slots by
parity), a seq flag per member/slot in host-visible memory, and the sum in member order so every member
lands the same bits and the replicated parts stay identical. The collective is two phases -
`push_reduce` / `complete_reduce`, as ik2's tp_push/tp_reduce and DS4's allreduce_host run it - so a
single-threaded driver (the test's fake) pushes for the whole group before any member completes, since each
waits on the others' flags; `all_reduce` is the two back to back. A stalled member never hangs a step
(D-054): the wait is a bounded poll budget, on exhaustion the Comm logs one line per stalled member and
refuses. It reuses the runtime's `DeviceApi` and `bounce_plan` rather than redefining them.

**The sums - models/glimmer/kernels/glm_tp_sum.inc, glm_tp_cpu.cpp, glm_tp.cu.** One body both backends
run. F32 in ik2's tp_sum4_kernel order (grid-stride, float4 on the F32 path where the pointers allow it,
scalar tail). F16 with DS4's ar_host_sum arithmetic bit for bit (src/ds4/ds4_host_ar.cpp: each partial to
F32 exactly, the adds in member order, the clamp with NaN to -65504, round-to-nearest-even to FP16).
glm_tp_cpu.cpp is the CPU twin; glm_tp.cu is the CUDA / HIP single source (the nemochonk / hy4 pattern),
compile-only here. Nothing is copied from llama.cpp: the order and arithmetic come from this tree's ik2 and
DS4; llama.cpp (#28777) was read for the caution, never for code (D-043), so no LICENSES.md line is owed.

**CMake - models/glimmer/CMakeLists.txt.** One target per library: `glimmer_tp` (glm_tp.cu under
CUDA/HIP, glm_tp_cpu.cpp on CPU) plus the three ctest modules, all labelled glimmer.

No Python was needed under tools/glimmer/ - the split and the Comm are C++, and the CPU reference of the
split is a C++ test.

## Tests run, with results (all CPU-only)

Three new ctest modules, all green:

- **glm_tp_split_test - 112 checks, 0 failed.** The 30B and tiny geometry's cuts at TP2 and TP4 (the column
  ranges tile the layer exactly, the K/V replication over cards_per_kv, the vocab ranges, the slice
  helpers), and the refusals (rank / tp out of range, a zero geometry, n_heads % tp, tp % n_kv_heads,
  n_ff % tp, n_kv_heads > n_heads, null out).
- **glm_tp_comm_test - 478 checks, 0 failed.** The fake device layer (whose copies move bytes) running
  PeerComm and HostBounce with 2 and 4 members, the mixed mangonel 2+2 group, the P2P fallback; F32 / F16
  sums bitwise against a member-order transcription, including a clamping partial and a NaN; the seq/slot
  parity over five sums; the refusals (null partial, odd bytes, wrong dtype, over-size, a second push while
  one is outstanding); and the stall - a member that never pushes makes the others refuse after the bounded
  budget, one log line per stalled member (D-054), no hang, and a fresh group recovering.
- **glm_tp_layer_test - 16,980 checks, 0 failed.** The plan's CPU reference of the split: one layer (ref.py's
  order) run unsplit and over TP2 and TP4. The E1 bound - the manifest's 1e-5 bar, max|tp - unsplit| /
  max|unsplit| (tools/glimmer/goldens.py's BARS) - on both all-reduce points' outputs (y after o_proj, y2
  after ffn_down) and the layer's output l_out. Bitwise where the reduction order is fixed: the column
  splits' q / gate / k / v shares (computed from the identical pre-all-reduce `cur`), and the all-reduce's
  member-order sum (the Comm's output equals the member-order sum of the same partials, identical on every
  member). The K/V replication (the member's K/V equals the unsplit's whole head). The FFN activation share
  is on the E1 bound, not bitwise - its input sits behind all-reduce #1, so it differs from the unsplit by
  the sum's rounding (checked via y2 / l_out). The family's real gemv and swiglu run on a member's sliced
  weights and match the transcription bitwise.

Full family suite after the change: **ctest -L glimmer 12/12 green** (the nine pre-existing - glm_kv_fmt,
glm_ring, glm_rows, glm_fake_host, glimmer_linear, glimmer_fixtures, glimmer_ref, glm_attn_ref,
glimmer_linear_fixture - plus the three new).

## The two required build checks (re-run first-hand, both pass)

- **CUDA sm_75** (`-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75`): glimmer_tp (glm_tp.cu) compiles under nvcc and glimmer_kernels,
  glimmer_linear, glimmer_ref_test, glimmer_linear_test, glimmer_linear_fixture_test, glm_kv_fmt_test,
  glimmer_attn_parity, artifact_qfn_source_test and all three TP tests link clean. This check caught the one
  real bug in the GPU source (09afa9417): the vector-path predicate in glm_tp_sum_f32 was `const` and then
  assigned in the alignment loop - "expression must be a modifiable lvalue" under nvcc. The CPU build never
  compiles glm_tp.cu, so the CPU tests were unaffected. The only warnings in the build are pre-existing
  (src/core/weights.cpp, src/kernels/cuda/glm_fast.cu, exl3.cu), none in this job's files.
- **HIP syntax check** (`python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`): the plan's literal command globs
  src/ only, so the family .cu was passed explicitly as well. Full src/ set: 92/92 clean for gfx1201.
  Family set named: glm_tp.cu, glm_attn.cu, linear.cu - 3/3 clean.

## Deviations and rulings for the manager

- **Placement: family-local vs the DESIGN "shared" row.** DESIGN-glimmer-shared.md marks the GL0.6 TP / Comm
  row "shared", and the plan says "shared pieces where DESIGN-glimmer-shared.md says". But binding Q7 says
  "a family-local Comm behind runtime/exec/comm.hpp's exec::Comm", and the plan's own instruction is "code
  under models/glimmer/". This job landed family-local under models/glimmer/ (as gl0-3a and gl0-4 did),
  behind the runtime's exec::Comm, reusing its DeviceApi and bounce_plan - which is what Q7 prescribes. This
  is the same placement question gl0-4's review raised (its BLOCKED F2: the five shared GL0.4 rows landed
  family-local with no registry entries, "needs a ruling, not a guess"); the manager has since ruled on it
  for gl0-4 (12-20, commit 793bd7e88, "GL0.4 accepted for GL0 + gl0-4-shared" - GL0.4 accepted as landed,
  the shared rows deferred to a gl0-4-shared follow-up), so the family-local-behind-exec::Comm pattern this
  job follows is the ruled one and the question is no longer open here.
- **docs/TOPOLOGY.md does not exist in this worktree.** The plan cites it for mangonel's 2+2. The plan's own
  description was used instead: mangonel 2+2 = two sockets x two cards, a mixed group. glm_tp_comm_test
  covers that mixed group (PeerComm within a socket pair, HostBounce across it).
- **The TP4 FFN cut crosses a Q4_K super-block.** At TP4 the FFN share is 4,992 rows = 19 x 256 + 128, which
  crosses a Q4_K 256-row super-block. Re-blocking a quantised weight at that cut is the loader's (GL0.2)
  job - ik2's re-blocked-rows precedent - so this library's arithmetic is over logical rows and columns
  only; the header says so (glm_tp.hpp:14-18). The card check must re-prove the bound on a real Q4_K slice
  once GL0.2's loader and the slice goldens exist.
- **No LICENSES.md line.** Nothing is copied from llama.cpp (D-043): the sum order and the F16 arithmetic
  are this tree's ik2 tp_sum4_kernel and DS4 ar_host_sum; #28777 was read for the caution only.

## What the card checks must prove later (the manager's batch)

1. **glm_tp.cu's sums are bitwise the CPU twin's** - the order is fixed, so the bits must match: F32
   (tp_sum4_kernel's order, the float4 path and the scalar tail) and F16 (DS4's ar_host_sum arithmetic, the
   NaN-to--65504 clamp, rtne). This is the Comm's member-order invariant on the device.
2. **Timing against ik2's tp_sum4_kernel** - the plan's all-reduce figures: ~15 us a pair, ~40 us across
   sockets.
3. **Real links, end to end** - PeerComm within a socket pair, HostBounce across sockets, mangonel's mixed
   2+2 group; TP2 and TP4 over 2 and 4 cards with the two all-reduces a layer; the replicated K/V identical
   bitwise across the cards that share it (TP4).
4. **The stall path on real hardware (D-054)** - halt one member mid-collective: the others refuse after the
   bounded budget with one log line each, no hang, and a fresh group recovers.
5. **The E1 bound on real weights** - the layer test's reference is F32 arithmetic; re-prove 1e-5 on a real
   Q4_K slice once GL0.2's loader and the goldens exist (the TP4 FFN cut's super-block crossing included).

## Carried items - ruled by the manager (12-20)

The two FIX-FIRST items this job carried from the merged reviews have since been ruled by the manager, and
the review papers dropped (12-20, commit 793bd7e88, "drop review papers already ruled by the manager":
BLOCKED.md and REVIEW-RESULT.md deleted). GL0.3a accepted, its real 5-layer Q4_K slice parity deferred to a
gl0-3a-slice-parity follow-up; GL0.4 accepted, its shared-kernel placement deferred to a gl0-4-shared
follow-up. This job resolved neither and added no new BLOCKED item; both follow-ups are the manager's.