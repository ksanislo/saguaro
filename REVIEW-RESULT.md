# REVIEW-RESULT - gl0-6-tp (Muse Glimmer 1.5 30B, job GL0.6, tensor parallel)

MERGE-WITH-NITS

Read-only review of `git diff c3383767df9cba1fe9318cb47fe3fb089341e210..HEAD` (7 commits: the gl0-4 merge
49059a080, the two carried manager-ruled fixes 84b02a314, the job's 73d32be45 + its CUDA build fix 09afa9417,
the report c4e28d52b, the papers-drop 793bd7e88, the report touch-up b613f84c2; 23 files, +3868/-243) against
PLAN-gl0-6-tp.md, REPORT-gl0-6-tp.md and the binding inputs (ref/PLAN-glimmer.md §3/§4's TP row/§7's GL0.6
row/§8's #28777 note, ref/DECISIONS-ken-glimmer.md Q7). The plan's manager note (merge gl0-4 into the gl0-3a
base first) is satisfied: both are ancestors of HEAD, the CMakeLists conflict resolved keeping both jobs'
blocks (GLIMMER_KERNELS_SRC vs GLIMMER_LINEAR_SRC - verified under the CUDA build below).

## The plan's required checks, re-run first-hand here (not deferred, not the manager's)

- **CUDA sm_75 build** (the plan's required check): fresh configure + build with
  `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75` (scratch/review-cuda):
  glimmer_tp's glm_tp.cu compiles under nvcc 13.1 with compute_75/sm_75 gencode, and glimmer_tp,
  glm_tp_split_test, glm_tp_comm_test, glm_tp_layer_test, glimmer_kernels and glimmer_linear (the merged
  gl0-3a / gl0-4 sources, checking the merge resolution) all build and link clean - no errors, no warnings in
  this job's files. Compile-only; no GPU run.
- **HIP syntax check** (the plan's required check, re-run myself): the plan's literal command
  (`--rocm .../rocm-7.1-syntax --ggml .../llama.cpp-3cf03257 --arch gfx1201 -j 16`) - **92/92 clean for
  gfx1201**; the family set the glob misses, passed explicitly as the report describes (glm_tp.cu,
  glm_attn.cu, linear.cu) - **3/3 clean**.
- **The plan's test modules, one at a time, CPU-only** (fake device layer; no GPU, no engine, no nvidia-smi):
  - `glm_tp_split_test` - 112 checks, 0 failed (the report's figure).
  - `glm_tp_comm_test` - 478 checks, 0 failed (the report's figure).
  - `glm_tp_layer_test` - 16,980 checks, 0 failed (the report's figure).
  All three match REPORT-gl0-6-tp.md's claimed counts exactly.

## Findings by severity

### Blockers (FIX-FIRST)

None. Every plan-required item is done (the table below); no required item is absent or pushed to a later
job; no test was weakened (the only pre-existing tests the diff touches, glm_kv_fmt_test.cpp:56,104 and
glimmer_attn_parity.cpp:50, are STRENGTHENED by 84b02a314 - the 2^-24 floor is now derived with
`std::ldexp(1.0f, -24)` instead of mirrored as a literal, so a wrong constant fails them; no "answered" test
turned "refused"/"fails").

### Nits (non-blocking)

- **N1 - a zero bounce chunk size is a lazy refusal, not a construction refusal.** glm_tp_comm.hpp:90 takes
  `bounce_chunk_bytes` unchecked; with 0, construction succeeds (the ring pins 0 bytes) and every bounce push
  then fails through bounce_plan's 0-chunks (glm_tp_comm.hpp:252-253; comm_impl.hpp:197-204). The runtime's
  HostBounceComm takes the same posture ("the caller refuses rather than loops", comm_impl.hpp:189-193) and
  the default is 8 MB (glm_tp_comm.hpp:70), so this is consistent with the tree's convention; a
  constructor-time refusal would be marginally stricter. No action owed.

### Info (verified, no action)

- **I1 - the sums' claimed bit-for-bit sources check out.** F32: glm_tp_sum.inc:30-34's member-order
  sequential add is ik2's tp_sum4_kernel (src/ik2/ik2_main.cu:9688-9697), and glm_tp.cu's launch shape
  (grid-stride, float4 where aligned, scalar tail, the same 256-thread / 1024-block cap at
  glm_tp.cu:59-61 vs ik2_main.cu:9772) matches; the tail is per-element the same body. F16:
  glm_tp_sum.inc:36-41 is DS4's ar_host_sum scalar path bit for bit (src/ds4/ds4_host_ar.cpp:78-84 -
  each partial exact to F32, member-order adds, the NaN-to--65504 clamp, rtne), and the tree's converters
  (include/maya/kernels/f16_bits.hpp:37-102) are bit-identical to DS4's local h2f/f2h branch for branch
  (checked: subnormal exponent 113-s vs 127-15-k with k = s-1, overflow to inf, the rtne tie rules). The
  device kernels' own bits vs the CPU twin are the manager's card check #1 (REPORT:131-133) - the order is
  fixed, so they must match, and the plan's no-GPU rule makes that check the manager's by design.
- **I2 - the Comm protocol is sound as written.** Slot parity (seq % slots, glm_tp_comm.hpp:177-178) keeps a
  refused or stalled member's stale slot from ever being read as fresh (a peer's flag for a slot only stamps
  with that slot's seq; two collectives apart is the same parity but a higher seq, so a laggard's stale flag
  never satisfies a newer wait - glm_tp_comm.hpp:268-273); the in-place sum is alias-safe (each element read
  before written, glm_tp_comm.hpp:220-232 + glm_tp_sum.inc:30-34, and the float4 path reads before it
  writes); the flag stamps only after stream_sync so a peer seeing it means the copies landed
  (glm_tp_comm.hpp:183-185); the bounce chunking covers exactly `bytes` (glm_tp_comm.hpp:252-261 over
  comm_impl.hpp's bounce_plan); ring pins/unpins are balanced on every constructor exit
  (glm_tp_comm.hpp:114-127,130-133). The stall path is a bounded poll with one logged stderr line per
  stalled member (glm_tp_comm.hpp:209-216), exercised by the comm test's capture (glm_tp_comm_test.cpp:369-402)
  including the fresh-group recovery.
- **I3 - the review-brief's other surfaces.** Feature OFF is unchanged: the job is purely additive -
  glimmer_tp is referenced only by models/glimmer/CMakeLists.txt:52-70 and its three tests; nothing under
  serve/, src/, runtime/ or include/ mentions glm_tp (grep clean), so every engine/runtime path is
  byte-identical. The files the diff modifies beyond additions are the manager-ruled carried fixes
  (84b02a314: the 2^-24 floor at glimmer_attn.hpp:97, glm_kv_fmt.hpp:64,105 - 5.9604644775390625e-08f is
  2^-24 exactly, verified - and the null post_w/pre_w guard at linear.cu:185,195, `post_w ? post_w[i] : 1.0f`
  which is bitwise the CPU backend's weightless norm since x*1.0f is exact) and the merge's CMake resolution.
  No locks anywhere in the new code (the Comm is one-outstanding-per-member by contract, caller-serialized,
  glm_tp_comm.hpp:27-28,165 - no nested-acquire surface); the only output is the single-line-per-member D-054
  stderr log (newline-terminated, no interleaving hazard); serve/qfn_engine.py untouched and no generated
  file or registry entry changed; no out-of-repo path and no secret in any code hunk (grep clean); no
  SAGUARO_* env knob (CFG-2 clean); D-043 clean - nothing lifted from llama.cpp (the order and arithmetic are
  this tree's ik2 / DS4; #28777 read as the caution only), so no LICENSES.md line is owed, and no Project
  Maya read anywhere.
- **I4 - the TP4 FFN cut's Q4_K super-block crossing** (4,992 = 19x256 + 128) is documented at
  glm_tp.hpp:14-18 and pinned by the split test (glm_tp_split_test.cpp:155-163); re-blocking a quantised
  weight at the cut is GL0.2's loader's job, and the card batch re-proves the E1 bound on a real Q4_K slice
  (REPORT:141-142). Not a defect of this job.
- **I5 - docs/TOPOLOGY.md does not exist in this worktree** although the plan cites it for mangonel's 2+2;
  the coder used the plan's own description and the comm test covers the mixed group
  (glm_tp_comm_test.cpp:280-311: Peer within each socket pair, HostBounce across, 4 d2d + 32 d2h + 32 h2d
  records). Recorded at REPORT:118-120.
- **I6 - placement (family-local vs DESIGN-glimmer-shared's "shared" row)**: Q7 binds "a family-local Comm
  behind exec::Comm" and the manager ruled the gl0-4 pattern on 12-20 (accepted + gl0-4-shared follow-up,
  commit 793bd7e88's paper-drop); this job follows the ruled pattern behind the runtime's exec::Comm,
  reusing DeviceApi and bounce_plan (REPORT:108-117). Closed by ruling, not an open question here.
- **I7 - the plan's HIP command globs src/ only**, so the family .cu files need naming explicitly (the same
  follow-up the gl0-4 review noted for linear.cu): extending tools/hip_syntax_check.py's glob to
  models/glimmer/kernels/ would close it. The coder ran them named and so did I (3/3 clean).

## Plan conformance

Every item PLAN-gl0-6-tp.md requires (it names ref/PLAN-glimmer.md §7's GL0.6 row, §4's TP row, §3/§5/§6 and
ref/DECISIONS-ken-glimmer.md Q7 as binding; no PLAN-UPDATE / RCA file is named):

| # | Item (plan line) | Status |
|---|---|---|
| 1 | Merge saguaro/q1-gl0-4-linear into the gl0-3a base first (plan:3,37) | done (49059a080; both ancestors of HEAD, CMake conflict resolved, verified under the CUDA build) |
| 2 | Split: column-split q/gate/k/v + FFN gate/up, row-split o/down, two all-reduces a layer (plan:8-9) | done (73d32be45; glm_tp.hpp:44-104, the layer test's two all-reduce points glm_tp_layer_test.cpp:423-458) |
| 3 | TP2: one K/V head a card; TP4: 8 Q heads a card, each K/V head whole on 2 cards (plan:9) | done (glm_tp.hpp:97-100; glm_tp_split_test.cpp:43-75 over the 30B geometry) |
| 4 | Comm: PeerComm within a socket pair, HostBounce across sockets (mangonel 2+2), from ik2 --tp + DS4 host-mapped all-reduce, family-local behind exec::Comm (plan:10-11, Q7) | done (glm_tp_comm.hpp:77-295; glm_tp_comm_test.cpp:280-344 mixed group + P2P fallback) |
| 5 | Head's vocab split (GL0.5) and drafter (GL0.7) off the same group; nothing assumes llama.cpp's shared-head layout (#28777) (plan:12-13) | done (glm_tp.hpp:63-71 glm_tp_vocab_rows; K/V heads replicated whole, never cut - glm_tp_split_test.cpp:62-75,106-125) |
| 6 | CPU reference of the split: TP2/TP4 sums equal the unsplit layer within the E1 bound, bitwise where the reduction order is fixed (plan:20-21) | done (glm_tp_layer_test - re-run first-hand: 16,980 checks, 0 failed; the E1 bar 1e-5 is tools/glimmer/goldens.py:45's BARS["f32"], worst_rel matches its rel definition) |
| 7 | Fake backend runs PeerComm and HostBounce with 2 and 4 members, including a member stalling (no hang, logged per D-054) (plan:21-22) | done (glm_tp_comm_test - re-run first-hand: 478 checks, 0 failed; stall refused + logged + recovery, glm_tp_comm_test.cpp:369-402) |
| 8 | LICENCE D-043: third-party only from llama.cpp (MIT) + the model's files + our tree; lifted kernels keep notice + LICENSES.md line; never Project Maya (plan:25-27) | done (nothing lifted - the sums are this tree's ik2/DS4; #28777 read as the caution only, REPORT:126-127; no Maya surface in the diff) |
| 9 | No GPU runs, no card time, no engine runs: CPU tests and the fake backend only (plan:28) | done (verified: all three tests run on the fake device layer, CPU-only; both build checks compile-only) |
| 10 | CUDA sm_75 build with the plan's nvcc passes (plan:29-30) | done (re-run first-hand here: clean, sm_75 gencode confirmed) |
| 11 | HIP syntax check gfx1201 passes (plan:30-31) | done (re-run first-hand here: 92/92 as the plan names it, 3/3 family named) |
| 12 | One CMake target per library, tests in ctest; no SAGUARO_* env knobs (CFG-2); minimal comments (plan:32) | done (glimmer_tp + three ctest modules labelled glimmer, models/glimmer/CMakeLists.txt:52-134; no env knob; comments heavy but the house style prior reviews noted) |
| 13 | Commits named-path only, plain message, no attribution lines, no push (plan:33) | done (verified across all 7 commits: named paths, no trailers, no Co-Authored-By / Claude-Session / Assisted-by) |
| 14 | REPORT-gl0-6-tp.md: what was built, tests run with results, what the card checks must prove later (plan:35) | done (c4e28d52b + b613f84c2; the three sections are all there, the card batch at REPORT:129-142) |

## GPU / card work owed to the manager (listed, never run here)

The report's batch, REPORT-gl0-6-tp.md:129-142: (1) glm_tp.cu's sums bitwise the CPU twin's on-card (F32 and
F16); (2) timing against ik2's tp_sum4_kernel (~15 us a pair, ~40 us across sockets); (3) real links end to
end - PeerComm / HostBounce / mangonel's mixed 2+2, TP2 and TP4, the replicated K/V identical bitwise on the
cards sharing it (TP4); (4) the D-054 stall path on real hardware; (5) the E1 bound on a real Q4_K slice once
GL0.2's loader and the goldens exist (the TP4 FFN cut's super-block crossing included).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md absent - no plans/ dir;
the job is an additive family library + Comm + ctest + CMake with no runtime/engine/spec surface; the plan's
own D-043 / CFG-2 / no-GPU / CUDA-HIP / named-path rules verified directly above).

Review hygiene: REVIEW-RESULT.md the only file written (committed with a named-path `git add -f` past the
shared exclude, the house pattern); no code, plan, config, test or fixture edited; build and test output only
under the gitignored scratch/ (scratch/review-cpu, scratch/review-cuda, the review-*.log files); relative
paths only; no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no GPU / engine / nvidia-smi run; no
attribution lines; no git add -A; tools/review_lint.py OK.