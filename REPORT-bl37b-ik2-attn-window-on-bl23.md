# REPORT-bl37b-ik2-attn-window-on-bl23 - bl37's verify-window rows' attention, re-ported beside bl23's block kernel

Plan: `PLAN-bl37b-ik2-attn-window-on-bl23.md`. Branch `saguaro/q1-bl37b-ik2-attn-window-on-bl23`, three commits on
`saguaro/int-134b` (`33e11cb66`): `56b90b12f` (step 1, the rows kernel), `e5cf44b4f` (step 2, the wiring),
`16a6b3e8d` (step 3, the parity test and its CMake target). No GPU run; no CHANGELOG and no docs change (the plan does
not ask - the switch is recorded here and in the commits and, like bl24's `SAGUARO_IK2_PASCAL_PROMPT`, would follow the
other `SAGUARO_IK2_PASCAL_*` switches into `docs/DIVERGENCE.md` if the manager wants it there; open question 4).

## The base, and bl37's source

**The base moved.** The plan names `saguaro/int-134b` as the base - the branch that carries bl23's verify-window
attention (`k::pascal::attn_gqa_block_kernel` in `src/ik2/ik2_pascal.cu`, to the bit against the one-token path). This
worktree's branch was first cut from `saguaro/dev` (`0c4602e87`), which predates bl23 and has no `attn_gqa_block_kernel`
at all - bl37's rows kernel has nothing to sit beside there, and the integration the plan describes ("both kernels do
the same job at the same call site") cannot even be reproduced without it. So the branch was fast-forwarded
(`git merge --ff-only saguaro/int-134b`) to `33e11cb66`, the tip of `saguaro/int-134b`. `saguaro/dev` is an ancestor of
`saguaro/int-134b` (`git merge-base --is-ancestor` confirms), so the fast-forward was clean - no merge commit, no
rebase - and the three commits below are the only divergence from `int-134b` (`git log --oneline saguaro/int-134b..HEAD`
lists exactly them). The whole port rests on bl23 being present: bl37's rows kernel is the R-row sibling of bl23's block
kernel, and the wiring falls through to bl23's kernel wherever the rows kernel declines.

**bl37's source, and the review that was not there.** The original is local branch `saguaro/q1-bl37-ik2-attn-window`
(three commits on `74c2dbc62`: `0ff7e1c88` the kernel, `250293334` the wiring, `b19a57e0a` the test). The plan says to
read "its diff + REVIEW-RESULT.md" from `/data/llm/maya`. Two notes. (1) `/data/llm/maya` is outside this worktree and
the run stays inside it, so nothing there was read. (2) No REVIEW-RESULT for bl37 exists anywhere in this repo's history
or tree: a search of every branch's file list (`git log --all --name-only`) finds no `REVIEW-RESULT*` at all - only
unrelated `apps/host` review docs - and the working tree has none. So the port stands on bl37's diff (saved at
`scratch/bl37_full.diff`, the seven-file `74c2dbc62..b19a57e0a` diff) and its three commit messages, which are detailed
(each names the kernel's arithmetic, the switch, the build and what is owed to the card batch). No review of bl37's work
was available to reconcile against; the integration's reasoning is taken as given from the plan.

**bl37's arithmetic still matches on the new base.** bl37's base (`74c2dbc62`) predates bl23, so the port turned on one
check: is `attn_gqa_kernel` - the per-row kernel bl37's rows kernel copies its softmax, merge and partials from - the
same on `int-134b`? It is, and the check was made rather than assumed. `attn_gqa_kernel` extracts byte-identical (73
lines, `template <int G, int WARPS> __global__ void __launch_bounds__(WARPS * 32) attn_gqa_kernel(...)`) from
`74c2dbc62` and `int-134b`. bl23 did change `src/ik2/ik2_pascal.cu` in that range - it appended `attn_gqa_block_kernel`
*after* `attn_gqa_kernel` and refactored the expert-weight helpers `rows_dot` / `rows_dot_q8` / `fill_f16` / `q8_dot4`
("rows_dot's load and sum split out so the per-row order is untouched") for its expert block kernels - but those helpers
are the MoE experts' and `attn_gqa_kernel` calls none of them: it inlines the attention's own dot (`__ldg` of K and V,
the `__shfl_xor_sync` wsum butterfly, the `-INFINITY` guard, the merge order), all inside its 73 unchanged lines. bl37's
rows kernel likewise inlines that dot (it never calls `rows_dot`), so the expert-helper refactor does not reach it. The
port is a placement, not a rewrite: step 1's added lines are byte-identical to bl37's `0ff7e1c88`.

## What the switch does

`SAGUARO_IK2_ATTN_ROWS=1` (default off) selects, for the drafting verify window's attention on a Pascal GPU, bl37's
one-pass rows kernel beside - never in place of - bl23's block kernel. `k::pascal::attn_rows_on()`
(`src/ik2/ik2_pascal.cu`) is the switch AND'd with `attn_on()`'s real-cc-6.x-device check, and is read once. In
`fast_block_launches`' ex path (`src/ik2/ik2_main.cu`), inside bl23's existing Pascal gate
(`k::pascal::block_on() && k::pascal::attn_on()`) and after the shared `prep_qkv_r_f16_block`, the window takes bl37's
pass when `T <= 4` and `attn_rows_on()` and `k::pascal::attn_split_rows_f16(...)` takes the case - then one
`k::attn_combine_rows` over the rows joins the partials and the rows' `gate_mul_f16` runs as before. bl23's
`attn_split_f16_block` is never replaced, and with the switch off (the default) or the rows kernel declining `T` above 4
(the rows kernel's bound; the window runs to 8) it is the path taken exactly as before. Two precisions (REVIEW-RESULT
finding 3): in the `H != 3 x Hkv` / `d_rel` above 32 / alignment cases the block kernel carries the same refusals
(`src/ik2/ik2_pascal.cu:1025-1026`), so there it is *called* as ever but then declines and the per-token loop runs
(unchanged behaviour either way); and a too-small scratch (`T * c.H * P * 130 <= W.lg_cap`, `src/ik2/ik2_main.cu:7895`)
skips the whole Pascal gate - both kernels - before either is reached. Same inputs (`q_p / q_ld`, `r_p / r_ld`,
`Ly.kc / Ly.vc`, `ring`, `W.pos`, `W.lg`, `W.sink`), same output (`W.o [T][H][128]`), so the A/B's two arms differ in
the attention's arithmetic alone.

**Why one pass can win.** bl23's block kernel gives each block one token's KV head's G query heads; a window of `T` rows
therefore reads the same keys `T` times (a grid-z a row). bl37's rows kernel makes a block a KV head and a split of the
*rows' union* of key ranges, so each key's K and V is converted once and dotted with the `R x G` queries that may see
it - a row `t` sees the keys at most `pos_d[t]` and within its window, the per-row causal ends and windows honoured per
key, a ragged window's rows falling where they may, a key no row sees not read at all. On the decode verify window (the
drafting's T-row attention) that is the difference between reading the window's keys once and reading them `T` times.

**Exactness - and what "vs bl23's kernel" resolves to.** bl23's block kernel is to the bit against the one-token path
(`attn_decode_f16_at`). bl37's rows kernel is *near-exact*, not to the bit: only the keys' order within a row's sums
moves (the union's split bounds differ from a row's own), so the answers differ in the last bits. The plan's "exactness
vs bl23's kernel where the original bl37 claimed exactness" therefore resolves to this: bl37 claimed near-exactness, not
bit-exactness, so there is no bit-exactness to verify against bl23's kernel - the two are not bit-comparable. The parity
test (step 3) holds bl37's rows against the per-row path at the per-row Pascal parity's bar (1e-4 relative, 1e-5
absolute), and the card A/B's exact-tokens and KL decide whether the near-exactness is acceptable in practice. bl23's
kernel stays the bit-exact default and the fallback.

## What changed

**Step 1 (`56b90b12f`) - the kernel.** `attn_gqa_rows_kernel` in `src/ik2/ik2_pascal.cu` beside bl23's
`attn_gqa_block_kernel`: a block per (KV head, split of the rows' union of key ranges), each key's K and V converted
once and dotted with the `R x G` queries that may see it; the per-(row, head) online softmax, the cross-warp merge and
the partials are `attn_gqa_kernel`'s per row, in the rows' `[R][H][P][130]` layout `attn_combine_kernel` reads (its
`gridDim.y = nq`), so one combine over the rows joins them. q / r's rows at `q_ld / r_ld` floats' stride (the window's
fused q | k | v | r | gate rows); the warps' rule is `attn_split_f16`'s where the partials fit (8 warps at `P <= 32`,
else 4; R 4's 8-warp partials would be 48 KB plus the maxima, over the 48 KB, so 4 warps at every split count).
`k::pascal::attn_rows_on()` (the switch AND `attn_on()`'s device check) and `k::pascal::attn_split_rows_f16` (false on
R above 4, `H != 3 x Hkv`, `d_rel` above 32, P below 1, the alignments - the caller runs the other path);
`k::attn_decode_rows_f16` beside `attn_decode_f16_at` in `src/ik2/ik2_kernels.cu` (the rows split under the switch plus
the one combine, else R calls of `attn_decode_f16_at` on the scratch strided a row's `H x P x 130` - today's per-row
path). The four source files' added lines are byte-identical to bl37's `0ff7e1c88`.

**Step 2 (`e5cf44b4f`) - the wiring.** The rows branch in `fast_block_launches`' ex path described above. The deviation
from bl37's step 2, recorded: bl37's base had no block kernel to fall through to, so it wired `k::attn_decode_rows_f16`
- whose refusal falls back to R calls of `attn_decode_f16_at` - into the per-token loop's place. Here the wiring calls
`attn_split_rows_f16 + attn_combine_rows` directly, so a refusal falls through to bl23's `attn_split_f16_block`, never
past it; `k::attn_decode_rows_f16` stays the parity test's self-contained entry. This keeps bl23's kernel as the default
and the fallback, as the plan requires ("Do NOT replace bl23's kernel"). bl37's other step-2 change (ik2_main.cu's
`ik2_pascal.cuh` include under `SAGUARO_IK2_PASCAL`) bl23 already carries. One correction to bl37's record: bl37's
step-2 message says "the engine refuses drafting on Pascal today ... so the switch is dormant there" - true on bl37's
base, but not here. bl23 gives the window its own kernels, and `ik2block::keep_block_pascal / window_off`
(`src/ik2/ik2_block.hpp`) keep drafting *on* on a machine of real Pascals with the exact window
(`SAGUARO_IK2_PASCAL_BLOCK` and `SAGUARO_IK2_BLOCK_EXACT` at their defaults), so on a P40 the verify window - and this
gate - is live and the switch is not dormant; it is the card batch's A/B that decides. (The step-2 commit message states
this; the branch is local-only, never pushed.)

**Step 3 (`16a6b3e8d`) - the parity test and its target.** `tests/ik2_attn_rows_test.cu` (bl37's, byte for byte save the
trailing newline every `.cu` test on this tree carries) and the `ik2_attn_rows_test` CMake target beside
`ik2_pascal_bench` in the `if(NOT _ik2_hip)` NVIDIA block, registered with ctest. The target links `ik2_kernels` alone -
which carries `src/ik2` as a PUBLIC include and `SAGUARO_IK2_PASCAL=1` PUBLIC, so the test's `ik2_pascal.cuh` include and
its `pascal::` calls resolve, as `ik2_kernels_test`'s do. The test sets `SAGUARO_IK2_ATTN_ROWS=1` before the first
pascal call and compares `k::attn_decode_rows_f16` against R calls of `attn_decode_f16_at` at Inkling-2-Mini's heads
(24 on 8, G 3, D 128, d_rel 16, extent 1024) on random q / K / V: R 1..4, full and sliding (window 1024) windows, linear
and ring (3072) caches, ragged positions and the window edge, both warp configurations (P <= 32's 8 warps, P 128's and
R 4's 4); the entry's refusals (H != 3 x Hkv, R 5, d_rel 33) are checked before any launch, so they are safe on any GPU.

## Files

`src/ik2/ik2_pascal.cu` (`attn_gqa_rows_kernel`, `attn_rows_on`, `attn_split_rows_f16`; +154),
`src/ik2/ik2_pascal.cuh` (their declarations; +13), `src/ik2/ik2_kernels.cu` (`attn_decode_rows_f16`; +20),
`src/ik2/ik2_kernels.cuh` (its declaration; +9), `src/ik2/ik2_main.cu` (the rows branch in `fast_block_launches`' ex
path; +18/-2), `tests/ik2_attn_rows_test.cu` (new; +197), `CMakeLists.txt` (the `ik2_attn_rows_test` target; +7/-1).
Seven files, +418 / -3 against `saguaro/int-134b`.

## Tests run, and their results

- **Builds (no GPU run), CUDA 13.1 (`/usr/local/cuda`, V13.1.115), `-DCMAKE_CUDA_ARCHITECTURES=75`,
  `-DMAYA_BUILD_TESTS=ON`, `-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`, `nice -n 19`, into a new dir
  `scratch/build-bl37b`:** `ik2_kernels` (step 1) clean - its three `#177-D` unused-symbol warnings are the untouched
  tree's (`kFaRawQ4`, `q2_dot4`, `fp4_dot4`; `scratch/build-baseline-kernels.log` vs `scratch/build-step1-kernels.log`,
  symbols identical, `kFaRawQ4`'s line the +20 the insertion at ~9335 shifts it); `saguaro-ik2` (step 2) clean - its six
  `#177-D` unused-symbol warnings are at `ik2_main.cu` lines 229-7097, all before the rows branch (~7890) and for symbols
  the diff does not touch (`g_apu`, `Shards::num`, `split_lane_asked/ok/order_lane`, `K`); `ik2_attn_rows_test` (step 3)
  clean, no warnings, and `nm` confirms the rows path linked (`attn_rows_on`, `attn_split_rows_f16`, `attn_decode_rows_f16`
  defined; `attn_gqa_rows_kernel<3, R, warps>` instantiated for R 1..4, R 4's the 4-warp variant; bl23's
  `attn_gqa_block_kernel<3, 8>` and `<3, 4>` alongside). No new warnings anywhere.
- **`tools/check_hip_compat.py`: rc 0** - every CUDA name and header the HIP build compiles has a mapping in
  `include/maya/hip_compat/`, no inline PTX, no void* arithmetic. The tool scans `src/`, `include/` and `tests/`, so the
  new test is in scope; it uses only standard runtime names the existing tests already map. The tool's own
  `<string>:1 SyntaxWarning` (its `#if`-expression `eval` at `tools/check_hip_compat.py:156`, under Python 3.12) is
  pre-existing tool behaviour and does not affect the exit code.
- **`tools/check_pre75.py`: rc 0** - 181 Pascal-tier sources (saguaro-ik2 and the ik2_kernels library it links, read
  under `__CUDA_ARCH__ = 610, SAGUARO_IK2_PASCAL = 1`) - every sm_70+ intrinsic sits in a guard the sm_61 pass does not
  compile. This is the CPU-only reading of the sources as a Pascal card's sm_61 device pass sees them; the touched
  `ik2_pascal.cu` / `ik2_kernels.cu` / `ik2_main.cu` are in the scanned set and add no unguarded intrinsic.
- **Not run, per the run rule:** every GPU test (below), and the modules the plan does not name.

## GPU tests left to the manager (the card batch)

1. **sm_61 compile** of `saguaro-ik2`, `ik2_kernels_test` and `ik2_attn_rows_test` with CUDA 12.x and
   `-DCMAKE_CUDA_ARCHITECTURES=61;75` - CUDA 13.1 refuses sm_61 ("Unsupported gpu architecture", as bl24 / bl25 / bl37
   found), so the builds above are sm_75 and the rows kernel's sm_61 compile is owed. `tools/check_pre75.py` (rc 0) is
   the CPU-only stand-in for it here.
2. **`ik2_attn_rows_test` on the P40** (`ctest -R ik2_attn_rows_test`; the test sets `SAGUARO_IK2_ATTN_ROWS=1` itself):
   the rows kernel's own check - the six window cases against the per-row path at 1e-4 / 1e-5, and the three refusals. On
   a T4 (or any non-Pascal) the rows kernel does not run (`attn_rows_on()` needs a real cc 6.x device) and both sides are
   the per-row path - the test then says so and checks the plumbing.
3. **`ik2_kernels_test` on the P40**: the library's own suite against the changed `ik2_kernels` (bl37 built it with its
   step 3; the library compiles clean here, so it is unaffected at the compile level, but the run is the card's).

## The card A/B to run

On a **P40** and a **T4**, Inkling-2-Mini with drafting on, `SAGUARO_IK2_ATTN_ROWS` **off (default) vs on**, measuring
**read and decode tok/s** and the **exact tokens** generated for a fixed prompt / seed (and the 512-token KL,
`tools/ik2/kl.py`):

- **P40 (Pascal)** - the real A/B. Off: the verify window runs bl23's `attn_split_f16_block` (to the bit against the
  one-token path). On: it runs bl37's rows kernel (near-exact). The decode tok/s is the number the rows kernel rests on
  (it reads the window's keys once per KV head instead of `T` times); the read tok/s is the control (the rows kernel is
  decode / verify-window only, so the read should not move). The exact tokens on vs off say whether the near-exactness
  changes what the model generates - within the KL floor, not bitwise, is the pass.
- **T4 (Turing)** - the switch is dormant: `attn_rows_on()` needs a real cc 6.x device, so neither bl37's rows kernel nor
  bl23's Pascal block kernel runs on Turing (the window takes Turing's own kernels). On vs off must give identical exact
  tokens and tok/s - the wiring's safety / no-regression check on a non-Pascal card.

## Open questions

1. **Which kernel wins on the P40's decode.** bl37's rows kernel reads each key once for the window's R x G queries;
   bl23's block kernel reads each key once per token (T times across the window). Whether the union's wider blocks (and
   R 4's 4-warp partials) beat bl23's to-the-bit kernel at the card's occupancy is the measurement; the plan ships the
   switch off until the card batch picks.
2. **The near-exactness in practice.** The rows kernel moves the keys' order within a row's sums (1e-4 / 1e-5 vs the
   per-row path). Whether the generated tokens and KL stay acceptable on the card's prompts is the A/B's exact-tokens and
   KL lines; bl23's kernel is the bit-exact fallback wherever the rows kernel declines or loses.
3. **The T <= 4 bound.** The rows kernel takes R <= 4; the verify window runs to 8. A window wider than 4 falls to bl23's
   kernel (or the per-token loop). Whether the window's T is ever above 4 in the card batch's decode - and so whether the
   rows kernel sees the whole window or only its first four rows - is for the measurement to say.
4. **The switch's home in the docs.** `SAGUARO_IK2_ATTN_ROWS` is recorded here and in the commit messages; like bl24's
   `SAGUARO_IK2_PASCAL_PROMPT` it would follow the other `SAGUARO_IK2_PASCAL_*` switches into `docs/DIVERGENCE.md` and
   the kernel table if the manager wants it there (the plan does not ask, and `docs/SETTINGS.md` is not where these live).
5. **bl37's missing review.** No REVIEW-RESULT for bl37 was available (above); if one surfaces in `/data/llm/maya`, the
   port's fidelity to it - byte-identical kernel, the recorded step-2 fall-through deviation, the corrected
   drafting-on-Pascal fact - is what to reconcile.