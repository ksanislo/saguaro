# REPORT - arch-sm61-decode (the P40 / sm_61 decode path)

PLAN-arch-sm61-decode.md, carried out off-card (no GPU, no nvcc/hipcc, no engine). Four commits, one per numbered item,
plus one follow-up fixup:

| item | commit | what it is | code changed? |
|---|---|---|---|
| 1 - the sm_61 defaults table | `86866955f1` | the staged / decode-once expert family added to the P40's table, its Q8_0 gate fixed to admit cc 6.1 | **yes** (table row + `dev_class()` gate + test + docs) |
| 2 - the staged family's type coverage | `29e81fb88e` | verified against the plan's type list: already implemented for all nine IQ types; Q2_K / Q3_K are not in this tree | no (a comment recording the coverage) |
| 3 - the FP16 arithmetic audit | `fcf1c23905` | the list, and the finding that the item's "move to FP32 or dp4a" is already satisfied | no (`docs/SM61-FP16-AUDIT.md`) |
| 4 - the admission rule | `088b170b83` | rewritten to "faster or equal on the card, output within the rounding spread (KL); Q8_0 exact" | no (comments + docs) |
| follow-up - citation fix | `6557555bc2` | the sm_61 table comment's `iq_kernels.cu` cross-reference had drifted +19 (step 2's comment inserted 19 lines at `:877`): `:6059` -> `:6078`; one comment line, in place | no |

So item 1 is the only change to behaviour; items 2-4 are verification, an audit and a wording rewrite. The branch is
`saguaro/q1-arch-sm61-decode`; nothing is pushed and no merge is proposed here.

## The plan, and the design doc it points at

The plan's first line sends the reader to `DESIGN-per-arch-kernels.md` ("copy it into your worktree; read it first").
**That file is not in the tree.** It is untracked like every `PLAN-*` / `REPORT-*` file of a run (the shared
`info/exclude` - `/data/llm/maya/.git/info/exclude`, the `PLAN-*.md` / `REPORT-*.md` patterns and a specific
`REPORT-arch-sm61-decode.md` entry at :1301 - keeps them out), and a search of the worktree, `ref/` and the git
history finds no copy to read. The sibling run `arch-nv-gating` (`e2360a0532`, a different branch) recorded the same
absence and treated the plan's own item list as the spec; this run does the same. The plan's line 2 says "items 1
(except the #16 kernel), 2 and 7 of its section 3" and then lists four items (lines 3-11); the mapping used here is
that the plan's item 4 - the admission rule - is design item 7, and the FP16 audit (item 3) is carried because line 13
asks the REPORT for "the FP16 audit list". **Open question 1.**

## What changed, per item

### Item 1 - the sm_61 defaults table (`86866955f1`)

The plan: add `SAGUARO_KQ_SPLIT`, `SAGUARO_EXPERT_V2K`, `SAGUARO_SM75_Q8ROWS1` to the sm_61 table (the sm_75 table's
three expert rows, for Qwen4), check from the code that each one's gate admits sm_61 and Qwen4's shapes, and fix a gate
that excludes cc 6.1.

* `engines/qfn/src/core/nv_defaults.cpp:97-99` - the three rows join the sm_61 table (which already held
  `SAGUARO_PATTN_SM60` and `SAGUARO_DENSE_F32`), with the reasoning at `:87-96` (the follow-up commit `6557555bc2`
  fixed one stale cross-reference in that comment: step 2's insertion at `iq_kernels.cu:877` had shifted the `q36geo`
  gate's line from `:6059` to `:6078`).
* **The gate that excluded cc 6.1, and its fix.** `SAGUARO_SM75_Q8ROWS1`'s one-row Q8_0 GEMV rule is reached through
  `dev_class()` in `engines/qfn/src/kernels/cuda/native_mmvq.cu`. Before this commit `dev_class()` read
  `SAGUARO_SM75_Q8ROWS1` only behind `is_sm75`, so on a P40 (cc 6.1) the rule never fired. `native_mmvq.cu:1320-1321`
  now reads it on `major == 6` as well, OR-ed with the Pascal twin `SAGUARO_SM61_Q8ROWS1` (`sm61_q8rows1_env()`,
  `:1298-1306`, which prints the `saguaro q8rows1 sm61:` log line `p40_sweep.sh`'s identity gate checks). With the
  table's row set, `q8_0_rows1()` (`:1329-1343`) fires the one-row rule at `n_out >= 2048` on a P40 by default. The
  comment at `:1287-1296` records the overlap with `SAGUARO_Q8_SM60` (open question 5).
* **The gates admit cc 6.1 and Qwen4's shapes** (checked from the code, as the plan asks). `SAGUARO_KQ_SPLIT`'s
  launchers key on `n_embd == kGeoN`, and `kGeoN` is 2048 for Qwen4 (`engines/qfn/include/strata/core/kernel_geo.hpp:17`,
  `Shape<true>`); `SAGUARO_EXPERT_V2K`'s `q36geo` gate is exactly the 2048 / 512 shape (`iq_kernels.cu:6078`; it was
  `:6059` when step 1 landed, before step 2's comment shifted it). Neither
  carries an architecture test beyond the environment switch, so both admit cc 6.1. `SAGUARO_SM75_Q8ROWS1`'s gate was
  the one that excluded 6.1, fixed above.
* `engines/qfn/src/core/nv_defaults_test.cpp` - the sm_61 checks now pin five rows (was two) plus the three new
  `has(...)` assertions.
* `docs/SETTINGS.md` - the `SAGUARO_SM61_DEFAULTS` row names the three new members; the `SAGUARO_SM61_Q8ROWS1` row
  notes that `dev_class()` also reads `SAGUARO_SM75_Q8ROWS1` on sm_6x.

Tests run off-card (CPU-only, one at a time): the standalone `g++ -std=c++17 -Wall -Wextra` build of
`nv_defaults_test` -> **OK**; `tools/test_settings_doc.py` -> **5 OK**; `tools/test_repeatable_switches.py` -> **5 OK**;
`tools/test_p40_sweep_split.py` -> **13 OK**. No GPU and no nvcc were used; the `.cu` change is verified by reading, and
its compile is owed to the manager with the build (below).

### Item 2 - the staged family's type coverage (`29e81fb88e`)

The plan: extend the staged / decode-once family (s27 / V2K / KQ_SPLIT) to Q2_K, Q3_K and the nine IQ types Qwen4 and
DeepSeek use (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL), bitwise vs the per-entry kernels
by construction, proved with a CPU/parity test per type.

What the code already carries, verified and recorded in a comment at `engines/qfn/src/kernels/cuda/iq_kernels.cu:877-895`
(no code change - the coverage is implemented):

* **All nine IQ types have a `Split`** (the decode-once kernel; each `load`/`apply` mirrors `Fmt<TY>::dot`'s operations
  in order, so a column is bitwise the per-entry kernel's): IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ1_S 19, IQ4_NL 20,
  IQ3_S 21, IQ2_S 22, IQ4_XS 23, IQ1_M 29. They are never `split_off` (`kq_type` is the K-quants only), so the
  decode-once path is unconditional for them. `kStageIqGrid` (`:878`) puts the seven grid formats' codebook grid in
  shared memory once a block; IQ3_XXS / IQ3_S additionally gate on `stage_tables_on()` (`SAGUARO_IQ_STAGE_TABLES`,
  default off - a measured no-op-to-slower on P100 / 3-13 % slower on a 3090 Ti, so deliberately not flipped). IQ4_NL
  and IQ4_XS use the 16-value `kvalues_iq4nl` codebook, a `__device__` table in CUDA builds
  (`engines/qfn/third_party/ggml/ggml-common.h:493`), not a staged grid.
* **The bitwise proofs already exist** (GPU + CPU, so they are on the manager's card list, not run here):
  `engines/qfn/src/kernels/qwen4_quant_exact.cpp` pairs IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S /
  IQ4_XS at the Qwen4 2048 x 512 shape, decode-once vs per-entry, bitwise; `engines/qfn/src/kernels/iq_multi_parity.cpp`
  covers IQ4_NL and the rest at the Flash-Next shape.
* **Q2_K (10) and Q3_K (11) are not in this tree's expert path.** They appear in no `STRATA_GU_FMTS` /
  `STRATA_D_FMTS` / `STRATA_MMVQ_FMTS` list; `iq_kernels.cu`'s NT512 comment states outright that the family "this tree
  does not have"; Q3_K shows up only as the Q2_0 file's token-embd dequant (`dq_q3_k`) and in dense/shared-expert
  comments. `docs/QUANT-PLAN.md:155-159`'s claims to the contrary - decode kernels "Done" for Q2_K 10 and Q3_K 11, and
  "the prompt path's MMQ now also builds Q2_K-Q6_K" - sit under that doc's "Engine work (Mercury/Uranus)" heading
  (`:153`; the Maya-era V100 machines, `:27`, `:179`) and do not match this tree.
  Per the house rule (precedent `245682318e`, which refused to fabricate a kernel that is not the reporter's), nothing
  was invented for Q2_K / Q3_K. **Open question 3.**

### Item 3 - the FP16 arithmetic audit (`fcf1c23905`)

The plan: audit every kernel reachable on sm_61 (decode, prompt, attention, MTP, PLE, GDN) for FP16 arithmetic, list
each with file:line, and move it to FP32 or dp4a on sm_61 behind the table. The full audit - method, the five sweeps,
and the reachability of every site - is `docs/SM61-FP16-AUDIT.md` (committed). The finding: **no move is needed**,
because no FP16 arithmetic is reachable on sm_61 by default. The list:

| site (file:line) | arithmetic | why it does not run on a P40 |
|---|---|---|
| `gemm.cu:1179` `Gemm::hgemm_sm60`, cuBLAS `CUBLAS_COMPUTE_16F` at `:1200` | FP16 sums | `hgemm_sm60_for()` is true only at `cc == 60` (`gemm.cu:1125`); the P40 falls through to the FP32 route (`gemm.cu:1544`) |
| `qsa_select.cu:985` `block_scores_sm60_kernel`, `__hfma2` at `:1069` | FP16 FMA scores | gated to `cc == 60` (`:2368`); the P40 uses the FP32 warp kernel (`:2508`). The file's own comment names the P40's 1/64 rate (`:2343`) |
| `iq_kernels.cu:6292` `gemm_iq_f16_grouped_kernel`, WMMA `__half` at `:6312` | FP16 tensor cores | host gate returns false below `major >= 7` (`:6634`) - "a pre-Volta card has no body for them" |
| `iq_kernels.cu:6508` `gemm_iq_f16_w2_kernel` + `w2_dq_iq4_nl` `__hmul2` at `:6498` | FP16 dequant + WMMA | opt-in (`SAGUARO_PF_WMMA2=1`) and inside the same `major >= 7` gate |
| `moe_f16_kq.cu:68` and `moe_fused_iq.cu:1366` (`__hfma2`, `__builtin_amdgcn_perm`) | FP16 FMA | AMD/HIP only (`STRATA_F16_DEVICE`); not compiled on NVIDIA |
| `gdn_chunk.cu:248` and `qsa_prompt_attn.cu:1782` (WMMA / `mma m8n8k4`) | FP16 tensor cores | `__CUDA_ARCH__ >= 700` / sm_70-only; the P40 runs the FP32 plain-CUDA GDN (`gdn_chunk.cu:3-4`) and `qsa_pattn.cu`'s sm_6x prompt attention |

The FP16-adjacent sites are already FP32 / exact / conversion-only on the P40: the dense-projection default GEMM
(`gemm.cu:1588`, `CUBLAS_COMPUTE_32F`) is FP32 and `SAGUARO_DENSE_F32` - **a member of the sm_61 table**
(`nv_defaults.cpp:86`) - makes it `cublasSgemm` on FP32 copies; `i8x2_to_h2` (`qsa_prompt_attn.cu:85`) is an exact
integer conversion in the FP32-dominant v1/i8 kernels; MTP (`mtp_head2.cu`), PLE (`native_ple_postops.cu`), flash
attention (`native_flash_attn.cu`) and `qsa_decode_attn.cu` carry zero arithmetic intrinsics and zero half softmax. An
sm_61 build targets compute 6.1 (`CMakeLists.txt:319`, `:1057`), so the quantized paths take native `__dp4a`
(`dp4a.hpp:27-43`; the VMAD fallback is `__CUDA_ARCH__ < 610`, sm_60 only). The P40's rule - FP16 arithmetic is for the
P100 (GP100 runs it at 2x FP32, `docs/P100-TESTING.md:10`), the P40 runs FP32 / dp4a (GP102 runs FP16 at 1/64,
`docs/P100-TESTING.md:5`) - already holds everywhere. No code change for this item.

### Item 4 - the admission rule (`088b170b83`)

The plan: rewrite the sm_61 comment/rule and the docs to "faster or equal on the card, output within the rounding spread
(KL); Q8_0 exact", and use the same wording for the other tables' comments. Comments and docs only; no table contents
and no code changed.

* `engines/qfn/include/strata/core/nv_defaults.hpp:1-2` (the file header) and `:4-10` (the canonical rule) - the
  criterion is now "faster or equal on that architecture AND its output stays within the rounding spread: the KL against
  the default's is within the run-to-run / re-ordering noise, not necessarily bit-identical, and Q8_0 is exact"; the
  148-nv methodology and the identity-gate measurement are kept, and the exclusion list moves from "change bits, hang or
  lost speed" to "hang, lost speed, or move the output beyond the rounding spread - or move Q8_0 off exact".
* `engines/qfn/include/strata/core/nv_defaults.hpp:17-20` - the stale "That table is EMPTY for now" note for
  `SAGUARO_SM61_DEFAULTS` is replaced with what the table holds (it stopped being empty at issues #4 / #14 and item 1).
* `engines/qfn/src/core/nv_defaults.cpp:72-74` (the sm_61 table comment) - the rule to the new wording; the superseded
  "(GDN_CHUNK changes bits, so never)" parenthetical is dropped, GDN_CHUNK staying a `p40_sweep.sh` candidate now judged
  by the KL / Q8_0-exact criterion.
* `docs/SETTINGS.md:2489` (the Pascal intro) - "a greedy-token identity gate" becomes "a KL / rounding-spread gate".

The new rule brings the table comments in line with what `docs/SETTINGS.md` already says of the KL-bounded Pascal
switches (`SAGUARO_Q8_SM60` / `SAGUARO_HGEMM_SM60` / `SAGUARO_SELECT_SM60` are each "not bitwise ... KL"). The sm_86 /
sm_75 / sm_60 table comments are left as they are: they carry table-specific measurements ("identity gate IDENTICAL",
"every member is exact", the sm_86 drop-one speed rationale), not the admission criterion, and every one is consistent
with the new rule (bit-exact is within the rounding spread); the canonical rule lives in the header, which governs all
four tables. Tests: the standalone `g++` build of `nv_defaults_test` against the edited header + `.cpp` -> **OK** (the
comment edits compile, the table contents are unchanged); `tools/test_settings_doc.py` -> **5 OK**.

## The one combined P40 card load (for the manager)

The plan asks for one combined P40 card load, arms table off / on. This is the A/B that admits item 1's expert family -
`nv_defaults.cpp:95` records it as "not yet measured on a P40".

* **Arms.** `SAGUARO_SM61_DEFAULTS=0` (the whole sm_61 table off) against the default (table on). The delta prices the
  three new rows together (`SAGUARO_KQ_SPLIT`, `SAGUARO_EXPERT_V2K`, `SAGUARO_SM75_Q8ROWS1`); `SAGUARO_PATTN_SM60` and
  `SAGUARO_DENSE_F32` are already measured (issues #4 / #14) and are not the question.
* **Quants.** Qwen4 UD-Q4_K_XL first (the precedent `245682318e` / `59cca1cf7b` order), UD-Q6_K secondary.
* **Measure.** decode tokens/s at 1 / 2 / 4 chats, prompt reads at 8K / 32K, and the greedy / KL check
  (`tools/qfn/kl.py`). The three rows are bitwise the per-entry kernels they replace (`iq_multi_parity`), so greedy
  equality is expected; the KL is the gate the admission rule (item 4) names.
* **The `SAGUARO_Q8_SM60` overlap must be priced** (`native_mmvq.cu:1289-1292`): with `SAGUARO_Q8_SM60=1` (the setup's
  default on all-sm_6x PCs) every eligible Q8_0 matrix is packed and runs `q8sm60::kernel`, which never reaches the
  one-row mapping - so `SAGUARO_SM75_Q8ROWS1` bites only where the exact GGUF kernels run. Bench the four corners
  (`SAGUARO_Q8_SM60` 0/1 x table off/on), or the Q8_0 row is measured against a path that is not running.

GPU / card tests owed to the manager (none run here - no GPU, no nvcc):

1. **The nvcc CUDA 12.x sm_61 build** heading the list - `native_mmvq.cu` (`dev_class()`), `iq_kernels.cu`,
   `gemm.cu` and the rest are not compile-checked off-card. CUDA 13 dropped Pascal (`CHANGELOG.md:334`), so the build
   must name CUDA 12.x and `CMAKE_CUDA_ARCHITECTURES` with the sm_60/61/70 archs.
2. **The full build with the table off byte-identical** to the previous release, then on.
3. **The parity harnesses** that prove item 1 / item 2 bitwise on a card: `qwen4_quant_exact` (Qwen4 2048x512,
   decode-once vs per-entry), `iq_multi_parity` (the IQ types incl. IQ4_NL), `gemm_f32_parity` (`SAGUARO_DENSE_F32`),
   `qsa_pattn_parity` (`SAGUARO_PATTN_SM60`).
4. **The combined card load** above.

## Open questions

1. **`DESIGN-per-arch-kernels.md` is missing.** The plan points at it; it is not in the tree (see above). The run used
   the plan's own four-item list as the spec and mapped "items 1, 2 and 7 of its section 3" onto it (item 4 = design
   item 7). If the design doc surfaces and its item 7 differs from the admission-rule rewrite here, item 4 needs a
   re-read against it.
2. **`p40_sweep.sh:120-121`'s "Flash-Next-ONLY" note is stale for Qwen4.** It keeps `SAGUARO_KQ_SPLIT`,
   `SAGUARO_EXPERT_V2K` and `SAGUARO_SM75_Q8ROWS1` out of the sweep's lists as "the Turing table's members, for
   Flash-Next's UD-Q4_K_XL / Q8_0", but item 1 added them to the sm_61 (Qwen4) table and the `q36geo` gate matches
   Qwen4's 2048 / 512 shape. The sibling run `port-sm61-expert-grp` (`59cca1cf7b`, a different branch) already
   diagnosed this as stale and added KQ_SPLIT / EXPERT_V2K to its Qwen4 sweep list. `p40_sweep.sh` is owned by that task
   (the plan says do not touch it), so this run left it; the manager may want that fix merged.
3. **Q2_K / Q3_K are not in this tree** (item 2). The plan asks to extend the staged family to them; they are not
   implemented here and were not fabricated. If a Qwen4 or DeepSeek quant the project ships actually uses Q2_K / Q3_K
   experts, that expert path is missing from this tree independently of this plan.
4. **`SAGUARO_SM75_Q8ROWS1` vs `SAGUARO_SM61_Q8ROWS1` naming.** The plan (item 1) names `SAGUARO_SM75_Q8ROWS1` for the
   sm_61 table; the tree also carries the Pascal twin `SAGUARO_SM61_Q8ROWS1` (which `p40_sweep.sh` uses and which
   prints the `saguaro q8rows1 sm61:` line). `dev_class()` OR-ed both on sm_6x (`native_mmvq.cu:1321`), so both work and
   the table's row fires the rule on a P40 by default. `port-sm61-expert-grp` (`59cca1cf7b`) calls
   `SAGUARO_SM75_Q8ROWS1` "Turing-only". This run followed the plan's naming; the manager may prefer the Pascal-named
   twin in the sm_61 table for consistency with the sweep.
5. **The `SAGUARO_Q8_SM60` overlap** (open question above, and `native_mmvq.cu:1289-1292`): the Q8_0 one-row row's
   benefit is only visible with the packed kernel off or on a declined shape, so the card load must price the two
   together.

## Constraints kept

Off-card throughout: no GPU of any kind (no CUDA / HIP test binary, no engine, no `nvidia-smi`), no nvcc / hipcc.
Relative paths only; no `cd`; no `git stash`; no `pkill -f` / `pgrep -f`; no `git add -A` (the one force-add below names
its file). Scratch under `scratch/arch-sm61-decode/`. No sub-agents; no questions asked (run unattended).
`serve/qfn_engine.py` untouched (no server change - and it is generated, so any switch work would go through
`engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py`, which this run did not need). The issue #16
kernel files and `tools/card_tests/p40_sweep.sh` were not touched (`port-sm61-expert-grp` owns them). The PLAN file
stays uncommitted (the house convention). This REPORT is force-added past the shared `info/exclude` that names it
(:1301) - the house way (`e2360a0532`, `245682318e`, `708004e7c1`, `f31b320a81`, `1d3244bd26` all do the same).