# REPORT-port-idx-fp16-rope-lazy — SAGUARO_IDX_FP16 + SAGUARO_ROPE_TABLE_LAZY (PR #8319, Strata)

Ken's plan: PLAN-port-idx-fp16-rope-lazy.md — port the cited upstream PR (Niko1221/Strata #8319, the survey's
top-10 item 9 in REPORT-up-strata-1207.md) exactly onto our tree, behind a switch (default OFF where numerics
change), build into a new dir (nice -n 19), CPU/syntax tests only, a card script for the manager, named-path
commits, no GPU runs. Branch `saguaro/q1-port-idx-fp16-rope-lazy` off dev @ `ec20e9978`, 7 commits (6 steps +
1 fixup), REPORT/PLAN never in a step commit.

## 0. What the PR gives us, and what landed

The QSA pooled indexer keys are FP32 (max_cells/4+2 rows x idx_dim) and the session's RoPE cos/sin table is
never read by the native kernels (they compute their own angles): for Qwen4 at 384K the keys take ~480 MiB and
the table ~96 MiB — room the expert cache wants on a 16 GB card. Two opt-in switches now exist here:

- **SAGUARO_IDX_FP16=1** (HIP builds only — the setter keeps f32 and says so elsewhere): the pooled indexer
  keys are stored as fp16 bits (f16_from_f32 of the very f32 the default stores, one rounding, to nearest
  even), half the bytes; `tail` and `dead` stay f32; every scorer widens the keys exactly and accumulates in
  its f32 order. **Numerics-changing** (the selection can flip — that is the switch's cost) → default OFF, per
  the plan's rule. The repo's gate for it is the tree's own SAGUARO_IDX_FP16_CHECK tool (the PR's measured
  justification, kept in qsa.hpp's comment: an RX 6900 XT 128K prompt shared 99.974% of the selected cells).
- **SAGUARO_ROPE_TABLE_LAZY=1**: the session's RoPE cos/sin table is left out — not sized, not built, null in
  every state — when nothing will read it: the native rope and indexer kernels on, SAGUARO_ROPE_TABLE not 1,
  and no MTP layer loaded (generate.cpp; this tree's dflash2 needs --mtp, so a drafter run always loads it).
  Its readers refuse a null table with a said line (rope_neox_apply, indexer_key_append). Bit-neutral when it
  applies, but **not proven bit-identical here** (the proof needs a card run) → it stays at the PR's default,
  OFF, rather than going ON unproven.

License/credit per the survey's check: Strata is MIT and NOTICE.md already credits it ("Strata (Niko1221 and
the Strata contributors) … MIT License … kept unchanged"); the ported code carries the PR's comments (including
the measurement citation, SAGUARO_-named). Nothing new to license.

## 1. What changed, per commit (all named-path, no attribution lines)

| commit | files | what |
|---|---|---|
| `d20736ef3` step 1 | include/strata/kernels/{qsa,qsa_select,native_qsa_indexer,mrope}.hpp, include/strata/core/{layer,conversation_snapshot}.hpp, src/core/layer.cpp, src/kernels/cuda/{native_rope,rope}.cu | the API and the sizing: qsa.hpp's qsa_idx_fp16 / qsa_set_idx_fp16 (HIP-gated) / qsa_idx_key_bytes; QsaState::idx_fp16; qsa_state_bytes / qsa_state_init / qsa_state_zero size and zero the pooled keys with the key's bytes (the carve, the slot pool's and the follow pool's per-row, the memset); qsa_set_rope_table_lazy / qsa_rope_table_skipped; rope_table_enabled exported (native_rope.cu, declared in mrope.hpp); rope_neox_apply refuses a null table; qsa_rope_move refuses FP16 keys (see §3 deviation 4) |
| `e71a71f23` step 2 | src/kernels/cuda/{qsa,native_qsa_indexer}.cu | the writers take the key type KT: indexer_key_append_kernel (the completed row computed and rotated in shared memory after the idx_dim doubles of s_mean, rounded once; the spare moves rounded), qsa_index_kernel (widens exactly, accumulates in double as before), append_body / append / append_layers / append_first / append_blocks (the tree's D and ROW template parameters kept), the three host impls' span checks and launch dispatch; append_tail stays f32 |
| `fa0a666d9` step 3 | src/kernels/cuda/qsa_select.cu | the scorers take KT: key_widen / key4 / KeyRaw widen four stored keys exactly to the float4 the f32 layout holds; block_scores_kernel, the wide indexer's block_scores_wide_kernel, simt, simt2 (KeyRaw's register loads widened when stored), multi, slots, rows read them; the dispatchers launch the uint16_t instantiation when the flag is on; the scorers with no fp16 path are passed over, said once (halving / four-lanes-per-query / WMMA); the CUDA-only scorers are never reached (a CUDA build keeps f32 keys) |
| `c882cecbb` step 4 | src/core/{conversation_snapshot,conversation_state}.cpp | the snapshot format carries the key layout (+64): an image or checkpoint never restores across the two layouts in either direction; the pooled part's bytes are qsa_idx_key_bytes (layout + save's reusable-prefix keep); conversation_spare_row — the pooled row a restore/copy writes for the spare key in the state's layout (f32 bytes, or the fp16 bits the indexer stores), half as many so the write ends where the next row begins; the direct copy refuses different key layouts |
| `9a1dfef07` step 5 | src/prefill/prefill.cpp, src/program/generate.cpp, tools/test_repeatable_switches.py | the wiring: SAGUARO_IDX_FP16 read after the KV setup (ignored with a said line off HIP); the native indexer/rope enables moved up next to the SAGUARO_ROPE_TABLE_LAZY read, both before the first session sizing; the load line says what each switch saved; the session config fingerprint carries idx_fp16 only when on; the pooled-part byte counts follow the key layout in the session-log turn keep, the KV-verify fingerprint and the pooled-keys hash; SAGUARO_IDX_FP16_CHECK is ignored with a said line when the keys are stored as FP16; both new reads classified NEUTRAL in the CI switch list |
| `d97ae6293` step 6 | src/kernels/{qsa_parity,batch_rows_parity}.cpp, src/core/{conversation_snapshot,conversation_validation}_test.cpp | the tests: qsa_parity's SAGUARO_IDX_FP16 section (five writers f32 vs fp16 over the same cells — the fp16 word must be f16_from_f32 of the f32 word bit for bit, dead/tail/block_pos unchanged; nine scorers over f32 keys vs the same keys widened from fp16 bits — bit-for-bit; HIP-only, skipped with a said line elsewhere); batch_rows_parity's fp16 rows case + the PR's fix to the top-k comparison (it compared d_ref against itself); the snapshot test's idx16 Fixture / put_spare / both-key-layouts full_session / the checkpoint spare row at the row's own bytes with the f32-sized overrun ruled out / the cross-layout refusal; the validation test's idx16 Pools/image (+64), the cross-layout refusals and idx_fp16_rows (part sizes of both layouts; the round-to-nearest-even spare bits: normals, ties to even, the largest finite, the smallest normal, subnormal) |
| `dbabbd2f8` fixup | src/core/layer.cpp | the qsa_rope_move refusal reads the state through the pair's first (no unused structured binding); no behaviour change |

## 2. Tests run (CPU-only, this box — no GPU, no ROCm, nothing card-bound was run)

Build (the plan's gate), `nice -n 19`, into the NEW dir `scratch/port-idx-fp16-rope-lazy/build-t4`:

- **Full CUDA sm_75 engine build** (`tools/build.py`, the setup's own recipe; the build's getter fetched
  llama.cpp at the pin): **OK** — 15:43, `saguaro-qfn` (109 MB) + the kq libraries linked. No new warnings:
  the two qsa_select.cu warnings are the base's (verified by compiling the base file: same #550-D and #63-D
  topk warnings), and the layer.cpp / generate.cpp / verify.cpp warnings are in code this port does not touch.
- **The five test targets built and linked** (the sub-build configures them with tests ON): qsa_parity,
  batch_rows_parity, conversation_snapshot_test, conversation_validation_test, conversation_transfer_test —
  **all OK** (compile + link gate; the GPU ones are NOT run here — the run rules).
- **conversation_validation_test** (host-only, CUDA_VISIBLE_DEVICES=): **1282 checks passed** — includes the
  new idx_fp16_rows, the idx16 fixtures and the cross-layout refusals.
- **conversation_transfer_test** (host-only, the --wrap variant): **2002 checks passed**.
- **tools.test_repeatable_switches**: **5 OK** (both new reads classified NEUTRAL — deterministic opt-ins the
  mode does not touch, the SAGUARO_KV_ROT / SAGUARO_HIP_PROMPT_F16 family; re-run at the final tree).
- **tools.test_settings_doc**: **5 OK** (the new engine switches follow the tree's pattern: source comments,
  not a SETTINGS.md row — like SAGUARO_KV_ROT / SAGUARO_ROPE_GROW / SAGUARO_IDX_FP16_CHECK, which have none).
- **tools/check_hip_compat.py**: **clean** (every CUDA name the HIP build compiles has a mapping; the port adds
  no CUDA runtime names). **tools/check_pre75.py**: **clean** (181 sources; no new unguarded sm_70+ intrinsic).
- **g++ -fsyntax-only**: layer.cpp, generate.cpp, prefill.cpp, conversation_state.cpp,
  conversation_snapshot.cpp, qsa_parity.cpp, batch_rows_parity.cpp, conversation_snapshot_test.cpp,
  conversation_validation_test.cpp — **all clean**. **nvcc single-file compiles**: qsa.cu,
  native_qsa_indexer.cu, rope.cu, native_rope.cu, qsa_select.cu — **all clean**.

Not run here, by the run rules: every GPU test (the qsa_parity fp16 section, batch_rows_parity's f16 case,
conversation_snapshot_test, any engine start). They are the manager's — §4.

## 3. Deviations from the PR (each forced by this tree, none by choice)

1. **Names**: SAGUARO_IDX_FP16 / SAGUARO_ROPE_TABLE_LAZY (the tree's one-name rule, `3e0ef5fd6`).
2. **The widening converter**: the PR's key_widen uses `__half2float(__ushort_as_half(...))` from cuda_fp16.h;
   this file carries no cuda_fp16.h under HIP (its include is gated `#if !defined(__HIPCC__)`), so the port
   widens with f16_bits.hpp's `f32_from_f16` — the tree's own converter (round 193's wrong-bits finding blessed
   it), exact for all 65,536 fp16 values, the same bits `__half2float` gives.
3. **The wide indexer's scorers**: this tree compiles a second indexer width (Qwen4 at Flash-Next's size,
   16 x 256 — block_scores_wide_kernel); the PR's tree has none. The port extends the same KT pattern to it
   (kernel + scores_wide dispatch) so the flag is safe on every geometry this tree runs; without it the flag
   would silently corrupt that geometry (the writers were already templated for D=256).
4. **qsa_rope_move refuses FP16 keys**: this tree's YaRN re-rotation (SAGUARO_YARN_ELASTIC) re-rotates the
   pooled keys in place (idx_pooled_rerotate reads them as f32) and rewrites the spare row from `dead` at 4
   bytes a key — both corrupt under the fp16 layout. The PR's tree has no such path, so the port adds the one
   refusal this tree needs: the move fails with a said line ("restart without SAGUARO_IDX_FP16") instead of
   corrupting. A conversation that never crosses the trained context never reaches it.
5. **No slot-group scorer case** in qsa_parity's new section: this tree has no qsa_block_scores_slot_groups
   (the PR's tree does); the other nine scorer cases ported as-is.
6. **mtp_loads = !o.mtp.empty()**: the PR's `df2_alone` term has no counterpart — this tree's --draft dflash2
   requires --mtp, so a drafter run always loads the MTP layer. (o.mtp is read before the spec<2 clearing, so
   the decision is conservative: a --mtp given but unused still keeps the table.)
7. **Three byte-count sites this tree has and the PR's does not**: the session-log turn keep, the KV-verify
   fingerprint and the pooled-keys hash now follow the key layout (generate.cpp); the PR touched none of them.
8. **The simt2 fp16 dispatch** sits in the CUDA-only branch (dead code there — the flag is HIP-only — kept to
   stay parallel with the PR; the tile==2 arm needs no dispatch for the same reason).
9. **The snapshot test's Fixture** has no `single_host` parameter (this tree's Fixture is `(fmt, mode)`);
   the idx16 parameter slots in where the PR's fourth one was.
10. **SAGUARO_ROPE_GROW + ROPE_TABLE_LAZY**: the skip branch precedes the grown-table branch, so with both
    set the table is left out entirely (the grown path is a table too, and its readers are the same gated
    non-native ones; qsa_rope_grow / qsa_rope_backed_cells are null-safe). The PR's tree has no grown-table
    path to decide for.

## 4. GPU tests left for the manager (none run here — the cards serve other work)

The card script is **`scratch/port-idx-fp16-rope-lazy/run.sh`** (this scratch dir; not committed). In order:

1. **The HIP build** (gfx1201) — the fp16-key paths exist only there; `tools/build.py --backend hip
   --arch gfx1201`, then reconfigure the sub-build for the test targets (the HIP sub-build takes
   SAGUARO_BUILD_TESTS from MAYA_BUILD_TESTS, which build.py passes OFF — run.sh does the reconfigure) and
   build qsa_parity / batch_rows_parity / conversation_snapshot_test / conversation_validation_test. **The
   HIP compile of this port is untested off-card** (no ROCm here): check_hip_compat passes, but that is a
   scanner, not clang — the build is the first real gate on the HIP branches (the thread pass-over, the
   uint16_t instantiations, key_widen under `__HIP_DEVICE_COMPILE__`).
2. **qsa_parity --selftest** on the HIP build: the SAGUARO_IDX_FP16 section RUNS (the five writers' fp16
   words = f16_from_f32 of the f32 words; the nine scorers' fp16-key scores = the widened-f32 scores, bit for
   bit). On a CUDA build it must print "skipped (this build keeps f32 keys)" and everything else pass as before.
3. **batch_rows_parity** on HIP: the rows kernel over fp16 keys == the per-row launches (the f16 cases at
   1/2/4/8 rows; the top-k comparison now takes the rows kernel's own scores — the PR's fix).
4. **conversation_snapshot_test** (GPU) on both builds: the FP16-keys save/restore/A-B-A loop, the cross-layout
   refusals and the checkpoint spare row at the row's own bytes; **conversation_validation_test** host-only
   (already green here: 1282 checks — re-run on the manager's box).
5. **The CHECK gate — the switch's quality number**: `SAGUARO_IDX_FP16_CHECK=1` (keys f32, the tool rounds to
   fp16 and re-selects) on a >= 128K-token prompt on the 9070 XT, with and without SAGUARO_SELECT_SIMT=0:
   upstream's number was 99.974% of selected cells shared (RX 6900 XT). With SAGUARO_IDX_FP16=1 the tool must
   print its "ignored" line instead. The agreement percentage is the number that decides whether 16 GB users
   run the switch on — record it.
6. **The VRAM A/B at 384K** (the point of the port): default vs `SAGUARO_IDX_FP16=1 SAGUARO_ROPE_TABLE_LAZY=1`
   (no --mtp) at `--max-context 393216`: the load must print both savings lines (the FP16 keys' MiB over the
   QSA layers — ~480 -> ~240 at Qwen4's 128-wide indexer — and the table's ~96 MiB), start, and answer
   coherently; then a >= 128K prompt through the expert cache with both on: the ~336 MiB the two switches free
   (240 of keys + 96 of table) is headroom the expert cache keeps (or a start that fits where the default did
   not), and decode speed is unchanged (the scorers read the keys widened — the same arithmetic, not a faster
   one). With --mtp: both "ignored" lines.
7. **The CUDA side**: SAGUARO_IDX_FP16=1 on the CUDA build prints "ignored: only HIP builds have the FP16-key
   scorers" and the keys stay FP32 (a T4/P40 smoke).
8. **The YaRN refusal**: SAGUARO_IDX_FP16=1 + SAGUARO_YARN_ELASTIC + a conversation past the trained context:
   the refusal line ("cannot move to YaRN … restart without SAGUARO_IDX_FP16"), not a corruption.
9. **The exactness rule** (the plan's: judged with tools/qfn/kl.py, never joins an exact arch-default table):
   switch OFF must be bit-identical to the pre-port engine on the same prompt (the default path is the
   original code by construction — the KL/ids check confirms it on the card); switch ON vs OFF is NOT
   expected bit-identical (FP16 keys move the selection — that is §0's measured cost); the manager judges the
   ON answer's quality (the golden/KL pair) and records it beside the CHECK percentage.

## 5. Open questions

1. **The HIP compile is unverified here** (no ROCm on this box): §4 item 1 is the first gate on it. The
   scanner (check_hip_compat) and the CUDA compile are green; clang's view of the `if constexpr` / generic
   lambda / `__builtin_memcpy` paths is not.
2. **The flip rate on OUR card and model** is unmeasured: upstream's 99.974% is an RX 6900 XT on their build.
   The CHECK gate (§4 item 5) is the number; until it is recorded, the switch's default stays OFF and the
   16 GB user's choice is informed by it, not by the survey.
3. **ROPE_TABLE_LAZY + vision**: the skip condition does not name pictures; the native rope kernels read the
   M-RoPE table (mrope_pos) and compute their angles, and the non-native readers are gated off by the skip's
   own condition, so a vision conversation should be covered by the same argument — but no card run here
   confirms it. A vision + lazy run on a card would (run.sh item 6 does not include one; add it if vision is
   in scope for the switch).
4. **The PR is open, not merged**: its branch was last touched months ago (the survey's stale-PR note); the
   port follows the PR's diff as fetched today (scratch/port-idx-fp16-rope-lazy/pr8319.diff). If upstream
   lands a different shape of #8319, re-diff before merging this.
5. **SAGUARO_ROPE_GROW interaction** (§3 deviation 10): with both switches set the grown table is left out
   too. That is the conservative reading (no table, no readers), but no card run exercises the combination;
   if ROPE_GROW users ever meet ROPE_TABLE_LAZY, confirm the refusal-free load.

## 6. Housekeeping

- scratch/ (not committed): pr8319.diff (the PR's diff as fetched), report-up-strata.md (the survey's item 9),
  build-t4/ + build.log + build-tests.log (the CUDA build), run.sh (the manager's card script), msg*.txt (the
  commit messages). The repo-root build-engine.log is the build tool's own output (gitignored, as always).
- The PLAN file stays uncommitted (the plan says so; the shared info/exclude names both it and this report —
  the report is force-added past it, the house way, per the run brief's "write … and commit it").
- No serve/qfn_engine.py edit (none needed — no serve/ change); no generated file touched; no sub-agents;
  every command ran inside the worktree (the one exception, `gh pr diff` for the PR's diff, is the survey's
  own documented method for reading the open PRs — its output went to scratch/).