# REVIEW-RESULT-port-idx-fp16-rope-lazy

VERDICT: MERGE-WITH-NITS

Reviewed `git diff ec20e99..HEAD` (8 commits: 6 steps + 1 fixup + the report commit) against
PLAN-port-idx-fp16-rope-lazy.md and REPORT-port-idx-fp16-rope-lazy.md. Read every changed file's diff, traced
every new branch and dispatch, re-ran the CPU-only tests at HEAD (below). No correctness bug found; the
feature-OFF behaviour is unchanged by construction on every touched path; the deviations from PR #8319 are each
real and disclosed. The nits are comment/coverage/hygiene items, none blocking.

## What was checked, and how

**Correctness (the ON paths).**
- The fp16 writer rounding is one `f16_from_f32` of the very f32 the f32 path stores, in both writer families:
  engines/qfn/src/kernels/cuda/qsa.cu:150-160 (`key_put`/`key_get`/`key_row`/`key_row_store`) and
  engines/qfn/src/kernels/cuda/native_qsa_indexer.cu:48-50. `dead`, `tail`, `block_pos` stay f32 everywhere
  (qsa.cu:214-215, native_qsa_indexer.cu:125-127, 226-227, 257-259).
- The rope-table writer's shared-memory row scheme is sound: smem sized `idx_dim*(sizeof(double)+sizeof(float))`
  under fp16 (qsa.cu:757), the row lives at `s_mean + idx_dim` (qsa.cu:236), the barrier at qsa.cu:243 completes
  the row before the rotation, and the barrier inside `key_row_store` (qsa.cu:158) is required and present —
  elements in [half, n_rot) are written by a different thread than reads them in the store (thread d-half writes
  row[half+d] in the rotation, thread d reads row[d]); every thread reaches both barriers (the `slot != r-1`
  return at qsa.cu:218 is uniform, pos is per-launch).
- Widening is exact: `f32_from_f16` maps all 65,536 fp16 values exactly (f16_bits.hpp), and every scorer widens
  after the load and keeps the f32 arithmetic order (qsa_select.cu:42-53 `key_widen`/`key4`/`KeyRaw`; the f32
  branches keep the original text — qsa_select.cu:88-95, 127-133). `uint2` loads are 8-byte aligned at every
  call site (offsets are multiples of 4 fp16 = 8 B from a 256-B-aligned base).
- `qsa_index_kernel` widens exactly and still accumulates in double (qsa.cu:284-287).
- Pass-overs go to scorers that have an fp16 path and are claimed bit-identical: halving -> multi
  (qsa_select.cu:2045-2046), thread -> warp (qsa_select.cu:2085-2086), WMMA -> caller's warp kernel via
  `return false` (qsa_select.cu:2263-2267) — the caller fallback is real (prefill.cpp:4538-4542). The thread
  pass-over sits in the `#if defined(__HIPCC__)` branch (qsa_select.cu:2076), i.e. where the flag can be on;
  the CUDA-side thread/sm75/TC/scalar-tc launches are unreachable under the flag because the setter forces f32
  off HIP (qsa.hpp:238-245).
- The YaRN refusal is placed before any pooled-key access in `qsa_rope_move` (layer.cpp:2579-2588); the two
  f32-assuming pooled writes (idx_pooled_rerotate at layer.cpp:2662, the 4-bytes-a-key spare rewrite at
  layer.cpp:2678) are then unreachable under fp16, and the caller propagates the failure with a said line
  (generate.cpp:16263-16266).
- Snapshot layout: the +64 format tag is used only in equality comparisons (conversation_snapshot.cpp:372, 446),
  so it cannot collide with the base format or the +16 rotation tag; save/restore/part-sizes/keep all take the
  pooled bytes from `layout()` with `qsa_idx_key_bytes(st.idx_fp16)` (conversation_snapshot.cpp:104-109, 343-345,
  547-553). `conversation_spare_row` (conversation_state.cpp:285-299) writes `idx_key_dim*2` bytes at
  `row * spare.size()`, so the write ends where the next row begins; the checkpoint restore and the direct copy
  both route through it, and the direct copy refuses mismatched layouts (conversation_state.cpp:270-275,
  324-333). `z.dead` is f32-sized in both layouts (conversation_state.cpp:148-149), matching the spare row's
  input.
- Wiring order: the SAGUARO_IDX_FP16 setter (generate.cpp:4006-4010), the moved native enables and the
  SAGUARO_ROPE_TABLE_LAZY read (generate.cpp:4109-4121) all precede the first session sizing (session.cpp:72-137
  runs inside session_init, far below). The moved setters are plain atomic stores with no side effects
  (native_rope.cu:210, native_qsa_indexer.cu:287), and no consumer of those two flags runs between the old and
  new positions (all other readers — mtp.cpp:1111, layer.cpp:592/3300/3398, verify.cpp:1780 — are session-time).
  `mtp_loads = !o.mtp.empty()` is conservative: the spec<2 clearing of o.mtp happens later (generate.cpp:6623-6626),
  so --mtp-without---spec keeps the table — as deviation 6 says.
- The load-line print cannot misfire under ROPE_GROW: the grown path sets cos_tab to the VMM base (layer.cpp:2921-2936,
  non-null), share_rope states borrow a non-null table, so `q0.cos_tab == nullptr` (generate.cpp:6229) implies the
  lazy skip.
- SAGUARO_USE_HIP propagation: the flag gate is an inline function in qsa.hpp, compiled per TU; every TU that reads
  the flag (generate.cpp, layer.cpp, qsa_parity.cpp, batch_rows_parity.cpp) links the GPU runtime target, which
  carries the define on HIP (CMakeLists.txt:324 + cmake/hip_backend.cmake:106) — the same established pattern the
  tree's other SAGUARO_USE_HIP gates use.
- Metal: `qsa_rope_table_skipped()` returns false before the `rope_table_enabled()` call on Metal
  (layer.cpp:2247-2253, guard at 2248), and the Metal target defines SAGUARO_GPU_METAL=1
  (metal/CMakeLists.txt:62) — Metal compiles layer.cpp (metal/CMakeLists.txt:95) without referencing any symbol
  the port adds to the CUDA/HIP sources. (Not built here — no Mac; see nit 2.)

**Feature OFF unchanged.** Both switches default OFF (qsa.hpp:231-236, layer.cpp:2244) and every new branch is
gated on them or on `st.idx_fp16`:
- qsa_state_bytes/qsa_state_init/qsa_state_zero use `qsa_idx_key_bytes(...)` = 4 and `qsa_rope_table_skipped()` =
  false when off (layer.cpp:2709-2711, 2725-2730, 2777-2782, 2864-2868, 2907-2909, 3153-3155) — identical values
  to the base.
- The float template instantiations keep the base's exact text (the `if constexpr` f32 branches at
  qsa_select.cu:88-95 and 127-133 are the original lines verbatim; `key_put(float)`/`key_row(float)`/
  `key_row_store(float)` are the original statements; the simt/simt2/wide/multi/rows/slots dispatchers take the
  float arm when the flag is off).
- The new null-table refusals (rope.cu:141-145, qsa.cu:752-755) cannot fire when off: the only way cos_tab/sin_tab
  go null is the lazy skip, which requires the switch on; every existing caller passes a live table when off
  (verified all call sites: mtp.cpp:1120/1158, layer.cpp:3301/3404, verify.cpp:1781, rope_parity.cpp, qsa_parity.cpp).
- The config fingerprint gains `idx_fp16` only when on (generate.cpp:11733-11734); the turn keep, the KV-verify
  fingerprint and the pooled-keys hash use *4 when off (generate.cpp:11971-11974, 21152-21156, 26212-26215).
- prefill.cpp:4568-4575: the CHECK path is byte-for-byte the base's when `st.idx_fp16` is false.
- The new load lines print only under the switches (generate.cpp:6219-6233).

**Locks, threads, stdout.** No new mutex/lock in the diff; the only synchronisation is `std::atomic<bool>`
said-once flags via `exchange` (qsa_select.cu:56-61, 2044, 2085, 2264) — no nesting, no acquisition while held.
The prefill "ignored" line uses a function-local `static const bool` initialised across the stage threads
(prefill.cpp:4571-4574) — thread-safe magic static, prints once. All new engine output is a single complete
`fprintf(stderr, ...)` line per message (generate.cpp:4008-4010, 4119-4120, 6220-6232; layer.cpp:2582-2585;
rope.cu:142-144; qsa.cu:753-754; qsa_select.cu:57-60) — no torn lines, no stdout/stderr mixing.

**Generated file.** `serve/qfn_engine.py` and all of serve/ and tools/saguaro/ are untouched by the diff
(`git diff --name-only ec20e99..HEAD` has no serve/ entry) — none needed, no engine-API change.

**Commits.** All eight commits are named-path and match the report's §1 table exactly; single author, no
Co-Authored-By/Claude/Assisted-by trailers (`git log --format` checked). The REPORT file is committed in its own
final commit (23e7dc36c), force-added past the shared info/exclude — the plan's "never commit REPORT/PLAN" reads
as a rule for the step commits (it holds: no step commit carries them); the house record commit is disclosed in
the report's §6.

**Paths and secrets.** No added line references a path outside the repo, and nothing secret-like
(grep over the diff for /data, /tmp, /opt, token=, password, secret: clean). scratch/ (build, run.sh, pr8319.diff)
is gitignored and uncommitted, as the report says.

## Tests re-run here (CPU-only, at HEAD, one at a time, nice -n 19)

The two host test binaries were rebuilt from the current tree first (incremental ninja, includes the fixup's
layer.cpp), then:

- conversation_validation_test (CUDA_VISIBLE_DEVICES=): **1282 checks passed** — matches the report, includes the
  new idx_fp16_rows (the round-to-nearest-even spare bits: normals, ties to even, 65504, smallest normal,
  subnormal — the expected-bit vectors at conversation_validation_test.cpp:269-270 are correct), the idx16
  fixtures and the cross-layout refusals.
- conversation_transfer_test --wrap (CUDA_VISIBLE_DEVICES=): **2002 checks passed** — matches the report.
- tools.test_repeatable_switches: **5 OK** — both new reads classified NEUTRAL (the classification is the author's
  "--repeatable does not touch it" claim; the test only enforces that a classification exists).
- tools.test_settings_doc: **5 OK** — the new engine switches carry no SETTINGS.md row, the tree's pattern for
  development switches (SAGUARO_IDX_FP16_CHECK / SAGUARO_ROPE_GROW / SAGUARO_KV_ROT have none either — verified).
- tools/check_hip_compat.py: **clean**. tools/check_pre75.py: **clean** (181 sources).

Build warnings: the only warnings on touched files in the engine build log are the two qsa_select.cu ones
(#550-D at 2472, #63-D at 2515) — git blame puts both lines in pre-port commit 4f780fe71, confirming the report's
claim; the test-build -Wmissing-field-initializers warnings are on unchanged lines.

## Nits (none blocking)

1. **qsa_select.hpp:20** — the new comment lists a "slot-group" scorer among the fp16-key readers, but this tree
   has no `qsa_block_scores_slot_groups` (the report's own deviation 5). The comment describes the PR's tree, not
   this one. Comment-only; fix the word out or note the absence.
2. **Host-class coverage is not stated.** The plan's 12-07 rule wants the card script to run on every class the
   change touches and to say which apply. scratch/port-idx-fp16-rope-lazy/run.sh covers gfx1201 and CUDA sm_75
   ("then the CUDA boxes") but never says P40 sm_61 and Mac Metal are out of scope or in it. The change does touch
   code both classes compile: layer.cpp is in the Metal build (metal/CMakeLists.txt:95) — inspection says it is
   safe there (nit's guard is a preprocessor `return false`, and no new CUDA-only symbol is referenced — see
   above) — but no Metal build exists anywhere to prove it, and only sm_75 was compiled (sm_61 is covered only by
   check_pre75's scan, which is clean and the new code adds no sm_70+ intrinsic). Worth one sentence in the report
   or one line in run.sh.
3. **generate.cpp:6229-6233** — the "table is not allocated" line attributes a null `q0.cos_tab` to
   SAGUARO_ROPE_TABLE_LAZY without checking the switch. Today only the skip path can null it (RopeGrow keeps a
   non-null base, layer.cpp:2931-2935), so it cannot misfire — but the attribution is positional, not causal; a
   future path that nulls cos_tab would print a false savings line.
4. **Sizing/init agreement is by contract, not enforcement.** `qsa_state_bytes` (layer.cpp:2729) and
   `qsa_state_init` (layer.cpp:2911) each re-evaluate `qsa_rope_table_skipped()`, and the pooled bytes read the
   global flag while `qsa_state_zero` reads the per-state `st.idx_fp16` (layer.cpp:3153-3155). All inputs are set
   once on the main thread before any sizing (the contract at layer.hpp:311-312 and qsa.hpp:229-231), and the
   wiring honours it — but nothing enforces "never while one is alive"; a mid-run setter call would silently
   diverge byte counts from the carve. A comment suffices; both exist.

## GPU tests left for the manager (not run here — the cards serve other work)

Listed here per the run rule; the card script is scratch/port-idx-fp16-rope-lazy/run.sh (uncommitted scratch) and
report §4. In order:

1. The HIP (gfx1201) build + test-target reconfigure — the first real gate on the HIP branches (the port's HIP
   compile is unverified off-card; check_hip_compat is a scanner, not clang).
2. qsa_parity --selftest on the HIP build (the SAGUARO_IDX_FP16 section RUNS: five writers, nine scorers) and on
   a CUDA build (it must print "skipped (this build keeps f32 keys)" and pass as before).
3. batch_rows_parity on HIP (the f16 rows cases at 1/2/4/8; the top-k comparison now takes the rows kernel's own
   scores — the PR's fix at batch_rows_parity.cpp:113).
4. conversation_snapshot_test (GPU) on both builds — the FP16 A/B/A loop, the cross-layout refusals, the
   checkpoint spare row at the row's own bytes with the overrun ruled out; conversation_validation_test re-run
   host-only on the manager's box (green here: 1282).
5. The CHECK gate: SAGUARO_IDX_FP16_CHECK=1 on a >= 128K prompt on the 9070 XT (with and without
   SAGUARO_SELECT_SIMT=0) — record the agreement percentage (upstream's 99.974% is their card/build); with
   SAGUARO_IDX_FP16=1 the tool must print its "ignored" line.
6. The 384K VRAM A/B (the point of the port): default vs both switches on at --max-context 393216 (no --mtp) —
   both savings lines, a coherent answer, the ~336 MiB as expert-cache headroom, decode speed unchanged; with
   --mtp both "ignored" lines. A vision + lazy run is not in run.sh — add it if vision is in scope (report §5 item 3).
7. The CUDA side: SAGUARO_IDX_FP16=1 on a CUDA build prints "ignored: only HIP builds ..." and keys stay FP32
   (T4/P40 smoke).
8. The YaRN refusal: SAGUARO_IDX_FP16=1 + SAGUARO_YARN_ELASTIC + a conversation past the trained context prints
   the refusal line, not a corruption.
9. The plan's exactness rule (tools/qfn/kl.py): switch OFF bit-identical to the pre-port engine on the same prompt
   (KL 0 / identical ids); switch ON is NOT expected bit-identical (the measured selection-flip cost) — the
   manager judges the ON answer's quality beside the CHECK percentage.