# REVIEW-RESULT-qe3-gemm-autotune

**Verdict: MERGE-WITH-NITS** — reviewed `git diff afddfbab..HEAD` (the 7 qe3 commits) against
PLAN-qe3-gemm-autotune.md and REPORT-qe3-gemm-autotune.md. The mechanism is sound and verified where
this tree can verify it (compiles clean incl. the pre-75-gated path, 50/50 unit checks, both house
source checks pass, feature-OFF dispatch paths are behaviour-identical to the base). No correctness bug
in the feature's own domain; the findings below are a documented-behaviour gap, a load-residue wrinkle,
a Metal link wrinkle in a config that was already un-linkable before the diff, and nits. If the manager
treats "the Metal build must link" as a merge gate, finding 3 alone would flip this to FIX-FIRST — but
the Metal build already carried an unresolved reference before this diff (finding 3's caveat), so the
diff does not flip a working build.

## Findings, by severity

### MEDIUM

1. **The two-card guard does not cover the normal ordering — a second, different card silently consumes
   the first card's winners.** `autotune_init` returns early whenever `mode != 0`
   (`engines/qfn/src/prefill/gemm.cu:306`); the "this process has two different cards … staying off"
   refusal (`gemm.cu:313-318`) only fires when the first card's init left `mode == 0` — i.e. only when
   the first card's fingerprint failed, its table home was missing, or its sweep failed. In the normal
   flow the first card sweeps and publishes (mode 1, `gemm.cu:343`), and a second card on a different
   GPU — a mixed-model layer split, the very case the `devs` vector and REPORT §7.6 exist for — passes
   the early return and then runs `autotune_winner` (`gemm.cu:1277`, `gemm.cu:1398`, `gemm.cu:525`)
   against winners measured on the *other* card. Impact is bounded and performance-only: the dispatch
   gates (`cc >= 70 && cc < 75` at `gemm.cu:1279/1281`, the `min_t` gate at `gemm.cu:1403`, the
   per-solution gates in `resolve_hipblaslt_algo`) keep every applied route one this build runs, so a
   mis-keyed winner can pick a slower-but-valid kernel, never a wrong one. But REPORT §3 and §7.6 and
   the step-3 commit message all claim the second card "refuses the table" — as implemented it refuses
   only in the failure orderings. Either widen the guard (remember the fingerprint and refuse loads
   whose card differs even at mode 1, or key the read path per device) or correct the report's claim.

2. **A load that fails on a malformed row leaves a half-table behind, and the sweep then treats those
   rows as already measured.** `Table::load` clears `rows_` only at the start
   (`engines/qfn/include/strata/prefill/gemm_autotune.hpp:84` — whose comment "a failed load leaves no
   half-table behind" is true only for failures before the first row); on an invalid/duplicate row at
   line N it returns false with rows 1..N-1 still in `rows_` (`gemm_autotune.hpp:119-139`).
   `autotune_init` then sweeps, and the sweep's `add_if_absent` (`gemm.cu:1802`, `gemm.cu:1936`) sees
   those keys as present — they are not re-measured — and the final `save` re-publishes them under the
   correct fingerprint. So a corrupted file whose prefix still parses keeps its (possibly corrupted but
   parse-valid) prefix across the "re-measure" cycle instead of being replaced. The common re-measure
   trigger — a fingerprint mismatch — is clean (the header check fails at the first line, `rows_`
   empty), and the dispatch is safe against the residue (an unrecognised variant falls back to the
   default, `gemm.cu:526-539` / `gemm.cu:1279-1284`), so the impact needs a hand-edited or bit-flipped
   file and is bounded. Fix is one line: clear `rows_` (or have `autotune_init` clear it) on any load
   failure.

### LOW

3. **New undefined reference in the Metal build.** `generate.cpp:5246-5250` calls
   `strata::prefill::gemm_autotune_set_table_path` unconditionally (no backend guard); the only
   definition is `engines/qfn/src/prefill/gemm.cu:792` (declared `gemm.hpp:138`). The Metal build
   compiles `generate.cpp` (`engines/qfn/metal/CMakeLists.txt:129`) but not `gemm.cu`, and no stub was
   added — `metal/src/engine/stubs.cpp` (generated, last touched long before this diff) has none, and
   the house pattern for exactly this sits at `metal/src/engine/setup_host.cpp:157-160`, which stubs
   `prompt_f16()` because shared code calls it. Caveat that keeps this out of MEDIUM: the Metal build
   already carried an unresolved reference before this diff — `prefill.cpp:1724` calls
   `Gemm::init_external`, defined only in `gemm.cu`, with no stub anywhere in `metal/` and no
   link-option relief in `metal/CMakeLists.txt` — so the Metal link was already not clean and this
   diff adds one more unresolved symbol rather than breaking a working build. Still: the diff should
   have stubbed or guarded its new call the way `prompt_f16` is handled; as it stands a Metal build
   fails with two undefined references instead of one.

4. **`parse_lt_variant` accepts ids far above `int` range, and the consumer casts to `int`.**
   `gemm_autotune.hpp:237` admits any id up to 2^40; `resolve_hipblaslt_algo` then does
   `std::vector<int> solution_ids{(int) solution_id}` (`gemm.cu:560`) — implementation-defined/UB for
   ids above `INT_MAX`. Real hipBLASLt solution ids are small (the packaged table's own column is
   `int`, `hipblaslt_tuning.hpp:21`), so this is theoretical; tightening the parse cap to `INT_MAX`
   (or keeping the id `int64_t` through `getAlgosFromIndex`) would close it.

5. **A measured winner overrides two explicit env opt-ins; one of them is undocumented.** The
   `"cublas"` winner sets `path = 0` on 7.0-7.4 (`gemm.cu:1281-1283`) even when
   `SAGUARO_BF16_TC=2` forced `bf16_path()` to 1 (`gemm.cu:1015` — the parity test's "FP16 path on
   any card" mode), overriding the forced test path. The `"fp16"` winner likewise blocks the FP32
   route even with `SAGUARO_DENSE_F32=1` (`gemm.cu:1403`, `!at_no_f32` before `dense_f32_on()`) —
   that one REPORT §4 documents ("fp16 keeps the FP16 call whatever the route measured"); the
   `SAGUARO_BF16_TC` override is not mentioned anywhere. Scope is narrow: `Bf16 TC=2`'s stated target
   is sm_80+ (`gemm.cu:1015`), where the cc 70-74 gates block winners entirely, so only a
   7.0-7.4 card run with both settings armed is affected. Worth a sentence in the report (or a
   `tc_forced`-style guard) so the parity test's mode cannot be silently re-routed.

### NITS

6. **Concurrent first starts share one temp name.** `Table::save` writes `path + ".tmp"`
   (`gemm_autotune.hpp:157`); two processes doing a first start at once write the same tmp (each
   `fopen`"w" truncates, writes interleave), so the renamed table can be a mix and the next load
   refuses it — self-healing (re-measure), and the final-path rename keeps readers from ever seeing a
   half file, but the header's "the file is never half-written and the last writer wins"
   (`gemm_autotune.hpp:74-75`) overstates it: the *tmp* is not atomic between two writers. A PID
   suffix on the tmp name would make the comment true.

7. **The winner key excludes `ldx`.** `key_eq` is `(dtype, n, k, ldy, t)` (`gemm_autotune.hpp:69-71`);
   the sweep measures unpadded X (lda `k`: `gemm.cu:1768-1771`, `gemm.cu:1901`, `gemm.cu:1911`) while
   production's fallback takes X's lda from `ldx ? ldx : K` (`gemm.cu:1359-1360`, SAGUARO_PF_PAD's
   padded X) and `try_hipblaslt` passes `ldx` into the descriptors. A winner measured on unpadded X
   therefore also answers padded-X calls — a valid route, possibly a slightly off choice. Fidelity
   note, not a bug.

8. **Per-call linear scan when the feature is on.** `autotune_winner` walks every row with string
   compares (`gemm_autotune.hpp:199-212`) on each `bf16()`/`f16()` call (`gemm.cu:1277`,
   `gemm.cu:1398`) — unlike the hipBLASLt path, which caches per call key (`state.cache`). ~48 rows
   (6 shapes x 2 dtypes x 4 buckets, Flash-Next) is negligible next to a GEMM, but it is on the decode
   hot path when on; a small per-shape index would remove it if the A/B ever shows it.

9. **One fewer stderr line in an OFF corner case.** With `SAGUARO_HIPBLASLT_TUNING=""` explicitly set
   and no packaged table beside the engine, the base printed the table load error before returning
   `nullptr`; the new code returns `nullptr` silently (`gemm.cu:490-497`, the `path != nullptr` guard
   skips the load). Behaviour (plain hipBLAS) is identical with the feature off — only the log line
   differs, in a corner case (empty env value) nobody sets by hand.

10. **The HIP warm-up thread can overlap the first-start sweep.** `generate.cpp:6690` starts
    `warm_gemm_libraries` (a HIP-only thread, `prefill.cpp:1487`) while the expert arena loads; the
    sweep runs later at `Gemm::init` but its event timings can share the card with the warm-up's small
    GEMMs. First-start only, relative comparisons stay fair (baseline and solutions are measured on
    the same contended stream), and the manager's A/B would surface it — but worth knowing when reads
    the "N winners measured" line off a contended first start.

## What was verified (and how), with the report's claims checked

- **Feature OFF is behaviour-identical.** Read against the base: `Gemm::bf16`'s path selection
  (`gemm.cu:1271-1285` — the winner block is a no-op at mode 0, and the refactored condition is the
  base's), `Gemm::f16`'s FP32-route gate (`gemm.cu:1398-1404` — `at_f32`/`at_no_f32` stay false, the
  condition reduces to the base's), `resolve_hipblaslt_algo` (`gemm.cu:525-547` — `autotune_winner`
  nullptr falls to `state.table.closest` as before), and `create_hipblaslt_state`
  (`gemm.cu:477-505` — every `lt_autotune == false` branch reproduces the base's returns and messages;
  the only delta is nit 9's log line). `generate.cpp:5246` is env-gated; `gemm.hpp` adds a declaration;
  `CMakeLists.txt` adds only a test target.
- **Compiles clean, including the path the report left uncompiled.** Recompiled `gemm.cu` with the
  build's own nvcc 13.1 flags (sm_75): zero warnings — and with `-DSAGUARO_PRE75_BUILD=1` added:
  zero warnings, which compile-checks the P40 sweep branch (`gemm.cu:1861-1864`, `gemm.cu:1919-1929`)
  and the `f16()` dispatch change the report's §5/§7.2 could not build here (a real P40 build still
  wants CUDA 12.x). The final `saguaro-qfn` in `scratch/qe3/engine-build` (15:54) contains the
  step-4 `gemm.cu.o` (15:41; `nm` shows `autotune_sweep`, `autotune_sweep_cuda`,
  `sweep_output_finite`), so the report's "saguaro-qfn links" claim holds for the final tree. The
  13:51 link failure in `scratch/qe3/build.log` (the same `gemm_autotune_set_table_path` undefined
  reference as finding 3, but in the CUDA build) was a mid-edit state during step 3's development —
  the definition landed in the same step-3 commit and the 14:10 build linked; not a report defect,
  though §5's "No fixes were needed" glosses it.
- **The two house source checks pass** — `python3 tools/check_pre75.py .` rc 0 (no sm_70+ intrinsic in
  any line the sm_61 pass compiles, so the new pre-75 sweep code is Pascal-safe) and
  `python3 tools/check_hip_compat.py .` rc 0 (every CUDA/cuBLAS name the HIP build compiles —
  `cudaEventCreate/Record/Synchronize/ElapsedTime`, `cudaStreamSynchronize`, `cudaMemcpy`, `cudaFree`,
  `cudaGetLastError`, the `cudaStream_t`/`cudaEvent_t` spellings in `sweep_time_ms`,
  `SweepBuffers`, `sweep_output_finite` — has a mapping in `include/maya/hip_compat/`). The report
  reviewed the HIP path "by eye" only; these two checks are the tree's own no-ROCm verification and
  both are clean. (The HIP path is still not *compiled* here — no `hipcc` — and `__float2half_rn` on
  the host side in `sweep_pattern_bits` (`gemm.cu:1642`) rests on HIP's fp16 header providing it, as
  it does for the device side already used at `gemm.cu:972`; the manager's gfx1201 build settles it.)
- **The named CPU tests pass, re-run here.** `gemm_autotune_test` rebuilt fresh with
  `g++ -std=c++20 -Wall -Wextra -Werror` (clean) and run: 50 checks, 0 failures, rc 0 — matching the
  report's count exactly. `tuning_header_arch_family_test`: 13 cases, 0 failures. `nv_defaults_test`:
  OK. (All CPU-only; no GPU test was run, per the run rules.)
- **The tests really exercise the change.** `gemm_autotune_test.cpp` covers the format round trip, the
  fingerprint gate (card/driver/build each refused), malformed-file refusal naming the line, the
  write-once merge, the nearest-bucket lookup incl. the tie rule and exact-shape/exact-ldy refusals,
  `parse_lt_variant`, `beside_profile` (incl. a bare name and a Windows path), and the sweep's shape
  list against `row_valid`. The `gemm.cu` wiring (state machine, fingerprint, sweep, dispatch) is GPU
  territory and is honestly left to the manager — the report says so.
- **SURVEY.md is the survey, byte for byte.** `diff` against `68d33f147:REPORT-k5-qengine-survey.md`:
  identical (the plan's `/data/llm/logs/...` source path was off-limits; the recovery from this repo's
  own history is the right move and matches the qe1/qe5/qe7 precedent). Idea 4 is what was built. No
  QEngine code was copied — the survey has no code fences, `gemm_autotune.hpp` is original prose-and-
  code restating the policy — so no MIT notice travels (the survey itself records QEngine's MIT at
  `SURVEY.md:30-33,78-79`).
- **Generated files untouched.** `serve/qfn_engine.py` and `serve/server.py` are not in the diff — no
  re-extraction owed, as the report says (the switch is read by the engine's C++, not the server).
- **Locks, threads, stdout.** `st.mu` (a non-reentrant `std::mutex`) is acquired only by
  `autotune_init` and `gemm_autotune_set_table_path`, never nested — the sweep runs under `autotune_init`'s
  hold and touches the table through non-locking methods (`gemm.cu:1624-1627` documents this); readers
  take no lock and are sound: `mode` is an atomic published with release after the table is final
  (`gemm.cu:328/343`), read with acquire (`gemm.cu:253`), and the table is immutable once mode is 1
  (a second `autotune_init` returns at `gemm.cu:306`; `set_table_path` only rewrites `path`, which no
  reader touches). A sweep failure leaves mode 0, so a later `Gemm::init` may re-sweep — readers never
  see the mid-sweep table (mode 0 → nullptr). All new output goes to stderr, matching the file's
  existing style; no stdout interleaving.
- **The sweep measures what production runs.** Baseline/variant calls match the production calls'
  dtypes, layouts (OP_T/OP_N, lda/ldb/ldc), compute types and algo tokens (`gemm.cu:1768-1771` vs
  `gemm.cu:1359-1362` and the HIP fallback; `gemm.cu:1901-1916` vs `gemm.cu:1435-1437`); the
  conversions a variant needs are inside the timed region as claimed (`gemm.cu:1907-1916` includes
  `bf16_to_f16`, `gemm.cu:1921-1929` includes `f16_to_f32`), with the same `slot` arguments production
  uses (`gemm.cu:1909-1910` vs `gemm.cu:1326/1332`); the finiteness sample rejects garbage winners
  after an event sync that makes `y` visible (`gemm.cu:1691-1701`); per-shape buffers are freed per
  shape and OOM degrades to "shape skipped" (`gemm.cu:1748-1756`, `gemm.cu:1884-1890`); the shape list
  matches `dense_f32_min_t`'s own sets plus each shape's hyper-connection down (`gemm_autotune.hpp:266-268`
  vs `gemm.cu:1072-1088`); `ldy` normalisation matches (`ldy <= 0 → N`, `gemm.cu:1226/1369`, sweep
  uses `ldy = n`); the geometry the sweep shapes come from is the loaded model's
  (`strata::geo::kQwen4`, set by `select_geometry` at load, `generate.cpp:3022`, before any `Gemm::init`).
- **House rules.** No attribution lines in any of the 7 commits (grepped); each commit's file list
  matches the report's §1 table exactly (verified with `git show --stat`); `git add` named files only
  (the tree's commits touch nothing else); no paths outside the repo in code (the table's home is the
  user-named expert profile's folder — the feature's documented home, the `prefill-pipe.txt` pattern;
  the test's `/models/...` strings are synthetic); no secrets; scratch/build output stayed under
  `scratch/` (gitignored, `.gitignore:22`).

## GPU tests left to the manager (none run here, per the run rules)

1. `gemm_f32_parity` on the cuBLAS build in use (the FP32 route's bitwise gate is
   cuBLAS-version-specific; REPORT §6.2).
2. P40: a real pre-sm_75 build (CUDA 12.x — mangonel's 13.1 dropped Pascal/Volta), then the
   `SAGUARO_GEMM_AUTOTUNE` 0/1 A/B in the `tools/card_tests/p40_sweep.sh` pattern with the
   greedy-token identity gate; the FP16-vs-FP32 choices at T 512/2048 on 10240x2560, 12288x2560
   (min_t 256) and 6144x2560 (min_t 512).
3. gfx1201: `tools/hip_syntax_check.py --rocm <install> --arch gfx1201`, then a real HIP build (the
   one compile this tree could not do — see the `__float2half_rn` note above), then the hipBLASLt
   table A/B through the new cache (`ref/reports/REPORT-qfn-amd.md:169-180`'s pattern).
4. Answer identity on both cards: `tools/qfn/kl.py` and the greedy-token gate — a shape whose winner
   changes answers at a near-tie must not be turned on (REPORT §6.4).
5. The switch A/B itself, `SAGUARO_GEMM_AUTOTUNE=0` vs `=1`, confirming the two start-up lines
   (REPORT §6.1) — and, on a first start, whether the HIP warm-up thread (nit 10) distorts the
   measured winners.

## Notes on the report's accuracy

Substantively accurate: the step table matches the commits, the test/build claims re-verify, and §7's
open questions are honest. Two claims overstate the code and are findings 1 and 2 above: the
second-card "refuses the table" (REPORT §3, §7.6 — it refuses only when the first card's init left
mode 0) and `gemm_autotune.hpp:84`'s "a failed load leaves no half-table behind" (true only for
failures before the first row). §5's "No fixes were needed" also glosses the mid-development link
failure in `scratch/qe3/build.log` (harmless — resolved within step 3 — but the build history is
there to read).