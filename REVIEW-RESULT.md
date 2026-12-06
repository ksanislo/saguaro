# REVIEW-RESULT — p100-sm60 continuation (read-only review of 22a0c5500..HEAD), 12-06

Verdict: **FIX-FIRST** — one HIGH finding: `tools/card_tests/p100_kl.py` reads the engine's logits-dump header in the
wrong order, so the KL check that is this feature's acceptance gate (PLAN item 3, REPORT manager item 3,
docs/P100-TESTING.md step 3) silently produces garbage numbers and a meaningless PASS/CHECK on real engine dumps.
The fix is one line plus the docstring; everything else in the diff is merge-quality (the engine code, the merge
resolution, the docs, the setup changes and the tests all check out, and all four CPU checks the plan names pass
here exactly as the report claims — see "Verification" at the end).

Reviewed: `git diff 22a0c5500f506d25d4e49df4f2431370334f78e5..HEAD` (19 files, +802/-17: the merge 25d961f47 of
`saguaro/p100-sm60` (b7facf8ac) into this dev-cut branch, plus the report commit b4638249f), against
PLAN-p100-sm60.md and REPORT-p100-sm60.md.

## Findings by severity

### HIGH — p100_kl.py reads the dump header reversed; the KL verdict is garbage

`tools/card_tests/p100_kl.py:21-22`:

```python
rows, vocab = (int(x) for x in np.fromfile(path, dtype="<i4", count=2))
return np.fromfile(path, dtype="<f4", offset=8).reshape(rows, vocab).astype(np.float64)
```

The engine writes the header **`[n_vocab][n_rows]`**: `engines/qfn/src/program/generate.cpp:8451`
(`hdr[0] = n_vocab; hdr[1] = n_rows;`), written with the first row at `generate.cpp:26413`. The existing canonical
reader of the same dumps agrees with the engine: `tools/qwen4/crosscheck.py:115-117` unpacks `n_vocab, n_rows` in
that order and reshapes `(n_rows, n_vocab)`.

Impact: for the documented run (8192 tokens, `--logits-stride 64`, `--max-new 1` → about 128 rows x ~151k vocab)
`reshape(151936, 128)` **succeeds** — the product is the same — so no error fires, but every "row" the tool then
scores is a 128-float window straddling the true rows. `kl_mean`, `kl_max`, `top1`, `max_dlogit` and the
PASS/CHECK verdict (`p100_kl.py:52-56`) are all computed over scrambled data, and `compare()`'s shape guard
(`p100_kl.py:27-28`) cannot catch it because both dumps carry the same wrong shape. A false PASS would certify
the sm_60 kernels on nothing; a false CHECK would burn a card session. The docstring at `p100_kl.py:10`
("int32 rows, int32 vocab") documents the wrong order too.

Why the self-test missed it: the report says p100_kl.py was "self-tested on synthetic dumps" — a synthetic file
written under the same reversed convention exercises the tool against itself, not against the engine's format
(the brief's "tests that really exercise the change" item).

Fix: unpack as `vocab, rows` (as crosscheck.py does) and correct the docstring; retest against a file written in
the engine's order (generate.cpp:8451), ideally one real `saguaro-qfn --dump-logits` output. This must land
before the manager runs manager item 3.

### NIT 1 — SAGUARO_QSA_WARP=1 no longer reaches the warp kernel on a P100

`engines/qfn/src/kernels/cuda/qsa_select.cu:2355-2363`: the warp A/B arm forces `cc_major[dev] = 7`, then the new
default-on `block_scores_sm60` (mode 1, cc 60) intercepts at :2361 before the warp fallback. On a P100 the arm now
silently scores with the HFMA2 kernel unless `SAGUARO_SELECT_SM60=0` is set as well. Neither the sm60 comment
(`qsa_select.cu:2208-2210`) nor the `docs/SETTINGS.md:2361` row mentions the interaction. One sentence in either
place, or skip sm60 when the warp arm is requested, would close it.

### NIT 2 — block_scores_sm60_kernel: a denormal-scale row turns into inf/NaN scores

`engines/qfn/src/kernels/cuda/qsa_select.cu:950` (frexpf) with `:967` / `:976` (`1.0f / sq[r]`, `1.0f / sk[c]`):
for a row whose largest |value| is denormal (< 2^-126), frexpf returns e ≤ -128, so the inverse power of two
overflows float to inf; `v * inf` then gives inf or NaN (0 * inf), and `__float2half_rn` propagates the garbage
into the scores. Zero rows are safe (m == 0 is special-cased at :949-950). It needs every one of a row's 128
values below ~1.2e-38 — unreachable from live activations in practice, and the bench's widest case scales rows by
2^-12, so nothing exercises it today. Noted for completeness; a floor on e (clamp to -126) would close it.

### NIT 3 — the prefill.cpp "FP16 route" line is not gated on MMQ being built, and misdescribes force

`engines/qfn/src/prefill/prefill.cpp:1371-1375`: `sm60_f16` does not depend on `mmq::built()`, so on a P100 box
without MMQ the "the routed experts' prompt products take the FP16 route" line prints even though the experts were
already on the FP16 route (nothing changed); and with `SAGUARO_HGEMM_SM60=force` on a non-P100 box the same line
claims "compute capability 6.0" while `docs/SETTINGS.md:2360` words the behaviour as "When every card is a P100".
Cosmetic; gate the line on `mmq::built()` or word it for the force case.

## Checked, no findings (with evidence)

1. **Merge fidelity.** The three conflicts keep both sides; the one semantic adaptation is exactly as reported:
   `hgemm_sm60`'s buffer growth calls the four-arg retiring `grow(h16_part_, h16_part_elems_, nch * N * rows,
   retired_)` (`engines/qfn/src/prefill/gemm.cu:997-1000`; grow at :653-661, the old three-arg freeing form is
   gone). Diffs against both merge parents (25d961f47^1 = 22a0c5500, ^2 = b7facf8ac) show nothing dropped: against
   ^2 the removals are dev's stall-132 changes (the three-arg grow, `unpadded_x_`'s cudaFree, `rdna2_grow`);
   against ^1 the p100 side is purely additive. `docs/MODELS.md` keeps dev's Qwen4-35B-A3B row and gives only the
   Flash-Next row the P100 cell (`docs/MODELS.md:43`); the report's open question 1 (that row lacks the note)
   stands as reported.
2. **Feature OFF = unchanged paths.** The f16 hook (`gemm.cu:1343`) returns false before touching Y when the
   setting is off or the card is not cc 6.0 (gate `gemm.cu:992`), falling through to the dense_f32 / FP16-accumulate
   calls exactly as before. `mmq_plan()` (`prefill.cpp:1364-1375`) is a one-shot function-local static, so
   `gemm_hgemm_sm60_all_devices()` (`gemm.cu:976-989`) runs once per process; with `SAGUARO_PREFILL_MMQ` set, or
   any card not cc 6.0 (default mode), or `SAGUARO_HGEMM_SM60=0`, the plan it builds is the old one.
   `block_scores_sm60` returns false when off or off-card (`qsa_select.cu:2219`, `:2233`) before any launch, and
   `block_scores_sm75` self-gates at cc ≥ 75 (`qsa_select.cu:2264`), so the new line after it (`:2361`) cannot
   change sm75/simt/warp behaviour on any other card. The bench bar defaults to the old 1e-5
   (`engines/qfn/src/kernels/qsa_select_bench.cpp:250-252`). The `hgemm_sm60` GEMM setup itself checks out:
   cuBLAS column-major operands (W row-major N x K via lda=K/strideA=kc, X slice via ldb=K/strideB=kc, slab
   ldc=N/strideC=N*n, `gemm.cu:1008-1011`) match the sum kernel's indexing (`gemm.cu:953-967`), the overflow
   recompute re-reads the right W/X chunk (`gemm.cu:959-963`), the first-slice failure path returns false with
   nothing written (`gemm.cu:1013`), and the partial buffer is bounded by kHgemmPartElems via `rows`
   (`gemm.cu:996-999`).
3. **Locks, threads, stdout.** No new locks, no nested acquire of a non-reentrant lock. The magic statics
   (`gemm.cu:926`, `qsa_select.cu:2213`, `prefill.cpp:1365`) are thread-safe initialisation; `current_cc()` is
   `std::atomic` (`gemm.cu:827-841`); the plain `static int cc[64]` in `block_scores_sm60` (`qsa_select.cu:2220`)
   follows the file's existing pattern (`:2255`, `:2345`) — benign, the same value written. One-shot stderr lines
   are guarded by `std::atomic<bool>` (`gemm.cu:1001`, `qsa_select.cu:2237`); the grow-path
   `cudaStreamSynchronize` (`gemm.cu:998`) mirrors dev's dense_f32 route (`gemm.cu:1349`); retire-instead-of-free
   keeps in-flight readers safe, and the destructor frees the retired list and `h16_part_` with no double free
   (`gemm.cu:697-698`, `:1170-1172` — the current buffer is never in the retired list).
4. **Generated file.** `serve/qfn_engine.py` is untouched by the diff; it declares itself the source ("This file
   is the source: edit it directly", `serve/qfn_engine.py:3`) and no C++ change flows into it.
   `tools/saguaro/extract_qfn_engine.py` does not exist in this worktree — nothing to regenerate.
5. **Tests really exercise the change.** `tools/test_check_pre75.py:202-219` (new) flags a raw `__dp4a` only in
   the 600 worlds, asserts the sm_61 world and STRATA_DP4A do not, and that the real dp4a header's sm_60 branch is
   clean; `tools/test_qfn_fit.py:456-457` pins MIN_CC 60 + UNTESTED_CC; `tools/test_setup_qfn.py:2435-2447` (new)
   runs a P100 through check_pc and asserts the warning, archs [60], and no warning for a P40.
   `gemm_h16_parity.cu`'s gate (rel RMS ≤ 4·rel FP32 + 4e-3, `:109`) and overflow shape (xscale 60000, `:66` —
   chunk sums pass 65504, so the FP32 recompute at `gemm.cu:959-963` is what must save them) match the plan; its
   CMake target sits in the SAGUARO_BUILD_TESTS-OR-conversation-tests block (`engines/qfn/CMakeLists.txt:928`
   opens, target at `:1222-1225`, guard balance verified 24 open / 23 closed to that line) beside gemm_f32_parity,
   with no add_test like its neighbour. `f16` keeps its defaulted ldy/beta (`gemm.hpp:60`; ldy = N when ≤ 0,
   `gemm.cu:1318`), so the parity tool's six-arg calls compile and its ldy = N matches hgemm_sm60's slab layout.
6. **docs/P100-TESTING.md's engine flags all exist** (`engines/qfn/src/program/generate.cpp`: --native :3035,
   --pack :3059, --tokens :3060, --max-new :3078, --max-context :3079, --greedy :3089, --dump-logits :3094,
   --logits-stride :3095, --prefill :3208, --spec :3246). The only format claim it makes — the dump's rows — is
   the one HIGH-1 breaks.
7. **No secrets; no code path outside the repo.** The report's narrative references to `/data/llm/saguaro-p100`
   and Paul's paths are deliberate manager information (where paul-batch.sh lives), not dependencies.
8. **Report accuracy.** All four CPU results re-verified here (below); the SETTINGS.md rows are at
   `docs/SETTINGS.md:2360-2361` as claimed; the grow adaptation, the merge-parent analysis and the nv_defaults
   skip rationale all check out.

## Verification (this review — CPU-only, one at a time, no GPU, no engine run)

| Check | Command | Result |
|---|---|---|
| test_check_pre75 | `python3 tools/test_check_pre75.py` | OK — 10 tests |
| test_qfn_fit | `python3 tools/test_qfn_fit.py` | OK — 54 tests |
| test_setup_qfn (system) | `python3 tools/test_setup_qfn.py` | 211 tests, 3 errors — `ModuleNotFoundError: jinja2` via serve/frontend.py, exactly the pre-existing gap the plan names |
| test_setup_qfn (venv) | `/opt/llm/saguaro/.venv/bin/python tools/test_setup_qfn.py` | OK — 211 tests, 1 skipped |
| check_pre75 | `python3 tools/check_pre75.py` | clean, exit 0 — "176 CUDA source(s) ... the sm_60 pass of engines/qfn and saguaro-ik2 calls no raw __dp4a" |

Not verified here, per the no-GPU rule and the plan's test list: the sm_60 compile of the merged tree (the
report's manager item 1 — the merge touched gemm.cu / gemm.hpp / prefill.cpp; the C++ I read is
signature-consistent but has not been through nvcc), `gemm_h16_parity` / `qsa_select_bench` on a card, and the KL.
These stay with the manager — and HIGH-1 must be fixed before manager item 3 runs p100_kl.py.