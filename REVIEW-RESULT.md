# REVIEW-RESULT — p100-sm60 re-review of 22a0c5500..HEAD (after the four fix commits), 12-06

Verdict: **MERGE-WITH-NITS** — the prior review's one HIGH and three nits are all fixed and verified here (each
fix re-read in full, HIGH-1 independently retested on engine-order synthetic dumps, and all five diff-touched
translation units compile-checked with local nvcc — build only, no GPU run). One new nit: the nit-1 fix's
justifying comment is inaccurate (sm75 is opt-in), and as a side effect `SAGUARO_SELECT_SM60=force` on a real
cc 7.x card is now silently ignored while `docs/SETTINGS.md:2361` still promises force "on any CUDA card below
sm_80". No documented workflow is affected (force is the P40/P100 correctness knob, both cc 6.x), so this is
wording/edge territory, not merge-blocking. The plan's four CPU checks re-run here one at a time, all green.

Reviewed: `git diff 22a0c5500f506d25d4e49df4f2431370334f78e5..HEAD` at 4871f2afb (the merge 25d961f47 of
`saguaro/p100-sm60`, the report b4638249f, the prior review 901d0815d, the four fix commits a93d382ad /
1818aedea / 6179d881c / 68454b245, and FIX-REPORT.md 4871f2afb), against PLAN-p100-sm60.md,
REPORT-p100-sm60.md and FIX-REPORT.md. Since the prior REVIEW-RESULT only three code files changed
(`git diff --name-only b4638249f..HEAD`: qsa_select.cu, prefill.cpp, p100_kl.py), so the prior review's
merge-fidelity / feature-OFF / locks / generated-file findings carry over unchanged; the three changed files
are re-reviewed in full below.

## The four fixes, verified

### HIGH-1 (a93d382ad) — p100_kl.py header order: FIXED, verified independently

`tools/card_tests/p100_kl.py:22-23` now unpacks `vocab, rows` and reshapes `(rows, vocab)` — matching the
engine's write order `hdr[0] = n_vocab; hdr[1] = n_rows` (`engines/qfn/src/program/generate.cpp:8451`, header
written at `generate.cpp:26413`) and the canonical reader `tools/qwen4/crosscheck.py:115-117` (`n_vocab,
n_rows` → reshape `(n_rows, n_vocab)`). Docstring corrected (`p100_kl.py:10-11`).

Independent retest (this review, CPU-only, synthetic dumps written in the engine's order, deliberately
non-square 5 rows x 1000 vocab so a reversed unpack scrambles instead of failing):
- identical dumps: shape (5, 1000) — right rows now, KL mean 0.000000, top-1 1.0000, max |dlogit| 0.0000;
- +0.01 on one row: max |dlogit| 0.0100 — the true row;
- a 64-vocab dump: refused by the shape guard ("(5, 1000) vs (5, 64)") — with the old reversed unpack both
  dumps carried the same wrong shape and the guard could not fire (the prior review's false-PASS scenario).

The FIX-REPORT's retest claims match. A real `--dump-logits` pair remains the first real exercise (manager
item 4 below); the prior review's requirement that the fix land before that run is met.

### NIT 1 (1818aedea) — warp arm reachable on a P100: FIXED (behavior correct; comment inaccurate — see NIT 4)

`engines/qfn/src/kernels/cuda/qsa_select.cu:2367` now skips `block_scores_sm60` when `cc_major[dev] == 7` at
that point, and the sm60 comment block (`qsa_select.cu:2211-2213`) documents it. Traced the dispatch:
`cc_major[dev]` is set once per device at `qsa_select.cu:2358-2361` — 7 when `SAGUARO_QSA_WARP=1|select`
forces the A/B arm, else the real (emulation-aware) major. On a P100 with the warp env: cc_major 7 → sm75
(off by default, false) → sm60 skipped → simt (off by default) → returns false → the caller's warp kernel
runs, which is the arm's point. On a cc 6.x card without the env: cc_major 6 → sm60 fires as before. On a
real cc 8.x card the pre-existing `cc_major < 8` gate already excluded everything. Feature-OFF paths
unchanged. The one side effect is NIT 4 below.

### NIT 2 (6179d881c) — denormal-row scale clamp: FIXED, correct

`qsa_select.cu:951-953`: `e` is clamped to -126 before `ldexpf(1.0f, e)` stores the scale, so the later
inverse `1.0f / sq[r]` (`qsa_select.cu:970`, `:979`) is at most 2^126 — finite. A denormal row's scaled
values are `v * 2^126 < 1`, the FP16 products and FP32 adds stay finite, and the final unscale
(`acc * sq * sk`, `qsa_select.cu:1032`) underflows to 0 at worst — no inf/NaN anywhere. Zero rows keep the
existing `m == 0` special case (`e` stays 0, scale 1.0). No behaviour change on any reachable input
(largest |value| ≥ 2^-126 gives e ≥ -126, clamp inert), as the FIX-REPORT says.

### NIT 3 (68454b245) — FP16-route line: FIXED, plan unchanged in every case

`engines/qfn/src/prefill/prefill.cpp:1373`: `sm60_f16` now also requires `mmq::built()`, and the message
(`prefill.cpp:1376-1377`) no longer claims compute capability 6.0. The plan is provably identical before and
after: `on` (`prefill.cpp:1374`) was already `mmq::built() && (...)`, so with `mmq::built()` false the old
code's `sm60_f16 = true` still gave `on = false` and `fallback = true` — the gate only suppresses a stderr
line that announced nothing; with `SAGUARO_PREFILL_MMQ` set, `sm60_f16` was and is false regardless. The
one-shot function-local static (`prefill.cpp:1365`) and the `std::atomic<bool>`-free single stderr print
inside it are unchanged.

## New finding

### NIT 4 — the nit-1 fix's premise is wrong (sm75 is opt-in) and force-on-cc-7.x is now a silent no-op

`qsa_select.cu:2365-2366` justifies the skip with "a real cc 7.x card already returned in sm75" — but
`block_scores_sm75` is opt-in: it returns false unless `SAGUARO_SELECT_SM75=1` (`qsa_select.cu:2252-2257`).
On a real cc 7.x card (T4, V100) without that env, sm75 does NOT return, cc_major is 7, and sm60 is now
skipped. Default mode is unaffected (sm60's own gate reads the real cc and rejects anything but 60,
`qsa_select.cu:2236`), but `SAGUARO_SELECT_SM60=force` on a real cc 7.x card — which ran the HFMA2 scorer
before 1818aedea — is now silently ignored, while `docs/SETTINGS.md:2361` says force "runs it on any CUDA
card below sm_80 (a correctness test)". Same edge via `SAGUARO_EMULATE_CC=7x` on a newer card. Nothing
documented breaks (force is the P40/P100 knob — both cc 6.x — and the manager's plan uses it exactly there;
the A/B warp arm is now honoured, which is the fix's purpose), but either the comment should say the skip
covers "a real cc 7.x card or the warp arm" and the SETTINGS.md row should scope force to cc 6.x, or the
skip should test the warp env directly instead of cc_major == 7.

## Carried-over checks (unchanged since the prior review — only three code files moved)

1. **Merge fidelity**: the three conflicts keep both sides; the stall-132 `grow` adaptation is exactly as
   reported (`engines/qfn/src/prefill/gemm.cu:997-1000`, four-arg retiring form, p100's
   `cudaStreamSynchronize` kept); nothing dropped from either parent (prior review's parent-diff analysis).
2. **Feature OFF = unchanged paths**: the f16 hook returns false before touching Y when off or off-card
   (`gemm.cu:992`, `:1343`); `mmq_plan()`'s static plan is the old one with the setting off, `SAGUARO_PREFILL_MMQ`
   set, or any non-cc-6.0 card (`prefill.cpp:1364-1380`); `block_scores_sm60` returns false when off or
   off-card (`qsa_select.cu:2222`, `:2236`) before any launch; the bench bar defaults to the old 1e-5
   (`engines/qfn/src/kernels/qsa_select_bench.cpp:251`). The four fixes add no new ON-path behaviour beyond
   what is described above.
3. **Locks, threads, stdout**: no new locks, no nested acquire; the magic statics are thread-safe
   initialisation; the one-shot stderr lines stay guarded by `std::atomic<bool>` (`gemm.cu:1002`,
   `qsa_select.cu:2239`); the nit-3 reword is inside the existing one-shot static, so no interleaving change.
4. **Generated file**: `serve/qfn_engine.py` untouched by the whole range (0 files under serve/ in the diff);
   it declares itself the source (`serve/qfn_engine.py:3`); `tools/saguaro/extract_qfn_engine.py` and
   `engines/qfn/serve/server.py` do not exist in this worktree — nothing flows into the engine driver.
5. **Tests really exercise the change**: the three setup-side modules pass (below); `gemm_h16_parity.cu`'s
   gate and overflow shape sit in the BUILD_TESTS block beside gemm_f32_parity
   (`engines/qfn/CMakeLists.txt:1222-1225`); the p100_kl reader fix is exercised by this review's retest.
6. **No secrets, no code path outside the repo**: the diff's only external references are documentation
   (Paul's paths in P100-TESTING.md / the reports as manager information).

## Verification (this review — CPU-only, one at a time, no GPU run, no engine run)

| Check | Command | Result |
|---|---|---|
| test_check_pre75 | `python3 tools/test_check_pre75.py` | OK — 10 tests |
| test_qfn_fit | `python3 tools/test_qfn_fit.py` | OK — 54 tests |
| test_setup_qfn (system) | `python3 tools/test_setup_qfn.py` | 211 tests, 3 errors — `ModuleNotFoundError: jinja2`, exactly the pre-existing system-python gap the plan names |
| test_setup_qfn (venv) | `/opt/llm/saguaro/.venv/bin/python tools/test_setup_qfn.py` | OK — 211 tests, 1 skipped |
| check_pre75 | `python3 tools/check_pre75.py` | clean, exit 0 — "176 CUDA source(s) ... the sm_60 pass of engines/qfn and saguaro-ik2 calls no raw __dp4a" |
| p100_kl retest | synthetic engine-order dumps (5x1000) | right shape, right KL/dlogit, mismatched-vocab dump refused (see HIGH-1 above) |
| compile checks (build only) | `/usr/local/cuda/bin/nvcc -std=c++17 -c ... -arch=sm_75` on qsa_select.cu, prefill.cpp, gemm.cu, gemm_h16_parity.cu, qsa_select_bench.cpp | all rc=0; the only diagnostics are two pre-existing warnings in qsa_select.cu's untouched topk-split template (`:2542`, `:2585`) |

The compile checks are this machine's CUDA 13.1 for sm_75 — a syntax/type check of the edited translation
units, not the sm_60 build: local nvcc has no sm_60 (`--list-gpu-arch` starts at compute_75, as the plan's
HANDOFF says), and the `__CUDA_ARCH__` 600 guards compile differently. The sm_60 smoke on Paul stays with the
manager, now covering the merged tree plus the four fix commits.

## Left for the manager (GPU — none of it run here)

1. **sm_60 compile smoke on Paul** (CUDA 12.0 `/usr/bin/nvcc`, `-DSAGUARO_ENABLE_CUDA=ON
   -DCMAKE_CUDA_ARCHITECTURES=60 -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_GEO_QWEN4=ON`, `-j2`, only while Paul's
   qwen4 is unloaded): the merged tree plus the four fix commits — strata_core, strata_kernels, strata_kq,
   strata_mmq, strata_prefill, gemm_h16_parity, qsa_select_bench, and the full `strata` target (never built).
   The local sm_75 compile checks above reduce the risk but do not replace the 600-world pass.
2. **`gemm_h16_parity --bench` on a card** (plan item 1): the parity gate (rel RMS ≤ 4·rel FP32 + 4e-3,
   `gemm_h16_parity.cu:109`) has never run; the overflow shape (xscale 60000) exercises the FP32 recompute
   at `gemm.cu:959-963`.
3. **`SAGUARO_SELECT_SM60=force QSA_BENCH_FAST_BAR=1e-3 qsa_select_bench --parity`** and the `=0` reference
   (plan item 1). Note nit 4: on a P40 (cc 6.1) force still fires — the skip only touches cc_major 7.
4. **Full engine sm_60 build + the KL** per docs/P100-TESTING.md step 3 (plan item 3): 8192 random tokens
   (4096 if it runs over ~10 min on a P40), `SAGUARO_HGEMM_SM60=force SAGUARO_SELECT_SM60=force` vs `=0`,
   Qwen4 Q4 model+pack, `tools/card_tests/p100_kl.py` PASS/CHECK — the first real-dump exercise of the
   fixed reader.
5. **After the results** (plan item 2): the result lines into docs/P100-TESTING.md and the SETTINGS.md rows
   (`docs/SETTINGS.md:2360-2361`), the WIP commit 2afa208f7's message reword, push to `saguaro/p100-sm60`;
   plus the prior review's carried open questions (the Qwen4-35B-A3B row's missing P100 note, the local-only
   merge) and NIT 4's wording choice.