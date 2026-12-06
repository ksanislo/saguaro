# FIX-REPORT — REVIEW-RESULT.md findings (p100-sm60 continuation), 12-06

Every FIX-FIRST finding and every nit is fixed and committed, one commit per finding. The plan's four CPU
checks re-run after the fixes, one at a time, all green. Nothing that touches a GPU was run here: the sm_60
compile of the edited tree and all card runs stay with the manager (listed at the end).

## HIGH-1 — p100_kl.py read the dump header reversed (FIXED, a93d382ad)

`tools/card_tests/p100_kl.py` unpacked the two-int32 header as `(rows, vocab)`; the engine writes
`hdr[0] = n_vocab; hdr[1] = n_rows` (`engines/qfn/src/program/generate.cpp:8451`) and the canonical reader
`tools/qwen4/crosscheck.py:115-117` agrees. Changed the unpack to `vocab, rows` (one line) and corrected the
docstring, which documented the wrong order too.

Retested (CPU-only, the engine cannot run here): synthetic dumps written in the engine's order, deliberately
non-square (header 1000, 5; 5 rows x 1000 vocab) so a reversed reshape scrambles instead of failing:
- the loader now sees shape (5, 1000);
- identical dumps compare KL mean 0.000000, top-1 1.0000, max |dlogit| 0.0000; a 0.01 nudge on one row shows up
  as max |dlogit| 0.0100 on that row only — the rows are the true rows now;
- a dump with a different vocab (64) is refused by the shape guard ("the dumps do not match ((5, 1000) vs
  (5, 64))") — with the old reversed unpack both dumps carried the same wrong shape and the guard could not
  fire, which is exactly how the review's false-PASS scenario slipped through.
A real `saguaro-qfn --dump-logits` pair is still the manager's to produce (manager item 3); the review's
requirement that HIGH-1 land before that run is met.

## NIT 1 — SAGUARO_QSA_WARP=1 no longer reached the warp kernel on a P100 (FIXED, 1818aedea)

The A/B arm forces `cc_major[dev] = 7`, and the default-on `block_scores_sm60` (mode 1, cc 60) intercepted
before the warp fallback, so on a P100 the arm silently scored with HFMA2 unless `SAGUARO_SELECT_SM60=0` was
set as well. Fixed both ways the review allows, cheaply: the dispatch in `qsa_select.cu` now skips
`block_scores_sm60` when `cc_major[dev] == 7` at that point — a real cc 7.x card already returned in
`block_scores_sm75` (it self-gates at cc >= 75), so 7 there can only mean the warp arm was requested — and the
`block_scores_sm60` comment block says so. The `force` path is unaffected: on a P40 without the warp env the
cc_major is 6 and the scorer still fires; with the warp env the arm is honoured, which is the point of the A/B
switch. `docs/SETTINGS.md` left as-is (the code now does what the row implies).

## NIT 2 — denormal-scale row turned into inf/NaN scores (FIXED, 6179d881c)

In `block_scores_sm60_kernel` (`qsa_select.cu`), a row whose largest |value| is denormal (< 2^-126) made
`frexpf` return e <= -128, so `ldexpf(1.0f, e)` and the inverse `1.0f / sq[r]` overflowed float to inf and the
row's scores became inf/NaN (0 * inf). Added the review's suggested floor: clamp `e` to -126 before the scale,
so the inverse stays finite (2^126) and a denormal row's scaled values are tiny-but-finite; zero rows keep the
existing `m == 0` special case. As the review notes, this is unreachable from live activations and nothing
exercises it today — fixed for completeness, no behaviour change on any reachable input.

## NIT 3 — the prefill.cpp FP16-route line (FIXED, 68454b245)

`prefill.cpp`'s `mmq_plan()` printed "the routed experts' prompt products take the FP16 route ... (compute
capability 6.0; ...)" whenever `gemm_hgemm_sm60_all_devices()` was true, regardless of whether MMQ was built
(and with `SAGUARO_HGEMM_SM60=force` on a non-P100 box, the cc 6.0 claim was simply wrong). Gated the line on
`mmq::built()` — without MMQ the experts were already on the FP16 route, nothing changed, and there is nothing
to announce — and reworded the message so it no longer names a compute capability ("SAGUARO_HGEMM_SM60 is on
for every card here"), matching `docs/SETTINGS.md`'s "when every card is a P100" wording for the default case.
The plan itself is unchanged in every case: `on` was already false whenever `mmq::built()` is false, so the
one-shot static's `fallback` outcome is identical before and after. The comment above the gate says why.

## CPU checks re-run after the fixes (plan's list, one at a time, no GPU)

| Check | Command | Result |
|---|---|---|
| check_pre75 | `python3 tools/check_pre75.py` | clean, exit 0 — 176 CUDA sources, the sm_60 pass calls no raw __dp4a (re-run because qsa_select.cu changed) |
| test_check_pre75 | `python3 tools/test_check_pre75.py` | OK — 10 tests |
| test_qfn_fit | `python3 tools/test_qfn_fit.py` | OK — 54 tests |
| test_setup_qfn | `/opt/llm/saguaro/.venv/bin/python tools/test_setup_qfn.py` | OK — 211 tests, 1 skipped (the venv python per the plan; the system python's three jinja2 errors are the pre-existing gap the plan names) |

## Left for the manager (GPU — not run here, per the no-GPU rule)

1. The sm_60 compile smoke on the MERGED tree **plus these four fix commits**: `qsa_select.cu` (nit 1 + nit 2)
   and `prefill.cpp` (nit 3) changed since the report's compile smoke, so the ~9.5 min -j2 build on Paul
   (CUDA 12.0, `~/p100/build60`, the plan's configure flags) must be re-done for strata_core / strata_kernels /
   strata_prefill / gemm_h16_parity / qsa_select_bench, and the full `strata` target still has never been built.
2. `gemm_h16_parity --bench` on a card (plan item 1; the parity gate rel RMS <= 4 rel FP32 + 4e-3 has never run).
3. `SAGUARO_SELECT_SM60=force QSA_BENCH_FAST_BAR=1e-3 qsa_select_bench --parity` and the `=0` reference
   (plan item 1).
4. The KL per `docs/P100-TESTING.md` step 3 (plan item 3): full engine sm_60 build, 8192 random tokens
   (4096 if it runs over ~10 min on a P40), `SAGUARO_HGEMM_SM60=force SAGUARO_SELECT_SM60=force` vs `=0`,
   report p100_kl.py PASS/CHECK. HIGH-1 is fixed, so this run's verdict is meaningful now; the retest above was
   on synthetic engine-order dumps, a real `--dump-logits` pair is the first real exercise of the fixed reader.
5. Plan item 2's follow-ups (result lines into docs/P100-TESTING.md + SETTINGS.md, the WIP reword, push to
   saguaro/p100-sm60) and the report's open questions (the Qwen4 row's missing P100 note, the local-only merge)
   stand as they were — nothing in this fix run changes them.

Commits (newest first): 68454b245 nit 3, 6179d881c nit 2, 1818aedea nit 1, a93d382ad HIGH-1. No GPU run, no
engine run, no attribution lines.