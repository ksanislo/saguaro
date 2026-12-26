MERGE-WITH-NITS

Rules checked: none touched (SPEC-saguaro.md is not in this worktree; D-069 checked: no card-name decisions in the diff).

## Plan conformance

| # | Plan item (PLAN-longctx-needle-words-142.md:4-6, ref/FOLLOWUPS-141.md:129) | Status |
|---|---|---|
| 1 | On a miss, print and save the answer and history | done (base 314fb8da11; tools/qwen4/long_ctx_check.py:391-409, 446) |
| 2 | Ask again live on a miss | done (base 314fb8da11; tools/qwen4/long_ctx_check.py:438-454) |
| 3 | Ask again on a fresh server on a miss | done (base 314fb8da11; gate fixed by 5c8a6620d1, tools/qwen4/long_ctx_check.py:426-435, 787) |
| 4 | Tell a refusal from lost context | done (5c8a6620d1, tools/qwen4/long_ctx_check.py:375, 412-423) |
| 5 | Plant a plain project fact, not a secret-looking plant; fix gate callers' wording | done (plant in base 314fb8da11; callers f206a5d4a7, tools/nemochonk/nc_g2.py:24,103,118 and tools/nemochonk/nc_cards.py:11,511,528) |
| 6 | Fake-server tests: right answer, refusal, lost needle, wrong needle, a server that ends | done (pre-existing plus 136d28a494: tools/qwen4/test_long_ctx_check.py:766, 774, 789, 806, 814) |
| 7 | REPORT-longctx-needle-words-142.md: what changed (file:line), test counts, what still needs a card | done (51aa70fb29) |

## Findings

### Nit

- The `--prepared-session` ctx-file item still gets only the live retry (tools/qwen4/long_ctx_check.py:811-823); `fresh_retry_due` is used only in `grow_item` (tools/qwen4/long_ctx_check.py:787). The coder flags this as an open question (REPORT-longctx-needle-words-142.md:44-47), with a stated reason (a restart there would be followed by the restore item's restart). This predates the branch and was not one of the two faults the second look listed (docs/research/SECOND-LOOKS-142.md:127-130), so it does not block this change; the manager/Ken should confirm it is intended or extend the gate to it.

### Checked, no finding

- Fresh-retry gate (tools/qwen4/long_ctx_check.py:426-435): `diag` is only built on a needle-gone first miss (tools/qwen4/long_ctx_check.py:444-454), so the `live_err` branch cannot fire on a pass; a live `finish=length` verdict and a live recall no longer trigger a fresh ask, and a dead live retry now does — exactly the second-look fault (docs/research/SECOND-LOOKS-142.md:129-130).
- `REFUSAL_RE` (tools/qwen4/long_ctx_check.py:375): "don't know"/"do not know" no longer count as refusals in either spelling; "can't"/"won't"/"unable to" etc. still do. A miss stays a FAIL either way (tools/qwen4/long_ctx_check.py:412-423, 496-499).
- Pass paths are unchanged: `grow_item` only consults `fresh_retry_due` when `not ok` (tools/qwen4/long_ctx_check.py:787), and `needle_turn_with_live_retry` returns `diag=None` on a pass or a self-diagnosing verdict (tools/qwen4/long_ctx_check.py:444-445). No feature flag is involved.
- Tests really exercise the change: `test_a_wrong_needle_is_a_miss_and_is_saved` (tools/qwen4/test_long_ctx_check.py:774) asserts the wrong answer, exactly two needle requests, stdout and the saved JSON; `test_a_server_that_ends_after_the_first_miss` (tools/qwen4/test_long_ctx_check.py:789) asserts `live_err`; `test_fresh_retry_due_only_for_needle_gone_or_a_dead_live_retry` (tools/qwen4/test_long_ctx_check.py:806) pins the new gate; the `miss_then_end` FakeServer mode guards `stop()` against a second call (tools/qwen4/test_long_ctx_check.py:544-549). No assertion was weakened; the only changed expectation is the renamed fixture string in tools/nemochonk/test_nc_cards.py:209-210, matching the new success wording.
- No locks, threads or stdout interleaving are added to production code (the only new thread is the FakeServer shutdown in tests). No generated file was touched (serve/qfn_engine.py unchanged). No paths outside the repo and no secrets in the diff; the remaining "vault code" mentions are historical comments or unrelated tools, not gate callers.
- Python only: no CUDA or HIP source was touched, so no CUDA build or HIP syntax check applies.

## Tests run (CPU only, one module at a time)

- `tools.qwen4.test_long_ctx_check`: 48 tests OK (43 before, +5 new, matching the coder's report).
- `tools.nemochonk.test_nc_cards`: 51 tests OK.
- `test_a_server_that_ends_after_the_first_miss` re-run 20 times: OK each time (no shutdown race observed).
- `tools/review_lint.py` run on this review: OK.

No GPU, CUDA/HIP test binary, engine or `nvidia-smi` was run. The live card run (real needle miss, print/save and retries on a real server) remains for the manager, as listed in REPORT-longctx-needle-words-142.md:41-43.
