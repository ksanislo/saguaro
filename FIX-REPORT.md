# FIX-REPORT — copies-small-142 review fixes

Every finding in `REVIEW-RESULT.md` addressed. Python only (`serve/host_copies.py`,
`serve/test_host_copies.py`); no HIP/CUDA files touched, so no HIP syntax check and no CUDA build owed.
No GPU, engine, or card run was made. No `serve/qfn_engine.py` change.

## Findings

1. **Poison mark conflated prompt and shared faults (high) — fixed** (`e0b3354e5d`).
   `_run` now marks `poisoned` only on `"failed a step: prefill:"` with the copy still up
   (`serve/host_copies.py:736`). A `prefill:` failure ends one row (`runtime/sched/src/host_loop.cpp:728`);
   a `decode:` failure ends every live row (`:1128`, `:1152`), so `decode:`/transient failures fall through to
   the pre-existing one retry on another copy, and still count as one fault via `c.fault_at`/`c.fell()`.
   `test_one_failed_step_of_many_chats_is_one_fault` restored to its old assertions: six different prompts
   fail together on a `decode:` fault, each is retried once on the other copy and returns `[5, 6]`.
   The old "transient faults are refused too" narrowing in `REPORT-copies-small-142.md:26` is withdrawn.
2. **Poison test pinned the wrong mark (high) — fixed** (`e0b3354e5d`).
   `Fake` now takes `fail_msg` (default `"decode: no"`). `test_a_prefill_failure_is_refused_not_tried_on_the_next_copy`
   drives a `prefill:` fault and asserts refusal with `b.ran == []` and the copy still up. New
   `test_a_decode_failure_is_tried_once_more_on_the_next_copy` drives a `decode:` fault and asserts `[5, 6]`
   after exactly one run on each copy, one recorded fault.
3. **Refusal pre-answer only (medium) — decided, no behaviour change** (`e0b3354e5d`, comment only).
   The `not begun` guard in `generate` is kept. A `prefill:` failure ends the row before its first token
   (`host_loop.cpp:728` precedes `read_done`), so a begun poisoned request cannot arise from a real prefill;
   if one ever did, it keeps the original `Died` (`EngineDied` in production), as other begun deaths do,
   rather than converting a partial answer into a `ValueError`. The refusal wording therefore stays
   pre-answer only by construction, not by omission.
4. **Nit: equal-rank test did not pin the chosen copy — fixed** (`88dd5cd779`).
   `test_a_higher_rank_waiter_is_sent_to_a_full_copy` now asserts the queued chat lands on copy 0's queue
   (`e.copies[0].queue`, length 1) and copy 1's queue stays empty, so picking copy 1 would fail.
5. **Nit: rank not range-checked — fixed** (`8f6a8b51d9`).
   `_Chat` and `_Wait` clamp an int rank to 0–9 (non-int/bool still defaults to 5), matching the
   `0 <= rk <= 9` acceptance in `serve/model_host.py:244` (`host_args`). New `test_a_rank_is_clamped_to_0_to_9`.

## Tests run (CPU only, one module, `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_host_copies`)

- Targeted: the restored/shared-fault, prefill-refusal, decode-retry, higher-rank, and rank-clamp tests — OK.
- Full module: **55 tests OK, 13 skipped** (no `MODEL_HOST_TEST_TOY` built).

## GPU tests left to the manager

The toy-backed `ToyCopiesTest`/`ServerTest` in the same module (need a built `saguaro-model-toy`), plus a
live check that a real `prefill:` step failure is refused rather than retried and that a `decode:` failure
still retries once on a real copy. No GPU test was run here, per instructions.
