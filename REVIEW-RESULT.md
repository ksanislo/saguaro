FIX-FIRST

Rules checked: SCHED-9, SCHED-5

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | copies-rank-room: high-priority waiter in `HostCopies._row` makes room as with one engine | done (73a0d6ce61) |
| 2 | copies-poison-prompt: a prompt that ends any copy it runs on must not end every copy; refused with a clear message instead of being tried on the next | missing (72bf28108c — mark is not prompt-specific; see Finding 1) |
| 3 | Without "copies" nothing changes (test) | done (73a0d6ce61, 72bf28108c; `ConfigsTest.test_one_engine_is_as_before` passes, `ModelHostEngine`/`host_args` untouched) |
| 4 | Report: REPORT-copies-small-142.md, short | done (99bbcab534) |

## Findings

### High

1. Poison mark conflates a prompt-caused failure with a copy-wide/transient step failure, and the test was changed from answered to refused. `serve/host_copies.py:736` marks any `Died` containing "failed a step" (and not "the device failed") on a still-up copy as `poisoned`, and `serve/host_copies.py:688-691` then refuses it with `ValueError` instead of the one retry. But `serve/model_host.py:469-470` renders both `prefill:` and `decode:` failures as that same text, and in `runtime/sched/src/host_loop.cpp:728` a `prefill:` failure ends one row while `runtime/sched/src/host_loop.cpp:1128` and `:1152` fail *every* live row on a `decode:` failure. The changed `test_one_failed_step_of_many_chats_is_one_fault` (`serve/test_host_copies.py:256-291`) exercises exactly that shared-failure case: six different prompts fail together, previously each retried once on the other copy and returned `[5, 6]`, now each is refused and `b.ran == []`. The coder's own report admits this (`REPORT-copies-small-142.md:26`): transient faults are refused too, narrowing deferred. A test changed from "answered" to "refused" is FIX-FIRST per REVIEW-BRIEF.md. Fix: refuse only a per-prompt mark (e.g. `prefill:`), restore the one retry for `decode:`/transient failures, and restore the old assertions — or get a manager decision to keep refusing shared failures.
2. The new poison test pins the wrong mark. `test_a_step_failure_is_refused_not_tried_on_the_next_copy` (`serve/test_host_copies.py:293-305`) drives the `Fake` failure at `serve/test_host_copies.py:151`, whose text is `decode: no` — the broadcast case in Finding 1 — so it proves refusal of a shared step failure, not refusal of a prompt that ends the copy it runs on. Add a per-prompt (`prefill:`) case and keep a `decode:` case that still retries once.

### Medium

3. Refusal is pre-answer only. `serve/host_copies.py:688` requires `not begun`, so a poisoned step failure after the first yielded token raises the original `Died` (`EngineDied` in production, `serve/server.py:13417,13421`) instead of the clear `ValueError`. Pre-existing for ordinary deaths, but Finding 1's fix should decide whether a begun poisoned request also gets the refusal wording.

### Nits

4. `test_a_higher_rank_waiter_is_sent_to_a_full_copy` second half (`serve/test_host_copies.py:400-405`): it asserts only that `w2` was not placed and copy 0's chat count stayed 1; if `choose()` had picked copy 1 it would pass the same way. Assert the chosen copy (or record `w2.got`/queue) to pin the equal-rank rule on copy 0.
5. Rank values are type-checked but not range-checked in `serve/host_copies.py:208` and `:218` (pre-existing in `_Wait`); `serve/model_host.py:244` accepts only 0-9. A rank > 9 from sampling would bypass a full copy. Clamp to 0-9 for consistency.

## Checked, no finding

- Rank-room core: `serve/host_copies.py:592-598` carries `_Wait.rank` into `_Chat` and sends a waiter on only when strictly higher than a running chat on its chosen copy, matching SCHED-9's strictly-lower-victim rule (`runtime/sched/include/saguaro/sched/displace.hpp:70-83`); equal/lower waiters take the old `c.queue` path. `serve/test_host_copies.py:390-405` and the updated rank-order test at `:371-388` exercise this.
- Without "copies": diff touches only `serve/host_copies.py` and `serve/test_host_copies.py` (plus the report); `serve/qfn_engine.py` untouched; no HIP/CUDA files, so no HIP syntax check or CUDA build owed; no GPU/engine/card run was made or needed.
- Locks/threads: `poisoned` is on the per-thread `self._tls` (`serve/host_copies.py:298,675,736`), reset per attempt and read in `generate` before any lock; no nested acquire added. No secrets, no paths outside the repo.

## Tests run (CPU only)

- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_host_copies` — 53 tests OK, 13 skipped (no `MODEL_HOST_TEST_TOY`), matching `REPORT-copies-small-142.md:19-20`. No GPU tests run; toy-backed/live checks remain for the manager as the coder listed.
