MERGE

Rules checked: SCHED-9, SCHED-5, ERR-1

Re-review of the fixes to the previous FIX-FIRST (e6c2321dcb): `e0b3354e5d`, `88dd5cd779`, `8f6a8b51d9`,
`d3f7b40dbd` address every finding. Full branch `1b23fd8..HEAD` re-checked against PLAN-copies-small-142.md and
REPORT/FIX-REPORT.

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | copies-rank-room: a high-priority waiter in `HostCopies._row` makes room as with one engine | done (73a0d6ce61; copy pinned 88dd5cd779; rank clamped 8f6a8b51d9) |
| 2 | copies-poison-prompt: a prompt that ends any copy it runs on must not end every copy; refused with a clear message instead of tried on the next | done (72bf28108c; mark narrowed to prefill-only per the previous review's fix instruction, e0b3354e5d) |
| 3 | Without "copies" nothing changes (test) | done (diff touches only `serve/host_copies.py` + `serve/test_host_copies.py`; `ConfigsTest.test_one_engine_is_as_before` passes) |
| 4 | One commit a point, each with a test that fails without it; report REPORT-copies-small-142.md, short | done (73a0d6ce61 + 72bf28108c each with a test the report shows failing before; 99bbcab534; FIX-REPORT.md d3f7b40dbd) |

## Findings

None. The previous review's five findings are each addressed:

1. (high, mark conflated prompt and shared faults) Fixed. `serve/host_copies.py:740` marks `poisoned` only on
   `"failed a step: prefill:"` with the copy still up. Verified against the sources: `serve/model_host.py:469-470`
   renders `prefill:`/`decode:`/`the device failed:` as `Died("the model host failed a step: ...")`;
   `runtime/sched/src/host_loop.cpp:728` fails one row on a `prefill:` failure (before `read_done`, so pre-first-token)
   while `:1127-1128` and `:1151-1152` fail every live row on a `decode:` failure. A device-lost prefill
   (`end_lost`, host_loop.cpp:729) has `c.up()` false, so it stays a death and retries once, as before.
   `test_one_failed_step_of_many_chats_is_one_fault` is byte-identical to the base version apart from one comment
   (assertions `[[5, 6]]` per chat, one fault per round restored) — no weakened assertion.
2. (high, poison test pinned the wrong mark) Fixed. `Fake.fail_msg` (serve/test_host_copies.py:111) drives the kind;
   `test_a_prefill_failure_is_refused_not_tried_on_the_next_copy` (serve/test_host_copies.py:281-293) asserts refusal
   with `b.ran == []` and the copy still up, and a later identical prompt is tried again;
   `test_a_decode_failure_is_tried_once_more_on_the_next_copy` (serve/test_host_copies.py:295-303) asserts one run on
   each copy, `[5, 6]`, one recorded fault. Both ran and passed.
3. (medium, refusal pre-answer only) Decided, no behaviour change: the `not begun` guard stands
   (serve/host_copies.py:688-693); a begun request keeps the original `Died`, consistent with other begun deaths and
   sound because a real prefill failure ends the row before its first token (host_loop.cpp:728 precedes `read_done`).
4. (nit, equal-rank test) Fixed: `test_a_higher_rank_waiter_is_sent_to_a_full_copy`
   (serve/test_host_copies.py:404-405) now pins the queued chat on copy 0's queue with copy 1's empty.
5. (nit, rank range) Fixed: `_Chat`/`_Wait` clamp to 0-9, bool/non-int default 5
   (serve/host_copies.py:208,218), matching `serve/model_host.py:243-244`; `test_a_rank_is_clamped_to_0_to_9` covers
   both classes and the non-int cases.

## Checked, no finding

- Rank-room core unchanged and correct: `serve/host_copies.py:592-596` sends a waiter on only when some running chat
  has strictly lower rank, matching SCHED-9's strictly-lower-victim rule
  (`runtime/sched/include/saguaro/sched/displace.hpp:70-84`); equal/lower waiters take the `c.queue` path. The host's
  own queue then orders the sent-on waiter, as with one engine.
- Without "copies": `ModelHostEngine`/`host_args` untouched; `serve/qfn_engine.py` not in the diff; the one-engine
  test passes.
- Locks/threads/stdout: `poisoned` is per-thread TLS, reset per attempt (serve/host_copies.py:675), set in `_run`
  before its lock is taken and read in `generate` before any lock — no nested acquire of a non-reentrant lock.
  No new print in the poison path; the retry print is pre-existing. No secrets, no paths outside the repo.
- D-069: no card product name in the diff; ranks come from the request, not the card.
- HIP/CUDA: the branch changes only Python files (`serve/host_copies.py`, `serve/test_host_copies.py`), so there is
  no HIP part to syntax-check and no CUDA target touched — neither check is owed (not deferred).

## Tests run (CPU only, the plan-named module, one at a time)

- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_host_copies` — 55 tests OK, 13 skipped
  (no built `MODEL_HOST_TEST_TOY`), matching FIX-REPORT.md:38. The restored shared-fault test, both new poison tests,
  the rank-clamp test and the pinned equal-rank test all ran and passed. No GPU, engine or card run was made.
- `tools/review_lint.py REVIEW-RESULT.md` — OK.

## GPU tests left to the manager (per instructions, none run here)

- The toy-backed `ToyCopiesTest`/`ServerTest` in `serve/test_host_copies.py` (need a built `saguaro-model-toy`).
- Live checks: a real `prefill:` step failure refused rather than retried on another copy, and a real `decode:`
  failure still retried once on another copy.