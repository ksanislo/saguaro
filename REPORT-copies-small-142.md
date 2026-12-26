# copies-small-142 — report

Two points, one commit each, Python only (`serve/host_copies.py`, `serve/test_host_copies.py`). No HIP/CUDA files touched, so no HIP syntax check and no CUDA build owed; no GPU, engine, or card run was made.

## 1. copies-rank-room (`73a0d6ce61`)

`_Chat` now carries the request's base rank (`serve/host_copies.py:204`). In `_place`, a waiter whose base rank is strictly higher than a chat running on its chosen copy is sent on even when that copy is at `engine.multi`, instead of being queued in `HostCopies._waiting` where the host never sees it. The host's own queue then orders it and pauses lower ranks when it needs room (SCHED-9, `runtime/sched/include/saguaro/sched/displace.hpp:70-84`). Equal- or lower-rank waiters wait as before. New test `test_a_higher_rank_waiter_is_sent_to_a_full_copy` failed before the change (no rank on `_Chat`); `test_waiting_goes_by_rank_then_arrival_and_can_be_stopped` updated: rank 8 now places at once.

## 2. copies-poison-prompt (`72bf28108c`)

Mark found: a `Died` whose text is "failed a step", is not a device failure, and leaves the copy up — i.e. the copy goes on, so the prompt, not the copy, ended the run (`serve/host_copies.py:727-735`). `_run` records that on the shared TLS as `poisoned`; `generate` then raises a clear `ValueError` naming the copy and the original error, instead of retrying on the next copy. Copy deaths (gone / device failed) still retry once via `not_on`, as before. New test `test_a_step_failure_is_refused_not_tried_on_the_next_copy` failed before the change (request was retried and succeeded); `test_one_failed_step_of_many_chats_is_one_fault` updated to the new rule — each chat is refused, none retried, and the fault is still counted once per round.

## Without "copies"

Unchanged: `ModelHostEngine` and `host_args` are untouched; the existing `ConfigsTest.test_one_engine_is_as_before` still passes (no `--copies` flag without the key).

## Tests run (CPU only, one module, `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_host_copies`)

- After step 1: targeted tests OK; full module 52 tests OK (13 skipped: no `MODEL_HOST_TEST_TOY` built).
- After step 2: targeted tests OK; full module 53 tests OK (13 skipped, same reason).

GPU tests left to the manager: the toy-backed `ToyCopiesTest`/`ServerTest` in the same module (need a built `saguaro-model-toy`), and a live check that a high-rank request beside a low-rank answer on a real copy actually pauses the low one, plus a real prompt that fails a step on one copy and is refused rather than ending the next.

## Open questions

- Step failure is not always prompt-caused: a transient fault affecting one step is now refused too, instead of being retried once on another copy (the previous `test_one_failed_step_of_many_chats_is_one_fault` behaviour). If that cost shows up, the mark needs narrowing (e.g. prompt-only failures from `prefill:`/`decode:` texts) before re-enabling retry.
- A poisoned prompt is refused only for that request; a later identical submission is tried again (once). A permanent per-prompt ban was not added — it would also ban transient faults.
