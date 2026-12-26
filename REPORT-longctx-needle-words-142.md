# longctx-needle-words-142

Base already carried the first half (commit 314fb8da11, via gate-small-141): the plain
project-reference-number plant, miss print/save, live retry, fresh-server retry, and
refusal-vs-lost-context classification in `tools/qwen4/long_ctx_check.py`. This job fixed
the two faults a second look found in it and added the missing fake-server cases.

## What changed

- `tools/qwen4/long_ctx_check.py:375` — `REFUSAL_RE` no longer counts "don't know" as a
  refusal (it counted the contracted form only, so "I don't know." read as refusal and
  "I do not know." as lost context). Either spelling is lost context; "can't"/"won't"/
  "unable to" etc. still read as refusal.
- `tools/qwen4/long_ctx_check.py:426` — new `fresh_retry_due(diag)`: the fresh-server ask
  fires only when the live retry missed the needle (needle-gone) or got no answer at all
  (live server ended). `tools/qwen4/long_ctx_check.py:787` (`grow_item`) now uses it, so a
  live `finish=length` verdict no longer triggers a fresh-server retry and a dead live
  retry now does.
- Callers' stale "vault code" wording for the plant: `tools/nemochonk/nc_g2.py:103,118`
  (docstring + NEEDLE success string) and `tools/nemochonk/nc_cards.py:11,511,528`
  (docstrings + fallback verdict), plus the fixture in
  `tools/nemochonk/test_nc_cards.py:209-210`.
- `tools/qwen4/test_long_ctx_check.py` — new FakeServer modes "wrong" (a different
  reference number, finish=stop) and "miss_then_end" (first miss, then shutdown), and
  five tests: `test_dont_know_in_either_spelling_is_lost_context_not_refusal:766`,
  `test_a_wrong_needle_is_a_miss_and_is_saved:774`,
  `test_a_server_that_ends_after_the_first_miss:789`,
  `test_fresh_retry_due_only_for_needle_gone_or_a_dead_live_retry:806`,
  `test_fresh_server_retry_keeps_the_live_diagnosis_when_restart_fails:814`.

## Tests (CPU only, fake servers, one module at a time)

- `tools.qwen4.test_long_ctx_check`: 48 tests OK (43 before, +5 new).
- `tools.nemochonk.test_nc_cards`: 51 tests OK.

No HIP/CUDA source was touched (Python tools only), so no HIP syntax check or CUDA build
applies. No GPU, engine, or `nvidia-smi` was run.

## What still needs a card (manager)

- A live long-ctx gate run on a real host with a genuine needle miss, to see the
  print/save + live + fresh-server retries and the refusal/lost-context FAIL line on a
  real server (the fake-server tests cover the logic, not a real model's wording).
- The ctx-file item (`--prepared-session`) still gets only the live retry, by design of
  the existing code; a fresh-server retry there would restart the server before the
  restore item restarts it again. Confirm that is intended, or extend `fresh_retry_due`
  use to it.

## Open questions

- None blocking. The plant, verdicts, and save format are unchanged, so existing
  prepared sessions remain valid.
