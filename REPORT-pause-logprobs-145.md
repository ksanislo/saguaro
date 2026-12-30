# REPORT-pause-logprobs-145: a paused answer keeps every token's logprobs entry

Branch `saguaro/q1-pause-logprobs-145`, base `a13b49abf2` (the int-145-prep tip). No card of any kind was run and
no GPU was touched: every check below is CPU-only with the toy model host (`scratch/build-toy/saguaro-model-toy`),
built and run per ref/RULES.md.

## The bug, and where the entries go (step 1)

Measured 12-29 (1.4.4-rc1, Qwen4 on the model host, mangonel): a low-priority answer a normal request pauses
returns its full text, but `logprobs.content` has no entries for the text written ahead of the pause (the
"6. Strawberry" gap, 5 of 5 paused answers); an unpaused answer's entries join up to exactly the text.

Reproduced on CPU with the toy host (scratch/repro_pause_lp.py - a real `ModelHostEngine` under a real `Service`,
a logprobs answer at low priority paused by a normal one): the entries are lost for the tokens the host wrote
**ahead** of the pause - the spill - not for tokens replayed after it. Before the fix a paused answer returned 88
entries of its 1200 tokens.

Where they go: `serve/model_host.py`'s `generate()` drain - the `finally` that collects the queue when a call is
cut - took each queued `batch_token` as a plain `int` and never read the `blp` frame the host writes before it.
The server's spill tail (`Service._sliced` -> `engine.take_spill()`) then yielded those tokens with no `.lp`, so
`logprob_entry()` made no entry for them. The main loop above the drain already pairs the `blp` with its
`batch_token`; the drain did not. `runtime/sched/src/host_loop.cpp` needs no change: `emit()` already writes the
`blp` before every token's `batch_token`, written-ahead tokens included, and keeps the conversation across the
cancel.

## The fix (step 2) - commit 6ccd544b6a

`serve/model_host.py` only. The drain now pairs the row the way the main loop does: an asked token's spill comes
back an `LpToken` carrying its logprob and its alternatives, one per token, in order, never twice; a host that
wrote a token without its row is refused with the same sentence the loop uses. `usage.completion_tokens` still
matches - the drain books the bdone's `produced`, spill included.

Verified on CPU: the reproduction's paused answer went from 88 of 1200 entries to the unpaused answer's 1198 (the
2 short are the byte tokenizer's held tail below, present unpaused too), pause/resume 3 of 3.

## The tests (step 3) - commit e87868826b

`serve/test_model_host.py`, CPU only:

- `test_a_cut_answer_hands_over_its_logprob_rows` (driver level, where the fix lives): an early cut (3 tokens
  read) and a late one (50). The spill comes back `LpToken` by `LpToken`, each row the toy oracle's at its
  position - one per token, in order, none twice - and the resume continues the sequence from the kept state.
- `HostPauseLogprobsTest` (end to end, the real `Service` over the real model host): a low-priority logprobs
  answer a normal request pauses keeps its entries, and paused **twice** (6000 tokens, so the segment the answer
  resumes on stays long enough for a second cut to land in it) keeps them too. The cut is watched on the server's
  own "answer paused at" / "the low answer continues" lines, so a pause of a few ms is caught however late the
  normal request reaches the line; `usage.completion_tokens` matches; the answer's stops are cleared for the test
  (the byte tokenizer's 249/250 would end it within ~128 tokens, too short to pause).

The tests are genuine regressions: run against the pre-fix driver (`a13b49abf2`'s `model_host.py`), test A fails
(the spill is not `LpToken`) and the end-to-end test loses 652 of its 2000 entries.

`serve.test_model_host` whole: 79 tests, OK, 24 skipped - the skipped are the card's NemoChonk, which need
`MODEL_HOST_TEST_BIN` / `MODEL_HOST_TEST_NC_PACK` / `MODEL_HOST_TEST_NC_RUN`.

## What a card run must show

- The 12-29 bug gone on Qwen4: a low-priority answer a normal request pauses returns its full text with
  `logprobs.content` holding an entry for every token - the joined entries equal the text, as an unpaused
  answer's do (5 of 5 paused answers, the gap filled), and `usage.completion_tokens` matches.
- The 24 skipped NemoChonk tests green on a card.

## Why "joined entries equal the text" is not asserted on the toy

The toy's byte tokenizer renders each high byte apart while the detokenizer combines valid UTF-8, so the toy's
joined entries run longer than its text however correct; and the detokenizer holds a trailing incomplete UTF-8
sequence, so the answer's last few tokens emit no text and carry no entry (the 12-29 control saw 2 of 1200; a
partial 4-byte sequence at most 3). The end-to-end tests therefore check the entry count against
`completion_tokens` within that held tail, and the rows themselves against the toy oracle at the driver level.
"Joined entries equal the text" is the Qwen4 measurement, on the card.

## Rules

No card, no GPU, no engine start, no model soak - CPU only. Built only what the change touches (the toy host,
`-DMAYA_BUILD_TESTS=ON`, `-j6 nice -n 10`) and ran the CPU tests. The branch changes no C++ (`serve/model_host.py`
and `serve/test_model_host.py` only), so there is no HIP/CUDA check for it and no full sweep owed here. Relative
paths only; `scratch/` for every temp file and log; no sub-agents; test modules one at a time; commits named-path
with no Co-Authored-By / Claude-Session / Assisted-by lines; nothing pushed. This REPORT is committed with
`git add -f` past the shared git-dir exclude (the standing pattern; the manager's merge drops it).