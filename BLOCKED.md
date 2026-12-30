# BLOCKED: the plan's "joined entries equal the text" test needs a real model on a card, which the coder cannot run

The FIX-FIRST ground I cannot hand to the coder is plan step 3's assertion "the joined entries equal the
text" (`PLAN-pause-logprobs-145.md:7`): the branch defers it to the card run
(`REPORT-pause-logprobs-145.md:63-70`), and measuring it needs a real model on a GPU - a manager action
(no GPU for coder or reviewer here), with no real-tokenizer toy available in the repo to stand in.

## Why the coder cannot fix it here

- The toy host the plan scopes the work to is byte-only by construction: the toy family's vocabulary is
  fixed at 256 (`app/model_host/tests/toy_family.hpp:42`) and the server's tokenizer for it is
  `ByteIdTokenizer` (`serve/model_host.py:195-228`) - one id per UTF-8 byte.
- Over that vocabulary the assertion cannot hold even for a correct implementation, for two reasons the
  report documents and I verified:
  1. Each high byte renders U+FFFD in its logprobs entry while the server's detokenizer combines valid
     UTF-8 sequences into characters, so the toy's joined entries run longer than its text however correct
     (the branch's own reproduction shows the parting: `scratch/repro_out_1.txt`, joined vs text parts at
     char 29 on a post-fix paused answer, and on the unpaused control too).
  2. The detokenizer holds a trailing incomplete sequence (`serve/server.py:4196-4204`), so the answer's
     last few tokens emit no text and carry no entry even unpaused (the 12-29 control saw 2 of 1200).
- A CPU test with a real tokenizer would need real model weights - not present in the worktree, and card
  runs are the manager's by rule (no GPU for coder or reviewer).

## What I tried (as reviewer)

- Confirmed the toy's vocabulary and tokenizer are byte-fixed (cited above); no other CPU-runnable host
  config with a real tokenizer exists in the repo.
- Confirmed the report's artifact claim against the reproduction's own outputs
  (`scratch/repro_out*.txt`: "joined entries == A's text: False" on paused AND unpaused toy answers, the
  parting pattern the byte rendering explains).
- Confirmed the branch's proxy coverage is as strong as the toy allows: driver-level rows exact against
  the oracle, one per token in order none twice (`serve/test_model_host.py:437-471`); e2e entry count
  within the held tail of `completion_tokens` (`:2058-2064`); `completion_tokens` asserted (`:2070,2080`).
  The module runs green here (79 tests, OK, 24 skipped - `scratch/review_test_model_host.log`).

## What would unblock it (the manager's choice)

1. Run the Qwen4 card measurement the report already lists (`REPORT:57-60`): a paused answer's joined
   entries equal its text, 5 of 5, `usage.completion_tokens` matching - then accept the join item as
   measured on the card and the branch's CPU proxies as the regression coverage.
2. Or amend the plan to accept the proxy coverage (driver-exact rows + e2e count within the held tail) as
   satisfying step 3's join item - a scope decision, which is why this is BLOCKED and not a coder fix.
3. Or rule a real-tokenizer toy in scope (a new toy family/pack with a real tokenizer on CPU) - a larger
   change than this bug-fix branch, so likewise a manager call.

The rest of the review's FIX-FIRST findings (the untested non-streaming dimension, `REVIEW-RESULT.md` F2)
are coder-fixable and not blocked; the manager can unblock the join item and send F2 back in one round.