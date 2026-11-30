# T1 (small) - park.sh: the 150000-token case answered HTTP 400 before the engine read anything - report

## What was wrong (the why the plan asked for)

`tools/card_tests/park.sh` sized its conversations by guessing: `gen_body` cut the filler word-string at
`N * 5` characters - five characters to a token.  With QFN's real tokenizer (qwen35 byte-level BPE, the pack's
vocabulary) those ten words run at roughly two tokens a word ("charlie", "foxtrot", "juliet" split into
subwords), i.e. closer to three characters a token than five.  A "150000" request therefore came to well over
200000 real tokens - at the mortar batch's `--max-context 262144` the prompt plus `max_tokens: 16` no longer
fit even at ~260k, and the server's `prepare()` (`serve/server.py:5801-5811`, `CTX_SLACK = 8`) raised
`ContextOverflow` ("maximum context length is 262144 tokens; prompt (...) + max tokens (16) exceeds the
context; requests are never truncated"), which `do_POST` answers as a **400 with the reason in the body**
(`serve/server.py:8870`, `error_body`) - server-side tokenizing, before the engine reads a byte.  The other
candidates the plan listed are ruled out: the body limit is 256 MiB and a body over it is a **413**, not a 400
(`body_limit()`, `serve/server.py:7706`); `max_text_file` (`serve/server.py:8580`) bounds the docs page, not
request messages; 30000 and 100000 fit under 262144 even with the ratio missed (the 100000 round's FAIL line
in `ref/park-150k-failure.txt` is park.sh's own RAM-pressure verdict, not the HTTP error - see open questions).

And the script hid the reason: `api()` called `urlopen` with no error handling, so the 400 body - which says
exactly "maximum context length is ..." - was never printed, only the bare traceback in the reference output.

## What changed

- **`tools/card_tests/park_build.py` (new helper, park.sh's builder).** Instead of guessing, it measures: it
  POSTs the would-be body to the server's own `POST /tokenize` with `messages` (same template, thinking level
  and tokenizer as the request; it never rejects, only `prepare()` does), reads back `count` and
  `max_model_len`, and re-scales the filler length with a two-point secant (`solve_length`) until the count is
  within 5 % of the asked N (`TOL`) and never above `cap = max_model_len - max_tokens(16) - margin(40)` - the
  same number `prepare()` checks the prompt against.  If N itself would not fit, it aims for the cap.  The a2
  body (with the assistant's reply replayed) is measured with its own messages, so both variants land sized.
  If `/tokenize` cannot be reached (a server too old to have it) it warns and falls back to 2 chars-a-token
  arithmetic for this word list - and the request's 400 body is then printed by `api()`, the reason, not hidden.
- **`tools/card_tests/park.sh`.** `gen_body` calls the helper (same CLI: file, N, seed, text, reply); `api()`
  catches `urllib.error.HTTPError` and prints `HTTP <code> <reason>: <body>` to stderr and exits 1, instead of
  the traceback swallowing the server's reason.  Header comments describe both.
- **`tools/card_tests/test_park_build.py` (new unit test, no server, no card).** Counts come from stand-in
  `measure()`s: arithmetic (1 token per 3 chars, the ratio the old builder missed) and the repo's own tokenizer
  `engines/qfn/tools/strata_tokenizer.py` with two vocabularies - a byte-only one (1 token a byte, above the
  old five-characters guess) and a whole-word one (below it) - bracketing the real pack ratio, since the pack's
  real `vocab.json` is not in the repo.  Tests: filler length exact; secant solve exact; `build()` lands within
  5 % of N for 1000/30000/100000/150000 under both vocabularies; never exceeds the context cap (the 150000 on
  262144 case: prompt + max_tokens + CTX_SLACK fits); unreachable-cap degrades to the empty-filler body with a
  warning; the reply-turn shape is kept; and `measure_with_server` round-trips `/tokenize` over loopback
  against a stand-in server (the body it writes lands in `scratch/`).

Commits: step 1 the helper, step 2 park.sh (builder call + 400 body printing), step 3 the unit test (plus two
helper fixes found by it: the filler keeps its word-separating spaces at the repeat joints, and when even an
empty filler is over the cap `build()` keeps the smallest over-cap body rather than the one closest to N).

## Tests run and results

- `bash -n tools/card_tests/park.sh` - clean.
- `python tools/card_tests/test_park_build.py` (the plan's builder-size unit test, run as the only test
  module): with `/opt/llm/saguaro/.venv/bin/python` (has the `regex` the repo tokenizer needs): **10 tests OK**.
  With the system `python3` (no `regex`): **7 OK, 1 skip** (the tokenizer suite skips itself, exactly the
  plan's "count with the tokenizer if one is in the repo, else test the arithmetic").
- No card run here (no model on this machine); `SIZES="30000 100000 150000" tools/card_tests/park.sh` on the
  card is the live check - see open questions.

## Files

- `tools/card_tests/park_build.py` (new, executable)
- `tools/card_tests/park.sh` (modified: `gen_body` -> helper, `api()` prints the 400 body, header)
- `tools/card_tests/test_park_build.py` (new)
- `REPORT-t1-park-150k.md` (this file)

## Open questions

1. The exact tokens-per-word of the pack's real vocabulary was not measurable here (no `vocab.json` in the
   repo, no model weights in this worktree), so the 400 at 150000 is fixed by *measuring at run time*, and the
   unit test brackets the ratio instead of pinning it.  On the card, expect the engine's own
   "conversation cache: parked N tokens" lines to now sit within ~5 % of the asked sizes.
2. Needs a re-run on the card: `SIZES="30000 100000 150000" ROUNDS=3 tools/card_tests/park.sh` at
   `--max-context 262144` - the 150000 case should now run (prompt ~150k, cap 262088 leaves room).
3. The 100000 round's `FAIL - a parked conversation was released for RAM pressure` is a different matter (the
   parking verdict, not the 400) and is untouched here; with the sizes no longer ballooning, the RAM pressure
   may also ease, but that is for the card run to say.
4. `tools/card_tests/ik2_kv_start.sh` and `p40_sweep.sh` build fillers with the same five-characters-a-token
   pattern and were left alone (the plan: park.sh and its helper only); they can adopt `park_build.py` if a
   later plan wants it.
5. Very old servers without `POST /tokenize`: the helper warns and falls back to the arithmetic ratio; a size
   miss then shows up as the server's printed 400 body rather than a traceback.
