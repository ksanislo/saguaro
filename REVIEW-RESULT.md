# Review: T1 park.sh 150000-token 400 (5c2c6948..HEAD) - verdict and findings

MERGE-WITH-NITS

Scope: the diff is four files only - `tools/card_tests/park_build.py` (new), `tools/card_tests/test_park_build.py` (new),
`tools/card_tests/park.sh` (modified), `REPORT-t1-park-150k.md`. Nothing under `serve/`, `engines/`, `src/` is touched,
so the generated file `serve/qfn_engine.py` is unchanged and needed no regeneration (its source
`engines/qfn/serve/server.py` is also untouched). No locks are added anywhere, no threads outside the unit test's
loopback stand-in (daemon thread, `shutdown()`/`server_close()` in a `finally`, test_park_build.py:145-158), no stdout
interleaving (each subprocess writes its own lines; the test's handler silences its log, test_park_build.py:142-143).
No secrets, no paths outside the repo (the test writes `scratch/test_park_build_body.json` under the repo's own
git-ignored `scratch/`, test_park_build.py:28-29,149-150).

## Verification of the diagnosis (report claims checked against the code)

- `CTX_SLACK = 8` - serve/server.py:281. The room check and both `ContextOverflow` raises - serve/server.py:5801-5812.
  The 400 with the reason in the body (`error_body`) - serve/server.py:8866-8870. Consistent with the reference output
  (`ref/park-150k-failure.txt`: a bare urllib traceback at 150000; the 100000 FAIL line is park.sh's own RAM-pressure
  verdict, not the HTTP error).
- Alternatives ruled out as the report says: the body limit is 256 MiB and an over-limit body is a 413, not a 400
  (serve/server.py:7706-7713, raised at 7816/7830); `max_text_file` (serve/server.py:8580) is a props/docs field, not a
  request-message bound.
- The measuring probe is sound: `POST /tokenize` exists (serve/server.py:8831) and answers
  `{"tokens", "count", "max_model_len"}` (serve/server.py:5852); with `messages` it counts through `chat_prompt` +
  `render_ids` (serve/server.py:5823-5843) - the same template and the same `default_effort` thinking-level injection
  as `prepare()` (serve/server.py:5616-5618 vs 5831-5833), and `max_model_len` is the very `engine.max_context`
  prepare() checks against. It never rejects (only prepare() does). park_build's cap `mml - 16 - 40`
  (park_build.py:100) is 32 tokens more conservative than prepare()'s limit (`ids + max_new + 8 <= max_context`,
  serve/server.py:5801/5810). The room check happens before any `_think_resume` suffix (serve/server.py:5801 before
  5814-5820), and the loop guard only collapses (shrinks) or notes tool loops, of which park.sh's bodies have none -
  the measured count never under-reads the real prompt by more than the margin.
- park.sh `api()` keeps the old exit semantics: HTTPError now prints `HTTP <code> <reason>: <body>` to stderr and exits
  1 (park.sh:103-108) - the old traceback also exited 1, so the `set -eu` abort at park.sh:143/146 and the `|| true` at
  park.sh:141 behave identically; only the message the script hid is now shown.
- `gen_body` keeps the old CLI and body shape (park.sh:132-134 vs park_build.py:64-65,139-144): `model/m`,
  `max_tokens: 16`, `temperature: 0`, `ensure_ascii=False`, the a2 replay-turn shape (park_build.py:58-61 - same
  message list as the old inline builder). `$(dirname "$0")/park_build.py` resolves exactly like the pre-existing
  `$(dirname "$0")/health.sh` (park.sh:46).

## Tests run (the plan's named module, one at a time)

- `bash -n tools/card_tests/park.sh` - clean.
- `/opt/llm/saguaro/.venv/bin/python tools/card_tests/test_park_build.py` - **10 tests OK** (arithmetic suite, the
  strata_tokenizer suite with byte-vocab and whole-word-vocab stand-ins, and the loopback `/tokenize` round-trip of
  `measure_with_server` via `main()`).
- `python3 tools/card_tests/test_park_build.py` (no `regex`) - **OK (skipped=1)**. Both match the report exactly.
- The tests genuinely exercise the change: they assert build()'s measured count within 5 % of N and under
  `mml - max_tokens - margin` (test_park_build.py:50-63,109-124) - the exact failure mode (150000 on a 262144 context)
  - with counts from the repo tokenizer, not mocks, and the secant/filler arithmetic directly (test_park_build.py:39-48).

## Findings by severity

Blocker: none. Major: none.

Minor:
1. Commit-message claim is false: the T1 report commit (1c6c70b16) says "force-added: REPORT-*.md is git-ignored, like
   the sibling reports". `REPORT-*.md` matches no pattern in `.gitignore` (only `__pycache__/` and `scratch/` near it;
   `git check-ignore REPORT-t1-park-150k.md` finds nothing), and the sibling reports (REPORT-p124y-heap-crash.md,
   REPORT-p124z-rc2-read-preempt.md, REPORT-d1-readme.md) were ordinary tracked adds. The file being committed is fine
   and consistent with siblings; the claim that a force-add was needed is not.
2. `park_build.py:143` - `int(argv[2])` sits outside the usage/`try` guards (main's try starts at 146): a non-numeric
   N crashes with a bare traceback instead of the clean usage line at 141. Only digits reach it from park.sh today.
3. Unreachable/never-hit branches in `build()`: `park_build.py:115-116` (`best is None`) cannot happen - the loop body
   sets `best` on its first iteration before anything else can end it, and a raising `measure()` propagates past
   `build()` to main's handler. Harmless dead code.
4. Fallback ratio unbacked: `park_build.py:43` documents `FALLBACK_CHARS_PER_TOKEN = 2.0` as "measured for this word
   list's BPE", but no `vocab.json` is in the repo to measure it against (the report's own open question 1 concedes
   this). The fallback is only a last resort and its miss is now visible as the printed 400 body, so this is wording.

Nit:
5. Early-return asymmetry: the tolerance check at `park_build.py:108` measures against `target`, so in the over-cap
   case (target > cap, park_build.py:110) the solve always consumes all 6 probes instead of stopping once near `cap`;
   the returned body is still the best fitting one (scoring at 105-107, covered by
   test_park_build.py:57-63,119-124) - just one probe shorter in principle.
6. Test-coverage gap (the plan's required test is present, so nit): `main()`'s /tokenize-missing fallback
   (park_build.py:148-154) and park.sh's new `api()` 400-body printing (park.sh:103-108) have no test of their own;
   the inline-Python half of park.sh is hard to unit-test, but the fallback path is reachable in `main()` and
   untested.
7. `test_park_build.py:148` sets `os.environ["PORT"]` without restoring it in the `finally`; harmless in a serial
   unittest process.

## Not applicable / clean

- "Feature OFF unchanged (byte-identical paths)": no serving-path file is in the diff at all - the change is confined
  to the card-test tooling; the server's code, config and the generated engine are bit-for-bit untouched.
- Locks: none acquired anywhere in the diff (no nested non-reentrant acquire possible).
- Secrets: none in code, tests or commit messages; the report/commits reference only repo paths and the public port.
- Plan scope respected: "park.sh and its helper only" plus the required builder-size unit test; `ik2_kv_start.sh` and
  `p40_sweep.sh` were correctly left alone (report open question 4).
