# REVIEW-RESULT: pause-logprobs-145 (a paused answer keeps every token's logprobs entry)

FIX-FIRST

`git diff a13b49abf21a212ceab3eb2979c13bb91e326247..HEAD` (3 commits: the fix `6ccd544b6a`, the tests
`e87868826b`, the report `7934be8476`; 3 files: `serve/model_host.py` +21/-2, `serve/test_model_host.py`
+179/-0, `REPORT-pause-logprobs-145.md`) read against `PLAN-pause-logprobs-145.md` and
`REPORT-pause-logprobs-145.md`, and the plan's test module re-run here CPU-only with no GPU of any kind.
The fix itself is correct - I found no correctness bug in it, the off paths are byte-identical, and the
tests that exist really exercise the change - but plan step 3 is not fully delivered: its
"the joined entries equal the text" assertion is deferred to the card (`REPORT:63-70`) and its
"streaming and not" dimension is half tested (no paused answer answered whole). The brief rules a required
item missing or deferred FIX-FIRST whatever the reason given, so the verdict is FIX-FIRST. The join
deferral rests on a ground the coder cannot fix (no GPU here, no real-tokenizer toy exists, card runs are
the manager's), so `BLOCKED.md` accompanies this review and names it.

## What I re-ran here (no card; every log under `scratch/`)

- **The plan's test module, one at a time**: `serve.test_model_host` with
  `MODEL_HOST_TEST_TOY=scratch/build-toy/saguaro-model-toy` (the coder's build; the branch changes no C++,
  so that binary matches HEAD's sources - verified against the diff's file list): **Ran 79 tests, OK,
  24 skipped** (`scratch/review_test_model_host.log`) - exactly the report's claim. The three new tests ran
  and passed: `test_a_cut_answer_hands_over_its_logprob_rows` (`serve/test_model_host.py:437`),
  `test_an_early_pause_keeps_every_entry` (`:2066`), `test_a_second_pause_keeps_every_entry` (`:2074`).
  The 24 skipped are card tests: 14 `HostFakeCardsTest`, 3 `HostGlimmerCardsTest`, 5
  `HostGlimmerConfigTest`, 2 `HostNemoChonkTest` (the report calls all 24 "NemoChonk" - nit N2).
- **CUDA build / HIP check: none owed, said so.** The branch changes no C++ - `git diff --stat` over
  `a13b49abf2..HEAD` carries `serve/model_host.py`, `serve/test_model_host.py` and the report only - so
  there is no changed CUDA target to build and no changed file with a HIP part to syntax-check. The report
  says the same (`REPORT:74-77`); I verified the file list myself rather than take its word.
- **The held-tail bound simulation** (`scratch/review_tail_sim.py`, 20000 trials per length): the e2e
  tests' `ct - len(entries) <= 3` bound is empirically flaky - nit N1 below.
- I did **not** re-run the tests against the pre-fix driver (a read-only review cannot swap the driver);
  the report's regression claim (`REPORT:50-51`) is sound from the diff - see "Correctness" below.

## Correctness, read term for term (no bug found in the fix)

- **The drain pairs the row the way the main loop does, and the pairing is sound at every cut point.**
  `serve/model_host.py:835-853`: `lp_wait` is ONE local shared by the main loop (`:768`) and the drain
  (`:836`), so a cut that lands between a `blp` and its `batch_token` still pairs - the row is held in
  `lp_wait` across the `finally` boundary - and the queue keeps `blp`-before-`batch_token` order because
  `HostLoop::emit()` writes `token_lp` before every token's `token`, written-ahead tokens included
  (`runtime/sched/src/host_loop.cpp:1830-1834`) - the report's "host_loop.cpp needs no change" claim
  (`REPORT:22-24`), verified at the source. One per token, in order, never twice: the driver test asserts
  exactly that against the toy oracle (`serve/test_model_host.py:455-467`).
- **A token without its row is refused with the loop's sentence**: `serve/model_host.py:849-850` mirrors
  the main loop's `:783-784` verbatim.
- **The off paths are byte-identical.** `n_top is None` -> `spill.append(int(t))` (`serve/model_host.py:844-846`)
  is the old comprehension's list, element for element; a `blp` with `n_top is None` sets an unused local
  (the old code ignored the item outright - no observable difference); the main loop is untouched; with no
  cut the drain never runs (`done` returns at `:816`). The `elif` chain is equivalent to the old independent
  `if` (`blp` != `batch_token`).
- **`usage.completion_tokens` matches**: `run()` counts every yielded token, spill included
  (`serve/server.py:8442` `n += 1`, `:8900` the done line); the drain books the bdone's `produced`
  (`serve/model_host.py:854-857`); the tests assert `ct == 2000` / `ct == 6000`
  (`serve/test_model_host.py:2070,2080`).
- **`LpToken` (an int subclass, `serve/logprobs.py:49-53`) flows through the server unchanged**: the spill
  loop (`serve/server.py:7870-7885`) appends, guards and stop-checks it as an int; `logprob_entry` reads
  `.lp` (`serve/server.py:1462-1464`) so the spill's tokens now carry entries - this is the fix's whole
  point; the entries ride the text events (`with_lp`, `serve/server.py:8162-8176`) and both HTTP modes
  carry them (`serve/server.py:9199-9208`).
- **Locks: no nested acquire of a non-reentrant lock.** The drain runs on the request thread inside
  `generate()`'s `finally`; `_tls.spill` is set (`serve/model_host.py:860`) and taken
  (`serve/server.py:7863`) on that same thread; no new lock is introduced anywhere in the diff.
- **Threads and stdout**: the test's `_Cap` locks every write (`serve/test_model_host.py:2009-2021`) and
  each server line is one `write` call, so the watched markers ("a low answer paused at", "the low answer
  continues") cannot be torn between the answering threads.
- **A generated file**: `serve/qfn_engine.py` (edited directly, its generator gone) is not in the diff; no
  other generated file is.
- **The tests really exercise the change, and none was weakened.** The test diff is additive (+179/-0); I
  checked every removed line of `serve/model_host.py`: the two removed lines are the old spill
  comprehension, replaced by the pairing loop. Against the pre-fix driver the spill comes back plain ints
  (`a13b49abf2`'s drain), so the driver test's `all(isinstance(t, LpToken))` (`serve/test_model_host.py:455`)
  fails, and the e2e tests lose the spill's entries - hundreds per cut, the report measured 652 of 2000 -
  and fail `ct - len(entries) <= 3` (`:2063`).
- **No paths outside the repo, no secrets**: no absolute path or secret-shaped string in any added line of
  the diff (grepped).
- **D-069 clean**: the diff makes no card decision of any kind.
- **One out-of-scope observation for the manager** (nothing owed by this branch): the QFN engine's own
  spill path carries no logprob handling at all - `serve/qfn_engine.py:2856-2862,3607`, and the file has no
  `LpToken`/`lp_attach` use - so a QFN answer asked for logprobs and cut under `SAGUARO_BATCH_WRAP_SPILL` /
  `collect_tail` may carry the same class of gap. This branch is the model host's (the plan names
  `serve/model_host.py` and `host_loop.cpp`; the 12-29 bug was measured on the model host).

## Plan conformance

| # | Plan item | Status |
|---|-----------|--------|
| 1 | Reproduce with the toy model, no GPU: pause a logprobs request, join the entries, compare with the text; say where the entries go (written ahead, or replayed after) | done - the reproduction ran as the plan words it (`scratch/repro_pause_lp.py:129-136` joins the entries and compares with the text; outputs in `scratch/repro_out*.txt`) and the answer is committed: the entries go for the tokens written AHEAD of the pause (the spill) - the drain took the queued `batch_token`s as plain ints and dropped the `blp` row before each (`REPORT:18-24`, carried by fix commit `6ccd544b6a`'s message). No dedicated commit for step 1 (nit N3). |
| 2 | Fix it at that place; the entries stay one per token, in order, none twice; `usage.completion_tokens` must match too: check it | done - `6ccd544b6a` (`serve/model_host.py:835-853`); one-per-token / in-order / none-twice asserted exactly against the toy oracle (`serve/test_model_host.py:455-467`); `completion_tokens` checked (`serve/test_model_host.py:2070,2080`; `serve/server.py:8442,8900`). |
| 3 | Test: pause early, late, twice; streaming and not; the joined entries equal the text | missing - early pause done (e2e `:2066` + driver early cut `:443`); twice done (e2e `:2074`); late: the driver's late cut (`:443`, read=50) but no controlled end-to-end late pause (the twice test's second cut is a real pause but its timing is incidental); streaming done (the event interface, `:1994-2007`); NOT STREAMING: no paused answer is answered whole - the new tests never go through HTTP (finding F2); "the joined entries equal the text" DEFERRED to the card (`REPORT:63-70`) - the toy cannot assert it (the byte vocabulary is fixed at 256, `app/model_host/tests/toy_family.hpp:42`; each high byte renders U+FFFD in an entry while the detokenizer combines them, and the held tail drops the last few - the repro's own joined-vs-text comparison fails on the toy even after the fix, `scratch/repro_out_1.txt`) (finding F1). |
| - | One commit per step (`PLAN:7`) | partial - step 2 (`6ccd544b6a`) and step 3 (`e87868826b`) each have a commit; step 1 is folded into the fix commit (nit N3); the report is its own commit (`7934be8476`). |
| - | `REPORT-pause-logprobs-145.md` (`PLAN:7`) | done - `7934be8476`, committed `-f` past the shared git-dir exclude (the standing pattern; nit N4 on repo_tidy). |

Rules checked: none touched (`plans/arch-next/SPEC-saguaro.md` absent, verified - `ls` fails); `ref/RULES.md`
checked instead: the 12-28 rule that task papers never go in the branch's tree (the report is committed `-f`
because the plan itself requires it - the standing pattern the manager's merge drops, nit N4), the 12-29 rule
that a system-dependent test patches or skips where it cannot run (the new tests skip without
`MODEL_HOST_TEST_TOY` / jinja2, `serve/test_model_host.py:1943-1944` - sound on any platform), and the
brief's D-069 (clean above). `tools/review_lint.py` run on this file: OK.

## FIX-FIRST findings (severity order)

- **F1 - the plan's step-3 assertion "the joined entries equal the text" is tested nowhere on the branch;
  it is deferred to the card run** (`REPORT:63-70`: "'Joined entries equal the text' is the Qwen4
  measurement, on the card"; `REPORT:57-60` lists it as a card-run requirement). The brief: any required
  item missing or deferred by the coder is FIX-FIRST, whatever the reason given. The reason is sound as
  far as it goes - I verified the toy cannot express the assertion (fixed 256-byte vocabulary,
  `app/model_host/tests/toy_family.hpp:42`; `ByteIdTokenizer`, `serve/model_host.py:195-228`; the re-decode
  `Detokenizer` combines valid UTF-8 and holds a trailing run, `serve/server.py:4196-4204`; the repro's own
  joined-vs-text comparison fails on the toy even after the fix) - but the deferral is the manager's to
  accept, not the coder's, and the ground (a real model on a card) is one the coder cannot fix: no GPU here,
  no real-tokenizer toy in the repo. **`BLOCKED.md` written and committed alongside this review**, naming
  it, with what would unblock it. The proxy coverage the branch does carry is real and strong (driver-exact
  rows against the oracle, e2e count within the held tail, `completion_tokens` matching) - the manager may
  well accept it and amend the plan; that is a scope decision, which is exactly what BLOCKED is for.
- **F2 - "streaming and not": no paused answer is answered whole.** The new tests drive `Service.run()`
  (the event interface, `serve/test_model_host.py:1994-2007`) only; neither `HostPauseLogprobsTest` case
  nor the driver test goes through HTTP, so a paused answer with `"stream": false` is untested. Risk is
  low - the entry attachment is mode-independent (`serve/server.py:8162-8176` runs inside `run()`, and both
  modes' chunk assembly is shared, `serve/server.py:9199-9208`) and the existing `test_logprobs_over_a_real_host`
  (`:1891`, green in my run) covers both HTTP modes for an unpaused answer - but the plan names the
  dimension and the brief does not read dimensions down. The coder can fix this: the module already has the
  HTTP harness (`HostServerTest`, `:1718`), as the streamed/non-streamed twins at `:1812,1850` show.

## Nits (none blocking)

- **N1 - the e2e held-tail bound is empirically flaky, and the report's rationale for it is wrong.**
  `assert_entries_kept` asserts `ct - len(entries) <= 3` (`serve/test_model_host.py:2063`) on the stated
  ground "a partial 4-byte sequence at most 3" (`:2060`, `REPORT:65-68`). That bound holds only for an
  incomplete VALID sequence: the re-decode `Detokenizer` (`serve/server.py:4196-4204`) also holds back
  trailing INVALID bytes - each a U+FFFD - so the held run is unbounded in principle. Measured
  (`scratch/review_tail_sim.py`, 20000 trials per length, the toy's greedy tokens are uniform bytes):
  2.90% of 2000-token answers and 2.62% of 6000-token ones end with a held run of 4 or more (max seen 12).
  Each e2e test has one answer, so a whole-module run has roughly a 5.5% chance of one spurious red - the
  bug this test guards loses hundreds, so the bound's purpose stands, but it will cry wolf. Fix: raise the
  bound to a safe empirical figure, or compute the held tail exactly - the `watched` wrapper
  (`serve/test_model_host.py:1980-1987`) sees every token the engine writes, so the test can replay the
  `Detokenizer` over them.
- **N2 - the report's skip attribution is off**: "the 24 skipped NemoChonk tests" (`REPORT:53-54,61`) -
  only 2 of the 24 are `HostNemoChonkTest`; 14 are `HostFakeCardsTest` (need `MODEL_HOST_TEST_FAKE` /
  `_FAKE_PACK` / `_NC_RUN`), 3 `HostGlimmerCardsTest` and 5 `HostGlimmerConfigTest` (need
  `MODEL_HOST_TEST_GLM_*`). The card list below names them correctly.
- **N3 - step 1 has no commit of its own** ("One commit per step", `PLAN:7`): the reproduction's artifact
  is a scratch script (untracked, as scratch files stay) and its finding is carried by the fix commit's
  message and the report. Substance done; the commit shape is not literally one-per-step.
- **N4 - `tools/test_repo_tidy.py` is red at the tip**: its regex (`tools/test_repo_tidy.py:12`) matches
  the tracked `REPORT-pause-logprobs-145.md`, the base's `REPORT-int-145-prep.md` and `REVIEW-RESULT.md`.
  The standing pattern - the plan requires the report, `ref/RULES.md` 12-28 says task papers never go in
  the tree, the manager's merge drops them; disclosed in the report (`REPORT:78-79`). Same treatment as
  int-145-prep's review N1; the manager's call at the merge.
- **N5 - the twice test's second cut is a race**: C starts 0.05 s after the resume
  (`serve/test_model_host.py:2048-2049`) and the test requires A still writing when it lands (`:2078`). At
  the toy's ~10k tok/s the window is ample (~0.5 s of writing left when C starts), but it is timing, and a
  loaded box could turn it red without anything being wrong.

## The card runs the manager still owes (none run here - no GPU of any kind)

1. **Qwen4 on the card - the plan's step-3 join property on a paused answer** (this is F1, the only place
   it can be measured): a low-priority answer a normal request pauses returns its full text with
   `logprobs.content` holding an entry for every token - the joined entries equal the text, as an unpaused
   answer's do (the 12-29 "6. Strawberry" gap filled, 5 of 5 paused answers), and `usage.completion_tokens`
   matches.
2. **The 24 skipped card tests of `serve.test_model_host.py` green on a card**: `HostNemoChonkTest` (2,
   `MODEL_HOST_TEST_BIN` / `_NC_PACK` / `_NC_RUN`), `HostFakeCardsTest` (14, `MODEL_HOST_TEST_FAKE` /
   `_FAKE_PACK` / `_NC_RUN`), `HostGlimmerCardsTest` + `HostGlimmerConfigTest` (8, `MODEL_HOST_TEST_GLM_*`).

## Disclosures

- I wrote `REVIEW-RESULT.md` and `BLOCKED.md` only (named paths, committed `-f` past the shared git-dir
  exclude, the standing pattern); no code, no test, no plan or report file was edited, and nothing else is
  committed. `scratch/` holds every log and the one script I wrote (`scratch/review_tail_sim.py`; the test
  log is `scratch/review_test_model_host.log`).
- No GPU of any kind at any point: no CUDA/HIP build (the branch changes no C++ - said so above), no GPU
  test binary, no engine start, no `nvidia-smi`/`rocm-smi` load. The plan's test module ran CPU-only on
  the toy host, one module, as instructed.
- Relative paths only (the sanctioned `/opt/llm/saguaro/.venv/bin/python` for Python); no `cd` out of the
  worktree, no `git stash`, no `pkill -f`/`pgrep -f`, no sub-agents, no questions asked; test modules one
  at a time; no `Co-Authored-By` / `Claude-Session` / `Assisted-by` lines; nothing pushed (the manager's
  job).