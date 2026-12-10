# REPORT - gh7-ernie-quant-choices (issue #7: setup rejects `--ds4-quant ernie-m`)

Plan: `PLAN-gh7-ernie-quant-choices.md`, base `saguaro/release/1.3.5` + `39e2655b4f` (1.3.6-dev). Branch
`saguaro/q1-gh7-ernie-quant-choices`. Issue: `gh issue view 7 -R ksanislo/saguaro` - on 1.3.4,
`./saguaro.sh --setup --model ERNIE-5.5-Flash --ds4-quant ernie-m ...` stopped at the parser ("invalid choice:
'ernie-m'"); the reporter's one-line fix (add `list(ERNIE_QUANTS) + [ERNIE_ALIAS]` to the choices) let setup
finish and ERNIE-5.5-Flash Maya-M serve normally on their 2x P40 host.

## What changed

**Step 1 (`62a36fee9d`) - the fix, `saguaro.py` (1 + 2 lines).** `main()`'s `--ds4-quant` choices were
`list(DS4_QUANTS) + [DS4_ABL_ALIAS]`, without ERNIE's - though `ERNIE_QUANTS` / `ERNIE_ALIAS` exist (saguaro.py:662-663),
`choose_ernie_quant` reads them (saguaro.py:9168-9173), `set_up_ds4` branches on them (saguaro.py:9059), `model_option`
checks them (saguaro.py:14181-14188) and the `--model` help already pointed at `--ds4-quant ernie-xs / ernie-s / ernie-m`
(saguaro.py:14462-14463); docs/MODELS.md:44 names them too. The reporter's one line verbatim:
`choices=list(DS4_QUANTS) + [DS4_ABL_ALIAS] + list(ERNIE_QUANTS) + [ERNIE_ALIAS]` (saguaro.py:14480). Plus one
disclosed addition beyond the literal fix: the option's help now names the values it takes
(`ernie-xs / ernie-s / ernie-m = ERNIE-5.5-Flash's Maya quants on the same engine (docs/ERNIE55.md), ernie = the size
this PC's memory holds` - the alias's rule is `choose_ernie_quant`'s own); trim it if the review wants the strict
minimal fix. The `--ds4-quant` line in docs/SETUP.md's options table was left as it is (open question 1).

**Step 2 (`06084ce6b6`, `80c8495e82`) - the tests, `tools/test_setup_quant_choices.py` (new, 126 lines).** The parser
is `main()`'s own (built inline, saguaro.py:14435-14656), so the module runs `main()` with `--help` appended: argparse
validates a choice as it meets it, so a refused value exits 2 at the parse and an accepted one prints the help and
exits 0 - nothing past the parse runs (no setup, no PC check, no GPU, no network; `stop_signals` patched so the test
process keeps its handlers). Coverage:

- `--ds4-quant`: all 21 documented values accepted - `DS4_QUANTS`' sixteen keys (docs/SETUP.md:361's row and the
  option's help), `abliterated`, and ERNIE's four (`ernie-xs` / `ernie-s` / `ernie-m` - docs/ERNIE55.md's model on
  saguaro-ds4, docs/MODELS.md:44, `choose_ernie_quant`'s docstring; and `ernie`, the alias); the reporter's exact
  command line parses; five values no doc names are refused (exit 2); and the refusal's choose-from list is exactly
  the documented set in both directions (the message's shape parsed for 3.12's quoted and 3.13's bare tokens - CI is
  on 3.12, this box on 3.13.5).
- The other `--*-quant` options, the plan's check, the same way: `--mm3-quant` (5 values: `exl3`, `maya-xs`, `maya-s`,
  `gguf-xs`, `gguf-s` - docs/SETUP.md:365), `--ik2-quant` (4: `ud-q4_k_xl`, `strata-sq-20`, `strata-sq-15`,
  `strata-sq-10` - docs/SETUP.md:362), `--hy4-quant` (4: `maya-s`, `maya-xs`, `maya-m`, `maya-l` -
  docs/SETUP.md:364) - every documented value in, a bogus one out and the refusal's list exact for each;
  `--qwen4-quant` takes any quant's name by design (no choices; docs/SETUP.md:363) - three names parse. Audit result:
  `--ds4-quant` was the only option whose choices left a documented family out; the other three were already complete.

The module catches the bug: with the step-1 fix reverted it fails 6 of 8 (the `ernie-*` acceptance subtests, the
issue's command line, the exact-set test, the help-independent refusals pass), with it restored 8/8 OK.

**Step 3 (`cfee51a17b`) - `CHANGELOG.md`, one line** under the first `### Saguaro 1.3.6 (unreleased)` heading (next to
the vram-reserve fix), crediting issue #7 and the reporter's one-line fix.

## Files

- `saguaro.py` - the choices line (14480) + the help clause (14491-14492). Nothing else; `serve/qfn_engine.py`
  untouched (the generated-file rule not engaged).
- `tools/test_setup_quant_choices.py` - new (126 lines, trailing newline per the house's L-5).
- `CHANGELOG.md` - one bullet.

Branch total: 3 files, +130 / -2 over the base. No `scratch/` files were needed (verification ran in-process and via
heredocs; nothing was written outside the worktree).

## Tests run (CPU only, one at a time, as the plan names)

- `python -m unittest tools.test_setup_quant_choices -v` - the plan's parser unit tests: **8/8 OK** on the final
  tree (0.8 s). Run three times: after step 2 (8/8), against the reverted fix (6 of 8 fail - the bug is caught), and
  on the final tree after the newline commit (8/8).
- No other test module was run: the plan names none (the fix is one choices line + a help clause; no existing module
  asserts the `--ds4-quant` choices or help text - checked by grep over `tools/test_*.py`), and the brief allows only
  plan-named modules. CI's `unittest discover -s tools -p "test_*.py"` (.github/workflows/tests.yml:109) picks the
  new module up automatically; the manager may also want `tools.test_setup_ds4` and `tools.test_models_doc` in the
  merge run (both import `saguaro` and read the DS4 tables / MODELS.md, neither touched by this branch).

## GPU tests for the manager

**None owed.** The change is a CLI parser choices line and a help string: no engine, no CUDA/HIP code, no build, no
serving path. The end-to-end check the issue needed (setup completes, ERNIE-5.5-Flash Maya-M loads and serves) was
already run by the reporter on their 2x P40 host with the same one-line fix. Nothing here was run on a GPU.

## Open questions

1. **docs/SETUP.md's `--ds4-quant` row (line 361) still does not list the ernie-* values** - they are documented on
   the ERNIE row of docs/MODELS.md:44 and (by the model) in docs/ERNIE55.md, and the plan used the docs as the source
   of the values, not a thing to change. The manager may want the row to name them as the parser now does.
2. **The CHANGELOG carries two `### Saguaro 1.3.6 (unreleased)` headings** on this base (`39e2655b4f` added the
   section; the second is empty). The new line went under the first, with the existing unreleased entry; the duplicate
   was left alone as out of scope.
3. **The issue affects `main` too** (the reporter: the same choices line about line 13351 there) and they offered a PR
   from a `main` branch. This branch fixes dev/1.3.6 (base release/1.3.5); if `main` still needs it, the one-liner
   cherry-picks. Closing issue #7 with credit to the reporter is the manager's at merge.
4. The help-text clause (step 1) is disclosed above as the one addition beyond the reporter's literal fix; it is
   user-facing text only, pinned by no test.
