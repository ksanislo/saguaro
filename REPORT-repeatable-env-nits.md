# REPORT-repeatable-env-nits

The plan: apply the MERGE-WITH-NITS findings of int134b-repeatable-env's review (REVIEW-RESULT.md, commit
`e41a11493` on branch `saguaro/q1-int134b-repeatable-env` - read from this worktree's git history, no path outside
it touched) on top of the 1.3.4 merge (`ec20e9978`). The fix itself shipped; only the review's nits were owed.
All four are serve-side Python; the engine is untouched. No GPU anything: no CUDA/HIP binary, no engine, no server,
no `nvidia-smi` (the one module that queries it was run with the card class pinned, as `test_qfn_repeatable` does).

## What changed (three commits, named paths, no attribution lines)

### Step 1 - review NIT 1: the `\d` vs `atoi` Unicode gap (`eb4fd4e2e`)

- `serve/qfn_engine.py` - `repeatable_env_on`'s regex now carries `re.ASCII` (serve/qfn_engine.py:3845), so `\d`
  matches ASCII digits only: a fullwidth "１" reads off here, exactly as C's `atoi` reads it off
  (`engines/qfn/include/strata/program/repeatable.hpp:104`'s rule the function pins). `re.ASCII` also narrows `\s`
  to ASCII whitespace, which is the more faithful reading too (atoi skips ASCII whitespace only).
- `serve/test_qfn_repeatable.py` - `test_env_rule_matches_the_engine` gains the pin:
  `repeatable_env_on("１")` is False.

### Step 2 - review NIT 2: the two consistent-but-untested entry-point combos (`f58820640`)

Two tests in `RepeatableEnvSwitch` (`serve/test_qfn_repeatable.py`), pinning behaviour the review verified by
construction:

- config `"repeatable": true` with `SAGUARO_REPEATABLE=0` still runs the mode - the engine reads the env only when
  the `--repeatable` flag is absent (`generate.cpp:3951`) and the flag is what the config key becomes
  (`repeatable_args`); pinned through `repeatable_on` and `repeatable_args` (the config-key message said).
- config `"repeatable": false` with `SAGUARO_REPEATABLE=1` still runs the mode - the engine turns it on from its own
  environment anyway (`child_env` fills it from `os.environ`); pinned through `repeatable_on` and `repeatable_args`
  (the env message said).

### Step 3 - review NIT 3: `REPEATABLE_PREFILL` duplicates the engine's 2048 - NO CHANGE (by the review's own word)

The review says "noted only - the comment is the right mitigation for a testing-mode constant". The comment at
`serve/qfn_engine.py:3881-3882` already points at the engine's fallback (`generate.cpp`'s "nothing to lend" 2048),
and `REPEATABLE_PREFILL` is asserted against in the sanitize tests. Left as is; recorded here so the trail is complete.

### Step 4 - review NIT 4: `test_qfn_q36_config` did not isolate the env switch (`c996b5f47`)

- `serve/test_qfn_q36_config.py` - new `CleanRepeatableEnv(unittest.TestCase)` base whose `setUp` patches
  `os.environ` and pops `SAGUARO_REPEATABLE` (the same shape `test_qfn_repeatable.py`'s setUps use); both
  `Q36Config` and `Qwen4SplitConfig` inherit it. The review's "one-line `setUp` pop would close it" - with the
  switch set in the shell, `parallel_args` returns `[]` under the mode (`serve/qfn_engine.py:3937`'s
  `repeatable_on` gate, mechanism confirmed with a direct call) and the module's `a.index("--batch")` assertions
  would raise.

## Tests run (CPU-only, one module at a time, venv python, `TMPDIR=scratch/tmp`, `CUDA_VISIBLE_DEVICES=`)

- `serve.test_qfn_repeatable` (the review-named module, run twice - after step 2 and again at the end):
  **25 tests, OK** (the review's 23 + step 2's 2). No GPU queried: `setUpModule` pins `drafting_card_class` to
  `"other"` (`serve/test_qfn_repeatable.py:15-21`), `SUGGESTED["other"]` picks mtp, so `engine_args`' drafting
  block is skipped and `nvidia-smi` is never called; `StrataEngine` is lazy.
- `serve.test_qfn_q36_config` - the review did not run it (it was never CPU-clean: `engine_args` reaches
  `drafting_card_class` -> `nvidia-smi`), so I ran it through a scratch driver `scratch/run_q36_cpu.py` (gitignored)
  that pins `drafting_card_class` to `"other"` the same way and sets `SAGUARO_REPEATABLE=1` in the process
  environment to prove step 4's isolation closes nit 4: **6 tests, OK**. Without the pin a plain
  `python -m unittest serve.test_qfn_q36_config` would still query `nvidia-smi` (pre-existing, disclosed by the
  review; making the module CPU-clean on its own was not asked).
- `python -m py_compile serve/test_qfn_q36_config.py` - clean.
- Direct check of step 1 before committing: `repeatable_env_on("１")` False, `" 1"`/`"1"` True, `"0"` False.

## Open questions / observations (nothing blocking)

1. `_leading_int` (`serve/qfn_engine.py:3927-3930`) uses the same `\s*[+-]?\d+` atoi regex **without** `re.ASCII` -
   the identical pathological gap as nit 1. The review named only `repeatable_env_on` (the values `_leading_int`
   reads are `--batch`/`--slots` arguments, which in practice come from serve's own config building), so I left it
   unchanged rather than widen the diff past the review's findings; a one-token change if the manager wants
   symmetry.
2. The review's LOW finding (a setup config carrying `--expert-profile-save` or `--prefill-pipe auto[:N]` still does
   not start under the mode - the engine refuses, `repeatable_sanitize` leaves it) is a disclosed scope gap, "the
   engine untouched" being bl33's design; no action asked, none taken. Its citation nit pointed at note 2 of
   `REPORT-int134b-repeatable-env.md` - that file is not in this tree (the task's report files were dropped,
   `6138a04be`), so there was nothing in-repo to correct.
3. The doc gates (`tools/test_settings_doc.py`, `tools/test_tuning_doc.py`) were not run: no doc changed (the
   review verified the shipped docs by reading, and `SAGUARO_REPEATABLE` is not in `ENGINE_CHECKED`), and the plan
   names no doc module.

## GPU tests left to the manager

None required - the review says so ("the fix is serve-side argument building, verified on the CPU"), and nothing
here touches a GPU. The review's optional on-card confirmation stands: both entry points (the config's
`"repeatable": true` and `SAGUARO_REPEATABLE=1`) start the engine in the repeatable mode (serve no longer passes
the refused `--batch` / `--adapt-every`; the auto `--prefill` is the fixed 2048), and the same prompt gives the
same tokens on every start. A plain (unpinned) run of `serve.test_qfn_q36_config` on a card machine would also be
a free confirmation that the module's pre-existing `nvidia-smi` lookup still works.

## Files

- `serve/qfn_engine.py` (step 1)
- `serve/test_qfn_repeatable.py` (steps 1-2)
- `serve/test_qfn_q36_config.py` (step 4)
- `scratch/run_q36_cpu.py` (gitignored verification driver, not committed)