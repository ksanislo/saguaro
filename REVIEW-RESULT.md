# REVIEW-RESULT repeatable-env-nits

**Verdict: MERGE**

The review's four MERGE-WITH-NITS findings are applied correctly on top of the 1.3.4 merge (`ec20e9978`): three
fixed (steps 1, 2, 4), one correctly left as the review's own word directs (step 3, "noted only"). Both test
modules re-run CPU-only by me and pass (25/25 and 6/6), the feature-OFF paths are byte-identical, no
locks/threads/stdout concerns, the direct `serve/qfn_engine.py` edit is the right call for this tree (the
generator no longer exists), and the commits are named-path, no attribution lines. Nothing blocks the merge.

## Scope

`git diff ec20e9978..HEAD` - 4 files, +128/-3: `serve/qfn_engine.py` (one line),
`serve/test_qfn_repeatable.py` (+21), `serve/test_qfn_q36_config.py` (+16/-2), `REPORT-repeatable-env-nits.md`
(new). The plan applies the findings of review `e41a11493`, read from this worktree's git history
(`git show e41a11493:REVIEW-RESULT.md`); I read that review in full and checked each finding's disposition
against it. Commits: `eb4fd4e2e` (step 1), `f58820640` (step 2), `c996b5f47` (step 4), `4582bb764` (the report).

## Findings

### The four nits - dispositions all correct

1. **Nit 1 - the `\d` vs `atoi` Unicode gap (fixed).** `serve/qfn_engine.py:3845` now carries `re.ASCII`, so
   `\d` is `[0-9]` and `\s` ASCII whitespace - exactly C's `atoi` rule
   (`engines/qfn/include/strata/program/repeatable.hpp:104`: `std::atoi(value) != 0`; atoi skips ASCII whitespace
   only and stops at the first non-ASCII digit). Confirmed by direct call: the old regex matches a fullwidth "１"
   (serve would read it on where the engine reads off), the new one does not; `repeatable_env_on("１")` False,
   `"1"`/`" 1"` True, `"0"` False - the report's own direct-check values. `re.ASCII` also narrows `\s`, the more
   faithful reading (atoi's `isspace` is ASCII). The pin (`serve/test_qfn_repeatable.py:100`) fails against the
   old regex - mechanism confirmed - so the test really exercises the change. Blast radius contained:
   `repeatable_env_on` is called only from `repeatable_on` (`serve/qfn_engine.py:3859`) and the tests, and
   `int(m.group())` at `:3846` is now guaranteed ASCII.
2. **Nit 2 - the two consistent-but-untested entry-point combos (fixed).**
   `serve/test_qfn_repeatable.py:124-132` pins config-true + `SAGUARO_REPEATABLE=0` (the flag wins:
   `engines/qfn/src/program/generate.cpp:3951` reads the env only when `!o.repeatable` - verified; the config key
   becomes the flag at `serve/qfn_engine.py:3871-3873`), and `:134-142` pins config-false + env-1 (the engine
   reads its own environment anyway: `child_env` fills from `os.environ` at `serve/qfn_engine.py:4284`, the
   config's env over it at `:4293-4294` - verified). Both assert the real return (`["--repeatable"]`) and the
   real start-up message (`'"repeatable": true'` at `serve/qfn_engine.py:3872`, `"SAGUARO_REPEATABLE"` at
   `:3875`), so they pin behaviour, not just the call. Both pass.
3. **Nit 3 - `REPEATABLE_PREFILL` duplicates the engine's 2048 (correctly left alone).** The review says "noted
   only - the comment is the right mitigation for a testing-mode constant". The comment
   (`serve/qfn_engine.py:3881-3882`) points at the engine's "nothing to lend" fallback - verified at
   `generate.cpp:3961-3964` (`o.prefill_chunk = 2048` at `:3963`) - and the constant is asserted against in the
   sanitize tests (`serve/test_qfn_repeatable.py:212-219`). Recording rather than changing matches the review's
   own word; the report's trail is complete.
4. **Nit 4 - `test_qfn_q36_config` did not isolate the env switch (fixed).** The new `CleanRepeatableEnv` base
   (`serve/test_qfn_q36_config.py:22-30`) pops `SAGUARO_REPEATABLE` under a `mock.patch.dict` - the same shape as
   `serve/test_qfn_repeatable.py:81-85` - and both classes inherit it (`:33`, `:59`). The failure mechanism is
   real and confirmed by direct call: with the switch set in the shell, `parallel_args` returns `[]` under the
   mode (`serve/qfn_engine.py:3937-3943`) and the module's `a.index("--batch")` assertion
   (`serve/test_qfn_q36_config.py:36`) would raise. Proven end-to-end: the report's gitignored scratch driver
   (`scratch/run_q36_cpu.py`, pins `drafting_card_class` to "other" so no `nvidia-smi`) sets
   `SAGUARO_REPEATABLE=1` in the process environment and the module passes 6/6 - the isolation closes the nit.

### Observations (non-blocking, all disclosed by the report)

1. `_leading_int` (`serve/qfn_engine.py:3927-3930`) keeps the non-ASCII `\d` - the same pathological gap nit 1
   closed for `repeatable_env_on`. The review named only `repeatable_env_on`, and leaving it is sound: the
   values `_leading_int` reads are `--batch`/`--slots` arguments, and under the mode the engine pins batch 0
   anyway (`apply_repeatable`, called at `generate.cpp:3953`), so even the pathological divergence has no
   outcome difference (serve would drop a flag the engine's atoi reads as 0 and would accept). A one-token
   `re.ASCII` if the manager ever wants symmetry.
2. A plain (unpinned) run of `serve.test_qfn_q36_config` still queries `nvidia-smi` through `drafting_card_class`
   (`serve/qfn_engine.py:3789`) - pre-existing, disclosed, not asked of the plan. The repeatable module stays
   CPU-clean because `setUpModule` pins the card class (`serve/test_qfn_repeatable.py:15-21`) and
   `SUGGESTED["other"]` picks mtp (`engines/qfn/strata_control/drafting.py:55`), so the drafting block
   (`serve/qfn_engine.py:3789-3791`) is skipped - verified by reading; both my re-runs queried no GPU.
3. The original review's LOW finding (setup-written `--expert-profile-save` / `--prefill-pipe auto[:N]` still
   not starting under the mode) is a disclosed scope gap - the engine refuses by design, `repeatable_sanitize`
   leaves it - and its citation nit pointed at `REPORT-int134b-repeatable-env.md`, which is not in this tree
   (dropped by `6138a04be`, verified), so there was nothing in-repo to correct. The report handles both right.

## Checks (file:line where it matters)

- **Correctness**: every engine-side citation the report makes checks out in this tree - `repeatable.hpp:104`
  (atoi rule), `generate.cpp:3951` (flag over env), `generate.cpp:3961-3964` (the 2048 fallback),
  `drafting.py:55` (`SUGGESTED["other"]` = mtp). The step-2 tests' `child_env` claims verified at
  `serve/qfn_engine.py:4284, 4293-4294`.
- **Feature OFF unchanged**: the only production change is the regex flag at `serve/qfn_engine.py:3845`;
  `repeatable_env_on` returns the same value for every realistic input (`None`'s fast path `:3843-3844`
  untouched; `""`/`"0"`/`"abc"`/ASCII digits match as before), and the OFF branches (`repeatable_sanitize`'s
  pass-through `:3893-3894`, `repeatable_args`'s `[]` `:3877-3878`, `parallel_args` `:3944+`) are untouched.
  The two test files are test-only. Byte-identical OFF paths, read through.
- **Locks / threads / stdout**: no new locks, no new threads, no new production prints in the diff (the changed
  line adds a comment only). The tests' `redirect_stdout` buffers are per-test, single-threaded; no interleaving
  risk; no nested acquire anywhere.
- **The generated-file rule**: the direct edit of `serve/qfn_engine.py` is correct for this tree - the file's
  header says "This file is the source: edit it directly" (`serve/qfn_engine.py:3`), and neither
  `tools/saguaro/extract_qfn_engine.py` nor `engines/qfn/serve/server.py` exists (checked; `3b064de7d` deleted
  both, as the original review `e41a11493` recorded). The generator recipe is stale here; house precedent stands.
- **Tests really exercise the change**: re-ran both modules CPU-only (`TMPDIR=scratch/tmp`,
  `CUDA_VISIBLE_DEVICES=`, the venv python, one at a time): `serve.test_qfn_repeatable` **25 tests, OK** (the
  review's 23 + step 2's 2 - the count matches the report); `serve.test_qfn_q36_config` through the scratch
  driver with the switch set in the shell **6 tests, OK**. The step-1 pin fails on the old regex (mechanism
  confirmed), the step-4 isolation is proven by the dirty-shell driver run, and the step-2 tests assert the real
  outputs of the changed paths.
- **No paths outside the repo, no secrets**: the diff touches `serve/*.py` and the report only; the report cites
  commit hashes and repo-relative paths; the scratch driver is gitignored (`git check-ignore` confirms) and
  uncommitted; the working tree is clean.
- **Commit hygiene**: each commit carries exactly its named paths (`eb4fd4e2e`: the two serve files;
  `f58820640`: the repeatable test; `c996b5f47`: the q36 test; `4582bb764`: the report), single author, no
  attribution lines (grepped the range's `%B`), no `git add -A` artifacts.
- **Report accuracy**: spot-checked every verifiable claim - both test counts and results (re-ran), the line
  references (`serve/qfn_engine.py:3845`, `:3881-3882`, `:3927-3930`, `:3937`;
  `serve/test_qfn_repeatable.py:15-21`), the engine citations above, and the absent
  `REPORT-int134b-repeatable-env.md`. Nothing overstated.

## GPU tests left to the manager

None required - the original review says so ("the fix is serve-side argument building, verified on the CPU") and
nothing in this diff touches a GPU; my re-runs queried no GPU (`nvidia-smi` never called - the card class is
pinned in both runs). The review's optional on-card confirmation still stands: both entry points (the config's
`"repeatable": true` and `SAGUARO_REPEATABLE=1`) start the engine in the repeatable mode (serve passes neither
the refused `--batch`/`--adapt-every` nor an auto `--prefill`), and the same prompt gives the same tokens on
every start; a plain (unpinned) `serve.test_qfn_q36_config` run on a card machine would also confirm the
module's pre-existing `nvidia-smi` lookup.