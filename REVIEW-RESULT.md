# Review: gate-only-142

MERGE-WITH-NITS

Rules checked: none touched

## Plan conformance

- Plan item 1, `--only` / `--skip-steps` (names checked, gate order kept, `--only soak`/`load` on a non-rc ref): done, commit f4d37ccd16 (`tools/release_gate.py:563-634`, `tools/release_gate.py:657-661`, `tools/release_gate.py:2206-2209`).
- Plan item 1, a `--only` run recorded partial and never release-ready by itself; passes of the same commit from several runs add up: done, commit f4d37ccd16 (`tools/release_gate.py:2625-2655`, `tools/release_gate.py:2736-2741`, `tools/release_gate.py:2789-2796`, `tools/release_gate.py:2884-2885`, `tools/release_gate.py:2954-2955`).
- Plan item 2, step script removes `/tmp/<host>.hold` only when this run created it: done, commit d004bd79e1 (`tools/release_gate.py:826-850`, `tools/release_gate.py:799-819`).
- Plan item 2, same for the P3 exit tool and Paul's hold: done, commit d004bd79e1 (`tools/release_gate.py:2892-2901`, `tools/p3_exit.py:1013-1022`, `tools/nemochonk/nc_cards.py:639-648`, shared helpers `tools/release_gate.py:320-334`); nc_cards/p3_exit inherit the mangonel/mortar fix via `RG._hold_block` / `RG._restore_block`.
- Do not change what a step tests: done. Default (no `--only`/`--skip-steps`) step names are identical for every host/ref checked against the base commit, and the only script diffs are the mangonel/mortar hold blocks.
- CPU tests that fail without the change: done (new `OnlySkipSteps` + hold tests; counts verified below).
- Finish with `REPORT-gate-only-142.md` (20 lines): done, 17 lines, commit 18d2105921.
- Push step: none in the plan; commits are on the local branch for the manager to push.

## Verification run by the reviewer (CPU only, one module at a time)

- `tools.test_release_gate`: 235 tests OK.
- `tools.test_p3_exit`: 96 tests OK.
- `tools/nemochonk/nc_cards.py`: `py_compile` only (its test module is not named by the plan).
- Python-only change: no HIP/CUDA part, so no HIP syntax check or CUDA build applies.
- No GPU tests run. Left to the manager: `--only soak` on a commit on a card host; a pre-existing `/tmp/<host>.hold` surviving a live step; the full gate after the change.

## Findings

- Minor (nit): the hold take is check-then-touch, not atomic — two runs starting together can both see the file absent, both set `GATE_HOLD_OWNED=1` / report `created`, and the first to finish removes the other's hold (`tools/release_gate.py:844-850`, `tools/release_gate.py:320-334`). This still fixes the reported single-run case; an atomic create (`noclobber` redirect) would close the race.
- Minor (nit): `tools/nemochonk/nc_cards.py:641-648` Paul-hold change has no test exercising a pre-existing hold (the identical pattern is tested for `release_gate` and `p3_exit`); only `py_compile` was run there.
- Minor (nit): a `--only` naming every step of a full gate is recorded `partial: True` on its row but `latest_by_host` clears it once the union covers a full gate (`tools/release_gate.py:2649-2651`). Safe — every step did run and pass — but it makes "a `--only` run never makes a version release-ready by itself" depend on the union, not the flag.
- Minor (nit): stale dry-run wording still says Paul's hold is "touched and removed around each of them" (`tools/release_gate.py:3122-3124`).
- No correctness bug, lock/threads/stdout, generated-file, secret, out-of-repo-path, or D-069 finding. Existing hold assertions were updated for the new script, not weakened.

## GPU tests left to the manager

- `--only soak` on a commit on a card host.
- A pre-existing `/tmp/<host>.hold` surviving a live step.
- The full gate after the change.
