# REVIEW-RESULT-bl33-qfn-repeatable-l1 - review of `git diff 79b80da94..HEAD` (commits 0643d4734..7aa4de588) against PLAN/REPORT-bl33-qfn-repeatable-l1.md

**Verdict: MERGE-WITH-NITS.** No correctness bug found that blocks the merge. The one substantive finding (M1) is a
residual run-to-run-varying PCIe policy under `--repeatable` in configurations the plan did not name (layer split,
`SAGUARO_PCIE_BALANCE`); it does not contradict the plan's literal scope and its token impact is exactly what the
manager's card step will confirm. Everything else is cosmetic. The report's file:line citations all check out, its
deviations are real and properly disclosed, and every CPU test the plan names passes (re-run here).

## What I ran (CPU-only; no GPU touched)

- `repeatable_test`: rebuilt fresh from source (`g++ -std=c++20 -Wall -Wextra -I engines/qfn/include`) - ok; and
  through the real CMake path (`ctest -R ^repeatable_test$` in the existing test build): `Test #55 ... Passed`.
- `python -m unittest tools.test_repeatable_switches` - 5/5 ok. Independently confirmed the counts (659 read = 40
  REVIEW + 619 NEUTRAL) and the READ regex's coverage: it captures all 623 literal `getenv("SAGUARO_*")` reads in
  `engines/qfn/src` plus 36 reads through env-named helpers; no literal read is missed.
- `python -m unittest serve.test_qfn_repeatable` - 7/7 ok; neighbours `serve.test_qfn_pool_cores` +
  `serve.test_exit_save` - 15/15 ok; `tools.test_settings_doc` + `tools.test_tuning_doc` - 8/8 ok.
- `engines/qfn/src/program/generate.cpp`: `-fsyntax-only` (CUDA toolkit headers, `-DSTRATA_VERSION=0.1.49.2`) -
  clean; preprocessor check - all 9 `strata::program::repeatable()` gates in generate.cpp survive preprocessing
  (the `SAGUARO_ROUTE_RESIDENT_MTP` gate at generate.cpp:10628 is not behind any false `#if`, as the report claims).
- No CUDA/HIP binary was executed and no engine was started (the full-build claim rests on the coder's build; the
  binary `scratch/build-bl33-cuda/qfn/saguaro-qfn` is present, unstamped by me).

## Checks the brief asked for

- **Correctness.** `apply_repeatable` (generate.cpp:978) maps all 16 view fields in and writes back exactly the 13
  `apply()` mutates (the three it does not - `adapt_every_given`, `prefill_chunk`, `prefill_pipe` - are indeed left
  untouched by the decision; repeatable.hpp:56). Refusal order matches the plan's enumeration; a refusal exits 2
  before any engine work. Placement holds: the call at generate.cpp:3917-3925 is before the `prefill_auto` block
  (3927), the dflash2 warm-up (3987, gated `adapt_every > 0` - sees the pinned 0) and the PCIe default block (4337,
  gated `pcie_frac < 0` - sees the pinned 0). A bare `--prefill auto` sets `prefill_auto_bare` only as a sub-case of
  `prefill_auto = true` (generate.cpp:3292,3307), so the refusal has no auto-form leak. Every turbo drop/skip use
  goes through the gated accessors (generate.cpp:14566,16449,18972,24236,25671). The `static const` env lambdas are
  all first evaluated after the flag is set (first call site generate.cpp:6395 > 3917), so their cached values see
  the mode. `state()` (repeatable.hpp:96) is a magic static - set once in main before threads start.
- **Feature OFF unchanged.** Every gate is `if (repeatable()) return ...` at the lambda head (generate.cpp:258,274,
  1372,2133,2148,19009) or an `&&`-guard (10628); `apply_repeatable` returns "" when the mode is off; the serve
  helpers return `[]` unless `"repeatable": true` (qfn_engine.py:3839,3849). The only always-on changes are the
  additive `--repeatable` usage row and `/health`'s new `"repeatable"` key - both required by the plan. The
  `--batch-groups` usage line's *string content* is unchanged (source-only whitespace, see N3).
- **Locks/threads/stdout.** No new locks, no nested acquire. New `static bool said` flags (generate.cpp:1382,1415)
  are non-atomic but follow the pre-existing pattern in the same functions; benign. New prints are single
  `print(..., flush=True)` / single `fprintf` calls - no new interleaving hazard.
- **Generated file.** The plan's recipe is stale and the report says so: `3b064de7d` (an ancestor of HEAD, after the
  plan's base `787351163`) deleted `engines/qfn/serve/` and `tools/saguaro/extract_qfn_engine.py`;
  `serve/qfn_engine.py:3` says "This file is the source: edit it directly." Editing it directly is correct; the
  `/health` edit went to `serve/server.py`, which still exists (server.py:4013, served at 9296).
- **Tests exercise the change.** The unit test drives the real decision function (overrides, every refusal naming
  its flag, refusal-untouched field by field, fixed order, env rule); the serve test covers the config forms, the
  args and the carried state; the switch-list test gates classification both ways. Gap: nothing on CPU exercises
  the `Options`<->view mapping or the engine's gate wiring - only the manager's card step can (see G3). The mapping
  I verified by hand, field by field.
- **No paths outside the repo, no secrets.** The diff's only out-of-worktree path mention is the report's own
  disclosure that DESIGN.md was unreadable. The tool's test reads only `engines/qfn/src` via `Path(__file__)`.

## Findings

### M1 (medium) - the mode's "no PCIe reads" claim does not hold under `--layer-split` or `SAGUARO_PCIE_BALANCE=1`
`pcie_given` is computed at generate.cpp:3725 from the *pre-pin* `o.pcie_frac` (always false under the mode, since an
explicit `--pcie-frac` is refused). After `apply_repeatable` pins `pcie_frac = 0.0`, two probe paths still consult
the stale `pcie_given` and remain live:
- the per-stage layer-split PCIe probe (generate.cpp:5235-5241, `if (!pcie_given && native_pack)`) sets each stage's
  `st.pcie_frac` from the measured H2D bandwidth - a run-to-run-varying number - which feeds
  `split_drive.pcie_num[st]` (generate.cpp:10963);
- `SAGUARO_PCIE_BALANCE=1` (generate.cpp:4385-4389, in the NEUTRAL list) enables measured-cost per-layer PCIe
  counts under the mode.
Under the mode's own premise (expert placement does not change tokens - the reason pinning `pcie_frac = 0` is safe)
these cannot break repeatability, only performance determinism; if that premise is false anywhere, layer-split +
`--repeatable` is not repeatable. Either way the usage text's "no PCIe reads" (generate.cpp:1165), the SETTINGS.md
row and the TUNING.md section are inaccurate for those configurations. The plan named only "pcie_frac = 0 / PcieAuto
off", which is implemented literally, so this is not a plan violation - but it should be gated (add `!repeatable()`
to both conditions) or documented (the mode does not claim layer-split repeatability) before anyone relies on the
mode with a layer split. The card step (G2/G3) is where the token question gets answered.

### Nits
- **N1** - proof-line spelling: the plan (PLAN-bl33-qfn-repeatable-l1.md:14) says `saguaro: repeatable (level 1): ...`;
  the engine prints `saguaro generate: --repeatable (level 1): ...` (generate.cpp:3922). The report calls its own
  line "the plan's spelling" (REPORT:73), which overstates it; the difference is visible either way and matches the
  tree's other load lines. Cosmetic.
- **N2** - three new files lack a trailing newline: `engines/qfn/include/strata/program/repeatable.hpp` (end),
  `engines/qfn/src/program/repeatable_test.cpp` (end), `serve/test_qfn_repeatable.py` (end). The tree's convention
  is a final newline.
- **N3** - unrelated whitespace change: the `--batch-groups G` usage line's C++ source line gained one leading space
  (generate.cpp:1164); the printed string is unchanged. Diffs noise.
- **N4** - `tools/test_repeatable_switches.py`: the NEUTRAL list's indentation is inconsistent (every 4th entry has
  7 leading spaces instead of 4, e.g. lines 76, 79, 82 ... 694). Cosmetic.
- **N5** - REPORT:12-13 says the config message is "said once": `repeatable_args` prints on every `engine_args`
  call (serve/qfn_engine.py:3826,3840), so the line repeats on every engine restart after a crash. Harmless, but
  "once per start" would be exact.

## GPU tests left to the manager (none run here)

- **G1** - the plan's card step, unchanged: two loads of the same greedy prompt in the mode on one T4 and the P40
  (rp1's arms), token ids compared; cost vs normal solo decode, clock-locked.
- **G2** - on-card mode behaviour: `--repeatable` proof line printed; `SAGUARO_REPEATABLE=1` equivalent; each
  refused setting (`--adapt-every 8`, `--adapt-async 1`, `--expert-profile-save f`, `--pcie-frac 0.25`,
  `--prefill auto`, `--prefill-pipe auto`, `--batch 4`) exits 2 naming it; server with `"repeatable": true` passes
  `--repeatable`, drops `"parallel"`, and `/health` reports `capabilities.repeatable: true`.
- **G3** - the M1 configurations under the mode: a `--layer-split` run (and one with `SAGUARO_PCIE_BALANCE=1`) with
  two loads each - if token ids ever differ across starts, M1 is a real repeatability hole, not just a doc issue.

## Confirmed deviations (REPORT §7) - all real, all disclosed

DESIGN.md not in the worktree or history (proceeding from the plan's enumeration is the only option under the owner
rule); `serve/qfn_engine.py` is the source since `3b064de7d`; `tools/build.py` has no `--geo`; `docs/DETAILS.md`
was deleted (`a7095249f`), so the paragraph went to TUNING.md (its section 6 anchor and both cross-links resolve);
the plan's base moved (`79b80da94` vs `787351163`); the unit test shipped with step 1. The doc anchors in
SETTINGS.md/TUNING.md were checked against the actual headings and resolve.