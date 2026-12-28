# FIX-REPORT-ling-joined-144

Fixes for REVIEW-RESULT.md (verdict FIX-FIRST) on the diff 6dc2e25fff..cb7c5b403c. Every FIX-FIRST finding and
both nits are fixed; each fix is its own commit, with a test that fails without it. CPU only: nothing that touches
a GPU was run (no CUDA/HIP test binary, no engine, no card); GPU tests are left to the manager, listed below.

## F1 (FIX-FIRST) - the drafting translation mapped "on" to a host config that drafts nothing - FIXED (8ce2fef244)

The review is right on every line, re-verified before the fix: the scheduler gates on `cfg_.max_draft > 0`
(`runtime/sched/src/host_loop.cpp:174-176`, `max_width_ = 1` at :182, the draft/verify block under `if (drafter_)`
at :1848), the plan books `1 + a.draft` cells (`app/model_host/host_main.cpp:549, :588, :943` feeding
`demand_of`'s width, booked `rows * width * vocab * 4` at :485-486), yet `models/ling/ling_host.cu:216-219`
reads a negative `cfg_.draft` as the drafter's own most, so the load line claimed drafts while the loop ran none -
on the production path, since the setup writes `--drafting auto`/`mtp` into every Ling config and the test pinned
`("--draft", "-1")`.

What changed (the review's consistent direction - the Python side emits the family's ceiling):

- `serve/families/ling.py`: new `DRAFT_MAX = 3` (kWindow - 1, `models/ling/ling_spec.hpp:44`), with the reason at
  the constant. `--spec-k auto` and `--drafting auto/on/mtp/1` now map to `draft = DRAFT_MAX` instead of `-1`: the
  loop caps the width at `drafter->max_drafts()` (`host_loop.cpp:175`; LingDrafter's most is kWindow - 1) and the
  plan books 1 + 3 = 4 cells a row, so 3 matches the engine's window exactly and the load line stays true.
- The false notes are gone. `LingDrafter::width_by_cost()` returns false (`models/ling/ling_draft.hpp:39`), so
  `hc.fixed_draft` stands (`host_main.cpp:1219`) and `given` is true (`host_loop.cpp:1857-1859`) - DraftWidth's
  propose/ask never decide; the width is fixed at `cfg_.max_draft`, capped by the drafter's max. The `--spec-k
  auto`, `--drafting` and `--draft-floor/--draft-cum` notes now say what the host really does (a fixed width, it
  does not follow acceptance per step; `--drafting auto` also says the host runs no one-start measurement), per the
  load-line honesty rule behind fd366b1122. The code comments carry the file:line reasons.
- `serve/test_ling_host.py`: the production-shape pin moves to `("--draft", "3")`; LingHostDrafting's docstring
  and value assertions follow; the new
  `test_every_drafting_on_setting_offers_drafts_the_host_actually_runs` asserts every setting the old program had
  draft translates to a number > 0. Shown to fail without the fix: run against `git show` of the pre-fix module,
  5 of its 6 subtests fail (all the -1 mappings).

The C++ gate was left alone, per the review: changing `> 0` to `< 0` handling would also require host_main's
demand width to follow the negative and a HostLoop test for it - more surface for the same behavior.

## N1 - `--spec-k N` passed through unclamped - FIXED (c0e2b20cbf)

`serve/families/ling.py` now clamps at translation as the old program clamped at parse
(`src/ling/ling_main.cu:2880`'s `max(0, min(kMaxWin - 1, atoi))`): `draft = min(n, DRAFT_MAX) if n > 0 else 0`,
so `--spec-k 512` no longer books 513 cells a row for a width the loop caps at 3. The note names the clamp when
it bites ("its window clamps 512 to the family's ceiling") - said, not done in silence. Pinned by
`test_spec_k_over_the_ceiling_is_clamped_as_the_old_program_clamped_at_parse` (512 -> 3 with the note, 4 -> 3),
which fails without the clamp. The pre-existing host behavior for any `--draft > 3` (booking vs capping) is
unchanged here - the translation simply no longer feeds it such values, as the review notes.

## N2 - "last wins" did not hold for a repeated same flag - FIXED (d6b6841571)

`options()` (`serve/families/ling.py:174`) folded a repeated flag into a single entry at its FIRST position, so
`--spec-k 2 --drafting off --spec-k 3` translated to draft 0 while the old engine's sequential parse ends at 3;
`take()` had the same limitation for the flags it takes. `options()` now moves a repeated flag to its LAST
position with its LAST value, so every consumer reading the dict in order - the drafting loop and `take()` alike -
sees what the engine's parse ends at. The comment at the drafting loop ("the last in the args wins, as the engine's
parse takes the last") is now true for repeats too. Pinned by
`test_a_repeated_flag_takes_its_last_as_the_engine_parse_takes_the_last` (3 cases; the first gives 0 against the
old fold - shown against the pre-fix module) and `test_a_repeated_flag_takes_its_last_value_wherever_it_stood`
(the `take()` path: a repeated `--gguf` ends at the last one). `options()` has no consumer outside `to_host()`
(checked serve/, tools/, saguaro.py), so the change is contained.

## Observations - not findings, nothing changed

- O1 (the planner's room over-counts the drafter's booked block): the review accepts it as flagged and honest;
  changing a figure pinned by a reviewed test is the manager's call. Untouched.
- O2 (D-069): checked by the review, fine. Untouched.
- O3 (the REPORT commit vs ref/RULES.md's 12-28 rule): left to the manager by the review; cb7c5b403c stands.
  Note on this very file: FIX-REPORT.md matches the worktree's info/exclude entry, so it is committed with
  `git add -f`, per this task's instruction and the branch's report precedent (cb7c5b403c).
- O4 (nothing to build or check): re-confirmed for the fix commits - see "CUDA / HIP" below.
- O5 (Feature OFF unchanged): the fixes touch only the flag-present paths; with no drafting flag `to_host`'s
  output is still the base's (no "draft" key), and `DEFAULT_HOST` stays False.

## CUDA / HIP: nothing to build or check

`git diff --name-only 6dc2e25fff..HEAD` is REPORT-ling-joined-144.md, docs/design/LING-ON-HOST.md,
serve/families/ling.py and serve/test_ling_host.py - no C++ anywhere in the branch diff, and the fix commits touch
only the two Python files. No file has a CUDA or HIP part: no CUDA target to build (the change touches none), no
HIP `-fsyntax-only` check to run, so no `compile_commands.json` configure and no nvcc invocation. The C++ baseline
is the one the review ran (it re-ran no C++ module either, for the same reason).

## Tests run (CPU only, one module at a time, the module covering the change)

- `serve.test_ling_host` after each commit: 36 passed / 1 skipped (F1), 37 / 1 (N1), 39 / 1 (N2) - the skip is
  `MODEL_HOST_TEST_TOY` unset, as before. The two "fails without the fix" claims above were demonstrated by
  running the new assertions against the pre-fix module extracted with `git show` into scratch/ (removed after).
- No other test module was run: the plan names this one, the review ran this one, and no other test exercises
  `to_host`/`options` (checked: the sibling `test_ik2_host`/`test_qfn_host` use their own families' `to_host`;
  `test_setup_ling`/`test_models_doc`/`test_setup_all_gpus` read other parts of the family module).

## GPU tests left to the manager (none run here - nothing touching a GPU was run)

The consolidated list in docs/design/LING-ON-HOST.md section 5, in its order (one T4 first): A1-A2 build and
carry; B1-B3 the drafter; C1-C4 the experts' tiers and give-way; D1-D5 the drafter's robustness; E1-E4 the server
path and the default flip (E3 runs `ctest --test-dir scratch/build-t4 -R ling`). B3/E1 are the runs that would
have caught F1 - after this fix the translation emits 3, which is what the list's B2/B3/D2 already use
(`--draft 3`), so no doc change was needed for the re-pointing the review asked for. What a card run must show
after these fixes, beyond the list: with a setup-written config (`--drafting auto`), the load line says "the MTP
block drafts: up to 3 drafts a row, 4 tokens at most a step" AND the done line's "drafts accepted x of y" is not
zero - the two halves of F1's lie, now required to both hold.