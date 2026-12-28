# REVIEW-RESULT-ds4-joined-144

Verdict: MERGE-WITH-NITS

Reviewed `git diff 74c010cc3432541e8b158d4483a0dc645a6ccd2e..HEAD` against PLAN-ds4-joined-144.md and
REPORT-ds4-joined-144.md. The branch's own work is three commits on top of the required merge:
`16f5a58936` (item 4), `9d8d793ad1` (item 5), `08bee36c03` (the report). The merge `c650141a50` brings in
`saguaro/q1-int-144` (223 commits, tip `f51aaccda1`, verified an ancestor of HEAD) and was checked clean:
the only files both sides touched are `config/env_reads_allow.txt`, `docs/design/DS4-ON-HOST.md` and
`serve/env_switches.py`, and in all three the merge preserves both sides' additions byte for byte
(side-1-only lines verified present against side 2); no C++ file was touched by both sides, so every C++
blob in the tree is one reviewed branch's own, as compiled there.

## Plan conformance

| # | PLAN item | State |
|---|---|---|
| 0 | FIRST merge `saguaro/q1-int-144` | done (`c650141a50`; clean merge verified above) |
| 1 | give-way while a drafted step runs / a draft ring is live - answered with file:line, fix what is wrong | done - answered safe, no code change; the cited lines verified here (below) |
| 2 | the plan books drafter, rings and take slots each once, drafting on and off | done - answered safe and pinned: `models/ds4/tests/ds4_pack_test.cpp:145-203` re-run green (40/40 below) |
| 3 | width-1 step after a partly refused window: every recurrent state rolled back | done - answered safe with the reason; `keep()` verified at `models/ds4/ds4_runtime.cpp:343-361` (commits kept rows via `spec_commit`, resets `spec_windows`/`spec_tails`), `decode()` resets at entry (`:280`) |
| 4 | `serve/families/ds4.py`: drafting settings translated, nothing refused the host now does | done (`16f5a58936`) |
| 5 | `docs/design/DS4-ON-HOST.md`: state of every unit + ONE ordered card test list with commands and expected results | done (`9d8d793ad1`; the list "The card tests, in order" holds five ordered tests, each with command and expected result, smallest machine first) |
| 6 | commit per step | done (items 1-3 change no code - nothing to commit; 4, 5, and the report each their own commit) |
| 7 | REPORT-ds4-joined-144.md: answers, done/not done honest, known gaps | done (`08bee36c03`, `git add -f` per ref/RULES.md, precedent cited) |
| 8 | CPU build and tests, CUDA + HIP compile of the changed files | done - CPU build and the family's tests re-run here (below); CUDA/HIP: the branch changed no C++/CUDA file (its whole diff is `serve/families/ds4.py`, `serve/test_ds4_host.py`, `docs/design/DS4-ON-HOST.md`, `REPORT-ds4-joined-144.md`), so there are no changed CUDA targets and no changed file with a HIP part; the merge's C++ is `q1-int-144`'s, compiled and reviewed per commit there |

No required item is absent, and no test was weakened: the two `--dspark` rows leaving the refusal test
(`serve/test_ds4_host.py:112-115`) is the plan asking for exactly that (item 4: the flag must no longer be
refused), and the new `test_dspark_is_translated_not_refused` (`:122-140`) pins all three values end to end
(env, `out["draft"]`, the host's `--draft 15`, the notes, the off/none shapes).

## What was verified, with file:line

- Item 4's mapping matches the old program one to one: `src/ds4/ds4_main.cpp:5407-5412` treats any value
  other than `none`/`off` as on (`spec = v != "off"; o.dspark = v != "none"`), and
  `serve/families/ds4.py:132-144` does the same (anything else -> env + `DRAFT_WIDTH`). `DRAFT_WIDTH = 15`
  against `kWin = 16` (`src/ds4/ds4_kernels.cuh:22`). `off` -> env alone: the host's default `draft` is 0
  (`app/model_host/host_main.cpp:101`), so the drafter loads and offers nothing - the old `off`'s meaning.
  `none` -> neither. `SAGUARO_DS4_DRAFT_COST` is read by `src/ds4/ds4_main.cpp` alone (grep clean);
  `SAGUARO_DS4_DRAFT_VRAM` by the engine (`src/ds4/ds4_model.cu:8943`); the host offers drafts only with
  `max_draft > 0` (`runtime/sched/src/host_loop.cpp:175-177`), clamped to the drafter's width.
- Item 1's safety citations spot-checked: `el_layers_ok()` skips `l.mtp` layers
  (`src/ds4/ds4_model.cu:2071-2089`), the take pool carries the expert tail's granules
  (`:2091-2102`), `store_.ensure_cells` runs at the top of `begin_group`
  (`runtime/sched/src/host_loop.cpp:1814,1816`) before `m_.begin` (`:1945`), `under_way_` pushed at begin
  (`:1965`) and erased at keep (`:1975`); DS4 overrides no side-thread shape, so no give-way lands inside a
  step.
- Item 2's booking citations spot-checked: `dalloc(d, l.win, g.win*win_rb(), ...)` for every layer including
  mtp (`src/ds4/ds4_model.cu:8630`), the `!l.mtp` guard covers only the spec backups (`:8631-8635`);
  `Work::spec`'s ring term and `drafter_rings` part (`models/ds4/ds4_pack.hpp:268,322`); `o.dspark =
  p.lay.drafter_rings > 0` (`models/ds4/ds4_runtime.cpp:171`); `bind()` matches `u.buffers + u.caches`
  (`:216-222`).
- Feature OFF unchanged: `DEFAULT_HOST` stays `False` (`serve/families/ds4.py:22`); the whole translation runs
  only inside `to_host()`, reached only when the host is wanted (`serve/families/host_port.py:152-168,177-189`),
  so a `saguaro-ds4` config with the switch unset or 0 takes the old program's untouched path.
- No generated file touched (`serve/qfn_engine.py` is not in the branch's diff); no locks, threads or stdout
  changes (no C++); no path outside the repo read by any changed code (the doc's `/data/llm/models/...` and
  `scratch/draft_measure` are commands for the manager's card box, as the plan's card-test list asks); no
  secrets.
- The report's open question 1 checked: the `check_env_ban` "stale" warning is the generator's, not a false
  entry - `models/ds4/ds4_pack.hpp:28` really reads `SAGUARO_DS4_HOST_DRAFT`, and
  `tools/gen_env_switch_table.py:23`'s `TREES` excludes `models/ds4`. Leaving the entry is right.

## What was run here (CPU only, no GPU)

- `cmake --build scratch/build-cpu -j6` (existing configure: `MAYA_BUILD_TESTS=ON`, `SAGUARO_HOST_DS4=ON`,
  CUDA off): rc 0, no warnings of ours.
- `ctest --test-dir scratch/build-cpu -R ds4`: 40/40 passed (4.4 s) - the report's figure, re-proven.
- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_ds4_host`: Ran 21, OK, 2 skipped
  (`MODEL_HOST_TEST_TOY` names no toy; pre-existing).
- `tools/check_env_ban.py`: rc 0, 3204 reads all in the allowlist, the one known stale-entry warning above.
- CUDA: no target to build - the branch changed no CUDA/C++ file (its diff is four files, none compiled).
- HIP: no file to check - same reason; none of the four has a HIP part.
- `tools/review_lint.py` on this file: see below.
- Nothing with a GPU was run: no CUDA/HIP test binary, no engine, no `nvidia-smi`.

## GPU tests left to the manager

None run here. The ONE ordered list is `docs/design/DS4-ON-HOST.md` § "The card tests, in order" - run in
order, each answer compared against the one before:

1. serve parity (unit 1a): `bench/ds4_host_check.py` old vs host, exit 0, answers match within the old-vs-old spread.
2. the four drafting arms (unit 4 + item 3's parked/ending chats): same tokens drafts on and off (greedy),
   one seed one text, two chats at once, a parked chat resuming to its text.
3. the give-way alone: `DS4_HOST_GIVE_WAY=1 DS4_CHECK_ELASTIC=1`, "every byte as given", no "PAST THE PLAN",
   free VRAM back at its first figure.
4. both switches at once (item 1): test 3's procedure drafting throughout, answers identical to test 2's third arm.
5. the measurement: `tools/card_tests/draft_measure.py` + the speed runs (each switch on against off).

Pack: `/data/llm/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO/pack-maya` (the one with the DSpark blocks; the load's
`[ds4]` line says which ran). One 16 GB card holds every test; 24 GB runs all with its own free-VRAM figure.

## Findings

Critical: none. Major: none. Medium: none.

Nits:

1. `docs/design/DS4-ON-HOST.md:11` says "`--dspark-conf` is refused with a note that the host has no
   confidence floor to set" - the code no longer refuses it: `serve/families/ds4.py:105-107` takes the flag
   and appends the note to `host_notes` (no ValueError; the test at `serve/test_ds4_host.py:138-139` pins
   the note, not a refusal). The doc should say "carries a note", matching the code.
2. `REPORT-ds4-joined-144.md:86` says "21 tests OK, 2 skipped"; the run is 21 tests, OK, 2 skipped (19
   passed + 2 skipped). The commit message's phrasing ("21 tests OK (2 skipped)") is the accurate one.

Observations (not defects):

- The card list's build paragraph names T4/P40 architectures ("75 is the T4's, 61 the P40's",
  `docs/design/DS4-ON-HOST.md`): descriptive guidance for the operator picking `CMAKE_CUDA_ARCHITECTURES`,
  not a runtime decision on a card's product name - D-069 targets behaviour, and nothing here branches on a
  name. D-069 checked: clean.
- The two skipped serve tests need `MODEL_HOST_TEST_TOY`; pre-existing, not caused here.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); D-069 and the feature-OFF,
locks/threads, generated-file and outside-path checks above done instead; review_lint run on this file.