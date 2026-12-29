# REVIEW-RESULT-ds4-pictures-144

Verdict: MERGE-WITH-NITS

Reviewed `git diff f45cbfd4a7d2d44a6466502ab2f0f9bce60b0eaf..HEAD` against PLAN-ds4-pictures-144.md and
REPORT-ds4-pictures-144.md. The branch's own work is the required FIRST merge plus four commits: `1acb507fa9`
(the merge of `saguaro/q1-int-144`), `be06ef4116` (step 1, the tower's facts sized/declared/booked),
`b00237ba07` (step 2, the seat and the runtime's seating), `417955327b` (step 3, the serve side), `78d25a34b3`
(step 4, the state and the report). The unit's own contribution is `1acb507fa9..HEAD` - 20 files, all
DeepSeek's pictures (`src/ds4`, `models/ds4`, `serve/families/ds4*`, the tests, the doc, the report); the
merge's other content is `q1-int-144`'s integration, reviewed per commit in its own units. The old program
(`src/ds4/ds4_main.cpp`) is not in the diff.

The merge `1acb507fa9` (parents `f45cbfd4a7`, `2407dd0bc1`) was checked clean: `2407dd0bc1`
(`saguaro/q1-int-144`'s tip) is an ancestor of HEAD, no conflict marker anywhere in the tree, and of the
seven files both sides touched six (`models/ds4/ds4_runtime.{cpp,hpp}`, `ds4_pack.hpp`,
`tests/ds4_pack_test.cpp`, `src/ds4/ds4_model.{cu,hpp}`) are byte-identical across both sides and the merge
result, so no code could be lost. The seventh, `docs/design/DS4-ON-HOST.md`, took side-1's newer version;
the 22 side-2 lines it drops are superseded older prose (an older state header, the pre-consolidation
give-way/drafter card-test paragraphs), not current content.

## Plan conformance

| # | PLAN item | State |
|---|---|---|
| 0 | FIRST merge `saguaro/q1-int-144` into the branch | done (`1acb507fa9`; clean, verified above) |
| 1 | CPU build and tests | done - rebuilt and re-run here (below), all green |
| 2 | CUDA + HIP compile of the changed files; NO card, no model start | done - CUDA rc 0 (nvcc 13.1, `-j6`), HIP `-fsyntax-only` PASS on the three changed files; nothing with a GPU run here |
| 3 | `ref/RULES.md` binds (book every new buffer, one load line, commit per piece, no push) | done - the loan and the pinned weights booked (`ds4_vision.cuh:37,85`, `ds4_pack.hpp:197-198,388`), the one load line carries pictures (`ds4_runtime.cpp:290-298`), four commits, nothing pushed |
| 4 | a REAL port on the shared parts; the old program's loop never called or wrapped, keeps working unchanged, stays the default | done - `DEFAULT_HOST` stays `False` (`serve/families/ds4.py:23`); `ds4_main.cpp` untouched; the seat is a callback seam (`Ds4SpanEncoder`), the old GENI path neither called nor wrapped |
| 5 | the tower behind `vision::Tower` as `models/mm3/mm3_tower` does it: memory booked, picture rows at the prompt's place with the picture keys, a picture that does not fit ends that request alone | done - `Ds4Tower` (`models/ds4/ds4_tower.{hpp,cpp}`) over the full `vision::Tower` interface, the host takes it at `runtime/sched/src/host_loop.cpp:181`; rows seated at each picture's `start` (`ds4_runtime.cpp:308-332`); a refusal removes the partial file and ends that request (`ds4_tower.cpp:80-83`, admission `host_loop.cpp:621`) |
| 6 | `serve/families/ds4.py` passes pictures on | done - `--vision` translated, not refused (`ds4.py:110-117`); the family's facts in `serve/families/ds4_pictures.py` in the shared IMG1 step (`serve/server.py:7106`) |
| 7 | tests on the fake card, one that fails without the change | done - `ds4_tower_test` (a fake span encoder; `ds4_tower.{hpp,cpp}` are new, so it cannot build without the change) |
| 8 | commit per step, state in `DS4-ON-HOST.md`, `REPORT-...md`: done/not done honest, memory booked, exact card test commands, known gaps | done - four commits; `docs/design/DS4-ON-HOST.md` § "Unit 6: pictures (state)"; the report's gaps and the manager's card commands |

No required item is absent or deferred, and no test was weakened: `--vision on` leaving the refusal test
(`serve/test_ds4_host.py:112-116`) is the plan asking for exactly that (item 6), and the new
`test_vision_is_translated_not_refused` (`:122-131`) pins both values end to end; the pack test's
`w.pinned + w.engram` -> `w.host()` (`ds4_pack_test.cpp:340`) is equal for a tower-less pack
(`Work::vision` is 0 then, `ds4_pack.hpp:326`), not a loosening.

## What was verified, with file:line

- Locks (the brief's nested-acquire check): `Impl::engine_mu` (`models/ds4/ds4_runtime.cpp:37`) is taken at
  five sites - `propose()` `:125`, the seated encoder `:246`, `prefill()` `:331`, `decode()` `:369`,
  `keep()` `:432`. Every locked body calls only `Impl`/engine methods (`regions`, `attach`, `window`,
  `engine.seq_attach/feed/step/...`, `engine.encode_image`), none of which takes `engine_mu`, so no call
  site nests and a `std::mutex` (non-reentrant) cannot deadlock. The encoder runs on the host's picture-step
  thread beside the loop's reads/steps (`host_loop.cpp:730-733`); the mutex keeps the single-threaded engine
  single-threaded. `keep()` returns before the lock for a one-cell step (`:424`). No nested acquire.
- Feature OFF unchanged: `DEFAULT_HOST` stays `False` (`ds4.py:23`); `describe_host` no longer forces
  `g.vision = false` but a tower-less pack leaves it false anyway (`ds4_pack.hpp` read_pack's coverage guard
  sets `p.g.vision = false`), so `describe()` builds no `VisionSpec` and `caps.images` stays false
  (`ds4_pack.hpp:422`); `prefill`'s added `set_images({})` is a no-op on an empty set and the lock is
  uncontended with no encoder thread. The load line's wording moves from "no pictures yet" to "no pictures"
  (`ds4_runtime.cpp:290-298`) - cosmetic, the one load line `ref/RULES.md` asks for.
- `describe()`'s new `served/on_card/in_pack = true` (`ds4_spec.hpp:240-242`) reaches only the host: its
  callers are `describe_host`, the `ds4-describe` CLI (`models/ds4/describe_main.cpp:74`) and
  `ds4_spec_test` - never the old program (`src/ds4/`, namespace `maya::ds4`), which keeps its own path.
- The seat is a seam, not the engine: `Ds4Tower` names no `maya::ds4` symbol (the encode is the seated
  callback), so the tower is pure CPU and its test seats a fake; `Model::vision_room()/vision_device()`
  (`src/ds4/ds4_model.cu:30228-30229`) and the drift note (`ds4_runtime.cpp:251-254`) tie the plan's loan to
  the engine's own room by name.
- The serve side sizes a picture the same way both paths do: `ds4_pictures.py` reuses `serve/ds4_vision.py`'s
  `prepare`/`plan`/`span_tokens` and the image token 129264 (pinned by `serve/test_ds4_vision.py`); the
  dispatch's ds4 branch (`server.py:7106`) is reached only under `engine.images` (`:7080`), so feature-off and
  the other families take the untouched path.
- No generated file touched (`serve/qfn_engine.py` is not in the branch's diff); no path outside the repo read
  by any changed code (the report's `/data/llm/...` and arch figures are the manager's card-box commands); no
  secrets (scan clean); no new `SAGUARO_*` read (`tools/check_env_ban.py` rc 0, 3201 reads all allowlisted).
- D-069: no card product name in any changed code; the report's "75 is the T4's, 61 the P40's" is operator
  guidance for picking `CMAKE_CUDA_ARCHITECTURES`, not a runtime decision. D-069 checked: clean.
- stdout/threads: the only new prints are at `bind()` (load time, single-threaded) - the load line and the
  drift note - so no interleaving is introduced; the per-request path prints nothing.

## What was run here (CPU only, no GPU)

- CUDA - the changed targets, nvcc 13.1, `-j6`, never deferred: the three `maya-ds4` objects the unit touched
  (`src/ds4/ds4_model.cu`, `models/ds4/ds4_runtime.cpp`, `models/ds4/ds4_tower.cpp`) were removed and rebuilt
  fresh in `scratch/build-cuda` (existing configure: `MAYA_ENABLE_CUDA=ON`, arch 80): rc 0, no warnings.
- HIP - `tools/hip_syntax_check.py`'s configure was already present (`scratch/hip-syntax/configure`,
  rocm-7.1-syntax + ggml llama.cpp-3cf03257, gfx1201); its full 668-file sweep was NOT re-run (the
  integration runs that once). `-fsyntax-only` through that configure's `compile_commands.json` on exactly
  the three compile targets the branch changed - `ds4_model.cu`, `ds4_runtime.cpp`, `ds4_tower.cpp`: all
  PASS. The two `*_test.cpp` are CPU-only and excluded from the configure (`MAYA_BUILD_TESTS=OFF`); step 3
  changed no C++, so neither has a HIP part - stated, not deferred.
- CPU tests - the five unit targets rebuilt fresh (`scratch/build-cpu`, `SAGUARO_HOST_DS4=ON`, tests on),
  then run one at a time: `ds4_spec_test`, `ds4_mem_route_test`, `ds4_describe_test`, `ds4_pack_test`,
  `ds4_tower_test` - 5/5 Passed.
- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_ds4_pictures`: Ran 8, OK.
- `... serve.test_ds4_host`: Ran 22, OK, 2 skipped (`MODEL_HOST_TEST_TOY` names no toy; pre-existing).
- `... serve.test_ds4_vision`: Ran 5, OK, 2 skipped (no DeepSeek pack; pre-existing).
- `tools/check_env_ban.py`: rc 0. `tools/review_lint.py` on this file: see below.
- Nothing with a GPU was run: no CUDA/HIP test binary, no engine, no `nvidia-smi`.

## GPU tests left to the manager

None run here (no card). The report's ordered card tests are the ones to run, each against the pack that
carries the tower (`ds4.txt`'s `vision.*` keys / `image_token_id`): (1) the start and its load line -
`pictures on (the engine's tower: a loan of K MiB ...)` or a named `no pictures`, no drift NOTE; (2) a picture
request answered (temperature 0, the answer describes the picture); (3) parity against the old program over the
same HTTP request; (4) the concurrency (a text chat never waits for an encode, every request answered);
(5) the bounds (a large picture resized within IMG1's bounds; an extreme-aspect one refused by name). The
report lists the exact commands.

## Findings

Critical: none. Major: none. Medium: none.

Nits:

1. The serve side sizes a picture with the standard DeepSeek grid - `serve/ds4_vision.py`'s `Geometry`
   defaults (patch 14, merge 3, max_tokens 1024, image_token 129264) - because the host's announcement carries
   no vision geometry (`serve/families/ds4_pictures.py:40-46` reads `engine.info`, which names none). A pack
   whose `vision.*` keys differ from the standard would size and splice pictures against a different grid than
   the engine's tower encodes, and the loan (`vision_room_max` of the pack's geometry) would not cover what the
   server sends. The report states this honestly (the host names no vision geometry; which pack carries the
   tower was not verifiable here); every real DeepSeek pack carries the standard grid, so the intended path is
   consistent. A later unit could have the host announce the pack's vision geometry to make this robust.
2. `docs/design/DS4-ON-HOST.md`'s state header and the report both describe the loan as taken "during an
   encode" and given back after; the engine's `take_vis_room`/give-back is the mechanism, but nothing here
   reserves it (Q9, reported not planned) - worth one clause so a reader does not look for a reservation at
   the load. (The report's "Memory booked" section already says this; the doc could match.)

Observations (not defects):

- `engine_mu` is taken on every `prefill`/`decode`/`keep`/`propose` even with the feature off (no encoder
  thread then, so the lock is uncontended); the cost is negligible and the alternative (a conditional lock)
  would complicate the five sites. Necessary for the feature-on correctness.
- The report's known gaps are stated, not hidden: the vision-while-giving-way pair is not serialized
  (`give_way`/`take_back` take no `engine_mu`; the give-way is `DS4_HOST_GIVE_WAY`, off by default),
  `caps.images` is announced before the load's outcome is known (a failed tower still announces `images=1`,
  the request is refused by name at the admission), and extreme-aspect pictures are refused by name on the
  host path where the old DSI1 path has no such bound (a product decision left to Ken).
- The two skipped serve test groups need `MODEL_HOST_TEST_TOY` / a DeepSeek pack; pre-existing, not caused here.
- The merge's `DS4-ON-HOST.md` handling (side-1's version kept) is correct: side-2's dropped lines are
  superseded older prose, and the unit's step-4 additions sit on top.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified); D-069 and the feature-OFF,
locks/threads/stdout, generated-file and outside-path/no-secrets checks above done instead;
`tools/check_env_ban.py` rc 0; `tools/review_lint.py` run on this file.