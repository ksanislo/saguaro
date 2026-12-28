# REVIEW-RESULT-ik2-pictures-144 - review of saguaro/q1-ik2-pictures-144 (unit 7: pictures)

MERGE

Reviewed `git diff 5ccbe782266ab1e364efa967f8bff4baf579b7cd..HEAD` (4 commits: 9ba9ebe390, 03bf02bc19,
49c447141f, 6a54fd84ea) against PLAN-ik2-pictures-144.md and REPORT-ik2-pictures-144.md. I ran the CUDA build of
the changed targets, the HIP `-fsyntax-only` check of the changed files and every test module the report names
(myself, no GPU used); all green, figures matching the report.

Rules checked: D-031, D-069 (plans/arch-next/SPEC-saguaro.md is absent from this worktree; the two ids are the
ones REVIEW-BRIEF.md and the diff name - D-031's vision-loan booking is verified done at
app/model_host/host_plan.hpp:188 / host_main.cpp:492 `d.vision_loan_bytes = s.vision->peak_bytes`, fed by
models/ik2/ik2_spec.hpp's vision fact; D-069: no runtime decision by a card product name anywhere in the diff -
`kVisionLoan` is a fixed measurement figure from docs/INKLING2.md section 10, the same shape QFN's loan takes, and
the encode's backend is decided per encode from the card's free VRAM, models/ik2/ik2_tower.cpp:105's `place`).

## What I ran (here, no GPU touched)

- CUDA build (nvcc /usr/local/cuda-13.1, sm_75, `-DSAGUARO_HOST_IK2=ON`,
  `-DMAYA_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257`, `-j6`): targets `ik2_engine`, `ik2_model`,
  `saguaro-ik2` (the three the changed files - src/ik2/ik2_main.cu, models/ik2/* - belong to) build, rc 0, only the
  pre-existing #128-D/#177-D warnings. Matches the report.
- HIP `-fsyntax-only` (tools/hip_syntax_check.py's configure, rocm-7.1-syntax + llama.cpp-3cf03257, gfx1201, over
  the changed files' own compile_commands.json entries): `src/ik2/ik2_main.cu` (both database entries, with and
  without `-DSAGUARO_IK2_HOSTED=1`), `models/ik2/ik2_model.cpp`, `models/ik2/ik2_tower.cpp` - all clean. The
  753-entry sweep was not run (ref/RULES.md: the integration's). Files with no HIP part: none - every changed
  .cu/.cpp carries a HIP entry.
- CPU tests (scratch/build-cpu, `-DMAYA_ENABLE_CUDA=OFF`, TMPDIR inside the worktree, one module at a time):
  `ik2_host_test` 365/0, `ik2_tower_test` 18/0, `ik2_hosted_call_test` 18/0, `ik2_store_test` 29/0,
  `ik2_lookup_test` 126/0; `serve.test_ik2_pictures` 16 OK, `serve.test_ik2_host` 11 OK; regressions
  `serve.test_nemochonk_pictures` 20 OK, `serve.test_glimmer_pictures` 18 OK, `serve.test_inkling2_frontend`
  46 OK (1 skip, as before), `serve.test_model_host` 68 OK (59 skips, as before), `serve.test_preprocess` 11 OK,
  `serve.test_families` 1 OK. Every figure matches REPORT-ik2-pictures-144.md.

## Plan conformance

| # | PLAN item | State |
|---|-----------|-------|
| 1 | The tower behind vision::Tower with its memory booked in the plan | done (9ba9ebe390): models/ik2/ik2_tower.{hpp,cpp}, `kVisionLoan`/`kPictureTokens` in models/ik2/ik2_spec.hpp's `describe`, booked at host_plan.hpp:188 / host_main.cpp:492 |
| 2 | The picture's rows at the prompt's place, the picture keys (Request::img_keys) with them | done (03bf02bc19): `Row::pics` + `hosted_seat` (src/ik2/ik2_main.cu:18440), prefill's intersect-and-seat (models/ik2/ik2_model.cpp:167-200); the keys ride the generic host-pictures-141 branch (serve/server.py:7102-7111), which family `ik2` now selects (serve/server.py:7093-7096) |
| 3 | serve/families/ik2.py: pictures through, no longer refused | done (49c447141f): the refusal removed, the "vision" entry translated to `mmproj` + `vision_exe` (serve/families/ik2.py:191-208), serve/families/ik2_vision.py new |
| 4 | A picture that does not fit ends that request alone | done (verified, no code needed; recorded in 6a54fd84ea): host_loop.cpp:940-941's `fail(..., false)` for the encode and pic_build refusals, :617-629's admission refusals, prefill's refusals as every prefill failure (:1159), the family's own matching (ik2_model.cpp) as the safety net in either mis-size direction |
| - | Tests on the fake card, one that fails without the change | done: `ik2_tower_test` cannot build on the base (ik2_tower.hpp is new); `ik2_host_test`'s six prefill checks fail on the base (it refused every picture - "not bound" / the GENI words vs the base's "pictures are not on the host path yet") |
| - | Commit per step; state in docs/design/IK2-ON-HOST.md; REPORT with done/not-done, memory booked, exact card test commands (one T4 first), known gaps | done: four commits, one per step; the design doc's tables/refusal list/unit-7 row/card step 11 updated (6a54fd84ea); the report carries all four |
| - | Ken: a REAL port on the shared code, the old program's loop never called or wrapped, the old program unchanged and the default, the precedent quoted | done: `Ik2Tower` drives the external reader over `glimmer::vision::VisionProc` - the QFN shape, quoted (qfn_tower.cpp:169's retry, qfn_model.cpp:94's bind order, qfn_spec.hpp:519's fact); src/ik2's GENI loop untouched; `HOST_DEFAULT` still False (serve/families/ik2.py:24) |

Nothing missing, nothing deferred by the coder. The one deviation from the plan's letter - the port follows QFN's
external-reader tower rather than "MiniMax's pictures ... the nearest example" (mm3_tower's in-pack tower) - is
justified in the report and code (Inkling 2's reader reads its pictures from the mmproj alone,
tools/vision/maya_vision.cpp:152; the in-pack shape does not fit), the plan's binding items are the four numbered
ones, and the vision::Tower seat is MiniMax's seat. Not a missing item.

## Findings

### Correctness

- The seat path is sound. `CallGate::call` (src/ik2/ik2_hosted_call.hpp:72-86) is synchronous and one call at a
  time, so prefill's local `pics` vector outlives the engine's read of it; `hosted_seat` copies the rows into
  `g_img` (ik2_main.cu:18440-18455) in the GENI path's own `Pictures` shape, `row_at` indexed by the absolute
  positions `place_pictures` (:2446) and the single-token guards (:10168, :10348, :10363) read - the same
  positions `forward` passes as `pos0`. A width-1 prefill row can never take the `hosted_par` route (it needs
  `rows.size() > 1`, ik2_main.cu:18678), and every decode route (`hosted_par`, `hosted_window`) clears `g_img`
  first, so no stale span is readable; `hosted_row` re-seats per row, so a text read clears.
- prefill's matching (ik2_model.cpp:167-200) is the GENI path's own, in both directions: too many rows for the
  span is caught by the image-token check, too few by `seen != seated`; the width is the model's; the offsets
  (`p.rows + (a - p.pos)`) and the chunk intersection are right.
- The tower (ik2_tower.cpp) is a faithful mirror of QfnTower's lifecycle: one mutex `mu_`, no nested acquire
  (`encode` holds it; `encode_once`'s `stop_locked`/`start` run under it; `release_idle` try-locks; the
  destructor locks once), the READY width checked against the model's (:141), the reader's ERR said by its own
  words (:204-206), the BMP writer correct (54-byte header, 24bpp, bottom-up, BGR swap, :39-58).
- Behaviour with the feature OFF is unchanged: `HOST_DEFAULT` stays False; the `to_host` translation only runs
  with the switch on; `describe` adds the vision fact only when the config names an mmproj; `bind` builds the
  tower only then; `prefill` with no pictures runs exactly as before; in the engine the hosted path's `g_img`
  was always empty (pictures were refused), and `hosted_seat` with no pics leaves it empty - the same state.
  `serve/qfn_engine.py` (the generated file) is untouched (0 lines in the diff).
- No paths outside the repo, no secrets in the diff.

### Nits (no fix required)

1. A failed GPU encode retries on the CPU twice: once inside `Ik2Tower::encode` (ik2_tower.cpp:162-167) and
   once more by the shared `HostLoop::run_tower` (host_loop.cpp:1390-1399). The third attempt repeats a CPU
   attempt that already failed - wasteful but harmless, and the shape is exactly QFN's through the same shared
   code (qfn_tower.cpp:169-178); fixing it would change shared host_loop behaviour, not this branch's.
2. `describe` books `kVisionLoan` whenever the config names an mmproj, while `Ik2Tower::peak_bytes()` returns 0
   when its config's `gpu` is false (ik2_tower.cpp/hpp) - an over-book, never an under-book, and unreachable
   from the server path (to_host deliberately does not carry the encoder's "gpu" over, serve/families/ik2.py's
   note). The ik2_host_test check ("a tower the config keeps off the card lends nothing") documents the intent.
3. `hosted_seat` sizes `g_img.row_at` to the last absolute position + n (ik2_main.cu:18447) - bounded by the
   context, fine, just larger than the GENI path's prompt-sized vector.

### Tests

- The tests exercise the change: `ik2_tower_test` drives the real `Ik2Tower` over the fake reader (the IMG1 blob
  out, the SVE1 records joined in prompt order - the fake's rows say which picture each is - the ERR words, the
  READY width refusal, set_gpu/release/release_idle's lifecycle, the restart); `ik2_host_test`'s six new prefill
  checks cover the valid set and each refusal by name; `serve.test_ik2_pictures` checks the geometry readings,
  the budget, `span()` against the tower's arithmetic done by hand, and `Service.prepare` end to end over the
  pack's own template. None of the changed assertions is weakened; `test_ik2_host.py`'s replaced refusal test is
  the feature itself (refusal -> translation), the reverse direction the brief singles out.

## GPU tests left to the manager (none ran here - no card, no engine started)

The plan's card-test list (docs/design/IK2-ON-HOST.md step 11, REPORT-ik2-pictures-144.md's "The card tests"):

1. `python tools/vision/inkling2v_patch.py third_party/llama.cpp` (the pin is not checked out in this worktree),
   then build `maya-vision` (tools/vision, `-DMAYA_VISION_CUDA=ON`, sm_75, `-j6`).
2. `SAGUARO_IK2_HOST=1 ... -m serve.server --config ik2-mini.json --port 18977` + the one picture request
   (docs/INKLING2.md:424's config): the answer names what is in the picture, the load books the 1290 MiB loan
   (D-031), the announcement carries `images=1`; then the same request through the old program (no switch) gives
   the same answer - one T4 first.
3. `tools/card_tests/picture_beside.py --url http://127.0.0.1:18977` (checks #35/#36/#37: the picture beside
   other requests, the resume past a picture, the idle stop under load), and a refused picture ends that request
   alone with the conversation staying.

`HOST_DEFAULT` stays off until those pass (the plan's rule). The full HIP 753-entry sweep is the integration's.