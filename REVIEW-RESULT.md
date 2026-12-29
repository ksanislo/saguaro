# REVIEW-RESULT-hy4-pictures-144: Hy4's pictures on the model host, read against plan and report

MERGE-WITH-NITS

Diff `1d1c296503..HEAD` read against PLAN-hy4-pictures-144.md and REPORT-hy4-pictures-144.md. The range carries
two things: the 43 commits of `saguaro/q1-int-144` merged under the plan's step 0 (fast-forward to `ac655ea614`;
that branch's own work, reviewed on its own branches) and the unit's four commits (`29b618ce67` C++,
`2ddd3e8fff` Python, `5ac379cf50` tests, `3d4df9738b` the state doc). This review covers the unit's diff
(`ac655ea614..HEAD`, 18 files). Verdict first, then findings by severity, then the plan-conformance table, then
what was run here.

## Verdict

MERGE-WITH-NITS. The port is real and on the host's shared parts: the tower's pure facts are header-only
(`src/hy4/hy4_vision.hpp`), `describe()` declares the picture fact from them, the seat adapter
(`models/hy4/hy4_tower.{hpp,cpp}`) reads the request's IMG1 blob and answers one SVE1 record per picture, the
family loads the engine with `o.vision` where the gate passed and seats the read's pictures per prefill call
(mm3's `SeatEnd` shape), and the server's picture step reaches it through `FAMILY_PICTURES["hy4"]`. The loan is
one number (re-derived the carve term for term below and pinned at 869188096), the tests fail without the change
by construction, and the OFF path is unchanged. Two nits, both cosmetic; no correctness findings. No BLOCKED.md.

## Findings

### No correctness findings

Checked at the lines:

- **The room carve is one number.** `vision_room` (src/hy4/hy4_vision.hpp:83-108) matches `Vision::Impl::layout`
  (src/hy4/hy4_vision.cu:584-618) take for take - pre, slot, slot, px, h, qkv, att, big, x16, sc, out, ws, with
  the same `slot_bytes` / `pre_bytes` figures (the header's `2 * D + 4 * D` is `pre_bytes`' `2 * D + M4`,
  `M4 = 4 * D` at hy4_vision.cu:616) and the same constants (kScoreBytes 128 MiB, kFfnRows 4096, kWs 32 MiB -
  the header's are function-local, the .cu's anonymous-namespace ones at :43-45, no collision). Re-derived the
  released geometry's figure independently: 869188096 bytes, the value `hy4_spec_test` pins
  (models/hy4/tests/hy4_spec_test.cpp:444-446) and `describe()` books (models/hy4/hy4_spec.hpp:544).
  `vision_room_max` is `room_for`'s inputs (N = max_pixels/patch^2 = 16384, oh = N/merge^2 = 4096;
  hy4_vision.cu:854-857). `Vision::room_for` still computes through `Impl::layout` rather than delegating to
  `vision_room` - a duplication the family's bind reconciles at load with a NOTE on drift
  (models/hy4/hy4_family.cpp:222-226), so the two cannot silently part. Accepted as disclosed.
- **The tokens rule is the worst case.** `vision_tokens_per_picture` (hy4_vision.hpp:121-124) is
  `2 * max_pixels / factor^2`; `VisionGeo::tokens` (hy4_vision.cu:300-304) is `b * (a + 1)` over
  `a * b <= max_pixels / factor^2` (sides multiples of the factor), maximised at a = 1 - so 8192 for the
  released geometry, a square picture carrying 64 * 65 = 4160. The seat's `tokens_per_picture` and
  `describe()`'s `VisionSpec` read it (hy4_tower.cpp:89-92, hy4_spec.hpp:545).
- **The seat's file formats match the host's readers.** The SVE1 head `{magic 0x31455653, n_tokens, nx, ny,
  out_dim}` then rows (hy4_tower.cpp:146-155) is `sve1_read`'s format (runtime/sched/include/saguaro/sched/
  img1.hpp:14-18, 103-140); the tower's `img1_read` (hy4_tower.cpp:33-85) carries the same limits and words as
  `img1_headers` (img1.hpp:44-88) - magic, count 1..4096, sides 1..8192, pixels <= 4194304 - pixels included,
  as the seat contract wants. The partial answer is removed on any refusal (hy4_tower.cpp:158-161) and
  `abandon` is checked before the file opens and before every picture (:103-106, :127-131).
- **The device answer is sound on this path.** `te.device = x.cfg.devices[0]` (hy4_family.cpp:217) could worry
  only if the engine's head GPU were not the first given card - the engine picks `main_gi` by measured
  bandwidth when `o.main_gpu < 0` (hy4_model.cu:2774-2781) - but the family refuses every multi-card start
  (hy4_family.cpp:83-84, "one card on this path"), so `devices[0]` is the only card and the head; the planner
  books the loan on device 0 (runtime/mem/include/saguaro/mem/planner.hpp:466) and the loop lends where
  `tower_->device()` says (runtime/sched/src/host_loop.cpp:1548-1552, 1609-1614). mm3 pins the same card by
  `o.vision_gpu = 0` (models/mm3/mm3_runtime.cpp:156); Hy4 gets it from the one-card gate.
- **The picture rows reach the engine per call.** `seat_images` (hy4_family.cpp:259-274) checks each record's
  width against the model's embedding and seats `{pos, rows}`; `SeatEnd` (hy4_family.cpp:255-258) clears with
  `set_images({})` at every prefill call's end - mm3's shape verbatim (mm3_runtime.cpp:493-499) - so a read's
  chunks splice their own intersection and another row's reads between them carry their own. The clear is also
  what the engine's MTP path wants: its anchor requires `imgs.empty()` (hy4_model.cu:14919) and a pass refuses
  with images seated (:12433).
- **OFF behaviour is unchanged.** No tower in the pack: `vision_in_pack` false -> `have_vis` false ->
  `o.vision = false` as before (hy4_family.cpp:120), no seat, `tower()` nullptr (hy4_family.cpp:426-431),
  `describe()` adds nothing (hy4_spec.hpp:538). `prefill` now calls `set_images({})` per call even on a text
  start - inert: `imgs` was already empty and `mtp_settle` is a no-op with no MTP block (the code says so at
  hy4_family.cpp:277-284); the engine-side contract's "kept until set_images({}) at the request's end"
  (hy4_model.hpp:314) is the old program's usage, the host's seat is per call as mm3's is. `external_refusal`
  no longer refuses `o.vision` (hy4_model.hpp:107-110) but it runs only under `external_state`
  (hy4_model.cu:5826) - `saguaro-hy4` never sets it, so the old program is untouched, its loop
  (`src/hy4/hy4_main.cpp`) never called or wrapped, `DEFAULT_HOST` still False (serve/families/hy4.py).
- **The serve side rides the table.** `FAMILY_PICTURES["hy4"]` (serve/server.py:113) -> `hy4_pictures`, whose
  `prepare_pictures` / `expand_ids` mirror `mm3_pictures`' shape (serve/families/hy4_pictures.py:16-34) and
  call the one source `hy4_vision.expand_ids` (serve/hy4_vision.py:79-98) that `Vision.expand` delegates to
  (:116-120) - saguaro-hy4's own path and the host's step read the same widening. `--vision on/off` is the
  host's way now, a note never a refusal, word for word mm3's shape (serve/families/hy4.py:94-105 vs
  serve/families/mm3.py:123-130); the one-shot picture flags keep their refusal with the new reason
  (:67-70). The host branch is gated by `engine.images` and never reaches the ENGINE_VISION branch
  (server.py:7097, 7146). No vision config key is needed: `kind == "host"` sets `vision = None`.
- **No test weakened.** The glm test's refused-family list drops "hy4" because its module landed - "ds4" still
  pins the refusal (serve/test_glm_pictures.py:303); the `--mmproj` check still pins a refusal by its new
  words (hy4_spec_test.cpp:852); the `o.vision` refusal flipping to a pass is the unit's point and the new
  check pins it (hy4_spec_test.cpp:877-879); `--vision on` leaving the refused list is replaced by a positive
  test pinning the note (serve/test_hy4_host.py:139-147). The new C++ checks pin the released figures straight
  from the header (8192 / 869188096, hy4_spec_test.cpp:444-446) and the seat's file logic over a fake
  `TowerEngine` - the IMG1 read, two pictures in prompt order with the row counts the rule gives (6 and 4), the
  refusal removing the partial answer, the no-tower and not-IMG1 refusals, the abandon check
  (hy4_spec_test.cpp:1113-1192). Fail-before
  holds by construction: the base's `external_refusal` refuses `o.vision`, so `!no(...)` at :879 is red;
  `serve/test_hy4_pictures` imports the new module.
- **No locks, threads or stdout-structure changes.** The new output is one stderr line at bind
  (hy4_family.cpp:227-230) and a NOTE on drift; no lock is acquired anywhere in the diff. `serve/qfn_engine.py`
  (the generated file) is untouched across the whole range (grep of `git diff --name-only 1d1c296..HEAD`).
- **D-069 clean**: no decision by a card's product name anywhere in the diff (grep); the geometry and figures
  read from the pack only. No secrets, no paths outside the repo.

### Nits

- **N1 (report figure).** REPORT's "Verification" names `test_mm3_pictures (2)`; the module carries one test
  method (serve/test_mm3_pictures.py:19, "Ran 1 test" here) and this branch does not touch it. A miscount, not
  a missing test - `test_hy4_pictures (3)`, `test_hy4_host (21)`, `test_hy4_vision (5)`, `test_glm_pictures (17)`
  and `hy4_spec_test` 225/0 all match what ran here.
- **N2 (style).** serve/families/hy4_pictures.py ends without a trailing newline (the diff's "\ No newline at
  end of file").

## Plan conformance

| PLAN item | Status |
| --- | --- |
| Step 0: merge `saguaro/q1-int-144` | done - fast-forward to `ac655ea614`, no new commit (the 43 upstream commits are that branch's own work) |
| Port the old program's picture path onto the host (a seat over the tower; the server's picture step a table by family name), as ik2_tower.hpp / glm_pictures.py did | done - `29b618ce67` (models/hy4/hy4_tower.{hpp,cpp}, hy4_vision.hpp's pure facts, hy4_spec.hpp's picture fact, the family's load/seat/prefill) and `2ddd3e8fff` (serve/families/hy4_pictures.py, `FAMILY_PICTURES["hy4"]`, hy4.py's `--vision`, hy4_vision.py's `expand_ids` one source). The tower kind follows the engine's reality - Hy4's tower is the engine's own, so mm3's in-engine shape, not ik2's external-reader one; the plan's mechanism (seat + table entry) is what landed. The old program has pictures (serve/hy4_vision.py, src/hy4/hy4_vision.cu), so the plan's "say so and stop" branch does not apply |
| CPU tests as serve/test_glm_pictures.py | done - `5ac379cf50`: serve/test_hy4_pictures.py (new, 3 tests) + the 34 new hy4_spec_test checks (picture fact, pinned figures, the seat's file logic on the fake card) |
| REPORT-hy4-pictures-144.md | done - written; not committed, per ref/RULES.md 12-28 (line 14: REPORT-/REVIEW-RESULT/PLAN files never committed into the tree), and the report says so with its grounds (the local exclude's entries verified with `git check-ignore`). The manager's call to force-add, per the branch's precedent (`401595bdfc` routed the same question) |
| State doc (the coder's step 5) | done - `3d4df9738b` (docs/design/HY4-ON-HOST.md: unit 7's row, section 8) |

Nothing missing or deferred. The card runs (the report's 7 ordered items: the family build over its engine, the
describe gate, the plan gate, the load line, a picture served end to end, a picture that does not fit ending that
request alone, text-only unchanged) are the manager's - no card ran here and none was touched.

## What was run here (CPU only; no GPU test binary, no engine, no nvidia-smi/rocm-smi)

- **CUDA, the changed targets**: reconfigured `build-cuda` with `-DSAGUARO_HOST_HY4=ON` and built `maya-hy4`
  (with `src/hy4/hy4_vision.cu`) and `hy4_model` (`hy4_family.cpp` + `hy4_tower.cpp`, `HY4_FAMILY_ENGINE=1`)
  under nvcc 13.1, arch 80, `-j 6`, `nice -n 10`: rc 0, no warning in any changed file. `hy4_vision.cu` also
  recompiled alone with its compile_commands.json entry verbatim: rc 0, the only warnings the two pre-existing
  ones the report discloses (src/mm3/mm3_os.hpp:156's volatile compound assignment, hy4_vision.cu:454's unused
  `pr`).
- **HIP**: `-fsyntax-only`, gfx1201, the configure's own commands (rocm-7.1-syntax, llama.cpp-3cf03257, one-time
  configure under scratch/hip-changed): all three changed files the HIP build compiles clean -
  `src/hy4/hy4_vision.cu`, `models/hy4/hy4_family.cpp`, `models/hy4/hy4_tower.cpp`. `models/hy4/tests/
  hy4_spec_test.cpp` is not in the HIP database (a CPU-only test target); the changed headers
  (hy4_vision.hpp, hy4_model.hpp, hy4_spec.hpp, hy4_family.hpp) carry no HIP part of their own - they are
  checked through those three; the Python files have no HIP part. The 668-file sweep left to the integration.
- **Tests, one at a time**: `hy4_spec_test` 225 checks, 0 failed; `serve.test_glm_pictures` 17 OK;
  `serve.test_hy4_pictures` 3 OK; `serve.test_hy4_host` 21 OK (2 skips); `serve.test_hy4_vision` 5 OK (1 skip);
  `serve.test_families` 1 OK; `serve.test_mm3_pictures` 1 OK (nit N1). `tools/check_env_ban.py` rc 0 (3204 reads,
  all in the allowlist); `tools/gen_env_switch_table.py --check` rc 0 - no new `SAGUARO_*` read, so nothing owed.

Rules checked: none touched (SPEC-saguaro.md absent, verified); ref/RULES.md 1.4.1's line 14 (REPORT/PLAN/
REVIEW-RESULT never committed) and the brief's D-069 checked instead.

REVIEW-RESULT.md the only file written and committed (named-path add, `-f` past the local exclude's entry, the
way every prior review commits it); no code edited; worktree-contained (the brief's own toolchain paths for the
Python and the HIP configure excepted); scratch/ for every log; relative paths only; no cd, no git stash, no
pkill -f/pgrep -f; no sub-agents; tests one at a time; no Co-Authored-By/Claude-Session/Assisted-by lines; no
git add -A; nothing pushed (the manager's job).