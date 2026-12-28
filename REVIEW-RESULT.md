VERDICT: MERGE-WITH-NITS

# Review mm3-pictures-144 - MiniMax-M3.1-Flash's learned expert profile and pictures (units 3 and 4)

Read-only review of `git diff b5a460bd3b8373875bb1b100617f936a3266ea31..HEAD` (6 commits: the four work commits,
the announce-comment 08292e173b, the design-state update 11bed31ec0) against PLAN-mm3-pictures-144.md,
REPORT-mm3-pictures-144.md, docs/design/MM3-ON-HOST.md's units 3 and 4, and ref/RULES.md (the plan's binding ref).
Every check below was re-run by me at HEAD or re-derived from the tree, CPU-only and compile-only, one at a time;
logs under scratch/. Nothing touched a card, no engine was started.

## Findings

### High / Medium

None. The port is a real one: the tower is a `vision::Tower` over the shared seat the way Glimmer's and
NemoChonk's are, the old program's loop is neither called nor wrapped, and the feature-OFF paths are unchanged
(verified below, piece by piece).

### Nits

- N1 (robustness, narrow): `vision_geometry` divides by `heads` before validating it - `g.hd = g.dim / g.heads`
  (src/mm3/mm3_vision.hpp:51) and the `g.dim % g.heads` check (:72). A pack declaring
  `vision.num_attention_heads 0` would SIGFPE in `describe()` (models/mm3/mm3_spec.hpp:285), which --plan,
  --describe and the serve announcement now reach, where before this branch the host never read `vision.*` for
  mm3 and started text-only. The arithmetic is the plan's "moved verbatim" from the engine's `Impl::load`
  (base src/mm3/mm3_vision.cu had the same division, and the same pack crashes saguaro-mm3's `Vision::load`),
  and no pack tools/mm3/pack.py produces can carry it. A one-line guard (`heads < 1` into the same
  "unexpected geometry" refusal) would make describe() total over every malformed pack; a follow-up, not this
  branch's job - the verbatim move is what the plan asked for.
- N2 (concurrency note for unit 9): `quiet()` (models/mm3/mm3_runtime.cpp:157-172) saves the profile through
  the engine's `save_profile`, whose cudaMemcpy D2H (src/mm3/mm3_model.cu:5715) runs on the loop thread. The
  loop's quiet gate is `!any_row()` (runtime/sched/src/host_loop.cpp:350) and a picture row stays used through
  its encode (host_loop.cpp:1430-1432), so quiet() and a live encode do not overlap in the normal path; but a
  row cancelled mid-encode (host_loop.cpp:1561) frees the row while the encode thread is still inside
  `Vision::encode` - `Mm3Tower::encode` checks `abandon` before the file is opened and before each picture
  (models/mm3/mm3_tower.cpp:109, :128), not during one - so quiet() can fire there. The two touch disjoint
  state (the profile's routing counts vs the
  vision's room), so this is benign, but it is the same class as the lender race the report already discloses
  (REPORT:112-114); unit 9's host-loop harness should cover both.
- N3 (completeness): REPORT's "Commits" section lists 4 of the branch's 6 commits - 08292e173b (the announce
  comment) and 11bed31ec0 (the design-state update, a plan-required item) are absent from the list though both
  are on the branch.
- N4 (trivial): models/mm3/mm3_tower.hpp:71 and models/mm3/mm3_tower.cpp:161 (each file's last line) carry no
  trailing newline.

### Observations

- O1: mm3's `describe()` ignores `ModelConfig::vision` - the host sets it false for every family
  (app/model_host/host_main.cpp:862). That matches how the tree actually gates pictures: qfn gates its vision
  fact on `cfg.mmproj`, not `cfg.vision` (models/qfn/qfn_spec.hpp:519), and `picture_facts`
  (app/model_host/host_plan.hpp:243-247) is the host's gate. The pack's own declaration is effectively mm3's
  switch; there is no config key that turns mm3's pictures off, which unit 9's serve/ switch-over should decide
  on. ref/RULES.md's "every change behind its own switch, OFF until measured, and one log line at load that
  says it is on" reads as satisfied in substance: the server cannot reach the path until unit 9 (no
  serve/families/minimax.py), the host's existing R1 line names the loan when the tower is up
  (runtime/sched/src/host_loop.cpp:321-325), and the profile's own line is models/mm3/mm3_runtime.cpp:65-66.

## What I re-ran or re-derived (all CPU-only / compile-only)

- The plan's test module: CMake CPU configure (Release, no CUDA/HIP) + `mm3_spec_test` built (-j 6, nice) +
  ctest: **159 checks, 0 failed** - the report's count exactly. The build compiles the changed host files
  (mm3_runtime.cpp, mm3_tower.cpp) and links them into the test.
- The plan's fail-without-change proof, re-run myself: a scratch copy of HEAD (`git archive`) with 5fa15bac90's
  two hunks reverted (describe's vision block out, `picture_facts` back to the mmproj-only rule) gives
  **151 checks, 2 failed** - `s.caps.images` and `s.vision.has_value()` at models/mm3/tests/mm3_spec_test.cpp:450-451,
  exit 1 - exactly what REPORT:86-93 claims. The new checks really exercise the change.
- The loan arithmetic, independently: `vision_room` (src/mm3/mm3_vision.hpp:84-113) matches the engine's carve
  piece for piece - the fixed part against `Impl::load`'s `pre()` (src/mm3/mm3_vision.cu:349-367), the stage
  against `add()`'s aligned/unaligned pieces (:298-304, :391-406), the slot against :407/:421, the thirteen
  carved pieces and their order against `layout()` (:459-484), kHeadChunk = 4 (:54) and kWs = 32 MiB (:232).
  A python re-derivation (scratch) gives the released geometry **372,333,824 B = 355.1 MiB** and
  `tokens_per_picture` **576** - the report's figures - and the test pack 34,124,800 B, which is both the test's
  hand count and `vision_room`'s answer.
- The geometry move is verbatim: base src/mm3/mm3_vision.cu:333-357 vs src/mm3/mm3_vision.hpp:48-77 (same keys,
  same defaults, same refusal words); `Vision::in_pack` delegates to the same predicate
  (src/mm3/mm3_vision.cu:686).
- Feature-OFF unchanged: `picture_facts` with `in_pack` false is algebraically the old rule
  (app/model_host/host_plan.hpp:245 - `(!mmproj && !false)` = `!mmproj`), so every other family's path is
  byte-identical; a pack without a tower takes no new describe path (models/mm3/mm3_spec.hpp:282); bind()'s
  `o.vision = spec_.vision.has_value()` is false exactly where the old hardcoded false was
  (models/mm3/mm3_runtime.cpp:58); settings fall back settings -> environment -> default in the old order
  (models/mm3/mm3_spec.hpp:62-70, SAGUARO_MM3_CHUNK/_STAGING/_PROFILE keep answering); a text prefill now calls
  `set_images({})`, leaving the same state the old refusal left (src/mm3/mm3_model.cu:5676-5679). The existing
  host_place_test picture_facts cases all use in_pack false and are untouched by the change.
- The tower's contract: IMG1/SVE1 reading and writing match the shared readers' limits and records
  (models/mm3/mm3_tower.cpp:22-26, :36-88, :107-158 vs runtime/sched/include/saguaro/sched/img1.hpp:26-29,
  :58-88, :114-137); an all-zero-n_tokens SVE1 record is unreachable because `Vision::encode` refuses sides that are
  not multiples of the factor first (src/mm3/mm3_vision.cu:487-493); the rows-size check
  (models/mm3/mm3_tower.cpp:139-143) matches the SVE1 record's n_tokens x n_embd.
- The picture's seating: `seat_images` (models/mm3/mm3_runtime.cpp:179-189) seats per prefill call, the engine
  splices at the image tokens' positions intersected with each chunk (src/mm3/mm3_model.cu:4798-4804),
  `forward_rows` skips the splice for decode (same line's `if (rows) break`), and the empty set clears the last
  prompt's (src/mm3/mm3_model.hpp:294) - the report's account is accurate. mm3's prefill uses `forward`, not
  `forward_rows` (models/mm3/mm3_runtime.cpp:121), so the splice path is the one that runs.
- The room's lending: the engine's lender (`lend_slots`, src/mm3/mm3_model.cu:3736, wired at :2781) is given
  back after every encode (src/mm3/mm3_vision.cu:541-542); `Mm3Tower::place()` = {gpu, no park} parks nothing
  (runtime/sched/src/host_loop.cpp:1635-1655) and the loop's own `card_lend` covers the shortfall
  (host_loop.cpp:1610); a picture request without a tower is refused at admission and ends that request
  only (host_loop.cpp:618-623).
- CUDA (the harness's rule - the changed target, at most 6 jobs): configure with
  `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80`
  (pinned, not the default `native` - no GPU detection), `mm3_engine` built -j 6: **rc 0**, both changed .cu
  files compile, the only warnings are in files this branch does not touch. Then `mm3_model` with the build's
  own `SAGUARO_MM3_ENGINE=1` (the engine branch of mm3_runtime.cpp and mm3_tower.cpp compile for real), and
  `saguaro-model` with `-DSAGUARO_HOST_MM3=ON`: **links** - which closes the gap REPORT:107-109 left open
  ("the engine branch's link ... not linked here"): every symbol the engine branch needs resolves.
- HIP (the harness's rule - compile only the changed files, no full sweep): the tree's own configure through
  tools/hip_syntax_check.py's own `prepare()`/`run_configure()` (rocm-7.1-syntax, gfx1201,
  llama.cpp-3cf03257; scratch/hip_changed.py imports the tool - configure only, sweep stopped), then
  `-fsyntax-only` through the database's own commands: **src/mm3/mm3_model.cu, src/mm3/mm3_vision.cu,
  models/mm3/mm3_runtime.cpp, models/mm3/mm3_tower.cpp, app/model_host/host_main.cpp - all OK**. Files with no
  HIP part, no check needed: the six changed headers (model.hpp, host_plan.hpp, mm3_spec.hpp, mm3_vision.hpp,
  mm3_model.hpp, mm3_tower.hpp - not compile units; exercised through the compiles above),
  models/mm3/tests/mm3_spec_test.cpp (not in the database - the check's configure has MAYA_BUILD_TESTS=OFF -
  and a CPU-only test), models/mm3/CMakeLists.txt, the docs.
- Lints: tools/lint/product_name.py (D-069 - no card-product-name decision; the diff names no card, and the
  refusal's "a V100 or newer" at models/mm3/mm3_spec.hpp:180 is pre-existing, outside the diff),
  stdout_lint.py (the family writes stderr only), err_lint.py, no_include_source.py, layering, raw_alloc -
  all pass.
- No generated file touched: serve/qfn_engine.py is absent from the diff (no serve/ change at all). No
  out-of-repo paths or secrets in the code: the test's "/tmp/mm3_spec_test_profile.bin"
  (models/mm3/tests/mm3_spec_test.cpp:427) is a note-only string - describe() formats it, nothing opens it, and
  the CPU test's NoEngine never reaches quiet(). No new locks anywhere in the diff; the family's log lines all
  go to stderr.
- The report's citations spot-checked present and as described: models/qfn/qfn_host.hpp:128-133,
  models/qfn/qfn_model.hpp:69, models/glimmer/vision/tower.hpp:4-16, models/nemochonk/model/nc_vision.hpp:28,
  src/mm3/mm3_main.cpp:2776, src/mm3/mm3_model.cu:2781/:3736, app/model_host/host_plan.hpp:243-247,
  app/model_host/host_main.cpp:492/:909-911, runtime/sched/src/host_loop.cpp:616-634/:741/:1498,
  src/ds4/ds4_os.hpp:257.

## Plan conformance

| # | Item (PLAN / the refs it names binding) | State |
|---|---|---|
| 1 | A REAL port: the part moves onto the shared code (runtime/, app/model_host, serve/); the old program's loop is never called or wrapped for it (PLAN:3) | done - Mm3Tower is a `saguaro::model::vision::Tower` over the shared seat (models/mm3/mm3_tower.hpp:32-69), the host calls it through `Model::tower()` (runtime/sched/src/host_loop.cpp:180); nothing of saguaro-mm3's loop is called or wrapped (5fa15bac90, 43fa935e55) |
| 2 | Reference for how a family does it: models/nemochonk, models/glimmer, models/qfn, quoted file:line in the report (PLAN:3; ref/RULES.md's QFN rule) | done - REPORT:15, :41-46 quote qfn_host.hpp:121-133, qfn_model.hpp:69, glimmer/vision/tower.hpp:4-16, nc_vision.hpp:28; spot-checked present and as described |
| 3 | The old program (saguaro-mm3) keeps working unchanged and stays the default (PLAN:3) | done - the geometry and in_pack reads moved verbatim and the engine delegates to them (src/mm3/mm3_vision.hpp:42-77; src/mm3/mm3_vision.cu:335, :686); REPORT:126-134's card test 1 pins byte-identical output against the base build - a card run, listed below, the plan itself forbids one here |
| 4 | docs/design/MM3-ON-HOST.md units 3 and 4 (PLAN:4) | done - unit 3 c31fae7475; unit 4 5fa15bac90 + 43fa935e55 + 376ec67fc0; the design's state line, settings text, pictures section and unit list updated in 11bed31ec0 |
| 5 | The tower as vision::Tower like models/glimmer/vision, its room lent by the experts and given back; the picture's key in the conversation identity; a refused picture ends that request only (PLAN:4) | done - the seat (models/mm3/mm3_tower.hpp), the engine's lender `lend_slots` (src/mm3/mm3_model.cu:3736, wired :2781) given back after every encode (src/mm3/mm3_vision.cu:541-542); the identity is the shared code's, not the family's (runtime/sched/src/host_loop.cpp:616-634, :741, :1498); a refusal ends the request (host_loop.cpp:618-623; models/mm3/mm3_runtime.cpp:104) |
| 6 | Tests: the family's fake-card tests plus one that FAILS without the change, proven by taking the change out and showing the failure (PLAN:5) | done - mm3_spec_test re-run here 159 checks 0 failed; the proof re-run here on a scratch copy with 5fa15bac90's two hunks reverted: 151 checks, 2 failed (models/mm3/tests/mm3_spec_test.cpp:450-451), exit 1 - exactly REPORT:86-93 |
| 7 | Commit per step; update the state in the engine's docs/design/*-ON-HOST.md; REPORT with done / not done (honest), the new card memory booked in the plan, the exact card test commands, known gaps (PLAN:5) | done - 6 commits on the branch; 11bed31ec0 updates the design's state; REPORT's sections present and honest (its "Not proven" list matches what I could and could not verify); the 372,333,824 B / 355.1 MiB loan and 576 tokens re-derived independently (python, scratch/) |
| 8 | CPU build and tests, CUDA + HIP compile of the changed files; NO card, no model start; ref/RULES.md binds (PLAN:2) | done - re-run here: CPU build + mm3_spec_test, CUDA mm3_engine (nvcc 13.1, sm_80 pinned, -j 6) plus the engine-branch link of saguaro-model, HIP -fsyntax-only of every changed compile unit, the six lints; no card touched, nothing started |

D-069 (the brief's binding rule): checked - no decision by a card's product name anywhere in the diff;
tools/lint/product_name.py passes; the numbers (the loan, the tokens) are read from the pack's declared
geometry and the engine's own figures, never from a card's name.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree, verified); the
decisions the diff itself names were checked instead - D-031 (the loan booked through the existing
`vision_loan_bytes` path, app/model_host/host_main.cpp:492, plus kPicCacheBytes of host RAM) and D-069 above -
and tools/review_lint.py passes on this file.

## GPU tests left to the manager

None of these were run here (the plan forbids a card run; the cards serve other work). They are the report's
own four, REPORT:121-157, on mangonel (4 x T4, hold file first), starting with one card and
`--max-context 8192` if the four-card load fails:

1. The tower regression - the refactored engine path, serial lend: `SAGUARO_MM3_VISION_LEND=1
   build-host/saguaro-mm3 --pack $P --encode-image PIC --size 672x672 --dump-image OUT.rgb --gpus 0`; pass:
   the "672 x 672 pixels -> 576 rows" and "the lent room given back" lines, and OUT.rgb byte-identical to the
   same command on the base build (b5a460bd3b) - the refactor moved code, it did not change it.
2. The host with the profile saved and reloaded (unit 3): the serve line with
   `SAGUARO_MM3_PROFILE_OUT=...`; pass: the profile file appears at a quiet point, stable across two quiet
   points; restarting with `SAGUARO_MM3_PROFILE=...` the load line names it and the answers match the
   no-profile run.
3. The plan books the loan: `--plan` / `--describe --family mm3 --pack $P`; pass: `"images": true` and card 0's
   must grows by the 355.1 MiB loan against the base build's plan.
4. The lender under concurrency (encode beside a decode, `SAGUARO_MM3_VISION_LEND=1`) - needs unit 9's
   end-to-end path or a direct host-loop harness; not runnable on this branch yet (the report's own note,
   REPORT:154-155), and N2 above belongs to the same harness.

The report's "not proven" engine-branch link (REPORT:107-109) no longer needs a card run: I linked
saguaro-model with the mm3 family on the CUDA build here (above). What stays for the card is the answers, the
speed and the memory figures - no picture was encoded anywhere in this review either.