# REVIEW-RESULT-split-free-room-145

MERGE-WITH-NITS

The diff `ea6afedd2e..HEAD` (four commits: `0321da37f8` step 1, `207ee8a754` step 2, `4f4919b935` step 3,
`d735a49123` the REPORT) read against PLAN-split-free-room-145.md and REPORT-split-free-room-145.md, and
re-run here CPU-only, no GPU of any kind: every check below was executed in this worktree, not taken on
trust. The change is one shared helper - `exec::plan_room_bytes` (runtime/exec/include/saguaro/exec/facts.hpp:42-44,
`vram_free_bytes ? free : total`, 0 when neither) - applied at the eight sites L1 names, plus the tests. The
helper is the precedent's own shape factored once (ling_spec.hpp:608, ds4_pack.hpp:398, glm_pack.hpp:323,417
re-read at HEAD, all still inline and unchanged, exactly `vram_free_bytes ? free : total`), so a card with a
desktop now prices its layer share off its free room in mm3, qfn, glimmer and nemochonk, and a fixed split in
the config still wins.

## Findings by severity

### Nits

1. **Stranded comment** - models/mm3/tests/mm3_spec_test.cpp:406: the comment "A bad layer behind good ones is
   found before any layer is written (Model::set_host_kv asks this first)" documented `test_host_kv_fault`
   (now at :509), but the step-2/3 test functions were inserted between the comment and its function, so the
   comment now reads as heading `test_free_room_split` (:411). Comment placement only; no behaviour.

2. **Comment overstates a fixed-cut path glimmer does not have** - models/glimmer/glm_place.hpp:326: "a row's
   fixed cut still wins" - `GlmLayoutRow` (glm_place.hpp:233-243) carries no cut field; what wins in glimmer is
   the config's layout row selection (glm_spec.hpp:416,435-441 pick the row; a `single`/`tp` row bypasses the
   layer split entirely), which is untouched. The plan's "a fixed split in the config still wins" holds for
   glimmer through that selection, and literally at the sites that do carry fixed cuts (qfn's `--layout`,
   qfn_spec.hpp:405-421 returns before the capacity path; nemochonk's `o.cuts` at nc_place.hpp:780 skips
   `cut_by_bytes`/`cut_by_need`, `o.rooms` overrides at :647-650/:773-776) - all verified by reading. Wording only.

### Observations (not blocking; the manager's to route)

3. **Item 3's on-paper load chain runs end to end for mm3 only; the other three families are pinned at the
   split level, with the report's bracketing argument carrying the rest.** mm3's failing-case test
   (mm3_spec_test.cpp:457-507) runs the whole paper chain - `describe_family` -> placement -> `card_demand` ->
   `mem::plan` - and my run answers valid with dev0 must 372124100 < dev1 must 411755140, both ok, A 1 layer /
   B 5. qfn / glimmer / nemochonk pin the changed code itself (the split's pricing): cut at 5 of 48 (not the
   totals' 24), A 5 / B 47 layers, A 5 / B 35 blocks - each asserted smaller-than-half and re-run here, rc 0.
   The load authority they feed is shared and unchanged - `card_facts` prices each card at its FREE bytes
   (app/model_host/host_plan.hpp:249-253, re-read at HEAD) - and mm3's chain exercises it. The REPORT documents
   the pack bracketing (REPORT:86-91, 136-139: the other families' packs are smaller than the free room or,
   nemochonk's `nano`, larger - refused with the true over-commitment, never a misleading SHORT) and leaves the
   refused-to-loaded flip on real hardware to the manager's card run (REPORT:118-125). I read this as done, not
   deferred: the failing-case step is delivered in each family on `4f4919b935`, the plan's own alternative
   branch ("or is refused with the true reason") covers the over-sized-pack case, and a right-sized 4-18 GiB
   pack for three families would be new CPU fixture work the plan does not name. Recorded so Ken can overrule.

4. **The shared `exec::choose` still splits by totals, and glimmer's DEFAULT multi-card layout rides it.**
   L1 names glimmer's three sites (all fixed), but glimmer's default path with `cfg.layout` empty and >1 card
   is "exec" (glm_spec.hpp:416) -> `choose_plan` -> `exec::choose`, whose LayerSplit weights read
   `d.vram_bytes` (runtime/exec/include/saguaro/exec/choose.hpp:394) and whose tp-stages group weights read
   `d.vram_bytes` (:309). So the symptom L1 describes - a totals-balanced split the free-priced per-card check
   refuses although another split fits - remains reachable on that path (refused with the true reason; no OOM,
   per L1's own "why LOW"). Out of the plan's binding scope ("every place L1 names" - choose.hpp is not
   named), and `exec::choose` is shared runtime code every family rides, so changing it is a scope decision
   for the manager, not a coder fix here. A follow-up candidate: fold `plan_room_bytes` into choose.hpp's two
   weight reads the same way.

5. **REPORT/REVIEW-RESULT commits vs ref/RULES.md:14** ("REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN- files
   are never committed into the branch's tree"): the branch commits its REPORT with `-f` (d735a49123, REPORT:148-150
   cites the standing pattern), and this review commits itself the same way - the standing pattern of the last
   several reviews (827fdf2141, 36f40ff3ee, 1daf8b4bf4). Flagged as the manager's, as before.

### Clean (checked, nothing owed)

- **Feature-OFF path byte-identical**: with `vram_free_bytes == 0` the helper returns `d.vram_bytes`
  (facts.hpp:43), term for term the old read at all eight sites; with free == total the split is unchanged.
  Pinned by the step-2 tests at 1/2/4 cards per family (mm3_spec_test.cpp:411-455, qfn_spec_test.cpp:84-113,
  glm_place_test.cpp:316-350, place_test.cpp:436-520), equal-free and free-unknown both asserted equal to
  today's split, and the even split named so the pin is not vacuous (qfn's cut 24 and 12/24/36, glimmer's 26
  and 13/13/13/13 - both re-run here and passing).
- **Every site L1 names is covered, and no split site in the five families still reads the total**: grep over
  models/mm3, models/qfn, models/glimmer, models/nemochonk finds no `vram_bytes` read left in any planning
  header (the remaining `vram_bytes` hits are runtime capacity - qfn_engine.cpp:4810, qfn_draft.cpp:225,
  glm_kv_tier.hpp:139, nc_model.cpp:1017, nc_experts.cpp:102,567 - and nemochonk's standalone main, which
  already read the free figure, run_main.cpp:155-157, the precedent the host path now matches).
- **Tests really exercise the change**: each family's step-3 assertion fails on the old code by reading -
  `a_layers < b_layers` / `2*a < total` fails at the totals' 3/3, 26/26, 20/20; qfn's `cuts[0] == 5` fails at
  24 - and the mm3 chain (`r.valid`, both ok, A's must < B's) fails outright when the split is totals-priced.
  No existing assertion was weakened; the diff is additive in all four test files.
- **Locks / threads / stdout**: no lock, thread or interleaving change in the diff; the new test printfs run
  in the test mains, single-threaded.
- **Generated files**: serve/qfn_engine.py untouched (`git diff` over it empty); no generated file in the diff.
- **No secrets, no paths outside the repo** in any changed file; the only absolute paths are the two sanctioned
  toolchain paths in the REPORT's HIP configure note, named by the review brief itself.
- **D-069 clean**: "Tesla T4" appears only as a fixture label (glm_place_test.cpp:47-56 and place_test.cpp:32-41
  `card()` set `d.name`; every decision reads the capacity figures, never the name) - no product-name branch
  added or changed.
- **The REPORT's figures re-derived here, not trusted**: 288/0 mm3, OK qfn, 63/0 glimmer_place, 205/0
  nemochonk_place, 54/0 glimmer_spec, 1132/0 nemochonk_model_place_fake; the failing-case shares (A 1/B 5,
  cut 5, A 5/B 47, A 5/B 35) and the mm3 plan figures (372124100 < 411755140, valid) all match my runs.

## What I re-ran (all CPU, one at a time, TMPDIR inside the worktree, logs under scratch/)

| check | result |
|---|---|
| `mm3_spec_test` (rebuilt, up to date at HEAD) | 288 checks, 0 failed; failing case A 1 / B 5, plan valid |
| `qfn_spec_test` | OK; failing case cut 5 of 48 |
| `glimmer_place_test` | 63 checks, 0 failed; failing case A 5 / B 47 |
| `nemochonk_place_test` | 205 checks, 0 failed; failing case A 5 / B 35 |
| `glimmer_spec_test`, `nemochonk_model_place_fake_test` | 54/0, 1132/0 (the report's regression rows) |
| CUDA: `glimmer_model` rebuilt fresh | object dir removed, nvcc 13.1 (`/usr/local/cuda-13.1/bin/nvcc`), arch 75 pinned, `MAYA_BUILD_TESTS=OFF`, `-j6` `nice`: rc 0, `glm_mem.cu.o` rebuilt, 36 warnings all the pre-existing set (weights.cpp, exl3.cu, glm_fast.cu, glm_ffn.cu), none in a changed file |
| HIP: `-fsyntax-only` on the changed files' GPU part | `glm_mem.cu` rc 0 through the tool's own configure database (rocm-7.1-syntax, gfx1201, llama.cpp-3cf03257 - verified in the cache); the full 668-file sweep not run (the integration runs it once). The five family headers and four test files have no HIP part - no `.cu`/`.cuh`/`.hip` in the whole tree includes any changed header except `glm_mem.cu` (grep-verified), so they need no HIP check |
| `tools/check_env_ban.py` | rc 0 (3205 reads, all in the allowlist) |
| `tools/gen_env_switch_table.py --check` | rc 0 |

The only CUDA target the change touches is `glimmer_model`: `glm_mem.cu` is the one GPU TU that includes a
changed header (`device_api.hpp` -> `comm.hpp` -> `facts.hpp`, glm_mem.cu:7), and no `.cu` includes any of the
five family headers - verified by grep over the whole tree, matching the REPORT's claim.

## GPU tests left to the manager (none run here)

No card was used: no GPU test binary, no engine start, no `nvidia-smi`/`rocm-smi` load; the CUDA arch was
pinned so nothing queried a GPU. The card runs the REPORT lists (REPORT:113-125), restated:

1. The failing case on a real box (A 16 GiB total / 2 free beside B 16/16), each family: `--plan` over the real
   topology shows the split giving A the smaller, free-priced share, and a right-sized pack's load - refused by
   the totals' 50/50 - now loads.
2. A homogeneous box (equal free room): the split is unchanged from before this branch (the step-2 pin on
   hardware) and decode is bit-identical.
3. The plan's per-card check (`card_demand` over the free room) passes where the totals' split said SHORT, for
   each of mm3 / qfn / glimmer / nemochonk.

## Plan conformance

| # | PLAN item | status |
|---|---|---|
| 1 | The same rule at every place L1 names, through one shared helper; a fixed split in the config still wins | **done** (`0321da37f8`): helper facts.hpp:42-44; all eight L1 sites - mm3_spec.hpp:144, qfn_spec.hpp:428, glm_place.hpp:329,369, glm_spec.hpp:451, nc_place.hpp:645,760,1011 - re-read at HEAD; fixed paths verified ahead of the capacity path (qfn_spec.hpp:405-421, nc_place.hpp:780,647-650,773-776) |
| 2 | Equal free room keeps exactly today's split, pinned at 1, 2 and 4 cards for each family | **done** (`207ee8a754`): mm3_spec_test.cpp:411-455, qfn_spec_test.cpp:84-113, glm_place_test.cpp:316-350, place_test.cpp:436-520 (plus tp-stages and EP at 4); the even split named in qfn and glimmer; all re-run here, passing |
| 3 | L1's failing case (16 total / 2 free beside 16/16) plans and loads on paper in each family, or is refused with the true reason | **done** (`4f4919b935`) with observation 3: mm3's full paper chain valid (re-run: 372124100 < 411755140, both ok); qfn / glimmer / nemochonk pin the changed split (cut 5, A 5/B 47, A 5/B 35 - all re-run), the report documents the pack bracketing and the shared free-priced check, and the hardware flip is the manager's card run |
| 4 | REPORT-split-free-room-145.md with the card runs you would want | **done** (`d735a49123`): REPORT:113-125 lists the three card runs; the report's figures re-derived here and matching |

Nothing missing, nothing deferred by the coder; no test changed from answered to refused or weakened.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from the worktree, verified);
ref/RULES.md checked instead - 12-28's REPORT/REVIEW-RESULT commit rule vs the branch's standing `-f` pattern
(observation 5) - and the brief's D-069 (clean, above).

REVIEW-RESULT.md the only file written and committed (named-path `-f` past the local exclude, the standing
pattern); no code edited; every log under scratch/ (review_build_tests.log, review_test_*.log,
review_build_cuda.log, review_hip_check.py/.log, review_check_env_ban.log, review_env_table.log); relative
paths only; no cd out, no git stash, no pkill -f/pgrep -f; no sub-agents; the test modules run one at a time,
CPU-only; no GPU test binary, no engine, no nvidia-smi/rocm-smi load; no Co-Authored-By / Claude-Session /
Assisted-by lines; no `git add -A`; nothing pushed (the manager's job).