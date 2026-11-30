# FIX-REPORT - the u85 review (REVIEW-RESULT.md, verdict FIX-FIRST)

Twelve findings, one commit each, on top of `2930f7d3e`. Nothing outside the worktree; temp files and logs
under `scratch/`. `serve/qfn_engine.py` was not touched by hand and is still byte-unchanged against
`fba6d7e02` (nothing in this round touched `engines/qfn/serve/server.py`, so no extractor run was due).

## Blockers

**1. `saguaro.py serve` crashed with a TypeError, every config, every start** -> `1efafec1b`.
Fixed. `check_parallel` (saguaro.py:2216) now takes the config as its optional third argument, as upstream's
does, and uses it for the model's name on screen: `ik2_cfg_shown(cfg)` when a config is at hand, else
`IK2_SMALL_SHOWN`/`IK2_SHOWN` by the setup's `--ik2-quant` (`ik2_small`). The three-argument call in
`server_command` (:5170) and the two-argument ones (:6033, :10332) all fit it; `start()` and
`serve_on_screen()` run again.
The *policy* stayed ours: `PARALLEL_FAMILIES` is still `glm/deepseek/minimax/qfn`, so `--parallel` is refused
for both Inkling 2 sizes here. Upstream's `parallel_ok` lets Mini through because its setup offers Small and
its engine answers several conversations on one card; our tree defers the Small entry and our kept-ours
serve/models.py has no such path, so taking that half would have changed what the setup accepts without the
engine work behind it. Checked by calling the function on the shapes: a Mini cfg, a Small cfg
(`iq2_xxs-mix`), no cfg, and a qfn cfg (not refused).

**2. CI's "Installer and tools tests" step: `tools/test_setup_ik2_small.py` does `import maya`** -> `87d6a8f66`.
Fixed by taking the file aside, as the review says - it belongs with the deferred Inkling-2-Small setup entry
(REPORT-u85-merge.md:85-93), which the report already keeps for 1.2.6. `.github/workflows/tests.yml:68` runs
`python -m unittest discover -s tools -p "test_*.py"`, which imports every `tools/test_*.py`; no `maya` module
exists here (the sibling `tools/test_setup_ik2.py:20` uses `import saguaro as maya`), and past the import the
file pins the entry's upstream API (`IK2_KV`/`IK2_WARM` in the config env, `ik2_fit` "small" on the `model=`
design our kept-ours `tools/ik2_fit.py` does not have), so it could not pass. No other `tools/test_*.py`
imports bare `maya` (checked), and nothing else referenced the file. The REPORT's taken list loses it and the
deferred entry gains it, naming the import the 1.2.6 copy will use.

## High

**3. `serve/web/models.js`: upstream's `ik2Fields` made the Mini GPU picker single-select** -> `f40fe63a2`.
Fixed by keeping ours, whole - the review's first option ("keep our ik2Fields"), with the guarded Small fields
left out rather than grafted: our `serve/models.py` sends none of `ik2_size`/`ik2_verdict`/`ik2_max_gpus`/
`ik2_kv_bytes`/`ik2_gpu_hint`/`ik2_drafter`, so grafted Small rows would be dead code of exactly the kind
finding 10 objects to. What came back: the shared GPU row (one or two GPUs, its `--gpus 2` hint, the two-card
cap in its click handler), `--chunk`, `--threads`, the `SAGUARO_IK2_KV` flag, `engineKvBytes` from the running
engine's INFO instead of the 16384-bytes table fallback, and our KV/drafting/images wording (FP16 the engine's
own, FP8 half the bytes; no "runs on one GPU for now", no "FP8, the default"). A four-line comment says where
upstream's Small-aware variant belongs: with the deferred entry, 1.2.6. `node --check` clean;
`serve/test_dashboard` renders models.js through node and is OK.

## Medium

**4. `docs/INKLING2.md` instructs upstream env names that do nothing here** -> `7cf391cc2`.
Fixed. All 29 bare `IK2_*` occurrences are prefixed to the names `saguaro-ik2` reads (28 from the merged
paragraphs, one - the drafter-couple line - already ours); `SAGUARO_IK2_VRAM_GB1..3` is real, the name is
built as a string at ik2_main.cu:10666. The engine reads `SAGUARO_IK2_*` only (182 names), `migrate_env_names`
maps `MAYA_`/`STRATA_` alone, and the rename tool rewrites those prefixes alone - which is why `--check` passed
over the dead names; docs/DIVERGENCE.md's rename list now says so. Two lines fixed beyond the name: the
multi-card paragraph's `IK2_PEER_DIRECT_SIGNAL=1` is now named as what it is here (kept dead, `mail = false`,
ik2_main.cu:3667-3669, no setter) instead of sold as a working switch, and `SAGUARO_IK2_PIN_CAP_GB` no longer
points at docs/SETTINGS.md, which carries no Inkling table in our tree. `rename_upstream.py --check` OK after
the change.

**5. `HY4_KV_GROW` has no docs row** -> `b84462c2d`.
Fixed, in our tree's home for Hy4 settings rather than SETTINGS.md: our `docs/SETTINGS.md` carries no Hy4 rows
at all (upstream's does - its row is at v1.1.86 docs/SETTINGS.md:2818), so the row went into
`docs/HY4-FLASH.md`'s switch list beside the elastic K/V and `HY4_HOT` paragraphs, with the answers-can-differ
sentence the KL card works from (the experts in VRAM change between answers; one moving between the card and
the CPU lane changes the last bits). The engine facts in the row are from `grow_wanted`
(src/hy4/hy4_model.cu:7775): one GPU, no KV streaming, no tensor parallel, `kGrowRoom` 16384.

**6. The merged serve tests for the merged feature were not run** -> `cda40b446`.
Not run, and the review's remedy could not be taken as asked: this run may only run the plan's five named
modules, one at a time, and `serve/test_inkling2_nothink.py` / `serve/test_inkling2_frontend.py` are not among
them (CI's serve discovery runs both). What could be done without running them was done, and it found two real
breakages in the merged half of `serve/test_inkling2_frontend.py`:
- `test_which_configs_get_it` asserted `is_ik2_mini(Defaults.CFG)` is False. Upstream's `Defaults.CFG` is its
  Small config; ours is the Mini the setup writes here (`model_name: Inkling-2-Mini-UD-Q4_K_XL`), so the
  assertion failed on our fixture. The Small shape is now spelled out in the test (its IQ2_XXS-mix file set and
  its name - what `is_ik2_mini` reads in a hand-written config), and our Mini fixture asserts Mini.
- `test_config_effort` called `server.checked_config_effort`, which never came into Saguaro's server (#807);
  `serve/test_hy4_frontend.py:317` already skips that with the words "upstream's checked_config_effort (#807)
  is not in Saguaro's server", so this test is skipped the same way instead of raising AttributeError.
Both files compile, and every `server.`/`frontend.` attribute they touch now exists (checked by importing the
two modules and resolving each reference). `serve/test_inkling2_nothink.py` needed no change: its imports are
`serve.*` only, it uses the module-level `service`/`answer` helpers that exist here, and its three `server.`
references resolve.

## Low / nits

**7. Dead `unions=` wiring** -> `3a0bf18c9`. Fixed: the keyword is out of `OutputParser.__init__`
(its :1371 before the change) and the argument out of the call that passed it (serve/server.py:6753 before the
change, with the blank line the merge left there). Nothing in this tree sets `template.glm_dsa` - `serve/test_hy4_frontend.py:125` asserts its
absence - and upstream's union-schema half of the parser did not come with the merge.

**8. `EngineFault.engine_fault` / `.restarts` read nowhere; the docstring oversells** -> `cfe4feed6`. Fixed the
docstring, kept the attributes: the class is caught nowhere by name (raised at serve/server.py:7277, handled by
the `EngineDied` catch at :7252), so the #827 behaviour comes from that path, and the two attributes are
markers nothing reads. The attributes stay because they cost nothing and a reader that wants to tell a fault
from a death can use them; deleting them would be a wider change than the finding asks for.

**9. The #827 branch still sets `finish = "length"` and prints the old line** -> `5c406a476`. Fixed, and the
review's "dead-ish" is weaker than it looks: the `finish` that branch set is read by the request's `finally` -
the `self.ended` history row (:7302) and the `/metrics` row (:7336) - which runs on the raise path, so the
request was still booked as `max_tokens` reached. It is `"error"` now, and the log line says the answer was cut
there (not the token limit), as the exception does. `serve/test_server.py`'s NonFiniteRetry pins the
exception's words, not the log's, and asserts no `done` event, so it is unaffected.

**10. `lingFields`/`lingFitNote`/`lingDraftOptions` are dead code; upstream names in comments** -> `1d51346d1`.
Fixed by removing the 36-line block: `fieldsOf` has no ling dispatch, and this tree has no Ling family at all
(no `LING_KEYS`, no `ling_draft_of`, no ling row in serve/models.py), so the three functions' only caller was
each other. A four-line note says they come back with the deferred Ling wiring (1.2.6) beside the dispatch that
calls them. The `maya-ling` comment went with the block; the `maya-ik2` one went with finding 3. The
`maya-mm3` comment at :426 stayed - it is ours, pre-merge (scratch/models_pre.js:458), not something this
merge brought in.

**11. `is_ik2_mini`'s name-contains-"mini" fallback** -> `49e27091a`. Fixed: the fallback is Mini, and Small is
claimed only on positive evidence - `installer.ik2_quant`, or a hand-written config naming a Small file set
(`IK2_SMALL_QUANTS`, `IK2_SMALL_IDS`, the file-set ids) in its `model_name` or its GGUF's name. Checked on the
shapes: setup Mini/Small by installer, hand Mini by name, hand Mini with no marker (now Mini, which is the
bug), hand Small by name and by its IQ2_XXS/IQ1_S file, an ik2 config with nothing but its exe. No sampling or
effort level moves for any config: `MODEL_DEFAULTS["ik2"]` and `["ik2-mini"]` are the same numbers.

**12. The answer-risk list is missing `SAGUARO_IK2_SPLIT_FETCH`** -> `b8bcacca8`. Fixed: a bullet after
`--gpus 3..8` in REPORT-u85-merge.md's "Changes that can alter answers" - default ON where the split leaves
experts in host memory and the cards are of one kind (ik2_main.cu:5346 arms it unless `=0`, :5827-5833 the
lane-parity half), copies only (the same bytes through the same kernels as GPU 0 fetching them all, bits equal
per expert like the hot-cache entry), and it is on by default on a two-card Mini rig with experts in RAM, which
is exactly where the KL card should check it.

## Not changed, with the reason

- The `--parallel` family set (finding 1's other half): ours stays - see finding 1.
- `docs/INKLING2.md`'s `--gpus N, N up to 8` paragraph: left as the engine's own description. Our
  serve/models.py:552 still refuses more than two GPUs for an ik2 config, so the row cannot reach it; the
  REPORT's risk list already carries `--gpus 3..8`, and narrowing the doc would hide what the engine does when
  the args are written by hand. Not one of the review's findings.
- The `maya-mm3` comment in models.js: ours, pre-merge (finding 10).
- `EngineFault`'s unused attributes: kept (finding 8).

## Verification (this round, one at a time, no GPU, no servers)

- `serve/test_server`: **OK (213)**. `serve/test_priority`: **OK (95)**. `serve/test_dashboard`: **OK (99)**.
  `tools/run_qfn_serve_tests.py`: **OK (13)**. `serve/test_tools`: 29 ran, **1 error** -
  `JsonMode.test_schema_reaches_the_model (tools/ds4/chat_template.jinja)`, the pre-existing U84a case the
  merge report records; neither that test nor the template changed here. Logs: `scratch/fix-*.log`.
- `tools/saguaro/rename_upstream.py --check`: OK (`scratch/rename_check2.log`).
- `serve/web/models.js`: `node --check` clean (scratch copy). Python sources touched: `py_compile` clean.
- `serve/qfn_engine.py`: unchanged in `fba6d7e02..HEAD` (no extractor run due: `engines/qfn/serve/server.py`
  untouched).
- The two inkling2 serve suites: not run (constraint, finding 6); compiled, and their `server.`/`frontend.`
  references resolved against the imported modules.
- HIP syntax check: still impossible here (no ROCm) - CI gate, as in U84a and the merge report.

# Round 2 - merge with dev (REVIEW-RESULT.md's FIX-FIRST: "bring dev in and resolve the conflicts")

One finding: dev (`saguaro/qfn-first`, 6118d904e) moved 142 commits past our merge base `fba6d7e02` and the
branch no longer merges. A real `git merge saguaro/qfn-first` (no rebase): the conflicts were exactly the four
places the review names; everything else auto-merged (saguaro.py, serve/server.py, serve/frontend.py,
serve/test_inkling2_frontend.py, src/hy4/hy4_model.cu, src/ds4/ds4_model.cu, .github, CHANGELOG, docs).
Commits: `efd95c42f` (the merge and its resolutions), `ac981ef5d` (a resolution fixup - the staged add had gone
in before the last edit, see the fetch paragraph), `8e1e02f76` (the rename gate, below).

## src/ik2/ik2_main.cu hunk 1 (~12631): the #1381 nopin rule vs upstream's split_unpin_plan + pin_ram_check

Kept both, as the review says. What came in from dev (its commit `611567283` "upstream #1381: plans the two-GPU
split before pin_later, skips host pinning for GPU-1-held experts"): the layer tables (tab_blob/tab_sc) allocated
first (two_setup's off_tables fills them), and when `pin_later && g_two.want` the two_setup runs EARLY - before
the pins - so it says which experts not to pin. Their share is then never read into host blocks: at that point
every expert still starts `nopin` (the load's assign), so two_setup's `copy_in` takes the peers' experts straight
from the files' mapping - the RAM holds only what no GPU holds. The nopin rule keeps #1381's OR, widened from
`g_two.own` (GPU 1's own alone, dev's two-GPU world) to `g_held` - upstream's marker for every peer's own, so a
3+ GPU split skips host copies of all its peers' experts, the same reason the block above it is N-peer now.
Upstream's block is kept too: `split_unpin_plan(M, off_value)` and the `pin_ram_check` stay. Both mechanisms do
the same job upstream's way and #1381's way - and they must not both plan: split_unpin_plan is a *prediction* of
the peer's share (it fires under RAM pressure or SPLIT_PIN=0 and is consumed by the two_setup that runs later,
pass 0 of `two_setup_one`), while the early two_setup is the *exact* split, already executed and never run twice.
So where the early one ran, `g_split_unpin` is 0 - the prediction has no two_setup left to feed, and the marked
bytes would only wander through `pin_from_file` later - and where it did not (no split, or !pin_later),
upstream's plan runs exactly as v1.1.86 has it. That is also the answer to the review's alternative question:
upstream v1.1.86 does do #1381's job its own way - `split_unpin_plan` (src/ik2/ik2_main.cu:5433, called at
:12652) marks the peers' share out of RAM before the pins - but only as a prediction and only under RAM
pressure; dev's port is exact and unconditional. Both kept, the prediction gated off when the exact plan ran.

## src/ik2/ik2_main.cu hunk 2 (~13026): dev's early-setup path inside upstream's block

Upstream's block is kept whole - `pfx_reserve`, the split entry with its `peer_all` graph rule (which supersedes
dev's plain `SAGUARO_IK2_TWO_GRAPH` line: upstream's `tg ? atoi(tg) != 0 : g_mpart.on` rides the same env and
adds the parts default; dev's line sat in the shape this block replaced), the lane timings, `split_pin_rest`,
`ahead_setup`, `pfx_init` - and inside it dev's entry guard: `two_early_done ? g_two.on : two_setup(M, EC,
off_value, false)`. What the early setup fixed (kept): the split's room is planned before the pins, so the pins
skip what the peers hold, and the setup is not redone (a second two_setup would plan the room against its own
allocations - `two_room` would see the peers' own blocks as free space). Dev's `two_early_done` had to move to
function scope (beside `off_cache`): upstream's !off_cache split of the block broke dev's scope assumption.

Why a textual keep-both was not enough - the one place the two halves genuinely interact (commit `ac981ef5d`):
upstream's two_setup ends with `if (reserve) pfetch_setup(M, tier, value)`, and pfetch_setup's fetch timing
copies FROM `g_offs.host[lm]` - the pinned host experts (:5775). Dev's load order has no use for that array and
never needs it early, and dev had no SPLIT_FETCH at all; at the early call the pins have not run, so the array
is empty and its timing would fault. The merge defers it: the early call computes and holds out the staging
reserve exactly as upstream does (the peers' room is subtracted before any peer takes a byte, so the staging
still fits), saves the tier, and the split's entry at the lane - where the pins, the host array and
`g_offs.host` all exist - runs the deferred `pfetch_setup`, then rebuilds the tables the way two_setup does
after its fetch (`g_offs.tick = ~0ull; off_tables(M)`), because the early split's off_tables predates the fetch
and the token path's tab_tok wants the fetched marks. Upstream's ordering relative to the lane decision is
kept: pfetch's split-lane timing (its :5818 block) decides before the entry's `!g_pfetch` lane block sees it.
`split_pin_rest` inside two_setup stays a no-op on the early call (`g_split_unpin` is 0 there) and the entry's
`split_pin_rest` stays for the planned path.

## docs/HY4-FLASH.md: one hunk, both sides' facts kept

Our `HY4_KV_GROW` bullet (finding 5's row) and dev's `Elastic K/V on AMD (G12)` bullet both stay, one after the
other, hanging off the shared elastic-K/V paragraph; the `K, --kv-spill` wrap takes dev's two-space indent (the
conflict was only the indentation plus the two bullets - the sentence itself existed on both sides).

## docs/SETTINGS.md: one hunk, dev's sentence wins

The Pascal-tuning paragraph's build sentence: dev's side is the current truth (S11 dropped qfn's
`STRATA_EXPERIMENTAL_SM60` gate - engines/qfn/cmake/saguaro_old_names.cmake:24 only translates old cache entries
now, and tools/test_setup_qfn.py pins the gate out of the build), while our side named
`-DMAYA_EXPERIMENTAL_SM60` - an option that exists nowhere in the merged tree except in that doc line itself
(checked at HEAD). So: the sm_60/61/70 tier "needs the pre-Turing build ... a supported tier since 1.2.5, no
extra flag". Not a fact dropped: the flag our side quoted is gone, so quoting a gone name as live would have
been the false fact.

## The rename gate broke on dev's new text -> 8e1e02f76

`tools/saguaro/rename_upstream.py --check` (the review's own command) failed on the merged tree: dev's rewritten
tools/test_setup_qfn.py quotes the gone gate bare twice (:524 docstring, :649 the `assertNotIn` that pins it
out of the top CMakeLists), where pre-merge the tree only ever wrote `-DSTRATA_EXPERIMENTAL_SM60=ON`, and the
settings pass keeps build-flag spellings (`is_build_flag`) but rewrites bare old-prefixed names. The tool wanted
to rename the test's strings to `SAGUARO_EXPERIMENTAL_SM60` - a name that never was - so the name joined
rename_rules.ALLOW (the sanctioned "stays on purpose" list, same class as `STRATA_USE_HIP`: a name that lives
only inside engines/qfn's own project, which the tool skips wholesale). --check OK after (`scratch/devmerge-rename-check.log`).

## Builds (new dirs under scratch/, nvcc 13.1, no GPU)

- `scratch/u85dev-sm75-cuda`: fresh configure (`-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DMAYA_BUILD_TESTS=ON -DSAGUARO_QFN=OFF`, Release). `saguaro-ik2`, `saguaro-hy4`, `saguaro-ds4` + `ik2_plan_test`
  + `hy4_elastic_test`: 135/135, 0 errors (`scratch/u85dev-cmake-configure.log`, `scratch/u85dev-build.log`).
  Those are every engine the merge diff touches: its src/ part is exactly ik2_main.cu, hy4_model.cu,
  hy4_elastic.hpp, ds4_model.cu (no mm3/glm/kernels/core source moved), and the block the review calls
  kernels/core is engines/qfn's own strata core+kernels, built next. ik2_main.cu's own warnings are the same
  eight carried from the pre-merge sm_75 build; dev's hy4_model.cu rides two style warnings of its own
  (#940-D at :8668, #177-D ffe) - compiled as dev has it, warnings not errors with MAYA_WERROR off.
- `scratch/qfn-sm75`: `tools/qfn/build.sh` with `QFN_GGML_DIR` pointed at the pinned-commit llama.cpp this
  configure had already fetched under scratch/ (same `3cf03257f` as setup.py's pin): **QFN BUILD OK** -
  saguaro-qfn + libstrata_kq.so + libstrata_kq_tab.so (`scratch/qfn-sm75.cmake.log`, `.build.log`).
  `serve/qfn_engine.py`: still byte-unchanged - the merge touches neither it nor `engines/qfn/serve/server.py`
  (diff empty), so no extractor run is due, and nothing here touched it.

## Tests (this round, one at a time, no GPU, no servers; logs scratch/devmerge-*.log)

- `ik2_plan_test`: **ok**. `hy4_elastic_test`: **ok** (both from the new build).
- `serve/test_server`: **OK (213)**. `serve/test_priority`: **OK (95)**. `serve/test_dashboard`: **OK (99)**.
  `tools/run_qfn_serve_tests.py`: **OK (13)**. `serve/test_tools`: **OK (29)** - the ds4 chat_template case that
  errored on the pre-merge branch now passes; the merge changed neither the test nor that template (checked),
  dev's auto-merged ds4/serve changes land it.
- `tools/saguaro/rename_upstream.py --check`: **OK** after the ALLOW line.
- HIP syntax check (`tools/hip_syntax_check.py --rocm ...`): **not run** - the toolchain the review names
  (`/data/llm/toolchains/rocm-7.1-syntax`) is outside this worktree and this run may not touch any path outside
  it, and nothing inside the worktree carries ROCm's clang-20 or HIP headers (the tool takes `--rocm`/
  `SAGUARO_HIP_SYNTAX_ROCM`, there is no copy under scratch/). So it stays the CI gate it was in U84a and the
  merge report. What this run does cover: the sm_75 CUDA build compiles the same ik2_main.cu with the HIP arms
  compiled out, `split_unpin_plan` returns 0 under `MAYA_USE_HIP` as upstream has it, and none of the resolution
  adds HIP-conditional code of its own.
- The two inkling2 serve suites: still not run (not named here either); the merge auto-resolved
  serve/test_inkling2_frontend.py on top of finding 6's fixes.
