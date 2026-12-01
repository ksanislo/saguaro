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

# Round 3 - the review of this branch (REVIEW-RESULT.md as committed at `53a327bf5`, verdict FIX-FIRST)

The review's ten findings, each in its own commit, on top of `53a327bf5` (F2 and F9 split in two where a fix
has two homes: the code and its tests, the comment and the report line). Three more things CI is red on, found
by running the modules the review names as never run by anyone: two in their own commits, one inside finding 2's
test commit, because the merge artifact it is only shows up once those tests run. Nothing outside the
worktree; logs and temp files under `scratch/`. `serve/qfn_engine.py` was not touched by hand and is still
byte-unchanged - nothing here touches `engines/qfn/serve/server.py`, so no extractor run was due, and none was
faked.

## Blocker

**1. The merged `INFO` line broke the pin `serve/test_new_engines_ui.py:492` puts on it** -> `033fd0c28`.
Fixed, ending the line as ours always did: `... watchdog_s=%d path=%s\n`, upstream's ` starts=1 think=1` gone
(`src/ik2/ik2_main.cu:13839`). The review left the choice open; this end was taken because both words advertise
what this tree does not have. `starts=` is upstream's GEN opening for a server-required tool call - the engine
reads a `starts=` key and the server sends openings (`Service.prepare`, `StrataEngine.sampling_keys`,
`openings_left` and their three tests), none of which is here: those serve pieces stayed deferred at U84a, and
after this line the only `starts=` left in `src/ik2/ik2_main.cu` is the comment saying why the word is not
printed, and nothing in `serve/` reads one. `think=` is read
by nothing either; the Inkling thinking word here is `maya_quants.is_ik2_mini` at `serve/server.py:11287`, which
the INFO line does not carry and does not need. Taking upstream's line and updating the pin would have made the
test certify a capability the engine does not have, so the line went back and the pin stands. What upstream's
half of that line was right about stays: `gpus=%d` keeps `1 + g_n_peer` (the three-to-eight-GPU pairing the plan
took), and the four literals that test asserts are each present exactly once now.

## High

**2. The streaming half of Inkling's tool calls did not come in - its docstring, its fields, its report line
and its absence from the tests all did** -> `a194de4d5` (the code), `bda0a17e9` (its tests).
Fixed by taking upstream's side, whole: `_stream`, `_end_call` and the scan's four patterns added, `_text`'s
call mode returns `self._stream()`, the `INK_CALL` mark re-arms with `_reset_stream()`, both segment ends go
through `_end_call`, `finish`'s docstring says what an unfinished streaming call does. The class is now
byte-identical to upstream v1.1.86's (checked by extracting both and comparing), so the paragraph about a client
seeing a long file being written is what the code does. The other option - restore the old docstring and delete
the state - was rejected on the plan's own rule ("port upstream's fix onto ours where it fixes something ours
still has"): the stall is ours still (the whole call landing only at `<|end_message|>`, and a client's
max_tokens losing it), `OutputParser`'s `jstr` path that carries the pieces is already in our tree and is
upstream's own, byte for byte where this matters, and the report already claims the fix. What changes for a body
that breaks after its head is upstream's stated change (it was text, now it is the call as far as its JSON
went), and the note half (`armed` / `note` / `release`, the part that did arrive) is untouched: the two meet
only at `_reset_stream()`, which upstream calls in the same place.
Upstream's five tests came with the code: `test_streamed_call_ends_where_its_json_stops`,
`test_unfinished_call_is_left_open`, `test_other_shapes_as_before` and the `Streaming` class's
`test_bodies_however_cut` / `test_a_long_write_streams`; our `test_unfinished_call_is_text` was the whole-call
era's and asserts the opposite of what a streamed call does, so it goes with the code it described.

## Medium

**3. `tools/maya_quants.py:79-81` is upstream's `model_key` body, dead, inside `model_defaults`** ->
`a43f1997b`.
Fixed: the three lines and the duplicate `IK2_MINI` are gone; `model_key`, `GLM53` and `is_glm53` exist nowhere
in this tree (grep over `tools/` and `serve/`), so nothing ever reached them and `py_compile` could not see
them. The rule they carried is kept where it belongs - `model_defaults` asks `is_ik2_mini(cfg)`, as upstream's
`model_key` does, instead of "any `installer.ik2_quant`", which would read a Small install's own quant as
Mini's row; both rows are the same numbers so nothing moves today (`model_defaults` of a Mini, a Small, a
Strata pack and a hand-written Mini config all still `({'temperature': 1.0, 'top_p': 1.0}, 'high')`), it is the
wrong name on the path the Small entry walks in 1.2.6.
`is_ik2_mini`'s docstring said `serve/server.py:11284` for the hidden thinking; the merge moved it to `:11287`,
and says so now. `SHOWN_KEY` is *not* removed - see "Not changed".

**4. The lane calibration's default folder moved from `~/.saguaro/` to upstream's `~/.maya/`** -> `158b5120a`.
Fixed as the review asks: the default is `~/.saguaro/ik2-offload-calib.txt` again - the dot-dir every other file
this install writes lives in (`tools/maya_bench.py:44-45`'s `~/.saguaro/locks` and `~/.saguaro/hot`) - and
`~/.maya/ik2-offload-calib.txt` is kept as a read fallback for a key our file does not have, so an install that
learned its lane under Project Maya is not back to re-measuring the CPU lane on every load
(`ik2_main.cu:6296+` is that measurement). Read only: what is learned now is appended to ours, and
`SAGUARO_IK2_CALIB` naming a file leaves no second file to look in. The key is the same shape in both builds
(GPU, RAM, cores, rows form, lane, C/F), so the numbers are the same kind of thing; reading the old name
beside the new one is the pattern `tools/test_config_names.py:381` pins for `.maya-switch.json`. The comment at
`:6278` that still said `~/.saguaro` agrees with the code again. The merge's other half of that hunk went too:
the read loop existed twice - upstream's `lane_calib_read()` with no caller at all (nvcc's `#177-D` for it, gone
now) and dev's copy inlined in `lane_init` - and the function is the single reader, called once per file.

## Low / nits

**5. Four user-visible lines name the engine `maya-ik2`, and the rename gate's rules walk past them** ->
`82b5eb391`.
Fixed: `pin_ram_check`'s two (`:10230`, `:10233`), the pinned-in-pieces note (`:12914`), the `--parallel` note
(`:13820`) and - since it is the same word in the same shape - dev's own drafter-left-out note (`:12496`) print
`NOTE saguaro ik2: ` now, as the file's other 17 notes do. Nothing parses the prefix: `serve/server.py` matches
`"NOTE "` alone and echoes it as `[saguaro] ...`, and `maya_bench`'s two drafting patterns match the sentence
(`MEASURED_LINE`, `MEASURING_LINE`), not the name.
The gate part is fixed at the table, not by leaving the lines: every `LOG_RULES` entry needs a quote directly
before the name, so a level word in between (upstream's `NOTE maya-ik2:` and `END maya-ik2:`) is invisible to
all eight. One rule added after `"maya-ds4: x"`: `(["'])(LEVEL )?(maya|strata)-(name)` with the level word from
a fixed list, replacing with `<level> saguaro <name>`. Anchored on the quote and on the level word, so
`"not a maya-ds4 pack: ..."`, `'CUDA's maya-ds4 only:'` and an already-renamed line are left alone; idempotent
like the rest; tried on those shapes before committing. `rename_upstream.py --check` over the tree: nothing to
rename, CHECK OK - the rule has no work today, it is there so the next intake's notes are not.

**6. The half-wired Inkling-2-Small entry** -> `de50e7e23`.
Fixed the half that is a plain bug: `ik2_vision_model(small)` used its argument for the label only and read the
top-level manifest for both sizes, so a Small setup was offered Mini's BF16 mmproj (`Inkling-2-Mini-Maya-GGUF`,
its files and sha256) under "Inkling 2 Small's vision tower ... (F16)", and it never read `ready` - which left
`ik2_vision_step`'s "holds Inkling 2 Small's vision tower back (`ready`: false)" line (`:9583`) able to fire
only in the opposite case (Mini's tower missing) and never in its own. Both are upstream's now: the table is
`ik2_man(small)`, and `ready` false keeps the tower from being offered. Nothing reachable moves today, as the
review says - `ik2_small()` can be true (`--model inkling-2-small` -> `iq2_xxs-mix`) but `ik2_entry` has no
small table and stops the setup with "names no Inkling 2 Small" before any download, and both existing callers
(`serve/model_pull.py:75`, `tools/test_setup_ik2.py:102`) pass no argument. Checked on the functions:
`ik2_vision_model()` -> `mmproj-Inkling-2-Mini-BF16.gguf` (0.6 GB) from the top table,
`ik2_vision_model(True)` -> `mmproj-Inkling-2-Small-F16.gguf` (0.7 GB) from the small one, and a `ready: false`
in that block now yields `None`, which is the case `:9582` reports.
`ik2_entry` / `ik2_published` stay as dev has them: the Small setup entry is deferred to 1.2.6 by the plan and
this report, and wiring it here would be the very step the review warns is not ready.

**7. `serve/server.py:7021` is the one `parser.release()` not wrapped in `with_lp(...)`** -> `5443207e4`.
Fixed, and with it the `parser.feed(held)` directly above it, which had the same gap: the loop-guard stop's last
two calls now take `was = parser.state` and go through `with_lp`, as the answer's end (`:7224`, `:7278`) and the
non-finite cut (`:7273`) do. Invisible on Inkling today, exactly as the review says - its INFO names no
logprobs, so `n_top` is None and `with_lp` passes the events through - and on an engine that does report them it
is the difference between the last buffered numbers being attached to the text they belong to and being attached
to nothing, or to the reasoning that ended before the note.

**8. The coverage claim about `serve/test_dashboard` and models.js** -> `9291f66ac`, in the report.
Corrected as the review prefers (the report, not the code): round 2's line said the module "renders models.js
through node, so the restored `ik2Fields` is exercised". What it does is load it - the node run is
`serve/test_dashboard.py:1797`'s version-string test importing the file - so it proves the file parses and its
top level runs; no test calls `fieldsOf`/`ik2Fields`. The sentence now says that, and keeps what is separately
known (the function is byte-identical to dev's, one `hy4Fields`, dispatched at `serve/web/models.js:302`).
No test was added for the Inkling rows: they read fields our `serve/models.py` does not send (finding 3 of round
2, kept ours), so a call to `ik2Fields` would assert the guarded-degrade path only, and that is a 1.2.6 job
with the Small fields, not a wording fix dressed as coverage.

**9. `src/ling/ling_model.cu` is built by nothing, and one comment names a dead setting** -> `73f7a137a` (the
comment), `9291f66ac` (the list).
The comment at `src/kernels/cuda/glmd_dec.cu:325` said `MAYA_GLMD_MLA_DEC` where `:315` reads
`SAGUARO_GLMD_MLA_DEC` and `include/maya/kernels/glmd_dec.hpp:16` documents that name - the one line that
explains what `any_device` does beside a setting nothing reads. Fixed. Ling's half is a report line: `+7` is the
trailing `any_device` argument at `:2136-2137` / `:4122-4124`, no target names `src/ling` (nothing in
`CMakeLists.txt` mentions it, and its test went by path at U84a), so it joins the report's "Half-ported upstream
files no build names" with its neighbour `src/kernels/cuda/glmd_dec.cu`, which the sm_75 configs and CI's steps
compile neither (its names appear only in `cmake/glm_dsa.d/`). No CMake target was invented for either: a build
that nobody asked for, for an engine this branch does not ship, is how half-ported files get *worse*.

**10. The split's room is planned before the prompt scratch is reserved** -> `9291f66ac`, a line in the report.
Added to the `--gpus 3..8` bullet, which is where the answer risk already rides: dev's early split plans the
experts' room at `ik2_main.cu:12637-12639`, before `pfx_reserve` at `:13041`, where upstream reserves each
peer's scratch first and plans its experts from what is left - so a peer short of room keeps its experts here
and leaves that GPU's prompt pass to GPU 0 (`:4424`'s line) where upstream would shrink its expert share. Same
experts, different cards, on such rigs only; one- and two-card runs are outside it, and the KL card is where it
is measured.

## Red in CI, found by running what the review said nobody had run

**11. `serve/test_inkling2_frontend.py` was red at HEAD too** -> inside `bda0a17e9`.
The module the review names as disclosed-unrun fails 4 subTests of `test_reasoning_stays_out_of_the_answer` at
`53a327bf5` (41 tests, the same 4 with this round's edits backed out:
`scratch/fixr5-baseline_head_test_rename_upstream.log`'s companion
`scratch/fixr3-baseline_head_test_inkling2_frontend.log`) for a reason with nothing to do with streaming: the
merge put upstream's `PicTok` on top of our `InkTok`, which has carried `<|unused_200054|>` since `d7171ea31`,
so the mark sits twice in `SPECIALS` - and a fixture tokenizer's two ways of reading a duplicate disagree
(`special_tokens` keeps the last index, 274; `ByteTokenizer.encode` takes the first, 273), which is why the
prompt's placeholder count asked for an id its own tokenizer never emits and found 0. The class is the merge's
(upstream's `PicturesThinkingOff`, adapted), so this one is the intake's, not dev's. `PicTok` is dropped rather
than the entry, because `InkTok` alone is what the test wants. 45 OK now.

**12. `tools/test_rename_upstream.py`: two needles our tree re-wrote for reasons that are not the rename** ->
`d7e981b17`.
`M1FromV1178` renames v1.1.78's text with the tool and asks for our committed line at the same needle. Both are
red at `53a327bf5`, where I reproduced them (35 OK + the same 2,
`scratch/fixr5-baseline_head_test_rename_upstream.log`) and so in CI's tools step; one predates this merge and
one is its own. `docs/RELEASE-CHECKS.md`'s "All three sit on `./maya.sh --bench`" became "The first three sit on
..." when that intro gained a fourth check - dev's tip has the new wording already, so that one has been red
since that docs pass. `src/core/glm_window.cu`'s 02c95f94a comment is the merge's: dev's line is the fixture's
12-space line byte for byte, this branch has it at 16 spaces and re-wrapped, because the block moved. In both
the tool's rename is right - the two lines differ only in what our tree changed - so what is stale is the
comparison, not the rule. Both entries now point at a line of the same file that no one re-touched and that the
tool still renames byte for byte (the doc's `--compare` row of the FULL definition, the very command `b2e85aa52`
renamed; `SAGUARO_GLM_WIN_MLA=0`, the same kind of comment mention). Same families, same files, nothing
dropped. (For the record: `d7e981b17`'s message says both were reproduced at `6118d904e`; the baseline I ran is
HEAD's, which is 2 failures, and only the doc line is older than the merge - the paragraph above is the
accurate version.)

**13. `drafting_choice`'s new fallback was dead behind dev's `or` line** -> `e6e69f1b5`.
v1.1.86 added "drafts offered and nothing named the drafter -> drafting on" to `tools/maya_bench.py`; the merge
brought those lines in *and* kept dev's `said = said or "no drafting"` at the end of the family block, which
filled `said` before the fallback could see it. `tools/test_bench.py`'s line that came with upstream's fix -
`drafting_choice([], {}, [], a, "hy4")` = "drafting on, 75% of drafts accepted" - has been red here since
(`tools/test_bench` 50 OK + 1). Upstream v1.1.86 has no `or` line; dev's `qfn` branch stays, the `or` line goes.
What can read differently is what upstream fixed and only there: no drafter named *and* drafts kept -> "drafting
on" in the bench header, where it said "no drafting" beside a run that kept 150 of 200 drafts. Nothing named and
nothing offered is "no drafting" as before, so the ik2 / ds4 / glm / qfn cases and both measurement cases land
where they did. 51 OK.

## Not changed, with the reason

- **`SHOWN_KEY` (`tools/maya_quants.py:245`) stays unread.** Nothing here reads it and it changes no behaviour,
  as the review says; deleting it is also defensible, but it is upstream's table for the Small file sets and it
  arrives with the Small entry that makes it readable (`shown()` takes the family's name here; upstream reads
  the table there, and `saguaro.py`'s `ik2_cfg_shown` names a Small install by hand meanwhile). Its comment now
  says exactly that, so it reads as waiting rather than as an artifact.
- **`ik2_entry` / `ik2_published` are not wired to the small table** (finding 6): the entry is deferred by the
  plan and the report; the fix removes the wrong-tower-under-the-wrong-label trap, it does not open the door.
- **No `starts=` / `think=` support was ported** (finding 1): that is the deferred serve work, and this round's
  rule was to stop advertising it, not to grow it.
- **No CMake target was added for `src/ling` or `src/kernels/cuda/glmd_dec.cu`** (finding 9): report line only.
- **No `ik2Fields` test was written** (finding 8), as above: it would test a guard, not a card.
- **The five `NOTE` renames did not touch `tools/test_bench.py`'s fixture lines** (`:272-273` quote upstream's
  `NOTE maya-ik2: ...`): `maya_bench` matches the sentence, so the fixtures still describe a real engine line,
  and rewriting them to a line some other build prints would make the test less true, not more.
- **`ik2_vision_step`'s `:9582` message** was left worded as it is: with finding 6 fixed its condition is
  finally reachable, so it needed no edit.

## Verification (this round, one at a time, no GPU, no servers; logs `scratch/fixr*-*.log`)

The plan's five, on the fixed branch:

- `serve/test_server`: **OK (213)**. `serve/test_priority`: **OK (95)**. `serve/test_tools`: **OK (29)** (the
  ds4-template case the merge report carried as an error passes, as in round 2). `serve/test_dashboard`:
  **OK (99)**. `tools/run_qfn_serve_tests.py`: **OK (13)**.

The CI-discovered modules the review names as never run here, and the ones covering this round's own edits:

- `serve/test_new_engines_ui`: **OK (39)** - the blocker's module, with node present as on the runner.
  `serve/test_inkling2_frontend`: **OK (45)** (the five streaming cases in, the 4 subTests fixed).
  `serve/test_inkling2_nothink`: **OK (17)** - the note half beside the now-live streaming.
  `tools/test_bench`: **OK (51)**. `tools/test_inkling2v_patch`: **OK (6, 1 skip)** - its mtmd half wants
  `third_party/llama.cpp`, which CI checks out (`tests.yml:18-27`) and this worktree does not have.
  `tools/test_rename_upstream`: **OK (37)**, run because `rename_rules.py` was changed.

Builds and gates:

- `saguaro-ik2` rebuilt clean in `scratch/u85dev-sm75-cuda` (nvcc 13.1, sm_75) after the INFO line, the
  calibration path and the NOTE names: 0 errors, and the `lane_calib_read` `#177-D` is gone with the duplicate
  reader. No other source of that build changed this round; `src/kernels/cuda/glmd_dec.cu`'s edit is a comment
  in a file no build here compiles (finding 9), so nothing of it is compile-provable from this worktree.
- `tools/saguaro/rename_upstream.py --check`: **OK** (2026 files, nothing to rename) before and after the new
  rule; the rule was tried on six shapes first, including idempotence.
- `tools/check_hip_compat.py` (CI's AMD-name gate): **OK**. The HIP compile itself stays CI's gate: no ROCm, no
  hipcc inside this worktree, as in the two rounds above and in U84a.
- `python -m py_compile` on every Python file this round touched; `serve/qfn_engine.py` untouched and
  byte-unchanged (its source `engines/qfn/serve/server.py` was not touched, so no extract was due).
