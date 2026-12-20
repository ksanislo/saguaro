VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT.md — gl0-2-loader, second pass (job GL0.2, Muse Glimmer 1.5 30B GGUF loader + describe() + --describe CLI)

Second-pass review of `git diff ba4dc3f9bb7b83bda264738a753e92c64870262a..HEAD` against PLAN-gl0-2-loader.md,
REPORT-gl0-2-loader.md, and the binding inputs (ref/PLAN-glimmer.md §3/§4/§7, ref/DECISIONS-ken-glimmer.md, and the
manager's real-header record ref/real-headers-1219.txt that the post-review fix names as binding). The first pass
(6c61d3c86) returned MERGE-WITH-NITS; since then three commits landed: 251d8df97 (the drafter vocab derivation +
its 5 test checks), 4f3d2f74b (first-pass nit N1, the CMakeLists EOF newline), 7d83e1515 (the report update; its
obligation-6 wording fixes first-pass nit N2). Both first-pass nits are addressed (verified below). I re-reviewed
the full range with emphasis on the post-review delta, and re-ran every plan-named check first-hand, CPU-only.

The post-review fix is correct and well-grounded: the manager's record of the real drafter header carries no
`dflash.vocab_size` key (ref/real-headers-1219.txt:5-24; the trunk's does, :282), the loader required it, and the
tree's own dflash loader has never read the key (src/metal/glm_metal_dflash.cpp:114-128 reads the trunk's vocab) -
so the published 3-file pack would have been refused at load before card obligation 1 could run. `derive_dflash_vocab`
(models/glimmer/loader/gguf_loader.hpp:487-497) takes the selector_predecessor.weight shape's non-rank dimension,
handles either dim order, throws one named line when neither the key nor the tensor is there, and map_tensors' shape
check then verifies the derived value against both selector tensors (dflash_specs gguf_loader.hpp:397-398). I checked
the derivation against the record: the real selector is [256, 202048] with selector_rank 256 → 202048, the trunk's
vocab (:282) - equal. The tiny fixture's [64, 256] → 256 (loader_test.cpp:236-239). With the key present the path is
unchanged and strict (gguf_loader.hpp:248; the non-integer refusal stays, loader_test.cpp:437-439).

I re-ran every plan-named check myself (logs under scratch/, one at a time, CPU-only): glimmer_fixtures Passed;
glimmer_loader_test Passed + the binary directly - **116 checks, 0 failures** (the report's figure: 113 + 3 new);
glimmer_loader_py Passed + the file directly with --describe-bin - **14 tests, OK, no skips** (12 + 2 new, the real
CLI driven end to end including both vocab tests); glimmer_ref_test (gl0-1's, for completeness) Passed. The CUDA
sm_75 build (scratch/build-cuda-sm75, nvcc V13.1.115 at /usr/local/cuda-13.1/bin/nvcc, arch 75, MAYA_GGML_DIR at
the pinned 3cf03257 checkout): rc 0, converged - the glimmer units were already current with the fix (built 20:08,
after the 20:00 source change; my run rebuilt only the remaining stale units), 0 `error:`/`FAILED` lines
(scratch/review2-cuda-build.log); the coder's full-tree log ends [722/722] with 0 error/FAILED lines
(scratch/cuda-sm75-build.log, re-verified); all four glimmer tests pass under this configuration too. The plan's HIP
syntax check, the exact command: **91 of 91 clean for gfx1201, rc 0** (scratch/review2-hip-check.log). The first
pass's hand-recomputation of every §3 number still stands and is unaffected by the delta (the fix touches no
byte-count path when the key is present; the synthetic no-vocab pack reproduces drafter_total 1,870,369,792
byte-identically, test_loader.py:405-415). One new finding, N1 below: the test's synthetic drafter type table and
the manager's record disagree on the conv_base tensors' type, which moves a non-plan-pinned number and could trip
the report's obligation-1 wording at the manager's card run.

## Findings by severity

### FIX-FIRST

None. Every item the plan requires is done and re-verified here (table below); nothing was deferred by the coder;
no test changed from answered to refused and no assertion weakened (the post-review test edits are pure additions:
loader_test.cpp +14/-0, test_loader.py +21/-0).

### Nits (no code action required to merge; N1 needs the manager's eye before obligation 1)

**N1 - the tests' synthetic drafter type table says conv_base is BF16; the binding real-header record says F32.**
loader_test.cpp:164-170 (real_types) and test_loader.py:195,197 mark attn_conv_base / ffn_conv_base as BF16
(the table's comment, loader_test.cpp:162: "the drafter's conv + selector BF16", mirrors PLAN-glimmer §3's
"BF16 conv/selector" shorthand, ref/PLAN-glimmer.md:175), but the manager's record of the real file has both
conv_base tensors at F32 (ref/real-headers-1219.txt:256 `blk.0.attn_conv_base F32 [6656, 2, 2]`, :262
`blk.0.ffn_conv_base F32`; conv_proj stays BF16, :257). The widths differ (4 vs 2 B/element), so the pinned
drafter_total is a BF16 number: 1,870,369,792 B (loader_test.cpp:335, test_loader.py:412, REPORT:76); with the
record's F32 conv_base the real pack's drafter_total is 1,870,902,272 B - +532,480 B (2 x 53,248 x 5 layers; I
recomputed both by hand from the tree's block table). Consequences, bounded: (a) no plan-required number moves -
the plan's table test names per-layer bytes, 13.89 GiB on the card and 4,160 / 6,760 / 39,936 / 20,480 B per token
(PLAN-gl0-2-loader.md:22-23), none of which involves drafter bytes, and §3's rounded "1.87 GB (1.74 GiB)" holds
under either type; (b) the loader itself is unaffected - it reads the real file's types at load (map_tensors,
gguf_loader.hpp:442-452); (c) but REPORT obligation 1 says the real pack "must print exactly the section-3 table
above" (REPORT:105-108) and that table carries drafter_total 1,870,369,792 (REPORT:76) - if the record is right,
the manager's card run prints 1,870,902,272 there and the obligation as worded fails on a cell that was never a
plan requirement. Resolution is the manager's (the real file is outside any worktree): confirm the drafter's
conv_base type; if F32 stands, fix real_types()/the two pins/test_loader.py's conv_base id and the report's
obligation-1 wording (or drop the exact pin - §3's rounded figure is what the plan binds). Until then the tests are
self-consistent and green, which is why this is a nit and not a merge blocker.

**N2 - the plan's binding cite "D-054" is dangling in this tree.** PLAN-gl0-2-loader.md:11 (and the code/test
comments at gguf_loader.hpp:7,58,87,403; loader_test.cpp:3,356; test_loader.py:3,35) cite D-054, but no file in
the worktree defines it (ref/DECISIONS-ken-glimmer.md runs Q1-Q10 with no D-ids; a tree-wide search finds only
these cites; the D-05x series appears elsewhere only as prose, REPORT-int-14h.md:11). No functional impact - the
plan's own text fully specifies the behavior ("name the tensor and type in one error line, never an abort") and
the code implements exactly that (gguf_loader.hpp:89-97, :431-461), tested at loader_test.cpp:356-388 and
test_loader.py:317-330 - but the cite cannot be checked against its source here. Plan-authoring artifact, for the
record.

### Info (for the record; nothing to fix)

**I1 - the first pass's I1-I5 all still stand** (absent drafter/mmproj tolerated visibly, gguf_loader.hpp:565-574;
split GGUFs refused one-line, :417-418; describe()'s vision part is capabilities not a numeric buffer, :827-828 -
correct GL0.2 scope; the synthetic key sets match the record's key sets - I re-compared all 17 trunk + 19 drafter
`muse-glimmer.*` / `dflash.*` keys in ref/real-headers-1219.txt against geometry_from_meta /
dflash_geometry_from_meta and every key maps or is optional as treated, the drafter's `attention.value_length`
included, which the tree's own dflash loader also ignores; DFlashGeometry still does not check vocab > 0 - now
moot for the vocab-less path, since derivation + the selector shape check cover it).

**I2 - two ordering edges in the new path, both harmless.** `derive_dflash_vocab` runs before
`validate_dflash_geometry` (gguf_loader.hpp:503-504), so a drafter with both a vocab-less header and an invalid
selector_rank reports the rank-mismatch line ("carries no selector_rank N") rather than "selector_rank must be
positive" - still one named line, never an abort. And a header carrying `dflash.vocab_size` with value 0 falls
through to derivation (`d.geo.vocab <= 0`, :503) - vocab 0 is unusable anyway, and map_tensors verifies whatever
was derived against every selector tensor, so the outcome is still a named refusal or the real vocab.

**I3 - the record's mmproj section carries a "type3" placeholder** (ref/real-headers-1219.txt:637-639, 810
tensors). GL0.2 only size-checks the mmproj (magic + version + bytes, gguf_loader.hpp:530-546) and never parses
its types - the plan forbids loading it ("not loaded: GL1.5 streams it", PLAN-gl0-2-loader.md:9) - so this touches
nothing today; it is the first thing GL1.5's streaming path will read.

## What I re-ran (CPU-only, one at a time; logs under scratch/)

- `ctest -R "^glimmer_fixtures$"` (scratch/build-gl02): **Passed** (0.51 s).
- `ctest -R "^glimmer_loader_test$"`: **Passed**; the binary directly: **116 checks, 0 failures**, rc 0 - the
  report's figure exactly (113 + the 3 new: the derivation over the tiny fixture's selector, the vocab-less meta
  parsing to 0, the non-integer vocab refusal).
- `ctest -R "^glimmer_loader_py$"`: **Passed**; `python3 tools/glimmer/test_loader.py --describe-bin ...` directly:
  **Ran 14 tests, OK** - no skips, the real `glimmer_describe` binary exercised end to end, including
  test_drafter_without_the_vocab_key (synthetic no-key drafter → identical section-3 numbers, drafter_total
  1,870,369,792) and test_drafter_vocab_neither_key_nor_selector (refusal naming `dflash.vocab_size`).
- `ctest -R "^glimmer_ref_test$"` (gl0-1's, completeness): **Passed** (2/2 with its fixture setup).
- CUDA sm_75 build, `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`
  (scratch/build-cuda-sm75; nvcc V13.1.115 confirmed): **rc 0, converged** - 5 steps (build_id + the two remaining
  stale units + links), 0 `error:`/`FAILED` (scratch/review2-cuda-build.log; the only warnings are pre-existing
  #177-D in src/ik2, not this job's). The glimmer binaries there were built 20:08, after the fix's 20:00 source
  change, so they carry 251d8df97; my run confirmed restat holds. The coder's full-tree log ends `[722/722]`,
  0 error/FAILED lines (scratch/cuda-sm75-build.log). All four glimmer tests pass under this configuration
  (4/4). Compile-only - no GPU touched.
- HIP syntax check, the plan's exact command (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`):
  **91 of 91 HIP compiles clean for gfx1201, rc 0** (scratch/review2-hip-check.log). `-fsyntax-only`: no GPU,
  no link.
- No engine run, no GPU test binary, no nvidia-smi anywhere in this review.

## The post-review fix, checked against the record key by key

- The record's drafter section (ref/real-headers-1219.txt:1-263) carries no `dflash.vocab_size` (the trunk's does,
  :282, 202048) - the fix's premise, confirmed. The tree's own dflash loader never read the key
  (src/metal/glm_metal_dflash.cpp:114-128; its vocab is the trunk's `g.n_vocab`, :130, :323) - the report's claim,
  confirmed.
- `derive_dflash_vocab` (gguf_loader.hpp:487-497): real selector [256, 202048] (record :252) with rank 256 →
  202048 = the trunk's vocab; tiny fixture [64, 256] with rank 64 → 256 (loader_test.cpp:236-239 pins it); either
  dim order handled; no tensor or a rank-less shape → one named line; neither dim equal to the rank → one named
  line. `selector_rank` is read strictly before derivation (gguf_loader.hpp:266), so the derivation's input is
  always the header's.
- The derived value is verified against every selector tensor by map_tensors' shape check
  (dflash_specs {rank, V} for predecessor and successor, gguf_loader.hpp:397-398; the check at :435-441) - the
  report's claim, confirmed. The synthetic no-key pack reproduces drafter_total 1,870,369,792 byte-identically
  (test_loader.py:405-415) - the derivation changes no number when the key would have said the same thing.
- All 19 `dflash.*` keys in the record map or are optional exactly as dflash_geometry_from_meta treats them
  (vocab_size now optional-by-derivation; causal/target_layers/conv/selector keys as before); all 17
  `muse-glimmer.*` trunk keys likewise (value_length 128 == key_length 128 passes the strict check, record :280-281
  region). The record's tensor totals match the spec sets: 731 trunk (3 + 52 x 14, main_specs
  gguf_loader.hpp:344-363) and 81 drafter (3 + 5 x 15 + 3 selectors, :375-398); the enumerated shapes I spot-
  checked (fc [33280, 6656], token_embd/output [6656, 202048], blk.0 attn_q [6656, 4096], attn_output [4096,
  6656], ffn_down [19968, 6656], conv_base [6656, 2, 2], conv_proj [6656, 1664], selectors) all agree with
  main_specs / dflash_specs. The one type disagreement is N1.
- First-pass nit N1 fixed (4f3d2f74b): models/glimmer/CMakeLists.txt now ends with a newline (the diff's
  `\ No newline at end of file` marker is gone). First-pass nit N2 fixed (7d83e1515): obligation 6 now records the
  manager's slice as made (REPORT:119-121, 232accb06), no "once the manager fetches it".

## Checks the brief asks for, with file:line

- **Correctness bugs:** none in the delivered code. The fix is correct for the real pack (above); every §3 number
  the plan binds re-verified by the first pass's hand-computation and unaffected by the delta; the D-054 path still
  collects and throws together, one named line each, never an abort (gguf_loader.hpp:431-461; describe_main.cpp:72-75
  catches to stderr, rc 1). The one cross-input disagreement (N1) is in a test's synthetic type table and the
  report's obligation-1 wording, not in the loader - the loader reads the real file's types.
- **Feature OFF unchanged:** the only behavior change is the vocab-less drafter header - previously a refusal,
  now a derivation; with the key present the path is byte-identical to before (gguf_loader.hpp:248), and the tiny
  fixture carries the key, so all 113 pre-existing checks run the old path and pass (116 = 113 + 3 new). The whole
  job is additive: the only pre-existing file touched in the range is CMakeLists.txt (+2, the family
  subdirectory, CMakeLists.txt:3354-3355); serve/, engines/, runtime/, include/ have empty diffs.
- **Locks / threads / stdout interleaving:** none added. No locks or threads anywhere in the new code; the CLI
  writes one block to stdout (describe_main.cpp:62-69), errors to stderr (:73); the C++ test prints its summary
  once (loader_test.cpp:452). No nested acquire surface.
- **Generated file:** serve/qfn_engine.py untouched (empty diff across the range) - no generator run owed.
- **Tests really exercise the change:** yes. The new checks drive `derive_dflash_vocab` directly
  (loader_test.cpp:236-239, :434-439) and through the real CLI end to end (test_loader.py:405-424, both the
  derive-to-identical-numbers case and the neither-key-nor-selector refusal). I re-ran all of them: green. No test
  changed from answered to refused; no assertion weakened (pure additions).
- **No paths outside the repo, no secrets:** the post-review code hunks add no absolute path (the only `/data`,
  `/usr/local`, `/opt` strings in the range are in REPORT prose describing the plan's and the manager's own
  commands). The synthetic packs are header-only (test_loader.py:53-92); the fixtures are tiny synthetic weights.
- **CFG-2 (no SAGUARO_* env knobs):** the new files read no environment; the only env touch in the family's tools
  remains gl0-1's `OMP_NUM_THREADS` setdefault (tools/glimmer/goldens.py:286, reviewed at ea836c118).
- **One CMake target per library, tests in ctest:** unchanged from the first pass (models/glimmer/CMakeLists.txt:2-10,
  :17-35); the EOF-newline fix changes no registration.
- **D-043 LICENCE:** the fix is original code (a 10-line derivation over the file's own tensor directory); no
  kernel or function body is lifted from any MIT project; Project Maya not read; `maya_artifact` is this project's
  own library, unchanged in the range.
- **Commit hygiene (the three new commits):** 251d8df97 (3 named paths: the loader + the two test files),
  4f3d2f74b (1 path: models/glimmer/CMakeLists.txt), 7d83e1515 (1 path: the report) - named paths only, no
  `git add -A` strays, no Co-Authored-By / Claude-Session / Assisted-by trailers (checked per commit), nothing
  pushed.

## Plan conformance

| # | PLAN-gl0-2-loader.md required item | Status | Commit | Note |
|---|---|---|---|---|
| 1 | models/glimmer/loader/ hparams: swa pattern, window, rope on the local layers only, logit_scale, softcap, the eps pair, head dims (:8-9) | done | b69c3a010 | gguf_loader.hpp:141-232; pattern length checked against block_count :227-229; eps pair :145, :209 (post 1e-8 fixed, not a GGUF key); untouched by the post-review delta |
| 2 | Tensor map for main + dflash GGUFs (:9) | done | b69c3a010 + 251d8df97 | main_specs :337-365 (731 specs = the record's total), dflash_specs :367-400 (81 specs = the record's total); the delta only relaxes the drafter's vocab key, the maps themselves are unchanged and re-verified against the record's enumerated shapes |
| 3 | mmproj located and size-checked, not loaded (:9) | done | b69c3a010 | locate_pack_file :517-528, size_check_gguf :530-546 (magic, version, bytes); never parsed further (I3: the record's "type3" placeholder is out of GL0.2's scope) |
| 4 | Every published type maps; a type we cannot run names tensor + type in one error line, never an abort (:10-11) | done | b69c3a010 + f15c93096 | unsupported_type_line :89-97, collected + thrown together :431-461; range covered: Q4_K, Q4_K_M mix, Q8_0, BF16, IQ2_XXS..IQ4_XS, Q2_K..Q6_K (test_loader.py:32-38, loader_test.cpp:357-388); D-054's cite is dangling (N2) but the behavior is implemented as the plan's text specifies |
| 5 | describe() = PLAN §7 ModelSpec: must bytes, state parts INT4 default 4,160 / INT8 6,760 (Q3), local ring, drafter K/V + taps, vision = activation peak + stream + encode_cpu, turbo {}, answer_reserve 32,768, reasoning xhigh (:12-14) | done | b69c3a010 + f15c93096 | describe :620-697, to_json :748-834; every §3 number hand-recomputed (first pass) and unaffected by the delta; the vocab-less drafter now derives to the same §3 numbers (test_loader.py:405-415) |
| 6 | `--describe` JSON tool over the 3-file pack (:7) | done | b69c3a010 | describe_main.cpp:21-76 (glimmer_describe, the nemochonk_describe pattern); load_pack :558-576; errors to stderr rc 1, usage rc 2 |
| 7 | ctest: the tiny and slice GGUFs load (:21-22) | done | f15c93096 | loader_test.cpp tiny_trunk :182-218, tiny_drafter :220-240, slice :243-255, pack :258-274; re-run green (116 checks 0 failures). The real 5-layer slice is manager-made (232accb06), outside the worktree - loading it through the loader is card obligation 6 |
| 8 | ctest: describe() numbers equal PLAN §3 - table test: per-layer bytes, 13.89 GiB on the card, 4,160 / 6,760 / 39,936 / 20,480 B per token (:22-23) | done | f15c93096 | loader_test.cpp real_table :301-354 + test_loader.py :227-287; every figure the plan names hand-recomputed and equal; the drafter_total pin is the coder's addition beyond the plan's list - see N1 for the record's conv_base type question |
| 9 | ctest: a synthetic header per published type maps or fails with the one-line error (:23-24) | done | f15c93096 | test_loader.py PublishedTypes :297-342 - 16 mapped types, 4 cannot-run types at 418 named lines each, the Q4_K+Q6_K mix; re-run green (14 tests OK) |
| 10 | CUDA sm_75 build with -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc must pass (:30-31) | done | b69c3a010..7d83e1515 | coder: 722/722 (scratch/cuda-sm75-build.log, re-verified, 0 error/FAILED); I re-ran it at HEAD: rc 0, converged, the glimmer units carry 251d8df97, all four glimmer tests green under the configuration |
| 11 | HIP syntax check (tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax --ggml .../llama.cpp-3cf03257 --arch gfx1201) must pass (:31-32) | done | b69c3a010..7d83e1515 | I re-ran the plan's exact command at HEAD: 91 of 91 clean for gfx1201, rc 0 (scratch/review2-hip-check.log) |
| 12 | Rules: D-043 LICENCE; no GPU runs / no engine runs; one CMake target per library, tests in ctest; no SAGUARO_* knobs (CFG-2); minimal comments (:26-33) | done | all | verified above: original code, CPU-only throughout (my runs and the job's), CMake registrations unchanged, no env reads in the new files, comments are header-docs only |
| 13 | Commit named paths only, plain message, no attribution lines, no push (:34) | done | all nine commits | verified per commit incl. the three post-review ones: named paths, no trailers, nothing pushed |
| 14 | REPORT: what was built, tests run with results, what the card checks must prove later (:36) | done | bae080ca0 + 7d83e1515 | the updated report carries all three and its figures match what I re-ran (116/0, 14 OK, 91/91, CUDA rc 0); N2's wording fixed; N1 is the one figure to revisit at obligation 1 |

Binding inputs honored: ref/PLAN-glimmer.md §3 (every number the plan's table test names), §4 row GL0.2 (:219),
§7 (the ModelSpec, :347-355), ref/DECISIONS-ken-glimmer.md Q3 (INT4 g32 default / INT8 setting), Q9 (streamed
tower, activations-only loan, CPU fallback), Q13 (xhigh default, 32K answer reserve), Q14 (turbo {}); and the
manager's record ref/real-headers-1219.txt (keys, tensor totals, shapes, and the vocab-less drafter header the fix
answers). The plan's "Read ..." lines are inputs, not deliverables.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are absent from this worktree -
there is no plans/ directory; the job is an additive CPU-only loader, CLI and tests over a new family directory and
touches no runtime/engine/spec surface, no spec.lock, no shipped numerics, no kernel; the plan's own binding rules -
D-043 LICENCE, CFG-2, no-GPU, named-path commits - were verified directly and are listed above).

## GPU / out-of-worktree work owed to the manager (none run here)

The report's six card obligations (REPORT-gl0-2-loader.md:105-121), re-confirmed as still owed and all requiring the
real pack or a card: (1) the real 3-file pack through `glimmer_describe --describe` printing the §3 table - **resolve
N1 at this run**: if the record's F32 conv_base stands, the pack prints drafter_total 1,870,902,272, not the report's
1,870,369,792, and the obligation-1 wording (and the test pins) should be corrected to match the file; (2) on-card
Q4_K kernel parity + the G2 KL check, which still needs the Q4_K dequantizer in tools/glimmer/gguf.py (gl0-1's
standing item); (3) mmproj streaming - the streamed read matching the size-checked byte count, the encode_cpu path
agreeing with the reference (the record's mmproj "type3" placeholder, I3, is the first thing this touches);
(4) runtime KV allocation matching describe()'s numbers under real generation; (5) the 13.89 GiB on-card footprint
measured on the card; (6) the real 5-layer slice (manager-made, 232accb06) loaded through this loader. Also
standing from gl0-1: the llama.cpp CPU reference logits on the real slice (mangonel, idle).

## Process note

REVIEW-RESULT.md is the only file written by this review (named-path `git add -f`, the house pattern). No code,
plan, config, test or fixture was edited; the tree was clean before and after (my builds and test runs wrote only
under the gitignored scratch/: review2-cuda-build.log, review2-hip-check.log, and the two build dirs' incremental
state). No GPU, engine or nvidia-smi; no CUDA/HIP binary run; the only out-of-worktree paths read are the
toolchain arguments the plan and the task itself name for the HIP check and the nvcc build; relative paths
everywhere else; no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked; no Co-Authored-By /
Claude-Session / Assisted-by lines; no git add -A. tools/review_lint.py run on this file before committing.