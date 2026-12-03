# REVIEW-RESULT - q1-n2-qwen38-27b (N2 Qwen3.8-27B roadmap), diff 63c8b66c..60d22732

MERGE-WITH-NITS

Docs-only diff: 3 new files, 459 insertions, 0 deletions - `ref/q38-dense-notes.md` (165),
`ROADMAP-q38-27b.md` (207), `REPORT-n2-qwen38-27b.md` (87). No code, no build, no config, no
generated file touched; the findings below are accuracy slips in the new docs' quotes/pointers,
none of which changes a decision the roadmap makes.

## Findings

**M1 (medium) - the donor-tree drift is misstated, and understated.**
`ref/q38-dense-notes.md:39-40` ("base tree v1.1.48, six Maya versions behind today's merge train
(HEAD carries u85..u88)", repeated at `ROADMAP-q38-27b.md:19-20`) does not match the tree's own
record: `CHANGELOG.md:116` is "Upstream Project Maya v1.1.89 - v1.1.90 taken in (2026-12-02)", and
HEAD's intakes are v1.1.75, 76-78, 79-84, 85-86, 87, 88, 89-90 (CHANGELOG.md:116, 841, 870, 911,
942, 966, 1069) - seven intake merges, `u84/u84b` and `u90` present in HEAD's log. So the v1.1.48
base is ~42 upstream versions / 7 intakes behind, not "six", and HEAD carries past u88. The
direction makes risk 3 (`ROADMAP-q38-27b.md:189-191`) *bigger* than written, so the phase plan is
unaffected - but a planning artifact whose job is checkable claims should carry the right number.

**L1 (low) - DS4 pointers don't resolve as quoted.** `ref/q38-dense-notes.md:107,110` cite
`src/dsv41/ds4_main.cpp:1231` and `src/dsv41/ds4_kernels.cuh:271-272, 290-292`; no `src/dsv41/`
exists at the repo root (root has `src/ds4/`, whose copies differ: `--tp` at ds4_main.cpp:4741).
The quoted lines match the *qfn-tree* copies exactly - `engines/qfn/src/dsv41/ds4_main.cpp:1231`
and `engines/qfn/src/dsv41/ds4_kernels.cuh:271-272,290-292`, re-read green - so only the missing
`engines/qfn/` prefix is wrong (the sentence does say "the qfn tree's DS4 path").

**L2 (low) - the q36 protocol quote stitches two lines and flips the first one.**
`ref/q38-dense-notes.md:69-71` quotes "GEN / READY / T / DONE / STOP / PP ... with --batch N
BGEN / BGENI <slot> ... BSTOP <slot>" as `(q36_engine.cu:3161-3164)`. That range holds only the
second fragment (re-read green); the first is at `engines/qfn/src/qwen35/q36_engine.cu:17` and
reads "READY / GEN / T / DONE / STOP / PP" - the READY/GEN order is swapped and the line range
covers half the quote. Substance (protocol tokens, batch window, BSTOP) is right.

**N1 (nit) - incomplete `tests/q35/` readback.** `ref/q38-dense-notes.md:52-55` lists 7 files
under `git show b1ec14561:tests/q35/`; the tree also holds `block_verify_sim.py`.

**N2 (nit) - the same readback's GENI half needs the other commit.**
`ref/q38-dense-notes.md:36-38` says `git show b1ec14561:src/program/dense_main.cpp` "has only
GEN/GENI/STOP" - as written that commit has GEN (:505) and STOP only; GENI arrives with 9ed577bf1.
(The "no BGEN slots" claim itself holds on the branch tip.)

**N3 (nit) - 9070 XT row parenthetical.** `ref/q38-dense-notes.md:122`: "QFN ~40 / 524 (IQ3-class
sizes fit 16 GB)" - the ~40/524 row is UD-Q4_K_XL per `docs/SPEEDS.md:11`; the IQ3_S rows are the
P40 and M2 Max ones.

**N4 (nit) - `FAMILY_MODEL_NAMES` is quoted as {qwen4exp, qwen35moe}**
(`ref/q38-dense-notes.md:89-90`); the dict at `engines/qfn/serve/server.py:9241-9242` also names
deepseek41.

**N5 (nit) - "(dense swiglu)" attributed to the vendored header** (`ref/q38-dense-notes.md:135-137`)
is an inference: `ref/upstream-llama.cpp/models.h:2342-2385` declares `build_layer_ffn` but says
nothing about swiglu; the graph's `llm_build_delta_net_base` base and separate `graph_mtp` (the
other two bracketed claims) are visibly there.

## Checks that pass (with evidence)

- Scope/OFF-behaviour: `git diff --stat` - only the 3 new .md files; every existing path is
  byte-identical, so feature-OFF behaviour is unchanged by construction. Locks, threads and
  stdout interleaving: vacuous for a docs diff.
- Generated file: `serve/qfn_engine.py` not in the diff; no `engines/qfn/serve/server.py` change,
  so no `tools/saguaro/extract_qfn_engine.py` re-run was owed (report's claim holds).
- Commits: three, one file each, matching the report's list; no Co-Authored-By / Claude-Session /
  Assisted-by trailers; tree clean at review time; the `-f` rationale is real -
  `git check-ignore --no-index` shows the shared info/exclude carries `ref/` and `REPORT-*.md`,
  so `ref/q38-dense-notes.md` and the report could only enter with `-f` (ROADMAP is not excluded).
- Git-history readbacks re-run green: `origin/pr/775` = b1ec14561 + 9ed577bf1 on v1.1.48
  (465a98157), unmerged, Benjamin Larsson 11-01, 33 files +11253; every quoted commit-message
  fragment (numbers, K8V8/256K, q35_mmt/q35_dflash, the V100 tables, the IMROPE (p, p+y, p+x) /
  p+max(nx,ny) passage, GENI/SVE1/640x400/291-token/0.5 s) verbatim; `dense_model.cpp` truly has
  no `cudaSetDevice`/`--tp`/`--gpus` (grep 0) and does carry load_gemma4/load_muse, the PP
  755/888/903 comment and the nextn metadata keys; `7f97c35ac:tools/dflash2_pack.py` and
  `f5ec61040^:engines/qfn/tools/dflash2_pack.py` both read back; `6612542e1:tools/qwen35/q36_lgcmp.py`
  carries 248320; `tools/qwen35` + `docs/QWEN36.md` absent in HEAD with f5ec61040 as their drop;
  `2f127b758` (check_markdown_links.py) is not an ancestor and the tool is absent in HEAD;
  AGENTS.md never in history; commits 1176eb3c5/14817168b/c2947a923/741903725/b4ef48e94/0408f092/
  cfc7686c0/14ba7a627/fb51ae6f/b60298605/164799b8e/4f780fe71 (from 81cdd6a1, 11-18) all ancestors
  with the quoted subjects.
- Code pointers re-read green: q36_engine.cu = 3966 lines, :12 (256/top-8), :1195-1197, :1453-1462;
  CMakeLists.txt:896-915 (gfx906 refusal text, SAGUARO_HAVE_QWEN35, SAGUARO_Q36_CPU_POOL);
  model_family.hpp:5-6; ik2_main.cu:262/344/365/862/898; ds4 "no other way" refusal (both trees);
  generate.cpp:3550 + MODELS.md:41 "the 48 layers in turn"; SPEEDS.md every quoted figure incl.
  :9 (72.3/1456) and the Ling 25.2->32.0 shape; llama-arch.cpp :41-42/:979/:1100/:1126, QWEN35
  absent from the :1142-1178 sm-tensor refusal list; models.h:2342-2385; llama-vocab.cpp:2266;
  serve/server.py:27-37 engine_kind, VIDEO_FPS=4.0 (:3053); qfn_engine.py slot-admission/pause/
  priority present; test_q36_config.py ("at most 8", --vision, --batch N); test_family_name.py,
  model_family_test, batch_reads_test (ctest sets CUDA_VISIBLE_DEVICES="") present;
  `tools/card_tests/test_card_checks.py` has exactly 44 `def test`s (not run - the plan names no
  test module; per instruction only plan-named modules may run); SAGUARO_Q36_VERIFY is the current
  name (q36_engine.cu:1576-1578, q36_kernels.cuh:4 - the report's step-2 rename fix holds);
  metal tree has gdn/dense_mm/gemv and names no q35/q36; README four-agent row; ref/ README pins
  the vendored llama.cpp at 272aad8b9... (an upstream sha, correctly not a local object);
  ROADMAP's single relative link resolves.
- Outside paths / secrets: the only absolute paths are text quotes of plan-given external
  references (/opt/llm/llama-q27p, /data/llm/ref/*), each explicitly fenced as "not in this
  worktree" (ref notes §7); no secret-shaped strings in any of the three files.
- Tests exercising the change: no code change to exercise; the report's "plan names no module -
  none run" is correct, and its CPU-gate note (44 OK, unchanged) re-counts green.

## GPU tests for the manager

None owed by this docs-only diff. The phases' card rows the report lists (P0 llama.cpp bar, P2
single-card, P3/P4 pause + the 4x T4 beat-the-bar row, P5 save/park/elastic, P6 pictures, P7
drafting A/B, P8 platform reruns) stand unchanged; none runnable here and none was run.
