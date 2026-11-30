# U84c round 6 - the manager's merge card + the review's findings: finding -> what was done (FIX-REPORT)

Branch `saguaro/q1-u84c-ik2-upstream`, answering `REVIEW-RESULT.md`'s top line ("**FIX-FIRST** (manager) - merge
conflicts with today's dev, see `MERGE-RESULT.md`; otherwise MERGE") and `MERGE-RESULT.md`, plus that review's one
MEDIUM and its three cheap nits. The merge is `146e0fac9` (`git merge saguaro/qfn-first`, not a rebase); this file is
the last commit. The P125u round's report stays in `4b8f32dab:FIX-REPORT.md`, the u84a manager's in the history too.

## FIX-FIRST (the manager's card): merge today's dev, keep BOTH sides -> `146e0fac9`

Dev now carries p125u (`dd31fd072`) and g9 (`8793e2a8d`), so the merge-base of this branch and dev is `c501a1972` -
elastic-3's tip, which our step 2 already merged. Dev also carries the card rows that landed AFTER that tip:
`213888146` (batch 8's park: the elastic K/V steps out through pinned RAM, never through the runtime), `483e59c63`
(batch 12: `kv_take`'s victims free out, `owner = -1`, before the compaction), `5ef9b1673` (batch 14: a demoted
expert's pick reads `EC.ram_at`, no slot asked), `9e2c89d53` (round 7's INFO 3: `kv_grow` clears `err` on success) -
plus the rest of dev (Ling, the Turbo cleanup, the QFN rows). Both sides therefore survive by construction: our
steps 1-2 are inside dev's ik2 history, and dev never saw our steps 3-5.

- **`src/ik2/ik2_main.cu` - auto-merged, and checked both ways for a silent evil merge.** Against dev
  (`git diff saguaro/qfn-first -- src/ik2/ik2_main.cu`) the merged file is EXACTLY our #1196: `graph_exec` at :3537
  and the `fast_token` / `fast_block` / `par_step` capture sites (:4778/4787, :5379/5384, :5780/5784) - 90 lines,
  nothing else. Against our pre-merge HEAD it is EXACTLY dev's four card fixes - 205 lines: `ram_at`, the demoted
  picks in `get()` / `prefetch_layer` / `run_prefill_moe` / `forward`, the free-out and `SAGUARO_DEBUG_VA` print in
  `kv_take`, `err.clear()`, and `full_rows`' pinned staging run. Nothing of either side is lost.
- **`serve/test_priority.py` - the one content conflict (1 hunk, not 3).** The manager's card expected three; only one
  still differed, because step 1's hand-merge had already produced the same both-wires content (G5 hy4 + G9 ik2) that
  dev's own g9 merge produced. What was left was the comment over
  `test_the_three_engines_print_the_word_the_driver_reads` - both sides restate the same rule in different words.
  Dev's wording kept: it describes the reconciled mechanism the merged engine actually carries
  (`src/ik2/ik2_main.cu:11132-11143` - a STOP *or* a PAUSE ends a solo read at `read_pos`; the `--parallel` line says
  `pause` and no `keepread`, the read's keep there arming on PAUSE alone). The assertions under the hunk are
  identical on both sides and all pass (94 OK).
- **`serve/server.py`, `serve/frontend.py`, `CMakeLists.txt`, `CHANGELOG.md`, `tests/ik2_plan_test.cpp` - auto-merged,
  each checked:** our #1129 prefill skip stands where it was (`serve/server.py:5742-5744`, the `effort_name !=
  "minimal"` clause); `effort_kwargs` / `effort_name` untouched by dev's frontend edit (its Qwen3.x
  `preserve_thinking` detection, a different region); `ik2_tier_test` still registered next to `hy4_plan_test`; our
  CHANGELOG "changes answers" line at `CHANGELOG.md:154-157`; dev's batch-12 straddle case rides `ik2_plan_test`.
- **The reports.** Dev's tree carries no `REPORT-*` / `RESULT-*` file at all (its checkout keeps them in
  `info/exclude`; dev's own u84a merge `c581e882b` dropped the tracked copies). Kept at ours: `FIX-REPORT.md`,
  `MERGE-RESULT.md`, `REVIEW-RESULT.md` (the three modify/delete conflicts), and the four the merge auto-dropped are
  restored - `REPORT-u84a-merge.md`, `REPORT-g9-ik2-pause.md`, `REPORT-p125o-ik2-elastic-2.md`,
  `CARD-RESULT-batch8.md` - because this branch's audit chain cites them (`REPORT-u84c-ik2-upstream.md` opens "Read
  `REPORT-u84a-merge.md` first"). Dev's deletion is its checkout's convention, not a content decision; the manager's
  card asks for a committed `FIX-REPORT.md` here, so the reports ride this branch.
- **The generated file.** `serve/qfn_engine.py` moves in the merge only as dev's own pair moves
  (`engines/qfn/serve/server.py`); `tools/saguaro/extract_qfn_engine.py` re-run at the merged tree leaves it
  byte-identical, and no commit of this round touches it by hand.

## MEDIUM 1: #1129's server half is exercised by no test -> `bb91179ee`

The review is right that the frontend file was the only gate and that the `serve/server.py` skip had no case
anywhere. Fixed on both counts: `serve/test_inkling2_frontend.py`'s `Serving` gains
`test_minimal_effort_thinks_and_gets_no_answer_prefill` - `reasoning_effort: "minimal"` renders the template's own
`0.1` AND leaves the prompt ending at the user's turn (no thinking-off `<|message_model|><|content_text|>` prefill,
which is exactly what `serve/server.py:5742-5744` skips for `effort_name == "minimal"`), and the reasoning segment
still parses (the `InklingRewriter` opens it on the template's own mark, `serve/frontend.py:1265-1271`, and the
`OutputParser` follows `THINK_AGAIN` at `:1615-1621`, so `prepare`'s `thinking=False` costs nothing). The sibling
`test_thinking_off_answers_at_once` keeps the `none` case, so the pair pins the clause both ways. The module is now
run here, as the review asked: **23 OK** (22 before). No `test_server` inkling case was added - the harness this
change needs (the inkling template, the marks as tokens, the scripted line engine) already lives in that file, and
duplicating it into `test_server` would only double the fixture.

## NIT 2: the REPORT's file:line anchors drift -> `a5c24e30d`

Refreshed at the post-merge HEAD (the round-5 class, third time): `graph_exec` is `src/ik2/ik2_main.cu:3537` (the
REPORT's :3470 is `g_graph_full`), the ik2 READY strings are :11141-11142 (not :10601-10602),
`OutputParser(..., stream_tools=True)` is the call at `serve/server.py:6661` with the `__init__` keyword at
`serve/frontend.py:1313`, `_force_tool` is `serve/server.py:5722`, `SAGUARO_IK2_FLASH_TURING`'s engine side is
:8503, and the deferred tier-wiring map is :1402 / :1507 / :1542 / :10026 / :4270 / :4480. The step list gains the
merge, and the Build / HIP / Tests sections carry this round's re-runs.

## NIT 3: `CMakeLists.txt:259-265` re-indented hy4's untouched lines -> `d615579e9`

Back to the file's two spaces (step 5's own `ik2_tier_test` pair took the same three spaces, so all six lines).
Re-configure of `scratch/u84c-merge-dev-sm75` rc=0; `ik2_tier_test` standalone ok.

## NIT 4: the shipped #1196 carries no card line -> `f9f3dc9b4`

The REPORT's #1196 row gains the one line the review priced it at: near-full card, `--parallel` with more
conversation shapes than there is room for graphs - the `saguaro-ik2: no device memory left...` line prints exactly
once, every request answers (no 503), and the answers are graph-identical to the same requests while the graphs do
instantiate (mode A unchanged).

## INFOs 5 - 9: not changed, each with its reason

- **5 `g_graph_full` never resets** (`src/ik2/ik2_main.cu:3533/3550`): upstream's design, and the plan says take
  upstream's #1196. Re-arming capture after the elastic tier gives VRAM back is our own behaviour change on the
  decode thread - it wants the card's evidence about capture churn (a graph's instantiate is not free), and the
  one-by-one path answers identically meanwhile. Left as upstream shipped it; the REPORT's #1196 row and its new
  card line are where a card row would start.
- **6 the `--tp` member graph still instantiates unguarded** (`src/ik2/ik2_main.cu:6635`, the `g_tpgraph` capture at
  :6629-6637): "left as upstream left it", as
  the REPORT says. Upstream's own call to change; the 503 shape there needs its own card row, and this round's rule
  is not to half-port a guard upstream did not write.
- **7 `minimal` + tiny `max_tokens` loses the Inkling thinking-answer reserve** (`serve/server.py`'s
  `thinking=False` at prepare, the `THINK_TINY_LIMIT` arm): upstream `41a7e4212` has the same gap; arming the reserve
  for `minimal` means deciding what 0.1 thinking costs under `max_new <= THINK_TINY_LIMIT`, which is a card
  measurement, and it would move answers for a level the plan only asked to reach the template. Left with upstream.
- **8 `minimal` named through the shared/default config still reads as off and prints as "none"**
  (`effort_name` maps it to "none" for the display/default paths): upstream left those paths too; the startup display
  and the shared config print the level the engine really runs, and every other engine reads `minimal` as off -
  printing 0.1 there would name a level those engines do not have. Per-request `reasoning_effort` reaches the 0.1,
  which is what #1129 asked for.
- **9 scope: five of the nine takes deferred**: the manager's decision, said openly in the REPORT with each item's
  spec and card/CI bar (the u84a staging precedent). Nothing to fix.

## Verification (one module at a time, exactly as the plan and the merge card name)

- `tests/ik2_plan_test.cpp` (g++ `-std=c++17 -Wall -Wextra`, standalone): **ok** - dev's batch-12 straddle case
  rides it.
- `serve.test_priority`: **94 tests, OK** (the merge card's named module; 86 before the merge).
- `serve.test_server`: **205 tests, OK** (68 s; 197 before the merge, the +8 dev's own).
- `serve.test_inkling2_frontend`: **23 tests, OK** (the review's named gate, now run, with the new case).
- `tests/ik2_tier_test.cpp` (g++ `-std=c++17 -Wall -Wextra`, standalone): **ok** - "waiting visits: whole layers 11,
  picks a byte 48".
- **sm_75 build in the NEW `scratch/u84c-merge-dev-sm75`** (same configure as the REPORT's: nvcc 13.1, arch 75,
  Release, `SAGUARO_QFN=OFF`): `saguaro-ik2` rc=0, the three standing `#177-D` warnings (`Shards::num`, `g_apu`,
  dev's `kFaRawQ4`) - none from the merge.
- **HIP**: no ROCm here, the engine build stays a CI gate. `ik2_tier.hpp` `-std=c++20 -Wall -Wextra -DMAYA_USE_HIP`
  clean; `ik2_vmm.hpp` `-fsyntax-only` clean through BOTH HIP branches (the `SAGUARO_IK2_HIP_VMM` one and the no-VMM
  fallback) against the hip stub in `scratch/hipstub/`; dev's new `SAGUARO_DEBUG_VA` print reads plain `Range`
  members (`ptr()` / `cap` / `mapped`), present in all three branches, and its copies use `cudaHostAlloc` +
  `cudaHostAllocMapped|Portable`, which `include/maya/hip_compat/cuda_runtime.h` maps.
- `py_compile` clean on `serve/server.py`, `serve/frontend.py`, `serve/test_priority.py`, `serve/qfn_engine.py`,
  `serve/test_server.py`, `serve/test_inkling2_frontend.py`.
- House rules: no GPU touched, no server started, temp files under `scratch/` only, the extractor leaves
  `serve/qfn_engine.py` byte-identical, and this round's five commits carry no Co-Authored-By / Claude-Session /
  Assisted-by lines.
