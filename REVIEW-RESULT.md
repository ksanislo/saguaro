**MERGE**

# Code review - U84c upstream v1.1.79-84 Inkling reconcile (diff bccf5698f..55781df39, round 7)

Round 7 reviews what the fix round added on top of round 6's range (`91fe06129..HEAD`): the manager's
merge of today's dev (`4b8f32dab` + `146e0fac9`) and the four finding fixes (`bb91179ee`, `a5c24e30d`,
`d615579e9`, `f9f3dc9b4`) with the round's FIX-REPORT (`55781df39`). Round 6's MEDIUM and all three NITs are properly closed, the
dev merge keeps BOTH sides and verifies in both directions, and every named module re-run here on this
HEAD reproduces the REPORT's post-merge figures. No shipped change is wrong; everything left is INFO.

## Verifications run here (one at a time, as the plan names)

- `serve.test_server`: **205 tests, OK** (112.6 s - the REPORT's post-merge count).
- `serve.test_priority`: **94 tests, OK** (134.5 s - the dev merge's named module).
- `serve.test_inkling2_frontend`: **23 tests, OK** (2.1 s - the #1129 gate, now 23 with the new case).
- `tests/ik2_tier_test.cpp` (g++ -std=c++17 -Wall -Wextra): **ok** - "waiting visits: whole layers 11,
  picks a byte 48". `tests/ik2_plan_test.cpp` (same): **ok**. `tests/ik2_cpu_test.cpp` +
  `src/ik2/ik2_cpu.cpp` (g++ -pthread): **all passed** (NVFP4 rows avx+scalar, the 7-thread pool).
- `tools/saguaro/extract_qfn_engine.py` re-run at HEAD: `serve/qfn_engine.py` stays **byte-identical**
  (git status empty) - the generated file matches its source + generator here and now.
- `src/ik2/ik2_tier.hpp` `-std=c++20 -Wall -Wextra -fsyntax-only` clean (the #pragma-once-in-main-file
  warning is the direct-compile artifact, not a finding); `py_compile` clean on the three edited serve
  files plus `engines/qfn/serve/server.py` and `serve/qfn_engine.py`.
- The sm_75 build and the HIP stub checks the REPORT describes are builds, not plan modules - not
  re-run here; nothing in the range contradicts them (the #1196 edit adds no API the file lacks:
  `cudaMemGetInfo` :2133/:6332, `cudaGraphInstantiate` :6635, `cudaErrorMemoryAllocation` :5445).

## Verified - the dev merge (`146e0fac9`) is exactly what the FIX-REPORT says

- `git merge-tree --write-tree 4b8f32dab 1c58bc3b5` recomputed: the conflicts are EXACTLY the declared
  four - modify/delete on `FIX-REPORT.md` / `MERGE-RESULT.md` / `REVIEW-RESULT.md` (dev's exclude
  convention deletes its copies) and ONE content conflict in `serve/test_priority.py`;
  `src/ik2/ik2_main.cu` and `serve/server.py` auto-merge. Recorded tree vs that re-run differs ONLY in
  the four restored reports and the resolved `test_priority.py` hunk - no silent evil merge.
- Against dev-as-merged (`1c58bc3b5`): `src/ik2/ik2_main.cu` = EXACTLY our #1196 (32 insertions /
  9 deletions, the `graph_exec` + three-site hunk, nothing else); `serve/server.py` = exactly 1 line
  (the `effort_name != "minimal"` clause at :5743); `serve/test_priority.py` = the two comment edits
  only. Against our pre-merge tip (`4b8f32dab`): dev's four card fixes ride (`ram_at`, `kv_take`
  free-out, pinned staging, `err.clear()`).
- `src/ik2/ik2_vmm.hpp` and `tests/ik2_plan_test.cpp` at HEAD are byte-identical to elastic-3's tip
  (`1d83483d7...` and `31ed4d350...` by hash-object) - the step 2 claim still holds post-dev-merge.
- `serve/test_priority.py` keeps BOTH wires: hy4's G5 pins (`:1481-1482`) and ik2's G9 READY pins
  (`:1484-1486`) + `test_the_pause_word_gives_the_cut_and_the_keep` (`:1510`); the engine says the
  pinned words at `src/ik2/ik2_main.cu:11141-11142`, and the 94-test run satisfies every static pin.
- NOTE for the manager: dev moved again after `1c58bc3b5` - s9's per-API-key priority (`5e5ca2ada`),
  s6 and g11 are not on this branch (that is why the branch's `test_priority.py` counts 94, not 95;
  nothing on this branch depends on them). The next merge to dev must reconcile s9 - as this round
  did - it changes nothing here.

## Verified - the round-6 findings are closed

- MEDIUM 1 -> `bb91179ee`: `test_minimal_effort_thinks_and_gets_no_answer_prefill`
  (`serve/test_inkling2_frontend.py:249-259`) is a real gate for the server half, not a restatement -
  without the `serve/server.py:5743` clause `prepare` would prefill `<|message_model|><|content_text|>`
  (kwargs carry `enable_thinking: False` for `minimal`), and the endswith assertion fails. It pins all
  three: `0.1` in the prompt, no answer prefill, the reasoning segment still parsing.
- NIT 2 -> `a5c24e30d`: every refreshed anchor checked at this HEAD: `graph_exec` at
  `src/ik2/ik2_main.cu:3537`, READY strings :11141-11142, the capture sites :4778/4787, :5379/5384,
  :5780/5784, `stream_tools=True` the call at `serve/server.py:6661` / keyword
  `serve/frontend.py:1313`, `_force_tool` at `serve/server.py:5722`, `SAGUARO_IK2_FLASH_TURING`
  `src/ik2/ik2_kernels.cu:7581` + `src/ik2/ik2_main.cu:8503`, tier-wiring map :1402/:1507/:1542/
  :10026/:4270/:4480, CHANGELOG :154-157 - all exact.
- NIT 3 -> `d615579e9`: `CMakeLists.txt:259-265` back to the file's two spaces, hy4's untouched lines
  restored; `ik2_tier_test` still registered (`:264-265`) and still referenced by nothing but its own
  test entry (grep: no engine `#include` of `ik2_tier.hpp`) - the deferred wiring really is OFF.
- NIT 4 -> `f9f3dc9b4`: the REPORT's #1196 row carries the card line ("prints exactly once, every
  request answers, graph-identical, mode A unchanged"), matching the code's once-only print
  (`g_graph_full` gate at `src/ik2/ik2_main.cu:3548-3550`).

## Verified - OFF paths, locks, stdout, hygiene

- #1129 with no `minimal` in play: `effort_kwargs` returns the identical dicts for every other word,
  `enable_thinking: False` included (`serve/frontend.py:252-265`), and `render` pops `effort_name`
  for every engine at :107, so non-Inkling templates, DeepSeek's encoder and the engine GEN lines
  get exactly the kwargs they got before. The only Inkling change is `minimal` -> its own 0.1 -
  the answer-changing item the CHANGELOG (:154-157) says so.
- #1196 unchanged above the line: with >= 256 MiB free `graph_exec` does precisely the old
  `CU(cudaGraphInstantiate)`; below it the fallback reuses the pre-existing `!g_graph` launch shape
  (the same `fast_token_launches` / `fast_block_launches` / `par_launches` at :4775/:5376/:5777), and
  the slot-change graph purge at :4769-4772 still runs before the `!g_graph_full` gate, so a stale
  slot's graph can never launch. `g_graph_full` is only read/written by the decode loop (the stdin
  thread never captures); the once-line is a single `fprintf(stderr, ...)` - the READY/protocol
  stdout lines are untouched, nothing interleaves.
- Locks: no new lock in any u84c-authored change. The merged `ExpertRamGaveback.poll`
  (`serve/server.py:1524-1553`) takes only its own `threading.Lock` and calls nothing that takes
  another - no nesting, no order to invert. No nested acquire of a non-reentrant lock anywhere in
  the diff's new lines.
- Generated file: zero first-parent commits touch `serve/qfn_engine.py` except the merge itself, and
  there it moved only with `engines/qfn/serve/server.py` (its source pair); the extractor re-run above
  closes the loop.
- Hygiene: no added path outside the repo beyond the card-test convention that predates this range
  (`PYTHON=${PYTHON:-/opt/llm/saguaro/.venv/bin/python}`, `tools/card_tests/*.sh`); the one
  `/opt/llm/models` string is the dashboard fixture's synthetic storage path. No secrets in any
  added line; no Co-Authored-By / Claude-Session / Assisted-by trailer in any commit of the range.

## Findings (INFO only)

1. **Inkling `tool_choice: required` + `minimal` renders effort 0.1 under a forced-call prefill.**
   A forced call sets `enable_thinking: False` (`serve/server.py:5724`), and at every other level the
   Inkling branch then renders `"none"`; `minimal` matches first (`serve/frontend.py:171-173`), so
   the prompt says `Thinking effort level: 0.1` while the prefill opens the model's message
   (`serve/server.py:5739`). Probed at HEAD (scratch): prompt ends `<|message_model|>`, effort
   0.1. Upstream `41a7e4212` has the identical branch order, so this is upstream's edge combination,
   not a porting slip - leave it to upstream or fold it into the U84b decision list.
2. `g_graph_full` never resets (a card that frees memory records no new graphs until restart) -
   upstream's choice, unchanged.
3. The `--tp` batch-member graph still instantiates unguarded (`src/ik2/ik2_main.cu:6635`) -
   upstream left it out of #1196 too.
4. `minimal` + a tiny `max_tokens` still loses the Inkling answer reserve, and a shared Chat default
   set to `minimal` still stores as `none` (`serve/server.py:10105`, `effort_name` maps it via
   `effort_level`) - both upstream-inherited, as round 6 recorded; the config's own
   `reasoning_effort: "minimal"` works end to end.
5. The four deferred takes (tier wiring, #1219 block types, thinking budget, ablation + Inkling 2
   Small) stay deferred with their card/CI specs (`REPORT-u84c-ik2-upstream.md:139-182`) - each is
   gated off, so nothing ships half-on; enabling them remains the manager's call, as in round 6.
