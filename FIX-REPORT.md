# U84a manager FIX-FIRST - merge with today's dev: finding -> what was done (FIX-REPORT)

Branch `saguaro/q1-u84a-merge`, on top of `d007047a8`, answering the REVIEW-RESULT.md top line
("**FIX-FIRST** (manager) - merge conflicts with today's dev, see MERGE-RESULT.md") and
MERGE-RESULT.md. The round-4 code review itself says MERGE, and its Observations section requires
no action, so the only finding is the conflict reconcile. The merge is `6bbb9f7c4`
(`git merge saguaro/qfn-first`, 7ff578d52, no rebase); this file is the last commit. Earlier
rounds' reports stay in `0ee952a73:FIX-REPORT.md` (round 1), `53d5e6dd4:FIX-REPORT.md` (round 2)
and `30fe793b0:FIX-REPORT.md` (round 3).

## Finding: merging today's dev conflicts in 3 files - keep BOTH sides' intent in every hunk

Fixed in `6bbb9f7c4` (one merge commit; the files it touched are exactly the three conflicts plus
two that belong to their resolution, `include/maya/core/glm_model.hpp` and `docs/BENCHMARKS.md`).

**1. `src/core/glm_fast_path.cu` - fast_setup's pool-lend block (1 hunk).**
- Dev's side is P125w (29c3da43f + 705801fdd): `k_keep0`/`k_setup_keep` (lend against the keep
  `prefill_setup` picked, `prefill_keep_slots()`), the `k_floor`, and `prompt_lend_keep` deepening
  a starved pool's lend to the floor - the fix for the 12.43x token-by-token read when a pool
  lands ON the keep or affords only sub-`kPromptAmortChunk` chunks. Upstream's side is #1254
  (42dba3eab): one `prefill_fit_pool(per)` reprice of prestage + Auto's chunk against the measured
  pool, replacing the `prefill_trim_prestage`/`prefill_trim_chunk` pair the P125w `lend_of` lambda
  still called - functions #1254 deleted, so the sides cannot ride along unchanged.
- Resolution: P125w's keep logic in full (setup keep, floor, `k_deep`, the deep-when-shallow-fails
  `k_try` and its one-way-reprice comment) kept, and its two trims become the one
  `prefill_fit_pool(per, k_try)` under the same guard shape (`per - k_extra < k_try`, with the old
  `k_max > 0` shape as `per - k_try > 0`). Dev's cliff fix therefore still deepens the lend where
  it did: `prefill_fit_pool` gained a second argument (`lend_keep`, -1 = the keep
  `prefill_setup` picked; declared at `include/maya/core/glm_model.hpp:1167`, applied at
  `src/core/glm_prefill.cu:1524`) and the choose lambda's measured-pool branch prices its loan off
  `S->keep_slots`, so the deepened keep is what the reprice lends against. HEAD's richer give-up
  line stays (`%d kept`, `%zu MiB available`), now quoting the keep the lend failed against
  (`k_deep`). Behaviour per case matches both sides' flows: no reprice when the borrow already
  fits the keep (HEAD's `k_extra > k_max` is the same test), one reprice against the deeper keep
  when it does not (dev's `k_try`), give up only past `k_deep`.

**2. `src/core/glm_prefill.cu` - prefill_setup's `choose` lambda (2 hunks).**
- Header hunk: HEAD's `PrefillPoolFit`-typed lambda (with the `measured_per` early exit into
  `prefill_pool_loan`/`prefill_pool_fit`) keeps dev's `S->keep_slots = keep` line above it and the
  body's `per - S->keep_slots` (auto-merged), and the measured-pool loan is priced off
  `S->keep_slots` instead of the captured pool keep - the same rule through both worlds.
- Pick hunk: dev's starved-chunk deepening (the `keep_floor` retry that prints the prompt-keeps-
  floor line, sets `S->keep_slots = keep_floor` and re-picks) kept verbatim in HEAD's shape:
  `pick.chunk` where dev read `pick.first`, `auto pick` for the reassignment; the rest
  (`pick.prestage`, `pick.bytes`) is HEAD's `PrefillPoolFit` tail.
- `glm_memory_test` covers both pure helpers unchanged (`check_lend_keep_floor`,
  `check_prompt_lend_keep`); #1254's `prefill_pool_fit`/`prefill_pool_loan` and
  `prefill_settle` ride the same `choose` unchanged.

**3. `README.md` - 1 hunk inside dev's new saguaro-top frame.**
- Dev (7e8eed187 etc.) restructured the README: the per-model benchmark tables moved to
  `docs/BENCHMARKS.md` and a "In the terminal: `./saguaro.sh top`" section with its frame took
  their place; the hunk is dev's frame lines where HEAD's side is the DeepSeek table with
  upstream's two v1.1.76 rows added (`@kyle-see` #1242 47.2 tok/s, `@handmade0octopus` #1006
  43.7 tok/s).
- Resolution: dev's restructure wins in README.md (the hunk is dev's frame), and the two upstream
  rows - the intake's own content - moved into `docs/BENCHMARKS.md`' DeepSeek table at their
  decode-order positions, exactly the rows upstream merged. The Strata credit (HEAD's other README
  change) auto-merged and stands.

## Verification on the merged HEAD (`6bbb9f7c4`)

- sm_75 build gate, as round 3's: new dir `scratch/u84a-merge-dev-sm75` (Release,
  `CMAKE_CUDA_ARCHITECTURES=75`, CUDA on / HIP / Metal off, nvcc 13.1),
  `make maya maya-ds4 maya-hy4 maya-mm3 glm_memory_test granule_arena_test` -> **rc=0**
  (`scratch/u84a-merge-dev-gate.rc`, log `scratch/u84a-merge-dev-build.log`), all four engines
  linked: saguaro-glm, saguaro-ds4, saguaro-hy4, saguaro-mm3. Zero errors; the only warnings from
  a touched file are `glm_fast_path.cu`'s standing 5408/10303 pair shifted to 5431/10339 by the
  added lines (P125w logged the same shift), plus hy4's standing `-Wreturn-type` (upstream's
  `streamed_pipe`, maintainer gates - no action, as round 3's report says).
- The GLM unit tests, one at a time: `glm_memory_test` rc=0 ("GLM memory policy checks passed"),
  `granule_arena_test` rc=0 (50 checks) - the pair P125w pinned its fixes with.
- The plan's four modules, one at a time: `serve.test_server` OK **197**; `serve.test_priority` OK
  **85**; `serve.test_tools` Ran 29, errors=1 - only the pre-existing `JsonMode`
  `test_schema_reaches_the_model` on `tools/ds4/chat_template.jinja` (template and test both
  zero-diff vs dev); `tools/run_qfn_serve_tests.py` OK 13. The 183->197 and 80->85 are dev's own
  test additions arriving with the merge (`serve/test_server.py` +180, `serve/test_priority.py`
  +299 lines vs the branch), not failures turned off - everything that runs is green.
- HIP: `tools/hip_syntax_check.py` still cannot run on this box (`FileNotFoundError:
  /opt/rocm/llvm/bin/clang++ not found`, no ROCm install), same as every earlier round and the P125w
  commits themselves; the HIP path stays a CI gate.
- Standing gates re-checked at this HEAD: `setup.py`, `tools/test_setup_vswhere.py`,
  `tools/test_maya_quants.py`, `tools/test_maya_refresh_targets.py`, `tools/test_bench.py` and
  `serve/test_read_rate_true.py` are zero-diff vs BOTH dev and `ab28e4d4a` - dev did not move any
  of the deferred files, so rounds 2-3's deferrals and their CI reasoning are unchanged. No
  conflict markers anywhere; `prefill_trim_prestage`/`prefill_trim_chunk` referenced nowhere.

## Observations (no action, per the review) and why

- `tools/strata_tokenizer.py`'s unknown-scheme `ValueError` "known:" list missing `bailingmoe2`:
  left as-is. It is upstream's text, error-wording only, the review lists it under
  "non-blocking, no action required", and changing it here would move a kept-upstream file off its
  upstream text for nothing - the U84b-side tokenizer reconciliation owns that file's wording.
- The REPORT's open questions (Volta default, #1290, #1271, the Maya-L `--tp 2` reconciliation)
  and the KL card list stay U84b/U84c/manager cards, as the review states.

## Answer-affecting note for the KL cards (addition to round 2's list, from the merge itself)

- The merged `prefill_fit_pool(per, lend_keep)` path can pick a **deeper lend (smaller main keep)**
  than dev's P125w or upstream's #1254 alone on cards where the shallow keep strands the chunk:
  which chunk and prestage ring a prompt runs with can differ from either parent on such a card -
  answers should not change (chunking is exact), this is a speed shape, same family as #1254's
  entry already on the KL list.

## Round 1 review (REVIEW-RESULT 11-29 16:56) -> changes (section written by the manager from the round's commits;
## the coder finished the work but did not rewrite this file)
1. Plan not implemented at HEAD -> f9b953f24 (step 2b-1: CMake saguaro-ling target), 88708b366 (step 2b-2: saguaro.py
   Ling wiring), 8f4fa5b3a (step 2c: Models page + server understand a saguaro-ling config).
2. `--model ling*` set up MiniMax -> 88708b366 (the LING_* constants and the setup branch; tools.test_setup_ling re-taken
   from upstream and adapted).
3. CI tools step (test_setup_ids) -> 88708b366 (the ids line up with the quant table).
4. The hard merge conflict never compiled -> the last commit: saguaro-ling's five targets are EXCLUDE_FROM_ALL, because
   upstream's src/ling does not compile against our src/ds4 (ds4_iq::mma_run era, the iq_cpu_q4x_* lane declared only in
   src/hy4/ds4, ds4_iq.cuh missing from the include path). The default build and every other engine are unaffected; the
   Ling engine port is follow-up work (1.2.6 L1-L3). The reviewer should confirm that is acceptable for this task.
5 / 7. Report fact + anchors -> REPORT-u84b-ling.md corrections (same commit).
6. serve.test_server's unittest.main() in the middle of the file -> 0953fc94e.
Decision 2 (MAYA_LING_WINDOWS -> SAGUARO_LING_WINDOWS) -> b976d3eaa.
Tests the coder ran (its last message): tools.test_maya_quants (32), tools.test_setup_ling, tools.test_maya_refresh_targets,
the docs test.
