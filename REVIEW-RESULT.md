# REVIEW-RESULT-mm3-stages-144 - unit 6: the host's lanes over the engine's pipe, a read beside the steps

Verdict: MERGE

Reviewed `git diff b3bd9858e0892cb72fcd3f9f40831a9112642942..HEAD` (5 commits: 5f93792ebc, ab53acccf0, 3986b86477,
b025912fac, 2d4942dea4) against PLAN-mm3-stages-144.md and REPORT-mm3-stages-144.md. Read-only; nothing edited.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not in this worktree; the brief's D-069 checked -
no card-product-name decision anywhere in the diff: the load line reads the stage count from `engine_->pipe_stages()`,
models/mm3/mm3_runtime.cpp:216-221)

## What I ran myself (no card, no GPU work)

- CPU build + tests (the plan's named modules, one at a time): `mm3_stages_test` **0 failed** (rc 0),
  `mm3_spec_test` **251 checks, 0 failed** (rc 0), from `scratch/build-cpu` (cmake Release).
- CUDA: `scratch/build-cuda` (configured `CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, arch 80) - the changed
  target `mm3_model` (the one compiling models/mm3/mm3_runtime.cpp) built, nice -n 10, -j 6: rc 0. The verbatim
  `compile_commands.json` entry for mm3_runtime.cpp re-run with `-fsyntax-only`: rc 0, no warnings.
- HIP: configured once with `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 --build-dir scratch/hip-syntax`, stopped after the
  configure (the 668+-file sweep left to the integration, per RULES line 4). The database's own entry for
  models/mm3/mm3_runtime.cpp (755 entries; `-DMAYA_USE_HIP=1 -DMAYA_HIP_ARCHS="gfx1201"`) with `-fsyntax-only`:
  **rc 0, no warnings**. That entry transitively covers models/mm3/mm3_stages.hpp and models/mm3/mm3_spec.hpp (both
  are included by mm3_runtime.cpp:6-7; both are plain C++, no backend conditionals). The two test files and
  CMakeLists/docs have **no HIP part**: the tests are not in the HIP build's database at all (CPU-only targets).
- Fail-before, reproduced: `git cat-file -e b3bd9858e0:models/mm3/mm3_stages.hpp` fails (the test cannot build on the
  base), and a scratch stub forcing the alone path (`mm3_stages.hpp:161` -> `if (true)`) fails **23** checks of
  `mm3_stages_test` - matching the report's claim exactly.
- Env switches: `python3 tools/check_env_ban.py` rc 0 (3204 reads, all allowlisted);
  `python3 tools/gen_env_switch_table.py --check` rc 0. `SAGUARO_MM3_STAGES` needs no allow-list row: the lint's
  trees are `("src", "engines", "models/qfn", "runtime/mem")` (tools/gen_env_switch_table.py:23) - models/mm3 is
  outside them, so a row would be stale and dropped by the next `--write`; unit 8's `SAGUARO_MM3_DEV_LOGITS` is the
  precedent in the same directory (also no row). serve/ and saguaro.py read neither switch (grep clean), so no
  docs/SETTINGS.md row is required; the diff touches neither serve/ nor SETTINGS.md, so `serve.test_legacy_env_warn`
  and `tools.test_settings_doc` are unaffected.

## Correctness reading (file:line)

- **OFF is byte-identical.** Every override falls through to the old body with the switch off: `lanes()` 1
  (mm3_runtime.cpp:327), `reads_beside()` false (:329), `reserve()` {} (:334-336), `begin()` is `decode()` (:345),
  `landed()` true (:380), `finish()` {} (:386), `read_begin()` is `prefill()` (:398), `read_landed()` true (:422),
  `read_finish()` {} (:427), `settle()` the draft's only (:464-468), `give_way()`/`take_back()` undrained
  (:435-450), `prefill()`'s stages branch skipped (:247), `bind()`'s wiring block skipped (:190), the drafter's
  `gate_` null (:67). `decode()` itself is untouched. The pair refusal in `refusal_of` (mm3_spec.hpp:203) fires only
  with both switches on; `dev_logits_on()`'s move above it is the same code.
- **The drive is CPU-safe and single-threaded as the plan demands.** StagesDrive holds no locks and no engine state
  (mm3_stages.hpp:20-22, :125-128); every engine call happens inside the loop's own begin/landed/finish/read_landed/
  settle/give_way/take_back calls (mm3_runtime.cpp:343-468), on the loop's thread; the drafter's gate drains inside
  `propose()` (:67), same thread. `mm3_stages_test` case 12 pins every call's thread id. No nested lock acquire
  anywhere (no locks added).
- **The window is always host memory under the switch.** The pair refusal keeps `SAGUARO_MM3_DEV_LOGITS` out, so
  `pl.logits_dev` stays -1 (mm3_spec.hpp:241, set to a card only at :323-324), `hc.head_dev` is -1
  (host_main.cpp:1275), and the loop's read and step windows are `kHost` (host_loop.cpp:986, :1940) - so `store_cb`'s
  memcpy (mm3_runtime.cpp:563-571) is always into host memory, sized `rows * vocab()`, within the window `begin()`
  validated (:355).
- **Failure handling matches the references.** A failed tick or seat wrecks every lane under way with `pipe_drop`
  called once and the reason said to each lane (mm3_stages.hpp:298-305), the nc_lanes rule; a failing begin's tick
  leaves the failing lane free (:191-196); re-begin, slot exhaustion and the DEV_LOGITS pair are refused by name
  (:138, :320; mm3_spec.hpp:203). `settle_conv` lands the conversation's lane before the host moves its state
  (:251-262; mm3_runtime.cpp:466), and `give_way`/`take_back` drain first (:437, :446).
- **The read path is sound under the loop's actual call pattern.** `read_landed()` runs the whole chunk synchronously
  and returns true (mm3_stages.hpp:236-242); the status rides `rd_st_` to `read_finish()` (mm3_runtime.cpp:426-433).
  The loop calls it exactly once per open read - from `read_rows()` (host_loop.cpp:424) - because mm3 does not
  override `lanes_keep_chats()`, so the `keep_lanes` wait path that also calls `read_landed()` (host_loop.cpp:1736)
  is unreachable for this family; no double-run of a chunk. `read_begin` seats the row's state and pictures into the
  read's own sequence (mm3_runtime.cpp:396-419), and `run_read_cb` is `prefill()`'s body with the chunk's status kept
  (:611-655), pipe drained first.
- **Tests exercise the change.** 12 cases over a fake pipe with deterministic logits, a call log and thread ids
  (mm3_stages_test.cpp:145-355): wiring, begin/landed/finish with the slot given back, re-begin refused, two lanes in
  begin order, the drafted step's drain-then-alone, slot exhaustion, the read's slot drained-then-run, tick failure
  wrecking every lane with one drop, a failing begin's tick, one stage - alone only, settle, one thread. The spec
  test's pair-refusal checks (mm3_spec_test.cpp:211-219) are additions - no assertion was weakened or answered-to-
  refused anywhere in the diff.

## Observations (nits, none blocking)

1. `StagesDrive::read_landed()` discards `run_read`'s bool and always returns true (mm3_stages.hpp:240-241) -
   deliberate and documented ("one call lands it whatever the status"); the failure surfaces through `rd_st_` and
   `read_finish()`. Fine as built.
2. `settle()` waits for lanes, not for an in-flight read's sequence (mm3_runtime.cpp:464-468). Safe today: the store
   moves only idle conversations (`store_.before_move`, host_loop.cpp:184) and a row's `settle` at its end
   (host_loop.cpp:2305) runs after its read finished - but a future caller that settles a reading conversation would
   race the read's `set_host_kv` pointers. Worth a comment if the read ever moves off the loop's thread.
3. A seat failure mid-step leaves the rows seated before it in engine sequences that then go back to the pool
   (mm3_stages.hpp:182-188) - harmless: the next `alloc` re-seats them and `set_host_kv` overwrites.
4. The report's "12 cases / 73 checks" vs 74 CHECK sites in the file - the runtime count differs through case 12's
   per-thread loop; immaterial.

## Plan conformance

The PLAN is prose; every requirement it states, each marked done (commit) or missing:

| # | PLAN requirement | State |
|---|------------------|-------|
| 1 | A REAL port on the shared parts; the old program's loop never called or wrapped, keeps working unchanged, stays the default | done - 5f93792ebc: StagesDrive is new code over the engine's pipe API (mm3_stages.hpp); the old `decode()`/`prefill()` bodies are untouched and remain the default with the switch off |
| 2 | Unit 6: lanes() / begin() / finish() over the engine's pipe_tick | done - 5f93792ebc (mm3_stages.hpp:87-89, :131-222), 3986b86477 (mm3_runtime.cpp:327, :343, :379, :384) |
| 3 | A read beside steps: reads_beside, read_begin / read_landed / read_finish | done - 3986b86477 (mm3_runtime.cpp:329, :396, :421, :426; mm3_stages.hpp:94-98, :224-242) |
| 4 | qfn's StepPipe the reference, nemochonk the second | done - quoted at mm3_stages.hpp:17-18 and in the report's References (models/qfn/qfn_step.hpp:29, qfn_step.cpp:108; models/nemochonk/model/nc_lanes.hpp:10) |
| 5 | host_loop.cpp's rules and the refusing-model test's rules carried | done - the loop's lane clamp/reserve run after bind() (host_main.cpp:1076 -> host_loop.cpp:193-199); settle/give_way/take_back drain first (mm3_runtime.cpp:435-468) |
| 6 | Every engine call on the host's thread, or each shared buffer named | done - single-thread rule held and pinned by mm3_stages_test case 12; the drive holds no buffers of its own (mm3_stages.hpp:20-22) |
| 7 | Behind a switch, OFF until measured | done - SAGUARO_MM3_STAGES (mm3_spec.hpp:192), off by default; one load line when on (mm3_runtime.cpp:216-221) |
| 8 | Tests on the fake card, one that fails without the change | done - mm3_stages_test (5f93792ebc): cannot build on the base (verified) and the alone-path stub fails 23 checks (reproduced) |
| 9 | Commit per step | done - 5f93792ebc, ab53acccf0, 3986b86477, b025912fac (+ the report, 2d4942dea4) |
| 10 | State in MM3-ON-HOST.md | done - b025912fac: the unit 6 section, the units list, the logits bullet, the card-test list's step 5 |
| 11 | REPORT: done / not done honest, exact card test commands, known gaps | done - 2d4942dea4: the gaps honest (drafted steps run alone, the read's burst, the can_take wreck, no bad marking, serve/ untouched) |
| 12 | Push | the manager's job (12-20): the five commits are on the local branch; not a finding |

No required item is missing or deferred. No test was changed from answered to refused; no assertion weakened.

## Left to the manager (GPU - never run here)

The report's card-test commands (REPORT-mm3-stages-144.md "The card test", design doc step 5), on the held cards:
1. stages on, two chats (`SAGUARO_MM3_STAGES=1 ... --devices 0,1 --parallel 2 ... --serve`) - the load line, answers
   matching the stages-off run within its spread, a long read interleaving in bursts;
2. the same with `--draft 6` - the acceptance rate stands;
3. the pair refusal (`SAGUARO_MM3_STAGES=1 SAGUARO_MM3_DEV_LOGITS=1`) - refused by name, host does not start;
4. off-is-unchanged against the base build within its spread.

Also left to the integration: the full `hip_syntax_check.py` sweep (RULES line 4) - I ran only the changed file's
entry, as instructed.