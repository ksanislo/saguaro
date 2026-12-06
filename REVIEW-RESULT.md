# REVIEW-RESULT - ds4-hy4-rename (reviewer, 12-05)

**VERDICT: MERGE-WITH-NITS**

Reviewed `git diff e5150222706d099517e7ca3e62d399fc6e90acc2..HEAD` (80 files, +1272/-1008; merge 92310271a of the
reviewed branch `saguaro/ds4-hy4-rename` (tip ca4972efc) onto dev 1.3.4-dev, plus the report commit bd875b0ee) against
PLAN-ds4-hy4-rename.md and REPORT-ds4-hy4-rename.md. No MAJOR findings. The nits are one stale comment the branch left
behind plus stale comments in the same deferred-rename category; everything else listed is pre-existing at the base.

## What was verified (beyond the report's own claims)

- **Rename is whole and rename-only vs dev.** Every added line in src/include/tests/bench/tools is either a
  SAGUARO_/saguaro_env rename or one of the two new files (include/maya/platform/saguaro_env.hpp,
  tools/test_engine_env_names.py); every deleted line is rename-related (old-name reads, the removed
  ds4_env/dense_req_env/q8_env fallback helpers, the two hy4_lane getenv lambdas). No conflict markers anywhere, no
  deleted files, no .orig/.rej, working tree clean. Merge parents confirmed: 92310271a = e51502227 + ca4972efc.
- **No bare reads left.** Independent re-grep: no getenv/setenv/_putenv_s of a bare "DS4_"/"HY4_" literal in
  src/include/tests; no SAGUARO_SAGUARO_ / SAGUARO_DS4_HY4 / SAGUARO_HY4_DS4 mix-ups; the setenv/_putenv_s writes
  (src/ds4/ds4_main.cpp:4927-4929) were renamed together with their read (ds4_main.cpp:4924). The remaining bare
  `std::string("DS4_...")` literals are error/log message strings only (plan item d, deferred - see REPORT).
- **Helpers consistent.** env_f (src/ds4/ds4_model.cu:2182), envi (:14635), env_tri (:9906), store_env (:9452),
  cs_env (:2435, builds "DS4_"+name for saguaro_env -> SAGUARO_DS4_<name>), hy4_lane's env lambdas
  (src/hy4/hy4_lane.cpp:280,366) all read the name as given or through saguaro_env - no double prefix possible.
  saguaro_env itself (include/maya/platform/saguaro_env.hpp:10-12) is safe: the temporary key string lives to the end
  of the full expression and getenv returns a pointer into the environment, not the key.
- **Dev's new code survived the merge** and reads the new names: module_warm_on (src/ds4/ds4_model.cu:4345),
  ep_reserve (:17385, reads SAGUARO_DS4_EP at :17386), WinSharedHist (:2219, reads SAGUARO_DS4_STREAM_SHARED :2221),
  read-group (:21741). Their ctest tests (ds4_ep_test, ds4_win_shared_test, ds4_read_group_test, ...) pass.
  SAGUARO_DS4_EP's HANDOFF open question is indeed answered by dev.
- **Every SAGUARO_(DS4|HY4)_* name the docs/bench/tools add is really read** (checked all 226 programmatically against
  engine literals + saguaro_env/env_f/store_env/envi prefixes + Python reads; includes the per-device
  SAGUARO_DS4_EXL3_NT<dev> built at src/kernels/cuda/exl3.cu:2784-2785 and the list read at src/ds4/ds4_os.hpp:569).
  The single exception is the pre-existing docs error below (finding P2).
- **Generated file untouched**: serve/qfn_engine.py has 0 diff lines, and engines/ has 0 diff lines - the
  source+generator rule is trivially satisfied.
- **Feature-OFF paths**: no new feature flags; with no bare names anywhere (fresh installs on the new names) every
  touched path reduces to the same getenv of the same effective name as before. The intentional behaviour change is
  the removal of the SAGUARO_-then-bare fallbacks (dev's q8_env/dense_req_env/cs_env/ds4_env shapes) - that is the
  branch's purpose, mitigated by the config migration (saguaro.py:13255-13273), merge_env/parse_env mapping
  (saguaro.py:4953-4956, 4970-4972) and server.py's NOTE. migrate_engine_env_names is idempotent, keeps a
  SAGUARO_ twin's value (saguaro.py:13266-13268), and only rewrites when a bare key exists.
- **Locks/threads/stdout**: the diff adds no locks, threads or atomics; the new NOTE goes to stderr with flush
  (serve/server.py:3367-3370), so no stdout line interleaving; child_env runs once per engine start
  (serve/server.py:11615; engine_environment's caller is the separate bench process).
- **No paths outside the repo, no secrets** in code. The "/opt/llm/saguaro/bin/saguaro-ds4" in
  tools/test_engine_env_names.py:53 is an in-memory fixture string mimicking a live config shape, never accessed.
- **Tests really exercise the change**: tools/test_engine_env_names.py's BAD patterns match the pre-rename fallback
  lines that exist at dev (e.g. `git show e51502227:src/ds4/ds4_gguf.cu` line 1459 `if (v == nullptr) v =
  std::getenv(name);`), so the test fails on the old tree as the HANDOFF claims.

## Tests run here (CPU only, one at a time, venv /opt/llm/saguaro/.venv/bin/python from the worktree root)

| module | result |
|---|---|
| tools.test_engine_env_names | 8/8 OK |
| tools.test_setup_ds4 | 85/85 OK |
| tools.test_setup_hy4 | 35/35 OK |
| tools.test_ds4_prompt_skip | 2/2 OK |
| tools.test_docs_new_engines | 7/7 OK |
| tools.card_tests.test_card_checks | 57/57 OK |
| serve.test_server | 223/223 OK |
| serve.test_priority | 101/101 OK (135 s) |
| serve.test_load_progress | 12/12 OK |
| serve.test_hy4_frontend | 34 OK (3 skipped) |
| serve.test_new_engines_ui | OK |
| tools.test_settings_doc | 5/5 OK (the HANDOFF's pre-existing SAGUARO_UPDATE_REEXEC failure is fixed on dev, as the report says) |

`ctest --test-dir build-rn -R 'ds4|hy4' -E 'hy4_(experts|kernels|vision)_test'` (build-rn binaries newer than every
source change): **38/38 passed on re-run** (see finding M3 for one flake on the first run). The three excluded tests
are genuine GPU tests - their sources cudaMalloc/launch kernels (verified) - matching the report.

## Findings

### MINOR (this branch)

- **M1. Stale comment left by the rename** - tools/test_settings_doc.py:82: the comment "(these four the docs carry
  under their old unprefixed spelling, which the engine's env helper still reads)" now sits above the four
  SAGUARO_-prefixed entries (tools/test_settings_doc.py:83); neither half of it is true any more.
- **M2. Stale comments at renamed code sites** (same deferred category as the message strings, plan item d):
  src/kernels/cuda/exl3.cu:2798 ("DS4_EXL3_MV1=0 is the explicit rollback"; code reads SAGUARO_DS4_EXL3_MV1 at
  :2799), src/hy4/hy4_model.cu:5082 ("HY4_LT_STORE's file"; reads SAGUARO_HY4_LT_STORE at :5083-5084),
  src/ds4/ds4_gguf_cpu.cpp:270 and src/hy4/ds4/ds4_gguf_cpu.cpp:273 ("DS4_MX_TIER=<name> picks one by hand"; reads
  SAGUARO_DS4_MX_TIER). Comments only - the code is correct.
- **M3. Flaky pre-existing test, for the record**: ds4_store_test failed once on my first full ctest run
  (tests/ds4_store_test.cpp:521 `st.counts().wait_ns.load() > 0` - a thread-scheduling-dependent wait counter) and
  passed on 5 standalone runs and 3 further full-suite runs. The test file and src/ds4/ds4_store.hpp are untouched by
  this branch and the test sets no env, so this is not the rename's; the report's 38/38 stands, but the manager
  should not chase a red ds4_store_test as branch-related.

### PRE-EXISTING at the base (not this branch's; listed so they are not lost)

- **P1. tests/ds4_index_score_tc.cu does not compile** - `cs.edge` at line 50, but `struct Case` (line 41) has no
  `edge`. File is byte-identical to dev e51502227 (hash 27296cf14... on both), EXCLUDE_FROM_ALL, not in ctest. The
  report's claim verified.
- **P2. docs/SETTINGS.md:170** says "Builds with `SAGUARO_NATIVE_EXPERTS=OFF` keep a no-op stub" - the CMake option
  is MAYA_NATIVE_EXPERTS (CMakeLists.txt:1982); no SAGUARO_NATIVE_EXPERTS exists anywhere. Identical text at dev
  e51502227:170; the merge correctly dropped the bare-alias sentence from the same row but could not fix this.
- **P3. CMakeLists.txt:217** comment says the DS4_CUDA_PEER_AR option's runtime name is "MAYA_DS4_HIP_PEER_AR"; the
  engine reads SAGUARO_DS4_HIP_PEER_AR (src/ds4/ds4_model.cu:20465, as docs/SETTINGS.md:1491 correctly says).
  CMakeLists is untouched by the branch.
- **P4. src/ds4/ds4_model.cu:2426** comment "read as MAYA_DS4_COPY_SWAP, DS4_COPY_SWAP too" - neither name is read
  any more (only SAGUARO_DS4_COPY_SWAP via cs_env). Pre-existing wording.

### OBSERVATIONS (decisions, not defects)

- **O1.** docs/SETTINGS.md keeps dev's "`DS4_STREAM_SHARED=1` works too" / "`DS4_DRAFT_COST=1` works too" sentences
  (and the engine-log quotes with bare names, which do match what the engine prints, e.g. src/ds4/ds4_model.cu:18418,
  :18766, ds4_model.cu:1770). "Works too" is true via the config migration and `--env` rename, but NOT for a bare
  name in a raw shell env (server.py prints its NOTE instead). The report's open question 2 flags exactly this; a
  one-line doc tweak if the manager wants the nuance spelled out.
- **O2.** The new bare-name NOTE in serve/server.py:3366-3370 has no direct unit test - commit 08af83798's "Tests for
  both" covers saguaro.py's merge_env/parse_env (tools/test_engine_env_names.py:74-86) but not the server print.
  Cosmetic behaviour; the gap is minor.
- **O3.** bench/hy4/RESULTS.md's historical entries were renamed (e.g. "HY4_HOT=1 + file" -> "SAGUARO_HY4_HOT=1 +
  file"), so the recorded commands no longer literally match what was run at the time - the HANDOFF's own rule kept
  release/triage docs historical. Purely cosmetic; the settings still map 1:1.
- **O4.** ds4_index_score_tc.cu's neighbours in the same EXCLUDE_FROM_ALL block (ds4_router_rows_test,
  ds4_multi_attn_test) are GPU tests, correctly not built/run here.

## Left for the manager (GPU / other hosts - per the no-GPU rule, none run here)

1. **Step c card smoke** (mangonel, claim /tmp/gpu-status): a COPY of the beta DeepSeek GSQ config through
   `saguaro.sh --config` on port 8091+, confirm the rewrite to SAGUARO_DS4_* and the settings-on log (COPY_DIRECT load
   ~107 s); same for Hy4 (SAGUARO_HY4_Q4X=0 kept). Reminder: never run a 1.3.1 engine with a migrated config; deploy
   engine + saguaro.py together.
2. **The 3 GPU ctest tests** (built in build-rn, not run): hy4_experts_test, hy4_kernels_test, hy4_vision_test.
3. **EXCLUDE_FROM_ALL GPU tests** (not built, not run): ds4_multi_attn_test, ds4_router_rows_test,
   ds4_index_score_tc (blocked by pre-existing P1).
4. **Step b HIP syntax check**: `python3 tools/hip_syntax_check.py --rocm /opt/rocm` for src/ds4 + src/hy4 (the
   exl3.cu hip path was touched) - no ROCm on this host.
5. **Step e**: merge into saguaro/dev after this review; deploy order engine + saguaro.py together.

## Bottom line

The merge is rename-only on top of dev, the rename is complete and self-consistent (no bare reads, no fallbacks, no
double prefixes, every documented name read), the migration/NOTE mitigations behave as documented and are covered by
tests that genuinely fail on the pre-rename tree, the generated file is untouched, and all 12 plan-named Python
modules plus the 38 CPU ctest tests are green. Merge after the manager's GPU items; the nits above are follow-up
sized.