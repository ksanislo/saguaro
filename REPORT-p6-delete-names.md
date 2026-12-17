# REPORT-p6-delete-names - the 13 setting names Ken approved (12-17) deleted, per ref/DELETIONS-FOR-KEN.md

Base: `78ceac1f6f` (p6-names-classify, reviewed MERGE-WITH-NITS). Branch `saguaro/q1-p6-delete-names`. CPU only:
no GPU binary run, no engine started, no nvidia-smi load; GPU code was built (objects compiled), GPU tests are
listed below for the manager. Five work commits plus this report; each commit names its files, so the log
carries the detail. The plan's steps, as carried out:

## Step 1 - the four behaviour-changing names deleted, each pinned as the doc's "after deletion" column says (`962d164cd2`)

- `SAGUARO_GLM_KDA_GRAPH` - `kda_graph_wanted()`'s `getenv` read (src/core/glm_fast_path.cu:8642) is gone; the
  behaviour is the compiled default: on in CUDA builds unless `SAGUARO_GLM_DEFER_CPU` is set, off in HIP builds.
  The test's A/B mechanism could no longer be setenv, so the switch became a test-only hook:
  `maya::core::kda_graph_force()` (include/maya/core/glm_model.hpp; -1 = the compiled default, 0/1 force), read
  at every call exactly as the env read was, set by tests/glm_pack_graph_test.cpp's `graph_mode()`. The
  bit-for-bit 192-row check's mechanism is kept; the hook is not an env name. Stale comments updated
  (glm_fast_state.hpp:1109, glm_layer_graphs.hpp:1).
- `SAGUARO_GLM_CPU_PIN` - the auto behaviour only: the `=0` early-out (:4159) and the `=1` force past the
  rest<4 guard (:4183) are gone (the guard and its one stderr note stay; the note's "`=1` pins all the same"
  parenthetical dropped - the name is gone), the split's per-part decision (:4384) is `numa_nodes().size() >= 2`
  alone, the one-GPU-pool `=1` request path (:4541) is deleted (it can never fire once `=1` is gone; a one-GPU
  private pool stays unpinned by default, as its docs always said - "off by default"), and the pin-timing
  message's "`=0`: left to the OS" parenthetical dropped. `SAGUARO_GLM_CPU_PIN_1S` stays (TUNING).
- `SAGUARO_GLM_MULTI_BOUNDARY` - src/program/generate.cpp:3267's `env_num` read is the literal 32 (the
  documented default). `SAGUARO_GLM_MULTI_BOUNDARY_READ` stays.
- `SAGUARO_SM75_Q8G_ROWS` - engines/qfn/src/kernels/cuda/native_mmvq.cu's `q8g_rows()` read is the literal 2
  (the documented default). The `g_q8g_rows` / `native_q8_0_turing_tune` force path stays; the hpp:142 comment
  updated.

## Step 2 - a deleted name set is named once at load, not silently ignored (`4ffc2fe60f`)

- serve/server.py gains `DELETED_ENV_NAMES` - the 12 names deleted (the four with what each is pinned to, the
  eight DEAD names whose doc rows went) - and `child_env` prints one NOTE line per name carried in the engine's
  env (a config's env block or the shell): `[saguaro] NOTE: SAGUARO_X is no longer read: ...`, the existing
  legacy-env warning path's kind. The live GLM config's `SAGUARO_GLM_KDA_GRAPH=0` (DIVERGENCE section 15) is
  the case that matters: the graphs are pinned ON now, so the start says so.
- **Decision: `SAGUARO_OFFLINE` is deliberately NOT in the table.** The plan keeps its two writes as the
  outside-tool marker (engines/qfn/strata_control/offline.py:60's OFFLINE_ENV, serve/qfn_engine.py:4584's
  ImportError fallback - both untouched), and its docs now say it is written for tools outside the tree; a
  "no longer read" line for a name the tree still writes would contradict that.
- serve/test_legacy_env_warn.py gains `DeletedNameWarning`: the config-carried and shell-carried warnings, the
  offline marker not named, the table's exact twelve, a current name (`CPU_PIN_1S` / `MULTI_BOUNDARY_READ`) not
  named.
- serve/env_switches.py regenerated (follow-up 1's table half): `SAGUARO_GLM_CPU_PIN` and `SAGUARO_GLM_KDA_GRAPH`
  out (1896 switches). Follow-up 2 verified: MULTI_BOUNDARY and Q8G_ROWS were never in it or the allowlist -
  read through `env_num` / `q8g_env_int`, which neither tool's shapes see.

## Step 3 - the DEAD 9's doc rows, the stale hint, and SAGUARO_OFFLINE's wording (`0316998b33`)

- docs/SETTINGS.md: the eight rows drop (ALLOWED_HOSTS, REPLY_REUSE, KEEP_EMPTY_TURNS, DROP_CACHE_ON_EXIT,
  REPLICA_START, NO_PRESET, TELEMETRY_KEY, OWNER_ATTEST_KEY). docs/FEATURES.md: the Server env list loses the
  four it carried (DROP_CACHE_ON_EXIT, TELEMETRY_KEY, OWNER_ATTEST_KEY, ALLOWED_HOSTS), the Reply-reuse bullet
  keeps only the live `SAGUARO_BATCH_WRAP_SPILL` half, the Replicas bullet loses the `=serial` remedy sentence.
  docs/TUNING.md: NO_PRESET leaves the launcher/server-names list (no tuning worker in this tree sets it).
- `SAGUARO_DROP_CACHE_ON_EXIT`'s stale hint fixed, not just dropped: engines/qfn/src/core/expert_source.cpp's
  `page_cache_hint` no longer tells the user to set the name (the `drop_caches` command stays), and
  engines/qfn/tests/core/file_expert_source_test.cpp:596's substring check becomes the regression guard (the
  hint must NOT name the deleted switch; `drop_caches` and the GiB figure still checked).
- `SAGUARO_OFFLINE`: the two writes kept (untouched); its SETTINGS.md row is reworded from a read doc
  ("`1`: no downloads and no proxies...") to what it is (written into the engine's env by the offline paths as
  a marker for tools outside the tree; nothing in the tree reads it); FEATURES.md's list mention says the same
  and the name stays in that list (it is still an env name the tree writes).
- SETTINGS.md's dead-switch note gains the 1.4 paragraph: the thirteen names, the four's pins, the nine read
  nowhere, the start line, and OFFLINE's kept writes.
- serve/server.py's ALLOWED_HOSTS / TELEMETRY_KEY notes corrected while here: "the live surface" overclaimed -
  nothing in this tree reads those names or the `allowed_hosts` / `telemetry_read_key` config keys (SETTINGS.md
  says the config keys do nothing under Saguaro; only QFN's former server read them), so the notes now say
  nothing reads them.

## Step 4 - the four's doc rows and every follow-up the doc names (`c34984db81`)

- docs/SETTINGS.md: the CPU_PIN and KDA_GRAPH rows drop (the DSA_FFN_GRAPH row's parenthetical keeps the
  GLM-KDA-GRAPHS.md link); the MULTI_ROOM/MULTI_BOUNDARY/SPEC combined row loses BOUNDARY (`16384, on`);
  MULTI_BOUNDARY_READ's and CONV_SHADOW's references become "the tier-boundary cadence (32, pinned since 1.4)";
  the SM75_Q8G row's rules clause pins the rows to 2.
- docs/FEATURES.md's contract-table cell names the pin instead of the switch. docs/GLM-KDA-GRAPHS.md: the page
  stays (it documents the feature and its v1.1.72 checks, which are still owed to a card) and says the name is
  deleted and pinned, the tests A/B through `kda_graph_force()`. The `--env` example name swap: docs/SETUP.md:384
  and saguaro.py's `--env` help now use `SAGUARO_GLM_RAM_HEADROOM_GB` (the help's own first example, a name
  that stays).
- Follow-up 3: tools/test_repeatable_switches.py's NEUTRAL entry for `SAGUARO_SM75_Q8G_ROWS` removed
  (`test_neutral_has_nothing_stale` fails while it sits). tools/test_settings_doc.py's ENGINE_CHECKED loses
  `SAGUARO_GLM_CPU_PIN` and `SAGUARO_GLM_KDA_GRAPH` (their rows went with the reads).
- Follow-up 1: config/env_reads_allow.txt regenerated (`tools/check_env_ban.py --write`): the KDA_GRAPH (:1061)
  and CPU_PIN (:1044) pairs drop with their reads. **The one addition is `tools/names_scan.py  SAGUARO_X`** -
  names_scan.py's docstring R2 shape line (`getenv("SAGUARO_X")`) matches the ban tool's shape; the check was
  failing on it pre-existing (that line is unchanged from the base, and the p6 commits never re-ran
  check_env_ban). It is the same harmless docstring-placeholder pattern `tools/gen_env_switch_table.py`'s pair
  already carries (allowlist line 2234, "harmless" per p2a's commit). Left as the tool gives it rather than
  editing a reviewed tool's docstring; the alternative (rewording names_scan.py:26) is a one-line follow-up if
  Ken prefers.
- The ledgers and the CSV (tools/names_scan.py): `BCD_NAMES` emptied - all four deleted as approved, each
  pinned as the ref doc says (the comment carries the cites and the pins); `DEAD_NAMES`' nine notes updated to
  what 1.4 did (the ledger stays: names_check fails if a DEAD name is read again, and the CSV carries the nine
  rows); the file_expert_source_test.cpp ledger row's path corrected (the file lives under engines/qfn/tests/
  core/, the entry said src/core/ - dead weight either way, a test file's shapeless occurrences are test-data).
- config/names.csv re-run: 2396 rows (the four BCD rows out; the rest is where_read line churn from the edits),
  DEAD=9 DEBUG=273 KEEP-SETTING=38 TUNING=2076, 0 unclassified.

## Step 5 - the CHANGELOG bullet (`c4ba9ce347`)

A new `### Saguaro 1.4 beta (unreleased)` section (the tree had none; 1.3.10's "comes with 1.4" is the first
cite) with one bullet: the four names and what each is pinned to - including the live GLM profile's `=0` flag
stated plainly (its graphs turn ON; measured flat on T4, 14.8-16.5 tok/s both arms, bit for bit; the exact card
check against the live `=0` owed to the release manager before release) - the nine read nowhere, the fixed cache
hint, OFFLINE's kept writes, and the one start line a config or shell still carrying a deleted name gets.

## Files changed (all commits)

src/core/glm_fast_path.cu, src/core/glm_fast_state.hpp, src/core/glm_layer_graphs.hpp,
include/maya/core/glm_model.hpp, src/program/generate.cpp, tests/glm_pack_graph_test.cpp,
engines/qfn/src/kernels/cuda/native_mmvq.cu, engines/qfn/include/strata/kernels/native_mmvq.hpp,
engines/qfn/src/core/expert_source.cpp, engines/qfn/tests/core/file_expert_source_test.cpp,
serve/server.py, serve/test_legacy_env_warn.py, serve/env_switches.py (generated),
docs/SETTINGS.md, docs/FEATURES.md, docs/SETUP.md, docs/TUNING.md, docs/GLM-KDA-GRAPHS.md, saguaro.py,
tools/test_settings_doc.py, tools/test_repeatable_switches.py, tools/names_scan.py,
config/env_reads_allow.txt (generated), config/names.csv (generated), CHANGELOG.md.
serve/qfn_engine.py untouched (its :4584 write is kept; the file is generated and no engine source changed).
scratch/ holds the build dirs and check outputs (ignored).

## Tests run and their results (CPU only, one module at a time)

- `python -m unittest serve.test_legacy_env_warn` - 18/18 OK (run twice: after step 2 and after steps 3-4;
  the one failure mid-way was the stale switch table, fixed by the regeneration the plan names).
- `python tools/test_settings_doc.py` - 5/5 OK.
- `python tools/test_repeatable_switches.py` - 5/5 OK (includes `test_neutral_has_nothing_stale`).
- `python tools/names_scan.py` / `--csv` - rc 0, 0 unclassified, 2387 read names / 3724 sites / 2396 CSV rows.
- `python tools/names_check.py --check` - rc 0 (the eight mid-step problems - four stale CSV rows, four stale
  BCD ledger entries - were the expected state after step 1 and are fixed by step 4's ledger + CSV re-run).
- `python tools/check_env_ban.py` - rc 0, 3114 reads all in the allowlist (2261 pairs); `--write` regenerated it.
- `python tools/gen_env_switch_table.py --check` - rc 0.
- Builds (no run): the three edited top-level objects compile - ninja `glm_fast_path.cu.o`, `generate.cpp.o`,
  `glm_pack_graph_test.cpp.o` in scratch/build (CUDA 13.1, sm_75, rc 0, only pre-existing warnings);
  native_mmvq.cu compiles standalone with `nvcc -c` (rc 0; the QFN cmake configure fails pre-existing in this
  worktree - third_party/llama.cpp is a gitignored build-time fetch that is absent - not touched by this work);
  expert_source.cpp and file_expert_source_test.cpp pass `g++ -fsyntax-only -std=c++20` (rc 0).
- `saguaro.py` parses (ast). No test module names the CHANGELOG's sections; the two that read the file
  (test_changed.py's fixture, test_docs_new_engines.py's model figures) are untouched by the bullet.

## GPU work owed to the manager (none run here)

1. `glm_pack_graph_test` on a card with a real pack: the reworked hook's A/B - 192 full-vocabulary logit rows
   bit for bit on and off, snapshots/reset, the mixed-plan liveness steps (the upstream v1.1.72 check).
2. The plan's card check before release: GLM decode with graphs ON (the pinned compiled default) vs the live
   profile's `=0` on mangonel - exact either way, measured flat (14.8-16.5 tok/s both arms per the ref doc).
3. `file_expert_source_test` (CPU, but it needs the QFN build, which cannot configure in this worktree):
   build and run it on a build host - the cache-hint regression guard is new.
4. The full CUDA and HIP builds of the tree (the KDA_GRAPH pin's HIP arm and the CPU_PIN edits touch both
   backends' code paths).

## Open questions / decisions the manager may want to revisit

- `SAGUARO_OFFLINE` kept out of the deleted-names start line (its writes are the marker; decided, reasoned
  above). If Ken wants the line for it too, it is one table entry.
- The `tools/names_scan.py  SAGUARO_X` placeholder pair in the allowlist (pre-existing docstring false
  positive; house pattern accepts it). The alternative is rewording names_scan.py's R2 docstring line.
- docs/GLM-KDA-GRAPHS.md kept as the feature's page with its text updated, rather than deleted (the ref doc's
  "Doc rows to drop" list names it as "KDA_GRAPH's page"; the feature and its checks remain, and SETTINGS.md's
  DSA_FFN_GRAPH row links to it).
- The CPU_PIN rest<4 guard's stderr note lost its "`=1` pins all the same" parenthetical - the guard now has no
  documented escape hatch in either direction, which the ref doc flags as the deletion's cost.
- The CHANGELOG's new section is titled `### Saguaro 1.4 beta (unreleased)`; the tree had no 1.4 section to
  append to.

## Rules checked

No GPU binary run, no engine, no nvidia-smi load (GPU code built only); worktree containment (every path
relative; the one absolute path typed is the allowed venv python); scratch/ for temp files and build dirs;
only the plan-named test modules run, one at a time; serve/qfn_engine.py never edited (its write is kept and
no engine source changed, so no extraction was due); named-path commits, no `git add -A`, no stash, no
sub-agents; no attribution lines; this REPORT force-added past the shared info/exclude that names it (line
1645), the house way (the plan's "untracked" note = the exclude; the task directs the commit).