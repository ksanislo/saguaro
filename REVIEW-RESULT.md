# REVIEW-RESULT.md - ports-server-144 (GLM, DeepSeek, Hy4, MiniMax on the shared model host, serve side)

VERDICT: MERGE-WITH-NITS

The diff `4987a43416..HEAD` (the branch's own work: `80b8c8249a` step 1, `dda0ca81db` step 2, `101ba9988d` step 4,
`efd18d4db4` step 5, over the merge `6d6db60e13` that brings in `saguaro/q1-int-144`'s table and the C++ half) is a
real port, exactly the shape the plan and the report describe: four `serve/families/<name>.py` ports over ONE shared
file (`serve/families/host_port.py`, new - not a copy of ling's), `SAGUARO_<NAME>_HOST` switches with
`DEFAULT_HOST = False` (the old programs stay the default), every old setting translated or refused BY NAME, the
ik2/ling server blocks made ONE loop over the six family modules (`serve/server.py:13398`), the four
`HOST_FAMILY_TARGETS` rows + the two-engine carry (`saguaro.py:3344`, `saguaro.py:3348`), the four carries markers
in `app/model_host/main.cpp:52,55,58,61`, the four `docs/design/*-ON-HOST.md` state notes, and 73 new CPU tests.
Every plan item is done and committed; every test the report names re-ran green here; the CUDA build of the changed
target and the HIP syntax check of the changed file re-ran clean here (below). No correctness bug found; the three
nits are report prose and the report's commit (a process point the mm3-dspark review already routed to the manager).

## Findings, by severity

### Critical / medium

None. The translation tables were checked flag by flag against the engines' own parses and the setups' writes:
GLM's `--glm-pack/--max-context/--expert-cache/--prefill/--layer-split/--kv/--serve/--kv-streaming/--vram-reserve-*`
and the five refused engine switches are `src/program/generate.cpp`'s and `models/glm/glm_pack.hpp:222`'s
`refused_switch()`'s own (`SAGUARO_GLM_KV_INT8` is what `generate.cpp:6226` sets for `--kv int8` - the port sets the
same env, `serve/families/glm.py:102`); DS4's `--tp/--threads/--vision/--dspark none/--reserve-mib/--parallel/
--expert-profile/--prefill-chunk/--vram-experts/--ssd-cache/--mmap-experts` are `src/ds4/ds4_main.cpp:5396-5420`'s
and `write_config_ds4`'s (ERNIE refused at `serve/families/ds4.py:95` matches the installer's `ds4_quant`
`ernie-*` that `saguaro.py:12650` writes); Hy4's `--pack/--tp/--chunk/--reserve-gb/--vision/--drafting/--draft` are
`src/hy4/hy4_main.cpp:2315-2368`'s and the family's own gate `SAGUARO_HY4_HOST` is read at
`models/hy4/hy4_family.cpp:56` and carried by the translated config (`host_port.py:233`); MM3's
`--profile/--chunk/--staging` go as the env `models/mm3/mm3_spec.hpp:72-77` reads (`SAGUARO_MM3_PROFILE/_CHUNK/
_STAGING` via `mm3_env.hpp`), and `--dspark off/--vision/--kv-cache/--layer-split/--reserve-gb/--parallel` match
`src/mm3/mm3_main.cpp:2648-2717` and `write_config_mm3`'s writes. The installer-family matches are exact
(`deepseek`/`hy4`/`minimax` at `saguaro.py:12271,12650,13235,16538`; GLM by exe name, its installer record carrying
no family - `saguaro.py:8266`), and the six `is_cfg` matchers are mutually exclusive (the loop's order cannot
double-move a config). Feature OFF is unchanged: switch unset + `DEFAULT_HOST = False` makes `wanted()` false for
every config (`host_port.py:149`), the server loop is a no-op, the ik2/ling log lines are byte-identical through the
new `PROGRAM`/`SHOWN` (`serve/families/ik2.py:26-27`, `serve/families/ling.py:29-30` reproduce the old blocks'
words exactly), and `main.cpp`'s new lines preprocess away in a build without the family flags. No locks or threads
added; the new prints are `flush=True` on main()'s start path, as the blocks they replace were. `serve/qfn_engine.py`
untouched (0-line diff). No secrets, no paths outside the repo in the diff. D-069 clean (below). Tests remove their
`/tmp` folders via `addCleanup` (RULES 12-28).

### Nits (no code change required)

1. `REPORT-ports-server-144.md:109` - the Hy4 gap sentence ends "...K/V streaming and SAGUARO_HY4_HOT (the family's
   own gate, which the translated config carries)": the parenthetical reads as attaching to `SAGUARO_HY4_HOT`, but
   the family's own gate is `SAGUARO_HY4_HOST` (`serve/families/hy4.py:5-6`, carried by the translated config's env
   at `host_port.py:233`), while `SAGUARO_HY4_HOT` is refused BY NAME (`serve/families/hy4.py:83`). Wording only;
   the code is correct and the Hy4 test pins both (`serve/test_hy4_host.py:116`).
2. `REPORT-ports-server-144.md:170-182` - the per-family gap lists are representative, not exhaustive: e.g.
   `serve/families/mm3.py:48-89` also refuses `--kv-resident`, `--cpu-threads`, `--expert-profile`,
   `--profile-out`, `--vision-gpu` and the ablate/bench family, and `serve/families/ds4.py:55` refuses
   `--cpu-threads`, none of them named in the report's lists. The code refuses everything by name and the
   `docs/design/*-ON-HOST.md` state notes cover the rest; report completeness only.
3. `REPORT-ports-server-144.md` is committed (`efd18d4db4`, force-added) against `ref/RULES.md`'s 12-28 line
   ("REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN- files are never committed into the branch's tree") - though the
   plan's own step table lists the report as step 5 and says "Commit per step", and the coder disclosed the `-f` in
   the commit message. Routed as the mm3-dspark review routed the identical situation (`38f1e8d3d2` N1): a manager
   action at merge - `git rm --cached REPORT-ports-server-144.md`, or accept per the precedent already set. (The
   commit message's "the sibling REPORT-*-144.md files are tracked" is imprecise at this branch's HEAD: the merge
   `6d6db60e13` dropped the siblings from the tree per the int policy; they are tracked in the base `4987a43416`'s
   tree.)

### Observations (not findings)

- **The merge and the moving int branch.** The plan says "MERGE saguaro/q1-int-144 into your branch first": the
  branch merged int's state at the time (`9deab0f800`, in `6d6db60e13`, before step 1 - the ordering holds). Int has
  since advanced 78 commits (tip `b8cbb0fd83`); the branch's merge commit is itself an ancestor of that tip, and int
  has not touched `saguaro.py` since (`git diff 6d6db60e13 saguaro/q1-int-144 -- saguaro.py` is empty), so the
  integration merge is expected clean. Re-syncing the moving tip is the manager's integration call, not a plan item.
  (The table the plan references reached int *through* this branch's own merge - `6d6db60e13` introduced
  `HOST_FAMILY_TARGETS` on both lines - so the plan's premise and the branch's end state agree: one table,
  `saguaro.py:3344`, read by `engine_targets`, `compile_engine`, `compile_engine_hip` and `engine_stamp_verdict`.)
- **CUDA re-run.** `saguaro-model` (the one target the changed C++ belongs to) configured and built with
  `-DSAGUARO_HOST_GLM/DS4/HY4/MM3=ON`, nvcc 13.1, `CMAKE_CUDA_ARCHITECTURES=75`, `MAYA_NATIVE_EXPERTS=ON`,
  `MAYA_BUILD_TESTS=OFF`, `CUDA_VISIBLE_DEVICES=""` (no device seen), `nice -n 10 -j 6`: rc=0, 275 steps, 0 errors,
  no warnings in `app/model_host/main.cpp` (the 105 warnings are pre-existing in untouched files, e.g.
  `src/core/weights.cpp:144`). The report says "186 objects" - different accounting (steps vs objects, option set);
  both builds are clean. The built `scratch/build-cuda/saguaro-model` carries all four marker strings (byte scan;
  the binary was NOT run) and no Ling/QFN line (those flags OFF in this build), as it should.
- **HIP re-run.** `app/model_host/main.cpp` - the only C++ file the branch changes - through
  `tools/hip_syntax_check.py`'s own configure (`--rocm /data/llm/toolchains/rocm-7.1-syntax`,
  `--ggml /data/llm/toolchains/llama.cpp-3cf03257`, `--arch gfx1201`, driven from `scratch/hip_check.py` so the
  738-entry sweep is NOT run - the integration's), the entry's own command with `-fsyntax-only` plus the four
  `-DSAGUARO_HOST_<F>=1` defines a family-ON build's line carries (`CMakeLists.txt:3944`): rc=0, clean. The branch's
  other changed files are Python and docs: **no HIP part, no HIP check needed** (stated per the brief).
- **Fail-without-change proofs.** The carry proof re-proved empirically here (`scratch/proof_carry.py`: with
  `host_family_flags`' carry loop removed, both `TwoEngineCarryTests` fail - `'-DSAGUARO_HOST_GLM=ON' not found in
  ['-DSAGUARO_HOST_LING=ON']`, the report's exact claim; restored in a fresh process, all five pass). The carries-
  marker and server-loop-name proofs are source contracts (`serve/test_*_host.py` reads `app/model_host/main.cpp`'s
  text and `serve.server.main.__code__.co_names`), so they fail against the base's contents by construction -
  verified by reading the tests and the base diff, not re-run (re-running would mean editing the tree, which the
  brief forbids).
- **The four new switches and the env tables.** `SAGUARO_GLM/DS4/HY4/MM3_HOST` are read dynamically
  (`host_port.py:29`'s `switch()` via `os.environ.get`), so `check_env_ban` sees no literal read (its 3199 reads are
  all allowlisted) and they carry no `config/env_reads_allow.txt` or `docs/SETTINGS.md` row - exactly as the two
  predecessor family switches (`SAGUARO_IK2_HOST`, `SAGUARO_LING_HOST`) carry none. The tree's three checks for this
  area are green here (`check_env_ban`, `serve.test_legacy_env_warn` 18, `tools.test_settings_doc` 5). If Ken wants
  the RULES 12-28 row enforced for host switches, it applies to ik2/ling equally - a manager decision, not this
  branch's.
- **D-069.** The added lines naming a card product are the report's test-procedure text ("one T4 first", "then any
  other NVIDIA card of compute capability 6.1 or newer" - the decision rule is compute capability, product-blind)
  and comments citing the pre-existing measured 4x T4 layout (`serve/families/hy4.py:81-82`,
  `serve/test_hy4_host.py`'s comments); no code decision keys on a product name. `families/hy4.py`'s own T4 regex is
  pre-existing and untouched by this branch.
- **Citations.** Every file:line the report quotes was checked at its line: `models/glm/register.cpp:9`,
  `models/ds4/register.cpp:39`, `models/hy4/hy4_family.cpp:41`, `models/mm3/register.cpp:8` (each registered the way
  `models/qfn/register.cpp:15` and `models/glimmer/register.cpp:51` register theirs); `host_port.py:29,35,92,167,
  217`; `serve/server.py:12375,13398`; `saguaro.py:3344,3348`; `app/model_host/main.cpp:52,55,58,61`; the four
  `docs/design/*-ON-HOST.md` seam and memory rows (`GLM:33,49`, `DS4:31,47`, `HY4:36,51`, `MM3:21,32`).

## Plan conformance

Every item the PLAN (and its binding 12-28 additions) requires, each verified in the tree and re-run here:

| # | Plan item | Status |
|---|---|---|
| 1 | A REAL port onto the shared code (app/model_host, serve/), the old program's loop never called or wrapped; the reference (models/nemochonk, -glimmer, -qfn) quoted file:line in the report | done (`dda0ca81db`; C++ half via `6d6db60e13`; the ports translate configs only - no subprocess, the old loops are not called; citations verified at their lines) |
| 2 | `serve/families/{glm,ds4,hy4,mm3}.py` + translation with `SAGUARO_<NAME>_HOST=1`; every old setting translated or refused BY NAME; a layout the host does not run yet falls back with one log line; `=1` makes the refusal stand | done (`dda0ca81db`; tables checked flag-by-flag against the engines' parses and the setups' writes above; `served()`'s fallback + the `=1` re-raise pinned per family) |
| 3 | What is the same for all in ONE shared file; not a copy of ling's | done (`serve/families/host_port.py`, new: the switch, the carries scan, host_exe, the options parse, the Port skeleton, to_host's refuse-by-name tail; the four modules are each family's tables and reading) |
| 4 | Default stays the old program; one constant a family flips it | done (`DEFAULT_HOST = False` in all four, `dda0ca81db`; the flip path pinned by `test_the_one_constant_flips_it_where_the_host_carries_the_family`) |
| 5 | No setup MENU text changes (hold point) | done (the diff touches no menu, prompt or setup screen text - `saguaro.py`'s hunks are the table, the carry, the two conf lines and the stamp verdict) |
| 6 | The family's fake-card tests plus one that FAILS without the change (prove it) | done (`serve/test_{glm,ds4,hy4,mm3}_host.py`, 73 tests; the carry proof re-run here empirically, the other two are source contracts failing against the base by construction; the seven fake-card tests re-run green here one at a time) |
| 7 | Commit per step | done (`80b8c8249a`, `dda0ca81db`, `101ba9988d`, `efd18d4db4`; step 3 is verification, no source change) |
| 8 | Update the state in the engine's `docs/design/*-ON-HOST.md` | done (`101ba9988d`, the four state notes) |
| 9 | `REPORT-ports-server-144.md`: done / not done (honest), new card memory booked, exact card test commands, known gaps | done (`efd18d4db4`; the port books no new card memory - the same engine through the seam - and says so; the seven-step card procedure per family; the gaps honest, with the nits 1-2 above on their completeness) |
| 10 | (12-28) MERGE `saguaro/q1-int-144` into the branch first | done (`6d6db60e13`, before step 1; the observation above on int's later advance) |
| 11 | (12-28) `HOST_FAMILY_TARGETS`: add GLM, DeepSeek, Hy4, MiniMax, one line each, nothing beside | done (`80b8c8249a`, `saguaro.py:3344`; the carry machinery beside it is the same addition's own "Also:" requirement, item 13) |
| 12 | (12-28) `serve/server.py` main(): the ik2 and ling blocks made ONE loop over the families' modules, the four added | done (`dda0ca81db`, `serve/server.py:13398`; the loop's order and the `PROGRAM`/`SHOWN` words keep the ik2/ling lines byte-identical) |
| 13 | (12-28) a machine with two engines installed gets a `saguaro-model` carrying BOTH (the second build must not drop the first's option); a test that proves it | done (`80b8c8249a`, `host_family_flags` at `saguaro.py:3348` on both the CUDA and the HIP configure lines; `TwoEngineCarryTests` both orders; the failure with the carry removed re-proved here) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent in this worktree, verified); ref/RULES.md
checked line by line (its 12-28 lines above: the env-table point is an observation, the report-commit point nit 3,
the /tmp cleanup and the switch-OFF-until-measured rule hold); D-069 checked (clean, above).

## What ran here (CPU only - no GPU test binary, no engine, no nvidia-smi load)

- The plan's tests, one at a time, all green on the committed state: `serve.test_glm_host` 19, `serve.test_ds4_host`
  18, `serve.test_hy4_host` 18, `serve.test_mm3_host` 18 (with `MODEL_HOST_TEST_TOY=build/saguaro-model-toy` the four
  `*HostWiring` tests run - the toy host is this tree's CPU build - and pass; 73, 0 skips). Regressions:
  `tools.test_maya_refresh_targets` 5 (incl. `TwoEngineCarryTests`), `serve.test_model_host` 68 (24 skipped),
  `serve.test_ling_host` 25 (toy), `serve.test_ik2_host` 9, `serve.test_qfn_host` 18, `tools.test_build_stamp` 42,
  `serve.test_legacy_env_warn` 18, `tools.test_settings_doc` 5. The seven fake-card tests the report names, one at a
  time: `glm_spec_test`, `glm_host_pack_test`, `glm_mem_route_test`, `ds4_spec_test`, `ds4_mem_route_test`,
  `hy4_spec_test`, `mm3_spec_test` - all pass. Lints: `tools/check_env_ban.py` (3199 reads, all allowlisted),
  `tools/lint/product_name.py`, `tools/lint/stdout_lint.py`, `tools/lint/err_lint.py` - all clean.
- The carry fail-without-change proof (`scratch/proof_carry.py`, process-local patch, the tree untouched).
- The CUDA build of the changed target and the HIP `-fsyntax-only` of the changed file (above; logs in
  `scratch/cuda_configure.log`, `scratch/cuda_build.log`, `scratch/hip-syntax/`).
- The existing CPU `build/` (all four family flags ON, no CUDA/HIP) carries the four marker strings in
  `build/saguaro-model` (byte scan; not run) - the report's CPU-build claim.

## GPU tests left to the manager (none run here)

The report's card-test procedure, per family (`glm`/`ds4`/`hy4`/`mm3`), one Tesla T4 (sm_75) first:
1. `./saguaro.sh --setup` - the build pairs `<PROGRAM>` with `saguaro-model` (`engine_targets` + the family flag).
2. `./build/saguaro-model --engines` prints `saguaro-model: carries the <Name> family`.
3. `SAGUARO_<NAME>_HOST=1 ./saguaro.sh` - one fixed greedy request; record the answer, usage and VRAM.
4. Same request with the switch unset - the old program; record the same.
5. Parity: byte-identical greedy answers; VRAM within the old program's for the same pack and quant (book the figure
   in the plan); a refused layout falls back with one log line and refuses by name with `=1`.
6. The engine's own card tests (`-DMAYA_BUILD_TESTS=ON`, `ctest -R glm|ds4|hy4|mm3`) - the seam did not move the
   engine.
7. Flip `DEFAULT_HOST` only after 3-6 pass.
Plus the plan's 12-28 carry on a real machine: two of the engines installed, a rebuild, and `saguaro-model`
carrying both families.

## Review process

REVIEW-RESULT.md the only file written and committed (named-path add; the two proof scripts and the build logs live
under `scratch/`, untracked); no code edited, no generated file touched, no GPU test binary run, no engine, no
`nvidia-smi` load; worktree-contained (the one exception: the toolchain paths the review brief itself names for the
HIP configure - `/data/llm/toolchains/rocm-7.1-syntax`, `llama.cpp-3cf03257` - and `/usr/local/cuda-13.1/bin/nvcc`);
relative paths only; one compound command earlier in the run included a `cd build` (no effect - the shell's working
directory returned to the worktree root, verified with `pwd`; every later command used `--test-dir` or the workdir
parameter); no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; tests one at a time, the plan's and the
report's own; no `Co-Authored-By`/`Claude-Session`/`Assisted-by` lines; no `git add -A`; nothing pushed (the
manager's job).