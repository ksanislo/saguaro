# REVIEW-RESULT - U84b round 2 (Ling-3.2-air as a Saguaro model)

Diff `bccf5698fbd06591739277b7f81e2322db840384..d1a0c9cd4`, against `PLAN-u84b-ling.md`,
`REPORT-u84b-ling.md` and the round-1 fix record.

**Verdict: FIX-FIRST** - the round-1 blockers are all genuinely closed and the tests are green,
but the step-3 gate record and the engine-port tracking the committed CMake comment points at do
not exist in the repo (the one account is the untracked `FIX-REPORT-u84b.md`, and its failure
list is contradicted by the tree and by a fresh rebuild), a shipped new header cannot compile, and
the tree offers a setup that cannot complete on every PC today.

## Blocking

1. **The gate record and the port tracker are outside the repo.**
   `REPORT-u84b-ling.md:190-191` is `## Step 3 - the gate` + "(see below; runs on the HEAD
   above)" - and there is no below: the plan's own report records no gate. `CMakeLists.txt:1106`
   sends the reader to "the engine port is tracked in `FIX-REPORT-u84b.md`" - that file is
   **untracked** (`git status`: `?? FIX-REPORT-u84b.md`); merged as-is, the repo records nothing
   about why saguaro-ling cannot build or what the port owes. And its list does not match the
   tree: it claims `ds4_iq.cuh` is missing from the target's include path - it is there
   (`CMakeLists.txt:1155`, same list as upstream `v1.1.84:CMakeLists.txt:1248`); it claims
   `src/ling` calls `ds4_iq::mma_run` - `mma_run` appears nowhere in `src/ling`. What the coder's
   own `scratch/ling-final.log` shows (and what a fresh configure + `ninja`
   object build at this HEAD reproduced - `scratch/review-ling-build.log`) is: (i) the
   `glm_env.hpp` fatal error below, (ii) `maya::ds4::gguf::iq::mv_heads`, wanted at
   `src/ling/ling_model.cu:2127,2142,4108,4130`, exists in neither `src/ds4/ds4_gguf_cpu.hpp`
   nor `src/hy4/ds4/ds4_gguf_cpu.hpp`, (iii) the `ds4_gguf_cpu.hpp` flat-vs-nested redefinition
   cluster (the one recorded item that checks out). `ling-final.rc` is RC=124 - the "final"
   attempt never finished a pass. Commit the gate record (into `REPORT-u84b-ling.md` step 3
   and/or `FIX-REPORT-u84b.md`), with the list corrected - a port engineer following the
   current three items chases two wrong claims and misses the first failure.
2. **`include/maya/core/glm_env.hpp:16` includes `maya/platform/env_alias.hpp`, which this tree
   does not have.** v1.1.84 and the intake side (`82193cf5a^2`) both do - the six-header intake
   in `f9b953f24` missed the seventh header its received header needs; it is the first fatal
   error of the saguaro-ling build (`CMakeFiles/saguaro-ling.dir/src/kernels/cuda/glmd_dec.cu.o`).
   Taking `env_alias.hpp` from v1.1.84 with the rename layer is intake work, in scope for this
   task (not the deferred engine port), and it is what the CMake block's own trap-note
   ("they must arrive with the target") demands.
3. **The branch offers a setup that cannot complete anywhere today.** The five saguaro-ling
   targets are `EXCLUDE_FROM_ALL` (`CMakeLists.txt:1108-1163` etc.) and the engine port is
   deferred to 1.2.6 L1-L3 - the EXCLUDE_FROM_ALL *mechanism* is accepted: it keeps the shared
   build green (verified below), it matches this tree's EXCLUDE_FROM_ALL + `add_test` convention
   (`CMakeLists.txt:284-286` precedent), and it fails loudly when built by name. But
   `tools/ling/download.json` is pinned (repo + rev `eb1c04217e`, all three sizes + vision), so
   `ling_published` is true and Ling is offered as settable: the picker row
   (`saguaro.py:2282`, no `family_unavailable` - `saguaro.py:802-808` excludes it only on Metal),
   the README table row, the `docs/MODELS.md` section, the Models-page catalog rows
   (`serve/model_pull.py:43-48`), `--model`'s help. `set_up_ling` runs steps 1-3 on any
   CUDA/HIP PC and dies in the step-4 `build_step` - a guaranteed failure for every user who
   follows the docs. Until the engine builds, say so where the offer is made (a
   `family_unavailable`-shaped reason like the NO_ENGINE entries, or unpin the sizes) - the
   wiring can land; the promise must not.
4. **The 2c Models-page/server changes have no test at all.** `serve/models.py`'s ling branch
   (`ling_draft_of`:259, `choices`:422, `settings_of`:455, `apply`:664-690, `:319` trained
   context, `describe`:1043/1046) and `serve/server.py`'s ling hunks (`:87`, `:280`, `:1723`,
   `:3063`, `:3228`, `:4049`, `:10768`) - `serve/test_server.py` has zero ling tests, and the
   test U84a deferred for exactly this landing is still deferred: `tools/test_ling_fit.py:2`
   "The serve/models.py parity test is set aside to U84b with the Models-page ling entry it
   tests" - the entry landed (`8f4fa5b3a`), the test did not come back. Round-1 fix 3 restored
   the `test_maya_quants`/`test_maya_refresh_targets` set-aside hunks for the same reason;
   restore this one (or an equivalent parity test) with them.

## Nits

1. `serve/models.py:319-323`: the ling branch passes the `--gguf` **file** itself (the config
   always names a file/shard) to `trained_context`, which globs a *directory*
   (`serve/models.py:245-252`) - for a ling config the trained context is therefore always
   None and the slider's `trained` never shows (the top only coincidentally matches:
   `CONTEXT_FALLBACK_MAX` is also 262144). Pass `gp.parent` in both cases; a shard set needs
   the folder anyway.
2. The untracked `FIX-REPORT-u84b.md:88` says "tools.test_maya_quants - OK" with the round-1
   `FIX-REPORT.md` section claiming 32 tests; the module runs 26 (+1 skip) - fold the count
   right when the record is committed (blocking 1).
3. `serve/model_pull.py:44` re-imports `saguaro` inside the per-row loop; the three existing
   lazy imports in that file (`:80,:191,:223`) do it once per function.

## Observations (no action)

- `--setup --dry-run`: no such flag exists in `saguaro.py` - the plan's "(if it exists)" is
  N/A; `tools/test_setup_ling.py`'s 32 tests exercise the steps instead.
- The HIP syntax check still cannot run on this box (no ROCm), same as every U84a round; now
  doubly owed since the engine does not compile on CUDA either. Record it as owed in step 3.
- Upstream v1.1.84's `serve/web/lib.js` `NAME_WORDS` has no ling either - the chat header's
  "Ling 3.2 Air Maya S" is upstream's behavior, cosmetic.
- `saguaro.py:779` puts `ling` between `hy4` and `ik2` in `FAMILIES`; `tools/maya_quants.py:19`
  puts it last - no code pairs the two orders (the picker pairs `saguaro.py`'s own rows list -
  parallel verified).

## Round-1 findings - status

1. plan not implemented -> fixed: 2b-1/2b-2/2c (`f9b953f24`, `88708b366`, `8f4fa5b3a`); hunks
   read against v1.1.84 line by line, adaptations match the report's list.
2. `--model ling*` set up MiniMax -> fixed: `saguaro.py:10373-10384` (v1.1.84
   maya.py:12655-12662 shape), covered by `tools/test_setup_ling.py` Names.
3. CI tools step -> fixed: `test_maya_quants` 26 OK, `test_maya_refresh_targets` 3 OK,
   `test_setup_ling` 32 OK - run one at a time at this HEAD.
4. the merge conflict never compiled -> closed: the coder's gate dir shows
   `hy4_model.cu.o` compiled 11-30 06:29 (source 11-29 15:36) and `saguaro-hy4` linked 06:38
   with the 338/338 default build rc=0 (`scratch/u84b-all-build.log`); the saguaro-ling half of
   this fix is accepted as a mechanism (blocking 3) but its record fails (blocking 1).
5./7. report fact + anchors -> verified: `82193cf5a^2` does carry `docs/MEMORY.md`;
   `v1.1.84 maya.py:886` / `:2190-2193` / `:12655-12662` and `CMakeLists.txt:1204` all say what
   the report now says.
6. `serve.test_server`'s main block -> moved to EOF (`serve/test_server.py:3742`);
   `python -m serve.test_server` runs **197** tests, OK.

## Clean (verified this round)

- The plan-named modules, one at a time, at `d1a0c9cd4`: `serve.test_server` 197 OK (`-m` path -
  nit 6 holds); `tools.test_maya_quants` 26 OK (1 env skip); `tools.test_setup_ling` 32 OK
  (1 Windows-only skip); `tools.test_maya_refresh_targets` 3 OK; `tools.test_docs_new_engines`
  7 OK; `tools.test_ling_fit` (planner half) still OK.
- Generated file: re-running `tools/saguaro/extract_qfn_engine.py` reproduces
  `serve/qfn_engine.py` byte-identical; tree clean afterwards. The G10 hunks
  (`engines/qfn/serve/server.py`, `serve/server.py:6256-6296`, `keeps_stopped_batch_read`) are
  dev's already-reviewed merge content (`2b1a62977`/`d7a133c64`).
- Fresh sm_75 CUDA configure at this HEAD (`scratch/u84b-review-cfg`, CUDA on, HIP/Metal off,
  nvcc 13.1): rc=0; the default build plan (338 targets) contains no ling target -
  EXCLUDE_FROM_ALL holds; the saguaro-ling objects fail loudly by name.
- Feature OFF: every Python hunk is gated on `family == "ling"` / the `saguaro-ling` exe name
  (`saguaro.py:782-825,2239,2282,2913-2917,4637,4799,5212,5715,6068,10373`; `serve/models.py`;
  `serve/server.py:87,280,1723,3063,3228,4049,10768`); `MAYA_LING_SWIGLU`/`MAYA_DS4_IQ_ONLY`/
  `DS4_IQ_MIN_FORMS` are target-only defines (`CMakeLists.txt:1163`); the diff touches no engine
  or `src/ds4` source; the Metal refusal is automatic (`saguaro.py:802-808`).
- Locks, threads, stdout: no new lock, thread or interleaved print in the U84b diff;
  `REPORT_LINES` gains only the alternation, identically in both readers (`saguaro.py:5480`,
  `serve/server.py:280`), and those strings are what the arrived engine prints
  (`src/ling/ling_main.cu:867,1480,1637`, `ling_model.cu:461-656`).
- The merge-conflict files are zero-diff since round 1's merge-tree verification
  (`src/hy4/hy4_model.cu`: `2b7c191cd..d1a0c9cd4` empty) and now compile (above). The rest of
  the `bccf569..HEAD` span is dev's merged content (G3 `7ccb87ff7`, G4 `549edd0ea`,
  G10 `d7a133c64`), including the `HY4_CONTEXTS` 1M list and the G3/G4 doc entries.
- The six received headers are byte-identical to `82193cf5a^2` except the rename layer
  (`glm_env.hpp` maya:/SAGUARO_GLM_NO_REUSE, `glmd_arch.cuh` comments) - the report's claim
  holds; blocking 2 is the missing *seventh* header, not a drifted one.
- No secrets and no paths outside the repo in any added line; `download.json` pins sizes and
  sha256; the tokenizer's `--check` round-trip and the sha256 checks are exercised in
  `tools/test_setup_ling.py`.
