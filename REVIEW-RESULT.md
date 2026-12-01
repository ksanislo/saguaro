# REVIEW-RESULT - U84b (Ling-3.2-air as a Saguaro model), round 3

MERGE-WITH-NITS

Round-2's four blockers are all closed and were re-verified at this HEAD by my own runs (not by
trusting the report), and the standing checks are green; what remains is five wording/coverage
nits, none load-bearing. Verdict: MERGE-WITH-NITS.

## Scope

The brief's range `bccf5698f..HEAD` also carries the dev work that arrived through the step-0
merge `f3608f747` (G3 elastic-K/V, G4 1M-context, G10 QFN batch keep, S3 - each merged with its
own review already passed, and U84a's intake, passed round 5). The U84b work itself is
`f3608f747..HEAD` (25 files, +2774/-268 excl. reports) and is what I reviewed line-by-line; the
merge's two conflict resolutions were checked through their artifacts (below).

## Round-2 blockers - all closed, each re-verified here

1. **Gate record in the repo** - `FIX-REPORT-u84b.md` is tracked and is what
   `CMakeLists.txt:1100-1108` and `saguaro.py:812-817` point at; `REPORT-u84b-ling.md` step 3
   carries the record. My own re-run of the recorded check: `cmake -S . -B scratch/u84b-review-cfg`
   over the committed file rc=0, and `ninja -n` there has **0** matches for `saguaro-ling` - the
   only case-insensitive "ling" plan lines are `strata_inkling.cpp.o` and the worktree-path
   build_id line, exactly as recorded; the full default build log `scratch/u84b-all-build.log`
   ends `[338/338]` with 0 ling mentions; the five targets are `EXCLUDE_FROM_ALL`
   (`CMakeLists.txt:1145,1172,1181,1194,1711`) and `saguaro-ling` remains buildable by name
   (`ninja -t targets` shows it). The two named gaps are corroborated by the in-tree build logs:
   `iq::mv_heads` at `src/ling/ling_model.cu:2127` and the `maya::ds4::gguf` redefinitions
   through `src/ling/ling_parity.cpp` (`scratch/r2-ling-target2.log`); 12 of 14 objects do exist
   in `scratch/u84b-sm75b` (ling_model.cu.o and ling_parity.cpp.o absent), glmd_dec.cu.o via
   `scratch/r2-objcheck.log`.
2. **The seventh header** - `include/maya/platform/env_alias.hpp` landed (`9254cdda0`);
   `glm_env.hpp:16` resolves. Diffed all seven arrived files against `v1.1.84`: identical but for
   the rename layer (`maya:`->`saguaro:`, `MAYA_GLM_NO_REUSE`->`SAGUARO_GLM_NO_REUSE`;
   `glmd_{f16_guard,route}.hpp` and `glmd_had/rope.cuh` byte-equal). Only
   `src/kernels/cuda/glmd_dec.cu` includes `glm_env.hpp` and only the excluded `saguaro-ling`
   compiles the glmd files (`CMakeLists.txt:1148`), so no built engine's logs or paths move.
3. **The offer is gated** - `LING_PORT_PENDING` (`saguaro.py:816`) is returned by
   `family_unavailable` for every backend (`saguaro.py:8994`): the picker row is marked and a pick
   refuses with NOT_HERE before anything is built or downloaded (`saguaro.py:2297-2303`,
   `check_pc` `saguaro.py:1833-1839`), `--model ling*` stops in step 1, the Models-page catalog
   skips the rows (`serve/model_pull.py:44-53`), and README / `docs/MODELS.md` /
   `docs/AMD_SAGUARO.md` / `--model`'s help all say "not installable with this version yet".
   Tested: `tools/test_setup_ling.py:195-239` (row marked, pick refused with the exact
   LING_PORT_PENDING+NOT_HERE, other rows byte-equal to before).
4. **The parity test came back** - `tools/test_ling_fit.py:37-152`: six real tests that drive
   `serve/models.py`'s ling hunks (settings_of, choices, apply, describe, trained_context_of)
   against a setup-shaped config, and assert every flag `apply()` writes is one the engine parses.
   I cross-checked that list against the parser itself (`src/ling/ling_main.cu:1536-1612`:
   `--gguf/--model/-m`, `--ctx|--max-context`, `--kv fp16|f16|q8|int8`, `--drafting auto|on|off`
   via `ling_drafting.hpp:21-31`, `--vision off|0` clears `--mmproj`, `--prefill-chunk`,
   `--cpu-threads`, `--gpus`) - consistent, and the engine's `spec_k=0` default really is off
   (`ling_main.cu:1514`), as `ling_draft_of` assumes.

## Correctness review of the wiring (no blocking findings)

- Family/ids/names: `maya_quants.py` ling hunks are additive (`FAMILIES` :19, QUANTS rows :141-143,
  `config_stem` :257, `resolve` :287, `family_of` :313, `config_key` :346); `config_stem` ->
  `maya-ling-3.2-air-maya-s` -> `saguaro-ling-3.2-air-maya-s.json` exercised by tests, sizes/manifest
  cross-checked against `tools/ling/download.json` (36.9/46.0/59.2 GB, mmproj 0.87 GB = the docs'
  0.9 GB, revision pinned - which is why fix 3's gate was required).
- `serve/models.py` / `serve/server.py`: every hunk is gated (`family(cfg) == "ling"`, the
  `saguaro-ling` exe name, or the family word): `NO_LIVE_TURBO` (`serve/server.py:87`, keyed like
  `svc.engine_kind`, `serve/server.py:10932`), `speculation_modes` reads the engine's real
  `engine_kind=ling ... spec=mtp+lookup|mtp|lookup|off` INFO words (`ling_main.cu:908-911`,
  `serve/server.py:3228-3231`), both `--ctx` sites (`serve/server.py:1720-1721`, `4048-4049`),
  layer-split kept out at both spots (`serve/server.py:3063`, `10768`).
- The `REPORT_LINES` additions (`serve/server.py:280`, `saguaro.py:5493`) match what this tree's
  engine prints (`"saguaro ling:"` x12, `ling prompt/stat/split-mode/numa/profile/env/draft-cal`);
  they are applied per line (`serve/server.py:4493`, `saguaro.py:5508`) so the `^` anchors work and
  no other engine's lines can newly match.
- `model_pull.catalog()` (`serve/model_pull.py:40-52`): the non-ling size expression is unchanged
  and ling rows are skipped while pending; the once-per-call `import saguaro` mirrors the file's
  existing pattern (:85, :196, :228), and `catalog()` already imports saguaro on default calls
  anyway.
- **Feature OFF is unchanged, byte-identical where it counts**: the new C++/headers compile only
  into excluded targets; the default plan and every default target are as before (verified above);
  `saguaro.py`'s `FAMILIES` insertion adds one picker row (asserted the rest are unchanged) and new
  code reachable only through `family == "ling"`; the serve hunks are family-gated.
- **Locks/threads/stdout**: the U84b diff contains no lock acquire, no thread, and no
  stdout-write change in any Python file (grepped the whole diff); engine output still rides the
  existing per-line reader.
- **Generated file**: `serve/qfn_engine.py` is byte-identical to
  `tools/saguaro/extract_qfn_engine.py` run now (153 definitions from
  `engines/qfn/serve/server.py`), and no U84b commit touched `serve/qfn_engine.py` or
  `engines/qfn` (only the reviewed G10 commits did, via the merge).
- **No paths outside the repo, no secrets**: the only absolute paths added are the `/proc/cpuinfo`
  AVX2 probe (`saguaro.py`, the usual shape), and test fixtures (`"/b/..."`, `"/cuda/lib64"`,
  `"/opt/rocm/lib"`); no keys, tokens or personal paths.
- Merge-conflict resolution: `hy4_model.cu.o` (Nov 30 06:29) is newer than the source and
  `saguaro-hy4` links (`scratch/u84b-hy4-build.log`, 0 errors) - the one hard conflict compiles.

## Tests - run by me at this HEAD, one module at a time

`python -m serve.test_server` **197 OK** (the `-m` path; nit-6's fix holds);
`tools.test_maya_quants` **26 OK** (1 env skip); `tools.test_setup_ling` **33 OK** (1 skip);
`tools.test_maya_refresh_targets` **3 OK**; `tools.test_docs_new_engines` **7 OK**;
`tools.test_ling_fit` **12 OK**. The counts match REPORT step 3 (including its correction
"26, not 32"). The CMake block itself is line-for-line v1.1.84:1204-1294 modulo the renames,
`SAGUARO_LING_WINDOWS` and the added `EXCLUDE_FROM_ALL` (diffed with the rename applied - only
the three `Maya:`->`Saguaro:` message prefixes differ), and the `add_test`-on-excluded-target
pattern is this tree's established one (e.g. `CMakeLists.txt:284-291`).

## Nits (by severity; none blocks)

1. **`serve/models.py:214` vs `:319`** - for a ling config `model_file_of` reads only `--gguf`/`-m`
   while `trained_context_of` also accepts `--model`, and the engine parses all three
   (`src/ling/ling_main.cu:1536`): a hand-made `--model file.gguf` config reads its trained context
   fine but `missing()` (`:980-984`) calls it "engine or model file is not set". The setup always
   writes `--gguf`; take all three in `model_file_of` with the port.
2. **`saguaro.py:814`** says "the port's three items are in FIX-REPORT-u84b.md" - round 2 corrected
   the list to two port items (`FIX-REPORT-u84b.md:53-63`, `CMakeLists.txt:1100-1105`); the comment
   kept round 1's count. Wording.
3. **No direct test for the `serve/server.py` ling hunks** - `NO_LIVE_TURBO` ling
   (`serve/server.py:87`), `speculation_modes` (`:3228`), the `--ctx` sites (`:1720`, `:4048`),
   layer-split (`:3063`) and the new `REPORT_LINES` alternatives: `serve/test_server.py` has no
   "ling" at all and the restored parity class covers `serve/models.py` only. Small and gated,
   but a handful of asserts (a fake `saguaro-ling` INFO line, one `engine_args` call) would pin them.
4. **`include/maya/platform/env_alias.hpp:1-2`** - the rename layer rewrote the comment into a
   self-contradiction ("Maya's settings are SAGUARO_X; the older SAGUARO_X still works"); the code
   (:35-37) is upstream's unchanged and still only aliases `STRATA_*` -> `MAYA_*`, names nothing in
   this tree reads - so upstream's old-name fallback does not extend to this tree's `SAGUARO_*`
   settings. Harmless (the file is inert here) and the engine files are left as upstream's per
   decision 2 - reword when the port touches it.
5. **`tools/ling_fit.py:294-311`** - the refusals say "maya-ling" where the engine is
   `saguaro-ling` here (also `ling_fit.py:2`'s docstring). Unreachable in this version (the
   LING_PORT_PENDING gate fires first at `saguaro.py:1833`) and the file is upstream's; fix with
   the port.

## What the next landing owes (already recorded, unchanged)

The engine port itself: `iq::mv_heads` into the flat `src/ds4` lane and one `ds4_gguf_cpu.hpp` for
both engines (`FIX-REPORT-u84b.md:53-63`); the HIP `gfx1100`/`gfx1201` syntax check - still owed,
doubly, since the CUDA side also does not compile; and only then lift `LING_PORT_PENDING`.
