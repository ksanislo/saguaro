**FIX-FIRST**

# Code review - U84b Ling-3.2-air wiring (diff bccf5698f..HEAD, round 1)

Reviewed against PLAN-u84b-ling.md / REPORT-u84b-ling.md. The branch carries step 0 (merge), step 1
(the REPORT) and a part of step 2 (the maya_quants names); steps 2 (rest) and 3 are not on the branch.

## Blockers

1. **The plan is not implemented at HEAD.** Step 2 landed only its first commit (1f062bc6d,
   tools/maya_quants.py). There is no `saguaro-ling`: no CMake target (committed CMakeLists.txt has zero
   `ling` hits), no `LING_*` constants, `FAMILIES`/`exe_for_target`/`family_target`/`set_up` entries
   (saguaro.py:777 is still the six-family tuple, :6010 dispatches no ling), no serve/server.py engine-kind
   row (serve/server.py:27 `engine_kind` knows no ling), no docs/MODELS.md or README row, no
   `tools/test_setup_ling.py` re-take. The report says so itself ("lands in the next commits",
   REPORT-u84b-ling.md:146) - but as queued the branch cannot do what its plan is for. Step 3 also did not
   happen: no sm_75 build of a `saguaro-ling` (there is no target to build), no HIP syntax check, no
   `--setup --dry-run` (that flag does not exist in saguaro.py - the plan's "if it exists" is moot), only
   serve.test_server ran. The worktree is additionally dirty with the step-2b work-in-progress: the
   uncommitted CMakeLists.txt `saguaro-ling` block and six untracked upstream headers
   (include/maya/core/glm_env.hpp, include/maya/kernels/glmd_{f16_guard,route}.hpp,
   src/kernels/cuda/glmd_{arch,had,rope}.cuh) - the recorded U84a trap; they look like clean rename-layer
   copies (SAGUARO_GLM_NO_REUSE, "saguaro:" log prefixes) and HEAD needs them absent (no committed target
   names glmd_dec.cu/glmd_batch.cu - verified), but nothing is reviewable or buildable until committed.

2. **`--model ling*` silently sets up MiniMax (live bug at HEAD, and an OFF-unchanged violation).**
   Step 2a added `("ling", None)` / `("ling", key)` returns to `Q.resolve` (tools/maya_quants.py:287-288)
   with no consumer wired, and model_option's per-family dispatch has no ling branch, so it falls through
   to its default at saguaro.py:9905: `{"deepseek": ..., "hy4": ...}.get(family, (MM3, "mm3_quant"))`.
   Measured at HEAD: `--model ling` -> `a.model='MiniMax-M3.1-Flash'`, `--model ling-3.2-air-maya-s` ->
   `a.model='MiniMax-M3.1-Flash', mm3_quant='maya-s'` - no error, wrong model. At bccf569 those names
   resolved to None and produced the clean "not a model Saguaro knows" error (saguaro.py:9883-9887), so the
   feature-OFF behaviour changed too. Fix with step 2b: port upstream's guard (v1.1.84 maya.py:12655-12662,
   the `ling_listed` check + `a.ling_quant`), not just the resolve addition. Same commit widened two user-
   visible strings while no engine existed: the --model error list (saguaro.py:9884) and the --model help
   (saguaro.py:10069) now offer the `ling-3.2-air-maya-*` ids.

3. **CI's tools step fails at HEAD.** `test_setup_ids` asserts `sorted(IDS) == sorted(Q.QUANTS ids)`
   (tools/test_maya_quants.py:168) and IDS (:31-47) got no ling rows, so `unittest discover -s tools`
   (.github/workflows/tests.yml:65) now fails on the three new ids (verified: the set difference is exactly
   ling-3.2-air-maya-{s,m,l}). Upstream ships the hunk this needs (v1.1.84 tools/test_maya_quants.py:47-50);
   the report (REPORT-u84b-ling.md:134-137) says these deferred ling test hunks are re-taken *with* the
   wiring - land them in the same commit as the QUANTS rows they test. (test_maya_refresh_targets.py has no
   ling references at HEAD and still passes, so only test_maya_quants breaks.)

4. **The one hard merge conflict has never been compiled.** Step 0's report checks (REPORT-u84b-ling.md:18)
   are py_compile + serve.test_server - neither touches a .cu. `git merge-tree --write-tree d7a133c64
   bccf5698` recomputes to the committed tree except the two claimed conflict files (verified), and by eye
   the hy4_model.cu resolution is self-consistent: ~Impl takes upstream's `sh[0].h_w..sh[0].h_pmap2` frees
   plus G3's arena release/close and the eager frees guarded `i >= kv_arena.size() || !kv_arena[i]`
   (src/hy4/hy4_model.cu:1311-1323 - no double-free of a registered arena slot), no reference to the
   pre-merge flat members survives outside the StageHost struct (:719-722), and sh[1]'s stream-pipe frees
   stay where upstream put them (:9863). But that is a review, not a build: an sm_75 compile of saguaro-hy4
   (which compiles hy4_model.cu) must run before merge. It could not run here - this checkout has no local
   pinned llama.cpp (`third_party/llama.cpp` absent; configure would FetchContent-clone from GitHub) and no
   ROCm/hipcc for the HIP check, so treat step 3's build + HIP gate as still owed, per the report's own
   step-0 gap.

## Findings (nits)

5. **Report fact wrong on docs/MEMORY.md** (REPORT-u84b-ling.md:130-133): "this tree never carried it past
   the rename - git log --follow finds no deletion commit". It did arrive - the v1.1.84 intake side has it
   with the rename applied and the Ling rows (`git cat-file -e 82193cf5a^2:docs/MEMORY.md` succeeds;
   ed251f755, 188caf9d3) - and merge 82193cf5a ("Merge upstream Project Maya v1.1.84 into Saguaro dev")
   dropped it; `git log --follow` hides merge-side drops, which is why the report's check came up empty.
   The keep-it-out decision may stand, but the manager's open question deserves the real history.

6. **serve.test_server's plan-name run silently skips 14 tests (pre-existing dev bug riding in this
   diff).** `unittest.main()` sits at serve/test_server.py:3569 while classes AllowNetworks (:3573) and
   NetworkSettings (:3616) - the s1-settings tests dev added - are defined after it, so
   `python -m serve.test_server` (the name the plan uses) reports "Ran 183 ... OK"; loading the module
   (`-m unittest serve.test_server`, and CI's serve discover at tests.yml:60) runs all 197. Both green at
   HEAD (verified: 183 OK under -m, 197 OK via loadTestsFromName), but the report's "197 OK" is only
   reproducible the second way. Move the main block to EOF in this branch or hand dev a one-line fix.

7. **Report anchor drift** (same class U84a round 5 flagged): model_option's upstream ling branch is
   v1.1.84 maya.py:12655-12662, not :12619-12627 (def model_option starts :12624, so "the whole section
   :12188-12662" :54 also runs past it into model_option); and "tier_of :380-381" (:62) is config_key's
   ling hunk - upstream's tier_of (:148) has no ling code. Everything else spot-checked (~40 anchors across
   v1.1.84 CMakeLists/maya.py/serve/maya_quants/MEMORY.md and this branch's saguaro.py/maya_quants/CMake/
   serve) reads true at the trees the report was written against.

## What checks out

- **Merge faithfulness**: recomputed merge-tree equals the committed f3608f747 tree except the two declared
  conflict files; the CMakeLists resolution keeps all three test targets under the saguaro names
  (HEAD CMakeLists.txt:269-280: dev's hy4_elastic_test beside upstream's hy4_pstream_test/hy4_snap_test),
  exactly as the commit message says. No third file rode in silently.
- **Step 2a matches upstream**: every ling hunk equals v1.1.84 tools/maya_quants.py (:19, :65-69, :226-228,
  :302-303, :330-331, :348-349, :380-381) with the expected renames plus `saguaro-ling` exe aliases
  (:313); the config chain is right: `Q.config_stem("ling","maya-s")` = `maya-ling-3.2-air-maya-s` and
  tools/config_names.py's locate writes it as `saguaro-ling-3.2-air-maya-s.json` - the plan's decision 1.
- **Generated file**: re-ran tools/saguaro/extract_qfn_engine.py - serve/qfn_engine.py comes back
  byte-identical; the +57 diff is dev's G10 change through engines/qfn/serve/server.py, not a hand edit.
- **Behaviour with the feature off**: beyond finding 2 (the --model names and their two help/error strings),
  unchanged - the setup menu still builds from
  saguaro.py's own FAMILIES (:777, no ling), NO_ENGINE's metal comprehension (:787-789) and every existing
  name/path are untouched, family_of's new ling arms (tools/maya_quants.py:313) read keys/exes nothing
  existing carries, and the rest of the bccf569..HEAD diff is dev content whose merge is verified clean.
- **Locks, threads, stdout**: step 2a is pure data; the merged regions add no locks, threads or prints -
  ~Impl is a straight-line teardown, hy4's pp_worker/printf discipline and the qfn batch read are the
  reviewed parents' code unchanged.
- **Paths and secrets**: the three step commits add no out-of-repo absolute paths and no secrets (scanned);
  scratch files stayed in ./scratch (ignored); no model download, no server started, no GPU touched.
- **Tests run** (one at a time, as the plan names): serve.test_server - OK (see nit 6 for the count word).
  `--setup --dry-run` does not exist; no HIP toolchain here (consistent with U84a's "ROCm-less").

## What the next round must show

Step 2b/2c commits (saguaro.py section, CMake saguaro-ling with the six headers committed, serve/models.py +
serve/server.py engine-kind rows, docs/MODELS.md + README rows, the upstream test hunks), the model_option
ling guard (fix 2), and step 3's artefacts: an sm_75 saguaro-hy4 + saguaro-ling build in a new scratch dir,
the HIP syntax check result (or this box's ROCm-less statement), and serve.test_server re-run - then this
review re-runs the build gate itself before a MERGE.
