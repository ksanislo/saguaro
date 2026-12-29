# REPORT-small-leftovers-144: three small things left over from today's reviews

Base `saguaro/q1-int-144` (b94058aabe). PLAN-small-leftovers-144.md carried out step by step; one commit per
numbered step. CPU + CUDA build only: no card, no engine run, no `nvidia-smi`, no GPU test binary.

## What changed

### 1. `tools/test_setup_preview*` runs in a folder of its own (commit 572c837eb2)

- `tools/test_setup_preview.py`
  - `fake_install()` now **copies** the tree's top level into the test's own temporary folder (`tempfile`,
    removed at the end) instead of symlinking the read-only trees beside them, and `setup_preview.ROOT` is patched
    to that same folder, so the preview keeps its own `scratch/preview-…` folder **inside** it. Nothing of the tree
    the tests run in is written: no `scratch/preview-*`, and no bytecode of the modules the test imports
    (`sys.dont_write_bytecode` for the run, back as it was in a new `tearDownModule`).
  - `tree_state()` compares the fake install's folder, the user's config folder, the card-hold folder and the
    listening ports. The real install's surface walk and the `git status` over the repo are gone (with `git_status()`):
    another run's files can no longer show up in it.
  - The "the preview left its temporary folder behind" check looks in the fake install's own `scratch/`, where the
    preview's folder is now.
  - New `in_install(fake)` patches `maya.ROOT`, `setup_preview.ROOT` and `sys.platform` together; the five places
    that patched `maya.ROOT` alone use it. The six `@NOT_MAC` skips are gone.
- `tools/run_tests.py`: `ALONE_MODULES` is empty again - the reason it listed this module (it compared the whole
  install tree, where another module's build files would show) is gone with that comparison.
  `docs/RELEASE-CHECKS.md` already said the list was empty, so no doc change.

### 2. `saguaro-ds4 --pack-info` takes each file where the load takes it (commit fde38b9723)

- `src/ds4/ds4_packinfo.cpp`: the file loop asks `maya::core::pack_weights_file`
  (`include/saguaro/core/pack_model_dir.hpp` - the lookup `src/ds4/ds4_model.cu`'s `Pack::load` uses, line 504)
  instead of joining `model_dir` and the name, so a moved model folder's shards beside the pack are no longer listed
  as missing. A missing `model_dir` is a warning now, not a dead pack on its own (the load reads the shards from the
  pack's folder's parent); the report says how many files were taken from where, and the `files: N …` line counts the
  ones beside the pack. The `MISSING` lines are no longer gated on `model_dir` being there (they name the path the
  load's own error would name), and the summary line's insert index no longer depends on a `dead` entry that moved
  to `warn` (that index was `dead.begin() + 1` on an empty vector before).
- `CMakeLists.txt`: `ds4_packinfo_test` gets `include/` on its path for that header.
- `tests/ds4_packinfo_test.cpp`: a new case - the model folder moved (the shard renamed beside the pack, `model/`
  removed) loads: rc 0, the file counted beside the pack, no `DEAD PACK`.

### 3. `src/core/glm_host.cu` sets the device before the drafts' event (commit 950d1a1388)

- `host_draft_batch_run` (src/core/glm_host.cu:1280) created the drafts' event with no `cudaSetDevice` ahead of it;
  the serial chain in `host_draft_run` sets `L->dev_` at the same point (src/core/glm_host.cu:1487). One line added
  before the create (REPORT-int-review2-144 finding 2).

## Files

```
 CMakeLists.txt                     (step 2: include/ for ds4_packinfo_test)
 src/core/glm_host.cu               (step 3)
 src/ds4/ds4_packinfo.cpp           (step 2)
 tests/ds4_packinfo_test.cpp        (step 2)
 tools/run_tests.py                 (step 1: ALONE_MODULES empty)
 tools/test_setup_preview.py        (step 1)
```

Commits: `572c837eb2` (step 1), `fde38b9723` (step 2), `950d1a1388` (step 3). Nothing pushed. No generated file
touched (`serve/qfn_engine.py` is not in the diff), no new `SAGUARO_*` read, no secret, no path outside the worktree.

## Tests run, and their results

| what | command | result |
|---|---|---|
| step 1's module | `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_setup_preview -v` | **Ran 26 tests in 440.3s - OK** (a first run before the last comment-only edit: 471.6s, OK) |
| step 2's test | `cmake --build scratch/build-cuda --target ds4_packinfo_test -j6` then `ctest --test-dir scratch/build-cuda -R ^ds4_packinfo_test$` | **Passed 0.01 s**, 1/1 |
| step 3's CUDA build | `cmake -S . -B scratch/build-cuda -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`, then `--target maya_engine -j6` (nice -n 10) | **100%, Built target maya_engine**; `glm_host.cu.o` built, no new warning (the two shown are `glm_fast_path.cu`'s own) |
| the other touched CUDA target | `--target maya-ds4 -j6` | **100%, Built target maya-ds4** (`saguaro-ds4`); no warning from `ds4_packinfo.cpp` |
| HIP syntax, the changed files | `tools/hip_syntax_check.py`'s own configure (`--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`, built under `scratch/hip-syntax`), then `-fsyntax-only` with each entry's own recorded flags - `scratch/hip_one.py` | `src/core/glm_host.cu` (1 entry) **PASS**; `src/ds4/ds4_packinfo.cpp` (2 entries) **PASS**; `tests/ds4_packinfo_test.cpp` (1 entry) **PASS**. The 668-file sweep was **not** re-run - the integration runs it once (ref/RULES.md) |
| env allowlist | `python tools/check_env_ban.py` | 3204 reads, all in the allowlist |

Not run here, and why: no Mac (step 1's six formerly-skipped walks), no card (below), no full HIP sweep, no full
CUDA build - only the targets the branch touches. `scratch/build-cuda` and `scratch/hip-syntax` are left in place
(both under the ignored `scratch/`).

### What a card run must show (left to the manager)

- **`src/core/glm_host.cu`** is the only change that needs a card. Its path runs only with
  `SAGUARO_GLM_HOST_DRAFT_BATCH=1` (off by default, so the default behaviour is untouched). On a CUDA PC and on the
  RX 9070 XT (HIP), with the switch on and two or more conversations drafting at once - best with the parts spread
  over more than one card, since the fault is an event made on the wrong card when the caller arrived through another
  part's work - the drafts must come out and `glm host: the drafts' event did not create` must never appear. A plain
  run with the switch off must be unchanged.
- Nothing else needs a card: `--pack-info` is host code (it reads no weights), and the setup-preview tests are CPU
  only.

## Open questions

1. **Step 1's premise was slightly off.** The plan says the test "is skipped on a Mac" because it reads and writes
   the tree; the skips were `check_pc`'s own stop - `if not (WIN or sys.platform.startswith("linux")): fail(...)`
   (saguaro.py:2270) - which a pretend NVIDIA PC hits on a Mac whatever folder it runs in. I did both halves: the
   tree independence (the DECIDED part) and the removal of the skips, by telling the setup the pretend PC's platform
   (`in_install` patches `sys.platform` to `linux`, the same lie `tools/test_setup_all_gpus.py:134` already tells for
   `check_pc`, and what the PCS table's own `platform` field and the preview's metal branch do). **The Mac runs are
   made but not run here - no Mac.** Please run `python -m unittest tools.test_setup_preview` on one: if the six
   walks still stop for another Mac-only reason (a `/proc` read, say), the skips should come back with that reason.
2. **The copy is the whole top level** (~81 MB, ~1.7 s per test case, ~14 copies per module run, ~1.1 GB in the
   temporary folder). A probe (`scratch/probe_needs.py`, an audit hook over the whole 16-PC x 13-model matrix) found
   only `saguaro-glm.json` is ever *opened* inside the fake install - but directory scans make no audit event, so
   "only what is opened" is not provably "all that is read", and the full copy is the safe set. The module went from
   309 s for `TestPretendPcs` alone (before) to 440 s for the whole module. If that is too much, the copy can be
   narrowed to the trees the setup reads; say the word and I will measure it.
3. **The test module's own `.pyc`** is still written by importlib before the module's body runs (noted in the file):
   `sys.dont_write_bytecode` is set by the module itself, which is after its own cache is written. `tools/run_tests.py`
   sets `PYTHONDONTWRITEBYTECODE=1` for its children, so a suite run writes nothing; only a direct
   `python -m unittest tools.test_setup_preview` writes that one file.
4. **Step 2, a short copy beside the pack** is reported `MISSING`, not `SHORT`: `pack_weights_file` returns nothing
   for a copy shorter than its tensors' end (and the load refuses it the same way). A short file *in* `model_dir` is
   still `SHORT`, as before. Left as the load's own behaviour.
5. `maya-ds4` was built although the plan names only the test for step 2 - done for completeness, since
   `ds4_packinfo.cpp` compiles into it too.

## Evidence for item 1's clash (why it was worth doing)

Before the change, a run of `TestPretendPcs` here failed on
`AssertionError: [PosixPath('.../scratch/preview-1335918-…')] is not false : the preview left its temporary folder
behind` (`scratch/baseline_pretend.txt`) - a concurrent probe process had a `scratch/preview-*` folder in the tree.
That is exactly the clash item 1 removes: the run's own folder is now in its temporary folder, and the check looks
there.
