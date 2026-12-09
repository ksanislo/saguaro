# REPORT - update-keep-old-engine (1.3.5 rc4 BLOCKER: a failed engine compile during --update leaves NO engine)

Base: v1.3.5-rc3 (c1e1251eb), per the plan. The worktree's branch `saguaro/q1-update-keep-old-engine` had been
created from `saguaro/dev` (ec20e9978, an ancestor of rc3); it was fast-forwarded to the plan's base v1.3.5-rc3
before any edit, so the three commits below stack directly on c1e1251eb. No GPU of any kind was run (no CUDA/HIP
test binary, no engine, no nvidia-smi); the fix is Python-only and the test replaces the build - the GPU list for
the manager is at the end.

## The blocker, and what was actually wrong

`./saguaro.sh --update --ref v1.3.5-rc3` on the Mac (Metal): the qfn link failed, and afterwards
`build-metal/qfn/saguaro-qfn` was gone (`[Errno 2]`) - the server then refused to start. The plan asked why the
old binary is not kept, offering three candidates: the build deleting/overwriting the target before the link, the
backup taken after the build started, or a later step removing it.

What the code does (`saguaro.py`, `do_update`): before each config's rebuild it copies the engine from before to
`<exe>.update-prev` - **beside the engine, i.e. inside the build folder** (`build/qfn/`, `build-metal/qfn/`,
`build-hip/qfn/`) - and on a failed build restores it with `os.replace(backup, exe)`.

The candidate that bites is the first and third together:

- **the build deletes its target before the link.** A linker (ninja/make) removes its output before writing it, so
  a failed link leaves no binary. That part the beside-copy was meant to cover.
- **but the build can also take the beside-copy with it.** `fresh_qfn_build()` (saguaro.py:3089) drops the whole
  build folder with `shutil.rmtree` when its `CMakeCache.txt` still names the pre-1.2.5 `STRATA_*` options - and
  the `.update-prev` copy sat inside that very folder. When the folder went, the copy went with it, and the
  rollback's `os.replace(backup, exe)` then failed with `FileNotFoundError [Errno 2]` - the plan's evidence - so
  there was nothing to put back and the engine was lost. (The backup is taken *before* the build, so candidate two
  - "the backup taken after the build started" - is not it; the backup is simply kept in a place the build can
  destroy.)

Reproduced exactly: the new test's folder-deleting build, run against the pre-fix `saguaro.py`, errors with
`FileNotFoundError: [Errno 2] No such file or directory: '.../build/qfn/saguaro-qfn.update-prev' -> '.../build/qfn/saguaro-qfn'`
- the gate's own `[Errno 2]`, from the rollback's `os.replace`.

A second, related gap the plan names: the engine is not one file. QFN's engine `dlopen`s its K-quant MMQ library
from **its own folder** (`engines/qfn/src/prefill/mmq_kq_loader.cpp`: `libstrata_kq.so` / `libstrata_kq_tab.so` on
Linux, `strata_kq.dll` / `strata_kq_tab.dll` on Windows - Metal and HIP build no kq library), and the Intel build
loads the oneMKL shim `libmaya-onemkl.so` from beside itself (top `CMakeLists.txt`:125). The old code backed up
only the engine binary, so even a restored engine could be left without the libraries it loads at run time.

## What changed

`saguaro.py` (commits 5e27f3629 + 909c819ab):

- **The copies move out of the build's reach.** `UPDATE_PREV_DIR = "update-prev-backup"`: `do_update` now stages
  the files from before in `<BUILD>/update-prev-backup/` - the build folder's **own root**, a subfolder no build
  step removes (`fresh_qfn_build` drops `<BUILD>/qfn` and `build-vision-qfn`; the cmake/ninja build never removes
  `<BUILD>` itself). A leftover of an interrupted `--update` is cleared first.
- **The engine's runtime libraries go with it.** New `ENGINE_RUNTIMES` (the kq library names per platform + the
  oneMKL shim) and `engine_runtimes(engine)` (the ones that are actually beside the engine). `do_update` stages
  each beside the engine, and the failed-build rollback puts them back next to the restored engine (a library a
  running process holds on Windows is skipped - what is on disk there already IS its own).
- **The picture reader** is staged the same way (its old `.update-prev` sat inside `build-vision-qfn`, which
  `fresh_qfn_build` can drop); the reader is a single program (no shared libraries), so its exe is the whole set.
- **The message is true.** The rollback restores the engine from the staged copy (`shutil.copy2`, which works
  across the staging folder and the config's path) and says "the engine from before is back in place" only when
  that restore landed; if it could not (an `OSError`), it says the engine "could not be put back" and names
  `--setup --rebuild` instead of claiming a restore that did not happen. The staging folder is removed on every
  path (failed build, reader refusal, success).
- **The restore makes the config's folder back if the build took it with it** (909c819ab). A failed compile leaves
  the engine AT the config's path even when the build removed the folder itself, not just its target - a compile
  that stops before the output dir is made, or the reader's `bin/` (created at link time, gone if
  `fresh_qfn_build` dropped `build-vision-qfn` and the build died before relinking). The engine's and the reader's
  folder is `mkdir(parents=True, exist_ok=True)`d before the files from before go back - a no-op in the usual flow
  (cmake re-creates the build dir), the guarantee the plan's "ALWAYS ... at the config's path" asks for.
- The `do_update` docstring and the new constants carry the why (the rc4 gate's `[Errno 2]`).

Every platform and every user runs this one path: on Linux `aside_if_in_use` returns the file itself (the
file-in-use rename is Windows-only), so this is the single code path there - the plan's "Linux too: the same path
runs for every user".

`tools/test_update_cli.py` (commits d607d29f9 + 909c819ab): the new test class
`UpdateKeepsTheEngineFromBefore` (two tests), below.

`CHANGELOG.md` (commit a786bcd02): one line under **Saguaro 1.3.5**, beside the Windows `--update` bullet it
belongs to.

## Files

- `saguaro.py` - the fix (new `UPDATE_PREV_DIR`, `ENGINE_RUNTIMES`, `engine_runtimes()`, `stage_update_prev()`;
  `do_update`'s backup/restore reworked; docstring).
- `tools/test_update_cli.py` - the two new tests (commit d607d29f9 + 909c819ab).
- `CHANGELOG.md` - the one line under 1.3.5.

`serve/qfn_engine.py` untouched (the fix is in the update path, not the server); `engines/qfn/serve/server.py`
untouched; no generated file regenerated. The PLAN is left uncommitted (house rule); this report is force-added
past the shared exclude that names it (house way).

## Tests run and their results

The plan names the update's existing tests; one module, run one at a time, CPU-only, `CUDA_VISIBLE_DEVICES=`
empty, the repo venv (`/opt/llm/saguaro/.venv/bin/python`). cmake is replaced throughout - no compiler, no GPU.

- `python -m unittest tools.test_update_cli -v` - **Ran 51 tests ... OK** (the 49 standing + 2 new). The 49
  standing are the Linux/Windows-aside identity check: they pass unchanged, so the reworked backup/restore keeps
  every existing behaviour (the failed-build restore, the stamp going back with the engine, the reader rollback,
  the Windows move-aside rule, the two-installs independence).
- The new tests, in `UpdateKeepsTheEngineFromBefore` - a Qwen3.8-Flash-Next-style fake install (`saguaro-qfn` in
  `build/qfn/` with `libstrata_kq.so` + `libstrata_kq_tab.so` beside it), its build faked to do what the gate's
  did:
  - `test_a_build_that_deletes_its_folder_keeps_the_engine_and_its_libraries`: the build `rmtree`s the engine's
    whole folder, writes a partial output, `SystemExit(1)`. Checks: rc 1; the engine byte-identical
    (`b"engine-qfn-before"`, over the partial); **both** kq libraries byte-identical; the "back in place" line
    said and no "could not be put back"; the staging folder cleaned; no `.update-prev` left beside the engine.
  - `test_a_build_that_takes_the_folder_with_it_still_puts_the_engine_back_at_its_path`: the build `rmtree`s the
    folder and leaves it GONE. Checks: the folder is made back, the engine and its library set come back
    byte-identical AT the config's path, the message true. This is the one that pins the restore's folder
    re-creation (only the restore can make the folder back - the fake build left it gone).
- **Genuine regression test, verified:** the first test run against the pre-fix `saguaro.py` (restored from
  `git show HEAD:saguaro.py` into the worktree, then the fixed file restored from `scratch/`) **errors** with the
  gate's own `FileNotFoundError [Errno 2]` on `build/qfn/saguaro-qfn.update-prev` - the old beside-copy was taken
  with the folder the build deleted. The fix is what makes it pass.
- `py_compile saguaro.py tools/test_update_cli.py` - clean.

No other test module was run (the plan names only the update's); nothing else in `saguaro.py` changed, so no other
module's subject moved. `scratch/` holds the two backups taken for the regression check (gitignored).

## The manager's GPU list (none run here; the fix is Python-only and CPU-tested)

The change is in `--update`'s backup/restore (Python) and its test replaces the build, so no GPU test is needed to
cover the fix itself. For end-to-end confirmation on real hardware, if wanted:

- **The Mac rc4 gate re-run** - `./saguaro.sh --update` on the Metal box that produced the blocker, with the qfn
  build failing (or succeeding): afterwards `build-metal/qfn/saguaro-qfn` must be the engine from before (byte-
  identical), the server must start, and the log must carry the true "back in place" line. This is the plan's
  evidence scenario end to end.
- **A CUDA and a HIP `--update` with a deliberately failing engine build** (e.g. a broken source edit): the engine
  from before AND `build/qfn/libstrata_kq.so` / `libstrata_kq_tab.so` (CUDA) must survive byte-identical at the
  config's path; the run exits non-zero.
- The standing 1.3.5 card batches are untouched by this diff (no engine, kernel or serve code changed).

## Open questions

1. **The gate's exact trace.** The plan's evidence says the update *printed* "the engine from before is back in
   place" yet the engine was gone. Mechanically the old code prints that line only after `os.replace` succeeds
   (engine restored), and the lost-copy case dies at `os.replace` with `[Errno 2]` *before* the line - which is
   what the reproduction shows. So the printed-message and the missing-engine halves of the note may be from
   slightly different moments (a second config sharing the engine, or the server's own compile-on-start deleting
   the restored binary on its failed relink after the update had put it back). The fix covers the root cause
   either way: the copy is now where the build cannot reach it, so the restore has something to put back on every
   platform, and the line is said only when it is true. The Mac rc4 gate re-run above would settle which exact
   sequence the box hit.
2. **A library the failed build CREATED that was not there before** is not removed (only the engine's own prior
   set is kept). The engine from before, without that library, either never loaded it (it postdates the engine)
   or refuses it on the ABI version check and falls back (the kq loader's "from another engine version" path), so
   a leftover is benign; deleting build outputs beyond the kept set was judged out of scope.
3. **`ENGINE_RUNTIMES` goes past the plan's `libstrata_kq*`** to include the Intel oneMKL shim
   (`libmaya-onemkl.so` / `maya-onemkl.dll`), the same class of runtime-loaded build output beside the engine. The
   Windows HIP runtime DLLs (`amdhip64_7.dll` etc.) are deliberately NOT included: the setup copies those beside
   the engine, not the engine build, so a failed engine build does not take them.
4. **The staging folder name** (`update-prev-backup`, inside the gitignored `build*/`) is new. It is cleaned at the
   end of every config and cleared at the start of each, so an interrupted `--update`'s leftover does not survive
   to the next run; nothing but `--update` reads it.
5. **Whether the rc4 CHANGELOG section header should move off "rc3".** The plan asked for one line under 1.3.5, so
   the line is under the existing `### Saguaro 1.3.5 (release candidate rc3, ...)` section; retitling the section
   for rc4 is the release step's call, not made here.