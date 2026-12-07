# REPORT - win2-update (PART2-ALL item H: the stock update path on Windows)

Date: 2026-12-07 · Branch: `saguaro/q1-win2-update` (base `ec20e9978`, the tip of `saguaro/dev`) · Role: coder, unattended, CPU only

## What the plan asked for

Item H of PART2-ALL.md: the stock update path on Windows (`START-SAGUARO.bat --update`): the file-in-use rules (a
running engine `.exe` cannot be replaced - stop/rename-then-replace), git fetch/checkout of a tag, rebuild of every
installed config's engine; make `saguaro.py`'s update path Windows-correct with tests (mock subprocess/os). Linux
behaviour must stay identical.

## What was not Windows-correct (and what already was)

Already Windows-correct, left untouched:

- **The git half** (`checkout_ref`): `git fetch --tags` + `git checkout <ref>` + the branch fast-forward rule run
  through `_git`'s `subprocess.run(["git", ...])` - Git for Windows is a prerequisite WINDOWS.md already names.
- **The rebuild loop**: `do_update` already walks every installed config (the install's own `saguaro-*.json`, plus
  `--config` / `--configs-dir`), selects each config's backend build folder, snapshots the stamp, keeps the engine
  from before as `<exe>.update-prev`, and restores it (with the stamp) when a build fails.
- **The re-exec** (the update continues as the checked-out version's `saguaro.py`, once, ref pinned): unchanged -
  but see open question 2 (its Windows emulation is unverified here).

What was not: **replacing a file a process runs**. On Windows a running `.exe` cannot be overwritten or replaced in
place (it can be *renamed*), so `--update` under a running server failed at the link step, and the rollback's
`os.replace(backup, exe)` would have failed over a running file too. The plan's rule - stop/rename-then-replace -
is what step 1 implements (rename-then-replace: the update never has to stop the server it updates under).

## What changed

### Step 1 - commit `4a004e8af` (`saguaro.py`, +123/-15)

Three helpers next to the update path (saguaro.py:3864-3915):

- `file_in_use(p)` - the probe: a write-open (`open(p, "ab")`). Windows refuses one on a file a process runs or
  holds; every system accepts one on a free file. **`False` for every file on Linux** (gated on `WIN`), so the
  whole rule is dead code there.
- `aside_if_in_use(p)` - the rule: `(the file from before, the aside, or why even the rename was refused)`. On
  Linux (or Windows with nothing holding the file) it returns `p` itself, untouched. Otherwise it moves `p` to
  `<p>.update-running` - a rename a running `.exe` allows - so the build writes the new file at `p`'s place and
  the running process keeps its file until the supervisor restarts it. A leftover aside from an interrupted
  `--update` is cleared first when nothing holds it; a refused rename returns the reason.
- `clear_aside(aside, name)` - the aside gone when nothing holds it any more; when a process still runs it, said
  and left (it goes when that process exits, or with the next `--update`, which clears leftovers then). A no-op on
  Linux (there is never an aside).

In `do_update` (saguaro.py:3987-4097):

- Every config's **engine** goes through `aside_if_in_use` before the stamp snapshot and the `.update-prev` copy;
  a refused move fails **only that config** ("stop the server that runs it, then run ... --update again") and the
  loop moves on - the install's other configs still update.
- The **picture reader** gets the same rule (the resident image encoder - `vision-glm` / `vision-qfn` - is a
  running `.exe` on Windows like the engine); a reader whose move is refused undoes the engine's move and fails
  only that config, leaving it exactly as the update found it.
- `refresh_vision` gains `moved_aside` (saguaro.py:3781): a reader moved aside is missing from its place but IS
  installed, so the check and the rebuild still run instead of the "never built here" early return.
- The rollbacks **never replace over a running file**: a failed build puts a moved-aside file back by the rename a
  running `.exe` allows (its now-redundant `.update-prev` copy goes); the copy is only replaced over a build
  artifact. A moved-aside file nothing was built at (engine or reader already up to date, or the run stopped before
  linking) goes back to its own place before the success path counts it.
- **Linux identical**: `file_in_use` is `False` for every file there, `aside_if_in_use` returns the file itself,
  nothing ever moves, `clear_aside` is a no-op - and a test pins it even with the probe forced to say every file
  is held. The 37 existing tests pass unchanged.

### Step 2 - commit `957af8f17` (`tools/test_update_cli.py`, +189/-5)

`UpdateWithAnEngineInUse` - 9 tests, WIN and the probe mocked (Linux cannot lock a file the way Windows locks a
running `.exe`), every file move/copy/rename the real one; the busy set names what a process holds, under its own
name and under the aside it was moved to:

1. a running engine is moved aside and the new engine built at the config's path; the running one's file is kept
   and said ("still in use"), no `.update-prev` left;
2. a running engine that is up to date moves back (nothing compiled);
3. a rename even refused fails only that config ("stop the server that runs it") while the install's other config
   still updates (the refusal is `os.replace` mocked to raise `PermissionError` on the aside target);
4. a running engine whose build fails keeps the engine from before - back by the rename, no `.update-prev` left,
   the stamp goes back with it;
5. the resident picture reader moves aside too and is still rebuilt (`moved_aside`; the reader's file kept and
   said - two "still in use" warnings, engine and reader);
6. a running reader that is up to date moves back (no reader compile);
7. a leftover aside from an interrupted `--update` is cleared at the start when nothing holds it;
8. Linux never moves anything even when the probe says every file is held (WIN pinned off);
9. the probe itself: a file nobody may write reads as in use (a `chmod 0444` stand-in, skipped as root), a free
   file and a missing one do not.

`FakeInstall` gains `ext` (`.exe` for a Windows install - `select_build_backend` derives the `.exe` engine names
under WIN) and `fake_steps` writes the suffixed name. `run_win` always pins WIN (to the case's value), so the
Linux-semantics case means the same thing on a Windows runner too - the tools suite's Windows CI step
(`windows.yml`, `continue-on-error`, "never run on Windows" yet) can adopt these tests as-is; the probe test skips
there (no `geteuid`).

## Tests run and their results

Every run: `/opt/llm/saguaro/.venv/bin/python`, `CUDA_VISIBLE_DEVICES=` (empty), `nice -n 19`, from the repo root,
one module at a time. No GPU code was built or run, no engine started, no `nvidia-smi`.

1. **`tools.test_update_cli`** - the suite the diff touches, run at each commit and at the final HEAD:
   **46 tests OK** (the 37 existing unchanged + 9 new). The 37 existing passing unchanged is the Linux-identity
   check the plan asks for.
2. **`py_compile`** on `saguaro.py` and `tools/test_update_cli.py`: OK.
3. **`tools/build.py scratch/build-win2 --print`** (no compiler, no GPU): the build recipe still drives off the
   changed `saguaro.py` - the configure and build lines print as before.
4. **The engine build into a NEW dir: not run.** The diff is Python-only - no engine source (C/C++/CUDA/HIP)
   changed - and `third_party/llama.cpp` is not in the worktree (an empty dir; a build would first fetch llama.cpp
   over the network at the pin). It would re-verify only the unchanged baseline; the house pattern for Python-only
   tasks (gguf-reader-clash, repeatable-env-nits) likewise skipped it. Listed for the manager as an optional check.
5. **`tools/win_syntax_check.py`: not applicable** - it checks engine C/CUDA sources through clang for
   x86_64-pc-windows-msvc; this diff changes no C/CUDA source.

## GPU / Windows tests for the manager

1. On a real Windows PC with the server running: `START-SAGUARO.bat --update` - the engine is rebuilt at the
   config's path while the old engine keeps running from `<exe>.update-running`; after the supervisor restarts, the
   new engine runs; the aside file is gone by the next `--update` (or said "still in use" while the old process
   lives).
2. The same with a picture-reader config (the resident encoder in use): the reader is rebuilt too, its old file
   kept and said.
3. A file locked by something that is not a running image (the rename refused): that config fails with "stop the
   server that runs it", rc 1, the other configs still update.
4. The write-open probe (`file_in_use`) on a real running `.exe` - the tests mock it; Windows is where it runs for
   real.
5. The `--update` re-exec on Windows (`os.execv`'s Windows emulation): the update continues as the new version's
   `saguaro.py` once, and a failed config's rc 1 still reaches the operator.
6. `windows.yml`'s "Installer and tools tests" step (continue-on-error): the new tests are written to run there.

## Open questions

1. **The start path has the same exposure**: `refresh_engine` at a server start (saguaro.py:6619) compiles a stale
   engine in place - on Windows, a rebuild while the old engine still runs (a restart overlap) would fail at the
   link step. Item H scopes the update path; the start path is left as it is (a future item, if the plan wants
   one). The dashboard's Update button (`serve/update.py`) sidesteps it: the server exits (UPDATE_EXIT) before the
   restart compiles, so no engine is running by then.
2. **`os.execv` on Windows**: CPython emulates it (the docs say "not Unix"); whether the parent waits for the
   child and propagates its exit code is unverified from Linux - manager item 5.
3. **Deletion of a running `.exe` on Windows**: the code never relies on it (`clear_aside` probes first and leaves
   what a process holds), but the exact semantics are worth confirming on a real machine.
4. **The `.update-running` aside is undocumented** in SETUP.md / WINDOWS.md - the plan asked for code + tests, and
   the warn message explains the file where it appears; a doc line could follow.
5. **The pre-existing `.update-prev` backups are copies, not the original**: unchanged behaviour (the plan did not
   ask for it), noted here because the aside path now restores the original file by rename where it can.