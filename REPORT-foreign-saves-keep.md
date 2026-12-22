# REPORT-foreign-saves-keep - a save of another identity is kept aside, not deleted

Base: saguaro/q1-int-14s (1929e4d48). Branch saguaro/q1-foreign-saves-keep, worktree
/data/llm/saguaro-q1-foreign-saves-keep. Two commits (code+tests, then docs). Nothing pushed. CPU only -
no card was touched (the CUDA/HIP work below is compile-only). VERSION stays 1.4.0-beta.14.

## What changed

`SessionDir::open()` (engines/qfn, the one shared file for QFN's CUDA/HIP/Metal builds) used to DELETE every
session file whose identity differs from the running one ("foreign" - a config or model fingerprint change, a
dropped `--mtp`, a rollback to an older build). On a Mac with 37 conversations / 61 GB that is all of them at one
start. Now such a save is **kept aside**, not deleted:

- A foreign save is **moved** (a `rename`, same file system, no copy) to `<session-dir>/foreign/<identity>/`,
  where `<identity>` is the file's own identity - the model and config fingerprints in hex
  (`%016llx-%016llx`). One log line says how many were kept and what changed:
  `N saved conversation(s) kept aside (identity changed: <model|config|model and config> fingerprint changed)`.
- A later start whose identity matches again (the rollback back, `--mtp` re-added) **moves them back** into the
  session dir first and restores from them as usual (`M saved conversation file(s) moved back ...`). A file is
  moved back only when its identity folder matches `--session-dir`'s identity or the YaRN one.
- The kept-aside area is **capped**, oldest file first, at `open()`: by **age** (`foreign_max_age`, default
  14 days) and by **size** (`foreign_max_bytes`, default `0` = the session dir's own byte cap, i.e. the cap
  `--session-dir-gib` and the disk set). One line per kind when it deletes. The live area's LRU/age rules
  (`max_age`, `max_files`, the cap) are **unchanged**; a save moved back is subject to them like any other.
- A file whose identity **cannot be read** (damaged, another format, an unknown version) is **not** kept aside -
  it is deleted exactly as before. The q36-log sweep and the stray-`.tmp` sweep are unchanged.
- The rename is atomic per file, so a run that stops mid-move leaves a half-moved set (some files in the dir,
  some in `foreign/`); the next `open()` finishes the move and the set loads either way.

New `SessionDir::Options`: `foreign_max_age` (default 14 days), `foreign_max_bytes` (default 0 = the folder's
cap). New private `SessionDir::cap_foreign_locked()`. New events on the wire: `sess_event=kept_aside` and
`sess_event=moved_back` (why `foreign`); the cap removals ride the existing `sess_event=deleted` with
`sess_why=foreign`, which the server's event text already maps.

## Files

- `engines/qfn/include/strata/core/session_dir.hpp` - the two new Options, the `open()` doc, the header note.
- `engines/qfn/src/core/session_dir.cpp` - the identity reader (`session_file_identity_of`), the
  `foreign/<identity>` naming/parse helpers, the move-back phase, the keep-aside branch in the scan, and
  `cap_foreign_locked()`.
- `engines/qfn/src/core/session_dir_test.cpp` - the foreign-identity block replaced with the keep-aside set
  (below); net +23 checks (201 -> 224).
- `docs/USING.md` - the "Saved conversations" section now says a foreign save is kept aside and moved back.
- `docs/design/arch14/ondisk-formats.md` - the session-files section and the two QFN rows no longer say an
  engine bump drops all sessions.
- `CHANGELOG.md` - a 1.4.0 bullet.

## The other engines (GLM/DS4/MM3 and the rest of the maya side): not covered, by design

The plan asked to apply the same rule where the other engines' session dirs share the code, else list them.
They do **not** share `SessionDir`: no file under `src/` or `include/maya/` includes
`strata/core/session_dir.hpp` (grep-clean). `docs/USING.md:388-398` already records that GLM/DS4, Hy4, IK2,
Ling and MM3 have their own save paths (`maya/program/restore.hpp`, `bg_writer.hpp`, `session_cap.hpp`) and do
not use `SessionDir`. Each keeps its own folder logic and deletes what it does not read at start - e.g. IK2's
`src/ik2/ik2_convs.hpp` `Table::load_folder` removes files older than `SAGUARO_IK2_SLOT_DAYS` or of another
model's/format's; DS4/GLM/MM3/Hy4 bind a slot `.meta`/conv identity and drop a foreign one. Porting the
keep-aside rule onto those is a separate change per engine (their folders are slot/restore-point stores, not
the conversation session-dir), so it is **left out of scope** and listed here.

## Tests run and results

- `session_dir_test` (the module the plan names) - **224 checks passed**, run one at a time:
  - standalone g++ build and `ctest -R ^session_dir_test$` in `scratch/build-cpu`
    (`-DSAGUARO_BUILD_CONVERSATION_TESTS=ON`): 1/1 passed, 6.5 s;
  - and in the CUDA build tree (`scratch/build-cuda-foreign/qfn/session_dir_test`): 224 passed.
  The new/changed cases: kept aside (model change) with the one log line; moved back on the matching identity
  and restored; a config-only change kept aside and moved back; the **age** cap (a 20-day-old kept-aside save
  goes, a fresh one stays, a longer `foreign_max_age` keeps it, the removal is said); the **size** cap (past
  `foreign_max_bytes` the oldest goes, the removal is said); a **crash mid-move** (a half-moved set loads - the
  rest moves back and both conversations restore); a **damaged** file is deleted, not kept aside.
- Sibling `SessionDir` test modules (`park_release_test`, `turn_save_test`, `stop_save_backlog_test`,
  `write_pacer_test`): **compiled clean** (rc 0) against the changed header in `scratch/build-cpu`. **Not run** -
  the plan names only `session_dir_test`, and the brief is to run only the plan-named modules. The change is
  additive (new Options with defaults, a new private method, the `open()` foreign branch); these exercise the
  turn-save / park-release / pacing paths the change does not touch.

## Checks (CPU only; no card time)

1. **CPU ctest** - `session_dir_test` via ctest (above): pass. The full CPU suite was **not** run (the brief is
   to run only the plan-named module); it is left to the manager (below).
2. **CUDA sm_75 build** (new dir `scratch/build-cuda-foreign`): configure rc 0 (Ninja, Release, arch 75,
   `MAYA_ENABLE_CUDA`/`MAYA_NATIVE_EXPERTS`/`SAGUARO_QFN`, `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`).
   Built the `saguaro-qfn` target (252 steps): **rc 0**, `qfn/saguaro-qfn` linked (117,791,928 bytes);
   `session_dir.cpp.o` built (428,240 bytes). Only pre-existing kernel warnings (iq_kernels.cu). The binary was
   **not run** (no card time). Note: the worktree's `third_party/llama.cpp` is absent (git-ignored, fetched
   externally), so ggml came from the sanctioned toolchain `/data/llm/toolchains/llama.cpp-3cf03257` - the same
   `--ggml` the HIP check uses.
3. **HIP syntax check** (`tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
   /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`, default build dir `scratch/hip-syntax`):
   **rc 0** - "engines/qfn 264 of 264, ggml 56 of 56, models/ 17 of 17, runtime/ 6 of 6, scratch 6 of 6, src/
   186 of 186, tests/ 75 of 75, tools/ 2 of 2 HIP compiles clean for gfx1201" (612 files, the int-14s set).
4. **check_non_linux** (`tools/check_non_linux.py --ggml-dir /data/llm/toolchains/llama.cpp-3cf03257`): **rc 0**.
   Stub syntax 15 of 17 compile; the two skips are `pool.cpp` and `generate.cpp` (headers this box does not have -
   environment skips, not failures). Backend definitions: 642 declared / 564 called / all defined.

## Open questions

- **Kept-aside age vs the live age rule.** The foreign area's default age cap is 14 days, but the live area's
  `max_age` default is 7 days. A save kept aside for more than 7 days and then moved back is removed by the live
  age rule at the next `open()` (its mtime is the last write, preserved across the renames). This follows the
  plan literally ("Keep the existing LRU/age rules for the live area unchanged" / "restore as usual"), so the
  14-day foreign cap bounds only saves that are never moved back. If the intent is for a moved-back save to live
  out the full live age window from the move-back, the move-back would have to refresh the file's mtime - not done
  here. Flagging for the manager.
- **Server event text for the two new events.** `serve/qfn_engine.py`'s `session_event_text` maps `deleted`
  (why `foreign`) but has no line for the new `kept_aside` / `moved_back` events; unknown events return `None`,
  so they get no human-readable server line (they are still written to the event log). `serve/qfn_engine.py` was
  **not** touched: the brief forbids editing it by hand and names `engines/qfn/serve/server.py` +
  `tools/saguaro/extract_qfn_engine.py` as the source/generator - **neither exists in this worktree** (and the
  file's own header says "This file is the source: edit it directly"). Left as-is; a human-readable line for the
  two events is an optional follow-up the manager can place.
- The Maya-side engines' foreign-delete paths (above) are unchanged; porting keep-aside to them, if wanted, is a
  per-engine change.

## GPU / card work left to the manager (none run here)

- The change is pure host code (no CUDA/HIP/Metal source touched); no new GPU test was added.
- `saguaro-qfn` (sm_75) was **built but not run**. On a card: start QFN with `--session-dir`, change the
  identity (a config/model change, or drop/re-add `--mtp`), and confirm the saves move to `foreign/<identity>/`
  and back, and that the age/size caps remove the oldest with a line.
- The full **CPU ctest suite** (376 entries by int-14s's count; only `session_dir_test` was run here) and the
  **GPU-linked ctest entries** (~149).
- The **Metal build** and the Mac end-to-end (the reported 37-conversation / 61 GB case) - not buildable here.

## Commits

- `8c3dfd664`  foreign-saves-keep: a save of another identity is kept aside, not deleted
  (session_dir.hpp/.cpp + session_dir_test.cpp).
- `7129a12e0`  foreign-saves-keep docs: USING.md's Saved conversations, the ondisk-formats row, a CHANGELOG
  1.4.0 bullet.