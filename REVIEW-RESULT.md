# REVIEW-RESULT - win2-hy4 (Hy4-Flash on Windows)

**Verdict: MERGE**

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (3 code/test commits + the report commit
`aa64eaa0a`) against PLAN-win2-hy4.md and REPORT-win2-hy4.md. Both fixes are correct, Linux behaviour is
unchanged by construction, the touched suites pass when re-run here (CPU-only, `CUDA_VISIBLE_DEVICES=`),
and the report's claims about the base all check out. No blocking findings; three nits below.

## What was checked

### Correctness

- **Fix A** (`7424907db`, src/hy4/hy4_main.cpp:112-114): `self_exe()`'s `_WIN32` branch calls `_get_pgmptr`
  (hy4_main.cpp:2078) and nothing in the chain declared it; MSVC takes it from `<process.h>`. The include sits
  under `#if defined(_WIN32)`, so the Linux translation unit is unchanged. Correct header, correct guard.
- **Fix B** (`6ee6c52c6`, saguaro.py:821 and :1414): `HY4_EXE` now derives `.exe` under `WIN` at both its
  module default and in `select_build_backend`, matching `EXE` (saguaro.py:128), `DS4_EXE` (:607), `MM3_EXE`
  (:702) and `qfn_exe()` (:933). The premise is real: `.github/workflows/windows.yml:91` runs
  `./build/saguaro-hy4.exe --help`, and CMakeLists.txt:1223 sets `OUTPUT_NAME saguaro-hy4`. The gates the fix
  unblocks are where the report says: `set_up_hy4`'s `HY4_EXE.exists()` gate (saguaro.py:12453) and the config's
  `"exe"` (:12384). The `HY4_EXE, IK2_EXE = ...` tuple split at :1414-1415 is semantically identical to the old
  one-liner.
- Downstream consumers handle the `.exe` name: `tools/card_tests/cardrun.py:69` uses `startswith`
  ("saguaro-hy4.exe" matches); `tools/maya_quants.py:468` likewise.

### Linux identity (feature OFF)

- saguaro.py:821/:1414: under `WIN=False` (`WIN = S.WIN`, saguaro.py:120) the value is `BUILD / "saguaro-hy4"`,
  exactly as before - byte-identical path.
- hy4_main.cpp: the added block is preprocessor-dropped on Linux; nothing else in the file moved.
- The diff touches no shared code path beyond the two guarded sites.

### Tests exercise the change

- New `test_the_engine_path_derives_exe_on_windows` (tools/test_setup_hy4.py:66-79) drives
  `select_build_backend("cuda")` under `WIN` True/False with a throwaway `ROOT` and asserts
  `saguaro-hy4.exe` / `saguaro-hy4`; it fails without Fix B. Its state save/restore covers exactly the eight
  globals `select_build_backend` writes (saguaro.py:1409), and `ROOT`/`WIN` are context-patched, so nothing
  leaks onward.
- `test_sizes_and_ids`'s name assertion follows the platform (tools/test_setup_hy4.py:62-63).
- Re-run here (repo root, `CUDA_VISIBLE_DEVICES=`, `/opt/llm/saguaro/.venv/bin/python`, one at a time):
  `tools.test_setup_hy4` **37 OK**, `tools.test_setup_amd` **38 OK** - matching the report's numbers.
- The report's inspection of `tools/test_setup_ling.py:487` and `tools/test_update_cli.py:116` verified: both
  patch or save `HY4_EXE` explicitly and assert no Linux name, so a Windows-only derivation cannot touch them.

### Locks, threads, stdout interleaving

The diff adds no locks, threads or stdout writes; nothing to interleave.

### Generated file

`serve/qfn_engine.py` is not in the diff (name-only diff: saguaro.py, src/hy4/hy4_main.cpp,
tools/test_setup_hy4.py, REPORT-win2-hy4.md). Neither is `engines/qfn/serve/server.py`.

### Plan items 4-5 (refusal lift, wording, docs) - confirmed done in base, as the report claims

- `family_unavailable` refuses only `ik2` on Windows (saguaro.py:12116); no hy4 branch.
- `windows_being_tested(HY4_SHOWN, "saguaro-hy4")` is called in `set_up_hy4` (saguaro.py:12427); the warning
  carries the "written for Windows, not yet built or run on a Windows PC" wording (saguaro.py:12105).
- Docs lines present: docs/WINDOWS.md:84, docs/SETUP.md:13, docs/AMD_SAGUARO.md:412, docs/MODELS.md:341,
  docs/HY4-FLASH.md:208.
- Base commits `b7e7fc391` and `40f98b721` are ancestors of HEAD (verified with `git merge-base`).
- `hy4_elastic.hpp` is pure arithmetic; `HY4_EG_POPULATE` routes through `mm3::os::populate_mapped`
  (hy4_model.cu:5535), whose Windows branch uses `sys::prefetch` (src/mm3/mm3_os.hpp:163-165) ->
  `PrefetchVirtualMemory` (src/ds4/ds4_os.hpp:443). Confirmed.

### Repo hygiene

- No paths outside the repo, no secrets in the diff.
- Commit hygiene good: two named-path code commits + the report commit; no Co-Authored-By / Claude-Session /
  Assisted-by lines (grepped); working tree clean; PLAN-win2-hy4.md left untracked (shared `info/exclude` names
  it, as the report states).
- The report's scope notes are honest: the engine link tail, the Windows compile check (clang + xwin SDK outside
  the worktree), the `LING_EXE` gap and the `IK2_EXE` inert gap are all listed for the manager rather than
  silently dropped.

## Nits (non-blocking)

1. **saguaro.py:821** - the module-level `HY4_EXE` default's `WIN=True` branch is not exercised by any test
   (the new test covers `select_build_backend`:1414; `test_sizes_and_ids` covers the module default only under
   the real platform, i.e. Linux). `select_build_backend` re-reads the path on every run, so the fallback is
   consistent by inspection; same pattern as every sibling. No action needed.
2. **REPORT-win2-hy4.md:17** cites the `<unistd.h>` chain as "mm3_os.hpp -> ds4/ds4_os.hpp"; the file is
   `src/ds4/ds4_os.hpp` (included from src/mm3/mm3_os.hpp:15, `<unistd.h>` guarded at :19-21 - note
   `src/hy4/ds4/` holds no `ds4_os.hpp`). Substance correct, citation loose.
3. **Pre-existing, out of scope**: `tools/ci/t1.py:43`'s `family_of` does an exact-name dict lookup, so a
   Windows-written config (`"saguaro-hy4.exe"`) would fall through to `"glm"`. This shape already applied to
   every other `.exe`-carrying family before this diff (`saguaro-ds4.exe` etc.), and t1.py is Linux CI - not a
   regression from this change. Recorded for the manager only.

## Left to the manager (no GPU work was done here)

- Complete the `saguaro-hy4` link in `scratch/win2-hy4-build` (all objects built; strata device-link + exe link
  remain).
- Windows compile check: `tools/win_syntax_check.py` over `src/hy4` (especially hy4_main.cpp after Fix A) with
  clang + the xwin SDK, or read `windows.yml`'s `maya-hy4` job status.
- Real-hardware Windows build + run of `saguaro-hy4.exe`; any Linux GPU regression run.
- `LING_EXE`'s `.exe` gap (ling is offered on Windows/NVIDIA) - another family's task, as the report flags.