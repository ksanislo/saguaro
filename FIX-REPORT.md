# FIX-REPORT-win2-ik2 — review findings fixed on `saguaro/q1-win2-ik2`

Scope: every finding of `REVIEW-RESULT.md` (verdict FIX-FIRST) over `106ca9a08` / `67c00a5e1`.
Seven commits, named paths, no attribution lines; `PLAN-win2-ik2.md` / `REPORT-win2-ik2.md` /
`REVIEW-RESULT.md` stay uncommitted (shared exclude). No GPU touched anywhere below: no CUDA/HIP
binary, no engine, no `nvidia-smi`; every test run is CPU-only with `CUDA_VISIBLE_DEVICES=` under
`nice -n 19`, from the repo root, with the repo venv (`/opt/llm/saguaro/.venv/bin/python`), one
module at a time. All work inside the worktree; temp output under `scratch/` (git-ignored).

## Blockers

### B1 — `IK2_EXE` carried no `.exe` on Windows — FIXED (`9358622d0`)

`IK2_EXE` now derives `.exe` under `WIN` at both sites the review named: the module default
(saguaro.py:836) and `select_build_backend` (saguaro.py:1414, kept as the one-line tuple assignment
with the conditional on the IK2 half, so the merge against sibling `saguaro/q1-win2-hy4`'s 6ee6c52c6
— which splits that same line — stays a two-way conflict on the IK2 line only). Linux identical by
construction: under `WIN=False` the value is `BUILD / "saguaro-ik2"` exactly as before. The comment
at :836 does not claim windows.yml builds ik2 (it builds `saguaro-qfn` and `maya-hy4` only; the
first Windows ik2 build is a manager item below) — it cites the siblings' `("...exe" if WIN else
"...")` shape instead.

Tests (the review asked for "a name test both sides", the sibling's select_build_backend test as
template), in `tools/test_setup_ik2.py`: the `Names` name assertion (:67) now follows the platform,
and `test_the_engine_path_derives_exe_on_windows` drives `select_build_backend("cuda")` under a
throwaway `ROOT` with `WIN` True/False, pinning `saguaro-ik2.exe` / `saguaro-ik2` (the eight engine
path globals saved and restored, as the hy4/AMD suites do). The downstream sites the review listed
(the `set_up_ik2` gate, the config's `"exe"`, `exe_for_target`'s shortcut, the update path's `own`
dict) all read `IK2_EXE`, so the two definition fixes carry them; `tools/test_setup_amd.py`'s
`EnginePaths` (re-reads every engine path through `select_build_backend`) passes unchanged.

### B2 — `tools/test_setup_qfn.py` pinned the removed refusal — FIXED (`d256a8d8e`)

`test_qfn_and_qwen4_offered_there_with_the_not_yet_built_note` asserted
`assertIn("Linux only", maya.family_unavailable("ik2", "cuda"))` under `WIN=True` — the suite
errored at HEAD (the review reproduced it). The stale assertion is gone; `ik2` joins the offered
loop (`family_unavailable` None for cuda and hip, as `test_setup_amd`'s `test_unavailable` and the
new ik2 test pin), and the "Inkling 2 Mini is not built there yet" comment is replaced with the
1.3.6 wording. The suite now runs clean: 217 tests, OK (1 skipped — the Linux-only memlock reader,
unrelated).

## Nits

### N1 — nothing pinned the new warning call — FIXED (`d359bdb0a`)

Two tests in `tools/test_setup_ik2.py`'s `Picker`, where the old Windows `check_pc` assertions had
been replaced by a comment: `test_windows_offered_not_yet_built` (the hy4 template — `family_unavailable`
None under `WIN`, and the shared `windows_being_tested` warn text captured: "saguaro-ik2, is written
for Windows, not yet built or run on a Windows PC") and `test_set_up_ik2_says_the_being_tested_warning`
(pins the call from `set_up_ik2` itself — `windows_being_tested(IK2_SHOWN, IK2_TARGET)` right after
`check_pc`, the flow stopped at the metal branch's stub).

### N2 — stale CMake comment — FIXED (`4eb6837be`)

CMakeLists.txt:1466 said "AMD: HIP on Linux …" above the gate that 106ca9a08 opened to Windows.
Now "Linux and Windows (Windows: written for it, not yet built or run on a Windows PC)" — the
setup's own caveat, and the "; Linux and Windows" shape the GLM block's comment (:999) uses.
Comment-only; a fresh configure into a new dir under `scratch/` (CUDA/HIP off, `nice -n 19`) exits 0.

### N3 — `docs/INKLING2.md` contradicted the setup — FIXED (`6e0e18614`)

All three lines: (1) the start-refusal list no longer names "AMD on Windows" (the setup's refusal
is lifted; the engine's sources carry their Windows sides — `ik2_main.cu` even handles the Windows
+ AMD start's queued work at a host wait, :4390); (2) the `MAYA_IK2_WINDOWS=OFF: not on Windows`
sentence is gone and the CMake-skip claim corrected — the gate is sm_60 or newer
(CMakeLists.txt:1463's own skip line; Pascal measured on a Tesla P40), not "70 or more", so the
sentence now says 60 with the Pascal note; (3) "**AMD (HIP, Linux)** … (not for AMD on Windows yet)"
is now "**AMD (HIP)** … (Linux; Windows: written for it, not yet built or run on a Windows PC)",
matching SETUP.md:13 and AMD_SAGUARO.md:411-413. No test pins any of the three (grep over tools/
and tests/); the doc tests read other parts of the file (drafter shas, the `maya-ik2` count) and
pass.

### N4 — the warning's syntax-check claim is unbacked for ik2 — NOT FIXED (merge coordination)

The claim lives in the shared `windows_being_tested` text (saguaro.py:12104-12107); this tree's
`tools/win_syntax_check.py` still defaults to `QFN_TARGETS` only and has no `TOP_TARGETS` — that
generalisation is on unmerged sibling `saguaro/q1-win2-crosscheck-all` (14e31b437, confirmed not an
ancestor; it excludes saguaro-ik2 "because of the NOT WIN32 gate this task removed"). Re-adding
saguaro-ik2 there is exactly the review's left-to-manager item 2/6 and must happen at the merge;
until then the claim stays false for ik2, and the manager's live `win_syntax_check` run over ik2's
sources (clang 18+ and the xwin SDK, both outside this worktree) is what would back it.

### N5 — `docs/WINDOWS.md` never mentions Inkling 2 Mini — NOT FIXED (editorial decision, documented)

Left as the original report's follow-up 4 left it, and the review verified the anchor still
resolves. Fixing it is not a cheap line edit: retitling the "Qwen4, Qwen3.8-Flash-Next and Hy4-Flash
on Windows" section would break the two anchors that point at it (AMD_SAGUARO.md:413, SETUP.md:154),
and the section's "sm_75 and newer" NVIDIA claim does not match ik2's floor, so bolting an ik2
sentence into it would introduce a new inconsistency. The shared "written for Windows, not yet built
or run on a Windows PC" wording that both docs point Windows readers at is present and correct in
the section body. Needs a human pass over the doc's structure.

### N6 — `unsupported()` kept its unread `windows` parameter — FIXED (`b65a5aedf`)

Parameter dropped from `tools/ik2_fit.py::unsupported()` (its docstring never named it) and from
every caller the repo-wide grep found — which is wider than the review's list: beyond saguaro.py's
four named sites, saguaro.py has four more (`set_up_ik2`'s two and the `--check` ik2 branch's two)
and `serve/model_pull.py:186,190` pass `sys.platform == "win32"` (the review missed these six).
Test call sites in `tools/test_setup_ik2.py` (test_amd, test_refusals, Metal.test_gate) and
`tools/test_setup_intel.py` updated. Behaviour unchanged on every platform — nothing read the
parameter. `test_amd`'s "offered on Windows" line now pins what it can (hip / empty-cards → None;
`unsupported()` branches on no platform); the Windows offer itself is pinned by
`family_unavailable` in test_setup_amd / test_setup_qfn / test_setup_ik2. No test module drives
`serve/model_pull.py`'s ik2 path (none exists); its two calls were checked by inspection against
the new signature, and `py_compile` passes. `LINGF.unsupported` / `QF.unsupported` are other
modules' functions with their own signatures — untouched.

### N7 — check_pc's ik2 refusal hint still said "a Linux PC" — FIXED (`470ccd8d8`)

The ik2 hint (saguaro.py:2345-2346) now reads "it runs on a PC with NVIDIA GPUs (V100 / Tesla T4
and newer, 8 GB or more) or one AMD RDNA 3 / 4 GPU of 12 GB or more" — platform-neutral, since the
hint now surfaces only for hardware refusals (e.g. `--gpus` naming three cards) on Windows too.
The hy4 branch's own hint and its comment are untouched (the review named the ik2 one only; no test
pins the hint text).

### N8 — "since 1.3.6" vs CHANGELOG's "1.3.5 (unreleased)" — NO ACTION (info)

The review marks it info: the plan labels the item 1.3.6, the plan asks for no CHANGELOG entry, and
the sibling branches do the same. Left as the plan directs.

## Verification (all CPU-only, at final HEAD `470ccd8d8`)

Test modules — the report's five plus the qfn suite the review added — one at a time from the repo
root, `CUDA_VISIBLE_DEVICES=`, `nice -n 19`, repo venv:

| module | result |
|---|---|
| tools.test_setup_ik2 | Ran 76 … OK (73 at HEAD + 3 new: the both-sides name test, the two N1 tests) |
| tools.test_setup_amd | Ran 37 … OK (its EnginePaths re-reads IK2_EXE) |
| tools.test_setup_intel | Ran 14 … OK (N6 call sites) |
| tools.test_models_doc | Ran 6 … OK |
| tools.test_docs_new_engines | Ran 7 … OK (reads docs/INKLING2.md: drafter shas, maya-ik2 count) |
| tools.test_setup_qfn | Ran 217 … OK, 1 skipped (the review's B2 reproduction, now clean) |

357 tests, no failures. Also: `py_compile` over every edited `.py` (saguaro.py, tools/ik2_fit.py,
serve/model_pull.py, the three test files) — OK; a fresh CMake configure into a new dir under
`scratch/` (`-DMAYA_ENABLE_CUDA=OFF -DMAYA_ENABLE_HIP=OFF -DMAYA_BUILD_TESTS=OFF`, `nice -n 19`) —
exit 0, log in `scratch/fix-win2-ik2-cfg.log`. `git status` clean after every commit; each commit
named its paths only (no `git add -A`), no trailers.

Not run here, same reason as the original report and the review's own run: the ik2 engine build
(no nvcc, no MSVC, no ROCm in this environment — the plan's "engine build into a NEW dir" is
unrunnable here for coder and reviewer alike).

## Left to the manager (GPU / Windows / merge coordination)

1. The first Windows build of `saguaro-ik2` — MSVC+CUDA and the HIP SDK — now that B1 is fixed;
   watch `ik2_lane.cpp` under `/fp:strict`, the `_ik2_hip` `-ffp-contract=on` options going through
   clang-cl (CMakeLists.txt:1539-1541 after N2's comment line), and the configure's HIP-VMM probe
   line. Then add ik2 to
   `.github/workflows/windows.yml`'s build/run list if a CI compile check is wanted (it builds
   `saguaro-qfn` and `maya-hy4` today).
2. `tools/win_syntax_check.py` live over ik2's sources (needs clang 18+ and the xwin SDK, outside
   this worktree), with saguaro-ik2 re-added to the sibling branch's `TOP_TARGETS` (N4) — until
   then the warning's "syntax-checked for Windows from Linux" claim is unbacked for ik2.
3. Windows end-to-end: `START-SAGUARO.bat --setup --model inkling-2-mini` on NVIDIA and on AMD, the
   first-run warning's wording, and the config's `exe` path existing (B1's point).
4. The Linux HIP regression on the RX 9070 XT box (the gate line the branch touched is the same one
   Linux HIP builds through).
5. The plan's engine build into a NEW dir (no nvcc/MSVC/ROCm here).
6. Merge coordination: `saguaro/q1-win2-hy4` (6ee6c52c6 splits the same saguaro.py:1414 line — this
   branch keeps the one-line tuple assignment, so the conflict is the IK2 half only) and
   `saguaro/q1-win2-crosscheck-all` (14e31b437's `TOP_TARGETS` re-add, N4). Also note for any
   future branch touching `ik2_fit.unsupported`: its signature lost the `windows` parameter here
   (N6), so callers passing it (saguaro.py ×8, serve/model_pull.py ×2, the test files) conflict
   mechanically wherever those lines meet.

## Commits (this pass, on top of `67c00a5e1`)

- `9358622d0` setup: IK2_EXE carries .exe on Windows, as every other engine path does (win2-ik2) — B1
- `d256a8d8e` tests: the qfn suite's Windows test no longer pins ik2's removed refusal (win2-ik2) — B2
- `d359bdb0a` tests: pin the Windows warning the ik2 setup says (win2-ik2, review N1) — N1
- `4eb6837be` cmake: the ik2 HIP gate's comment says the gate admits Windows now (win2-ik2, review N2) — N2
- `6e0e18614` docs: INKLING2.md no longer contradicts the Windows setup (win2-ik2, review N3) — N3
- `b65a5aedf` ik2_fit: unsupported() drops its unread windows parameter (win2-ik2, review N6) — N6
- `470ccd8d8` setup: check_pc's ik2 refusal hint says "a PC", not "a Linux PC" (win2-ik2, review N7) — N7

This file (`FIX-REPORT.md`) is in the shared `.git/info/exclude` (line 43); it is committed here
with `git add -f` because the task asks for it to be committed.