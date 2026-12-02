# REVIEW-RESULT — x1-intel-refuse (976543f2f..fbcbca8fb)

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 976543f2f6bd0bf439ca71865d3848c61f54f370..HEAD` against `PLAN-x1-intel-refuse.md` and
`REPORT-x1-intel-refuse.md`. No code was edited by this review; only this file was written.

## What was verified

- **The plan's job is done**: `INTEL_NO_ENGINE` (saguaro.py:1635-1636) is the plan's line word for word. The
  refusal stands at the top of `check_pc`'s intel block (saguaro.py:2070-2075, before `check_intel_pc` and any
  GPU read) and at the top of `set_up` (saguaro.py:6424-6428, before `choose_family` asks or picks a model).
  `fail()` (setup.py:70-79) prints and `sys.exit(1)`, the same house mechanism as every other refusal; the code
  it pre-empts stays in place, commented as the port's to remove (saguaro.py:1630-1634) - the recognition side
  (`check_intel_pc`, `first_run_backend`, `compile_engine_intel`, `IK2F.unsupported`'s intel branch,
  tools/ik2_fit.py:353-356) is untouched, per the plan.
- **Feature OFF unchanged**: every added statement is guarded by `backend == "intel"` / `intel`; the only text a
  non-intel run can see differently is the `--backend` help string (saguaro.py:11271-11274), which the plan
  asks for. No other line of saguaro.py moved.
- **Locks / threads / stdout**: no locks or threads added; output goes through the same sequential `fail()` as
  every other refusal. Nothing here can interleave.
- **Generated file rule**: `serve/qfn_engine.py` and all of `engines/` and `serve/` are absent from the diff
  (`git diff --stat`). saguaro.py was edited directly, which is correct - it is not a generated file.
- **Tests really exercise the change**: `test_backend_refused` drives the real `check_pc` for ik2/deepseek/qfn
  and asserts the new words; `test_setup_refused` drives the real `set_up` with a namespace that lacks every
  attribute the model question would need, so the test breaks if the fail ever moves after `choose_family`;
  `test_integrated_refused` was retargeted to `check_intel_pc` directly (still tested for the port). All CPU
  mocks - the module spawns no subprocess and reads no GPU tool.
- **Test results reproduced** (all `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_setup_X`, one at a
  time, CPU only): intel 14 OK, amd 35, buildlog 6, dash 38 OK (38 skipped), download 2, ds4 83, hy4 35,
  ik2 58, ling 32, memlock 9, mm3 31, qfn 159 OK (1 skipped), tui 25 OK (14 skipped), vswhere 10 - every count
  matches the report's table. `py_compile` passes on saguaro.py and tools/test_setup_intel.py.
- **Housekeeping**: no `Co-Authored-By` / `Claude` / `Assisted-by` lines in the five commits; the report commit
  adds only REPORT-x1-intel-refuse.md (force-added past the shared exclude, as claimed); `scratch/` is ignored
  and the tree is clean; the diff adds no absolute paths outside the repo and no secrets (the venv path appears
  only as documentation text in the report).
- **Docs/CHANGELOG**: plan's line is verbatim in CHANGELOG.md's Known issue (CHANGELOG.md:83-88); no stale
  "fails at the compiler" claim survives any grep of docs/*.md README.md; README.md names no Intel backend, as
  the report says; docs/SETTINGS.md's `SAGUARO_IK2_*` Intel rows left alone - correct, they describe engine
  behaviour the port defines.

## Findings by severity

**Medium** - none.

**Low**

1. `--check --backend intel --gpus 0,1` (or `--check --backend intel --model <ik2>` with two `--gpus`) meets the
   preview's old line, not the plan's one line: check_pc's hy4/ik2 block (saguaro.py:2051-2053) calls
   `IK2F.unsupported("intel", ...)`, which at tools/ik2_fit.py:354-355 returns "Inkling 2 Mini on Intel runs on
   one GPU for now: pick one (--gpu N)" for `gpus_asked > 1` before the Intel refusal at saguaro.py:2073 is
   reached - with the NOT_HERE end and an NVIDIA/AMD hint. It still stops before anything is checked, built or
   downloaded (the plan's substance holds), and the `--setup` paths are unaffected (set_up refuses at
   saguaro.py:6425 first), but this invocation is not "one plain line".
2. The Intel refusal is not strictly the first line on a Windows PC for some families: check_pc's order puts
   the mm3-Windows (saguaro.py:2047-2049) and hy4/ik2 `family_unavailable` "Linux only" refusals
   (saguaro.py:2051, 9669-9670) before the Intel block, so `--backend intel --model hy4*` on Windows says the
   family line first. This is the report's open question 2, judged fine there; noted so the manager sees it.
3. `tools/test_setup_intel.py::test_backend_refused` would fail on a Windows runner: the qfn case does not patch
   `WIN`, and `family_unavailable("qfn", "intel")` (saguaro.py:9667-9669) pre-empts the Intel refusal there
   with the QFN-Windows line. Harmless on the Linux runners this repo uses, but the old test had no such
   assumption.

**Nits**

4. `tools/test_setup_intel.py` (refused helper) asserts the message words only; nothing pins the `end=INTEL_STOPPED`
   closing line or the hint, and no test drives main()'s `--check --backend intel` fam-forcing
   (saguaro.py:11563-11564). The check_pc-level pinning is adequate for the plan; noted only.
5. saguaro.py:11271 - the re-indented `--backend` help continuation uses 21 spaces where every neighbouring
   `add_argument` continuation (e.g. saguaro.py:11279) uses 20. Cosmetic.
6. Plan-header/version mismatch: the plan's title says "Saguaro 1.2.8" while the work is folded into the 1.2.7
   draft (VERSION is 1.2.7-dev; CHANGELOG.md's 1.2.7 section carries the change). The report's open question 3
   explains why (it amends the u90 intake in that draft); the manager should confirm the target release.

**Informational**

7. On a first run the refusal can come after `setup_screen` installs Textual from the bundled wheels
   (saguaro.py:6409-6415, reached at saguaro.py:11628 before `set_up`): no GPU check, build or download happens,
   but the venv can gain Textual before the stop. Pre-existing house behaviour shared by every backend's stop
   paths, not X1-specific.
8. Arc auto-pick at first run kept as the report's open question 1 says (saguaro.py:11489 -> refusal); a config
   with `"backend": "intel"` can never exist because no Intel setup completes.

## GPU tests left to the manager (as listed by the coder, REPORT-x1-intel-refuse.md:71-77)

- `saguaro.py --check` (plain CUDA default) on a fleet PC - must be byte-for-byte as before.
- On an Arc machine if reachable: `--check --backend intel` and `--setup --backend intel` - both must stop with
  the one line and build/download nothing.
