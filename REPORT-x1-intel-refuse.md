# REPORT-x1-intel-refuse (1.2.7): `--backend intel` refuses in one plain line until the Arc engine exists (2026-12-02)

Base: `saguaro/q1-x1-intel-refuse` branched by the manager at `976543f2f` (u90-merge's tip, u90 already in).
No GPU was used for anything: nothing was built, no engine or test binary ran, no nvidia-smi - the tests are CPU
mocks of the setup's checks. `PLAN-x1-intel-refuse.md`'s one job: make `--backend intel` stop *before* the
compiler step in one plain line, the way `family_unavailable()` / `NO_ENGINE` stop the other backend+model pairs,
keeping the recognition code so the SYCL port can flip it on.

## The commits

| Commit | What |
|---|---|
| `78fca2d48` | step 1: the refusal in `saguaro.py` - `INTEL_NO_ENGINE` / `INTEL_STOPPED` beside the preview's Intel texts, said at the top of `check_pc`'s intel block (for every model, before anything is checked, built or downloaded) and at the top of `set_up`'s intel branch (before the model is picked or asked); the `--backend` help line says the engine is not in this build |
| `229af7550` | step 2: `tools/test_setup_intel.py` - the refusal pinned |
| `5a89a7a99` | step 3: CHANGELOG 1.2.7 - the Known issue line and the preview bullet say the plain refusal |
| `9adf54066` | step 4: `docs/SETUP.md`, `docs/SPEEDS.md`, `docs/INTEL_ARC.md` say the same |
| (this) | step 5: this report (force-added past the shared `REPORT-*.md` exclude, the house way) |

## What changed and why

- **`saguaro.py`**: two new constants - `INTEL_NO_ENGINE`, the plan's line word for word ("Intel Arc is not
  supported by this version's engines yet (the SYCL port of Inkling 2 Mini's engine is not in this build)"), and
  `INTEL_STOPPED`, the end line (nothing was checked, built or downloaded; the engines run on NVIDIA, AMD and
  Apple silicon). `fail(INTEL_NO_ENGINE, ..., end=INTEL_STOPPED)` stands at the top of `check_pc`'s
  `a.backend == "intel"` block (covers `--check`, `--setup` and every family's step 1 - checked on a smoke run:
  ik2, deepseek and qfn all stop with the same line, exit 1, before any GPU read) and at the top of `set_up`'s
  intel branch (covers `--backend intel` with another `--model`, which used to meet the preview's "runs Inkling 2
  Mini only for now" line - the refusal says it before the model is picked or asked).
- **Nothing was taken out**: `check_intel_pc`, `first_run_backend`'s Arc auto-pick, `compile_engine_intel`, the
  oneAPI/oneMKL side, the preview's `INTEL_MODELS_ONLY` refusals and the `--check`'s Arc lines all stay in place,
  now unreachable while the two fails stand - the comments say the port takes them out to flip the backend on.
  An Arc-only PC's first run still auto-picks `intel` and meets the plain refusal (clearer than the CUDA path's
  nvidia-smi message).
- **`tools/test_setup_intel.py`**: `test_backend_refused` (check_pc refuses with the new line for ik2, deepseek
  and qfn - the old `test_other_models_refused` tested the preview's Inkling-only line, which the refusal now
  pre-empts), `test_setup_refused` (set_up stops before the model question), and `test_integrated_refused`
  retargeted to `check_intel_pc` itself - the recognition side stays tested where the port calls it. The other
  eleven tests (detection, verdicts, adapters, oneAPI finder, build folder, Monitor readers, `ik2_fit`
  `unsupported`) are untouched.
- **`CHANGELOG.md`** (1.2.7 draft): the preview bullet's "reaches the compiler step and stops there" becomes the
  plain refusal before anything is checked, built or downloaded; the Known issue line says the same and names
  what stays for the port.
- **Docs** (the plan's `grep -i intel docs/*.md README.md`): `docs/SETUP.md`'s Intel Arc install note,
  `docs/SPEEDS.md`'s Arc B580 "no Saguaro row yet" note and `docs/INTEL_ARC.md`'s first paragraph (it claimed
  the preview "runs Inkling 2 Mini" - it now says the setup side is in, the SYCL engine is not, and
  `--backend intel` refuses until the port lands). `README.md` names no Intel backend (grep: nothing to change).
  `docs/SETTINGS.md`'s `SAGUARO_IK2_*` "on Intel GPUs" rows are engine behaviour the port defines - left.

## Tests (all CPU-only, run one at a time, `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_setup_X`)

| Module | Result |
|---|---|
| `test_setup_amd` | 35 tests OK |
| `test_setup_buildlog` | 6 tests OK |
| `test_setup_dash` | 38 OK (38 skipped - no Textual here, as before) |
| `test_setup_download` | 2 tests OK |
| `test_setup_ds4` | 83 tests OK |
| `test_setup_hy4` | 35 tests OK |
| `test_setup_ik2` | 58 tests OK |
| `test_setup_intel` | **14 tests OK** (the changed module) |
| `test_setup_ling` | 32 tests OK |
| `test_setup_memlock` | 9 tests OK |
| `test_setup_mm3` | 31 tests OK |
| `test_setup_qfn` | 159 OK (1 skipped) |
| `test_setup_tui` | 25 OK (14 skipped) |
| `test_setup_vswhere` | 10 tests OK |

Plus `py_compile` on `saguaro.py` and a scratch smoke (`scratch/x1_smoke.py`, ignored): `check_pc` for
ik2 / deepseek / qfn and `set_up` each print the one line and exit 1 without touching a GPU.

## GPU tests left to the manager

- `saguaro.py --check` (plain CUDA default) on a fleet PC: must behave exactly as before - the refusal only
  stands on the `intel` branch (this run may not load nvidia-smi).
- If an Arc machine is reachable: `./saguaro.py --check --backend intel` and `--setup --backend intel` there -
  both must stop with the one line and build/download nothing (no engine to test; the preview's compile path is
  dead while the refusal stands).

## Open questions

1. **Arc auto-pick at first run**: kept - a first run on an Arc-only PC picks `intel` (recognition stays, per the
   plan) and meets the plain refusal; if the manager would rather such PCs go down the CUDA path (the nvidia-smi
   message) until the port, that is one line in `first_run_backend`, not taken here.
2. **Windows + `--backend intel --model hy4*`**: the family-specific "runs on Linux only" line still comes
   first (check_pc's order predates X1 and applies to hy4/ik2 before the backend block); an Arc Windows PC with
   another `--model` gets the Arc line. Judged fine - the family refusals are true too.
3. **VERSION stays `1.2.7-dev`**: X1 is 1.2.7-draft work like the u90 intake it amends; no version bump was in
   the plan.
