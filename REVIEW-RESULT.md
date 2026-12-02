# REVIEW-RESULT — u90 merge (v1.1.89+v1.1.90 → 1.2.7-dev), review of `git diff 5aca8d37d..HEAD`

**MERGE-WITH-NITS**

Reviewed 2026-12-02, CPU-only (no GPU binary run; the card items are listed under "Owed to the manager").
Base claims verified: `merge-base 5aca8d37d v1.1.90` = `3ab51d48c` = tag **v1.1.88** exactly, and
`git rev-list --count v1.1.88..v1.1.90` = **20** — the merge carries precisely the preview's 20 commits.
`7d1742ce2` is a real merge (parent2 = `aad6b12c5` = v1.1.90). No conflict markers, no unmerged index
entries, no Co-Authored-By / Claude-Session / Assisted-by lines in any commit, no secrets in the diff
(the only "password" hit is the sudo prompt text at saguaro.py:1697).

## Findings

### 1. Medium — docs/SETTINGS.md documents eight ik2 knobs the shipped engine never reads

docs/SETTINGS.md:264-272 adds rows for `SAGUARO_IK2_VRAM_TRACE`, `SAGUARO_IK2_RECENT`,
`SAGUARO_IK2_RECENT_PCT`, `SAGUARO_IK2_WLEND`/`_CHECK`, `SAGUARO_IK2_HEADROOM_MB`,
`SAGUARO_IK2_HOT_POOL`, `SAGUARO_IK2_KEEP_EST`, `SAGUARO_IK2_HFETCH` — several stating default-on
behavior ("on where the engine picks the bus-fetch decode mode", "on (Linux + NVIDIA, one GPU)",
"on by default on Intel GPUs on Windows"). The engine is held at 1.2.6's state: `grep` of
src/ik2/ik2_main.cu for all eight names is empty, and what did land is dead or guarded —
`off_fetch_split_kernel` only under `#ifdef MAYA_USE_SYCL` (src/ik2/ik2_off.cu:153-166,778-783, called
by nothing in this tree), `looped_order` used only by its test (src/ik2/ik2_tier.hpp:72,
tests/ik2_tier_test.cpp:82-100), the `xe_*` hooks declarations only (src/ik2/ik2_kernels.cuh:319-325).
A user who reads the page and sets `SAGUARO_IK2_RECENT=0` changes nothing. No gate catches this
direction: tools/test_settings_doc.py:131 only checks settings *read* by saguaro.py/serve for a row,
never a row without a reader. The CHANGELOG is honest about the held engine (CHANGELOG.md "Not
taken", "Known issues") — the report's claim (REPORT-u90-merge.md:66) that "the CHANGELOG/SETTINGS
already phrase everything so the flips are not claimed here" is true of the CHANGELOG only. Fix:
give the eight rows the same "the port follows in 1.2.8" caveat the CHANGELOG carries, or hold the
rows with the port. (The `SAGUARO_GLM_PREFILL_ATTN=mfma` row at docs/SETTINGS.md:192 and the
`SAGUARO_IK2_LANE_ROWS` / `_LANE_NUMA` rows *are* live — src/core/glm_prefill.cu:186-190,
src/ik2/ik2_cpu.cpp:50, src/ik2/ik2_lane.cpp:643 — no caveat owed for those.)

### 2. Low — the report's merge-commit file list names files the merge commit does not touch

REPORT-u90-merge.md:170-176 lists the merge commit as 36 files including `src/ik2/ik2_main.cu`,
`src/ik2/ik2_kernels.cu`, `tests/ik2_kernels_test.cu`, `src/kernels/cuda/glm_dsa_indexer.cuh`,
`VERSION`, `CHANGELOG.md`. `git diff --name-only 5aca8d37d..7d1742ce2` (38 paths) contains none of
those: the held files are byte-identical to dev (empty diff to HEAD — confirmed), glm_dsa_indexer.cuh
was resolved to dev's side with no change, and VERSION/CHANGELOG came in `63cffabb1`. The "36 files
(+3453/−122)" figure is the diff against the *first parent* (`63cffabb1`), not against the base. The
list is the conflicted paths, not the changed ones — worth one clarifying word, since the same
section's "Held at dev's state" (line 57) says the opposite of listing them as landed.

### 3. Low — the two new rename rules have no test cases

tools/saguaro/rename_rules.py:150,164 (`"maya (Intel):"` → `"saguaro ik2 (Intel):"`) and :204
(`^import maya$` → `import saguaro as maya`) are new, but tools/test_rename_upstream.py gained no
cases (37 tests, none mention `Intel` or `import maya`; the file is absent from the diff). The rules
work today — the compat print is renamed (include/maya/sycl_compat/cuda_runtime.h:232),
tools/test_setup_intel.py:92 uses the aliased import, `rename_upstream.py --check` exits 0 — but a
future upstream line of either shape can regress silently. The report's "37 ok with the new rules"
(line 84) is accurate but thin.

### 4. Low — new user-facing strings in setup.py say "Maya's Intel engine"

setup.py:1103,1106. dev's setup.py carried zero "Maya" mentions; the house precedent for this
phrasing is saguaro.py's engine-refresh failures ("Maya's NVIDIA engine changed with this update",
saguaro.py:2715 etc.). Not a rename-gate miss (it is prose, not a name), but a brand-new file
choosing the upstream product name in setup messages is inconsistent with the rest of setup.py
("Saguaro's tools", "Tuning Saguaro for this PC"). Cosmetic; the same wording appears in the
CHANGELOG's own Intel line, so it may be deliberate — say so once.

### 5. Low — the Monitor's Intel card index and the setup's Intel card index can differ

serve/telemetry.py:817-833: `_WinIntelGpu` numbers the card by *DXGI order among discrete Intel
adapters* (`cards[index]`, telemetry.py:831), while saguaro.py's `check_intel_pc` and the config's
`"gpu"` use setup.py's `intel_gpus()` enumeration (Windows registry `\0*` order, setup.py:1064-1078;
Linux DRM name order). On a Windows PC with two discrete Arc cards the two orders can disagree and
the Monitor reads the wrong card. The preview supports one card, so this is latent; worth a comment
at telemetry.py:820 or a bus-based match like `_WinGpu` does (telemetry.py:785-797).

### 6. Low — the NUMA taskset guard rests on an untested first-caller assumption

src/ik2/ik2_lane.cpp:642-661: `numa_parts()` computes the affinity check once in a function-local
static via `sched_getaffinity(0)` — the calling thread's mask. The comment says the first caller is
the load thread before any pinning; the call sites in the held engine agree (ik2_main.cu:6225,
10494, 12769 — all load-time). If a later refactor ever makes a pinned lane thread the first caller,
placement silently turns itself off. No CPU test covers the guard (the only test that links
ik2_lane.cpp, tests/ik2_off_test.cu, is a GPU binary). Static init itself is thread-safe (C++11);
no lock is involved.

### 7. Info — what this CPU-only review could not exercise (owed to the manager, matches the report's list)

- The NVFP4 lane-row rewrite (src/ik2/ik2_lane.cpp:112-160 AVX-512, :180-235 AVX2 — the
  "same bits" claim: LUT products exact in F32, `-0` argument at :180-184) is exercised only by
  tests/ik2_off_test.cu (GPU; `cudaMalloc` ×42). ik2_cpu_test covers ik2_cpu.cpp's rows, not the
  lane's. Run `ik2_off_test` on a card.
- The MFMA kernel (src/kernels/cuda/glm_batch.cu:1914-2036, dispatch :2792) is CDNA3/4-only
  (`__builtin_trap()` elsewhere, :2034); its test tests/hip/glm_prefill_attention.cpp:183-199 needs
  a gfx942/950 nobody here has. The opt-in wiring itself I checked by reading:
  `mla_wmma2_arch()` returns 5 for gfx942/950 (glm_batch.cu:2056) but `mla_wmma2_supported()`/
  `_default()` exclude 5 (:2781-2782), so the CDNA default path is byte-identical to 1.2.6's (F32),
  and `mla_attn_path` with `mfma` unset is the old chain exactly (src/core/glm_prefill.cu:186-193).
- `sycl_compat_test.cpp` and the whole `MAYA_ENABLE_SYCL` block need oneAPI — not buildable here;
  the block is `option(... OFF)` (CMakeLists.txt:69) with a FATAL_ERROR guard against mixing backends
  (:71-73), so CUDA/HIP builds are untouched.
- `qfn_engine`: not buildable in this worktree (`third_party/llama.cpp` absent — confirmed); the
  merge touched no `engines/qfn` or `third_party` path (empty diff), and **serve/qfn_engine.py is
  unchanged** (empty diff) — the generated-file rule holds trivially.

### 8. Info — review-run observation, not a merge finding

With `TMPDIR` pointed at this worktree (ZFS), tools/test_setup_ling.py:313
`test_model_step_checks_the_sha256` fails: saguaro.py:3390-3407 `sha256_checked` remembers a checked
file by (size, mtime_ns), and two writes land in one timestamp tick on that filesystem, so the
second `ling_model_step` accepts the swapped bytes. Pre-existing (neither file touched by the merge);
CI's default TMPDIR and the coder's run both pass. A future hardening could add the inode or a
content hash to the cache key.

## What I verified green (CPU-only, one module at a time)

| Check | Result |
|---|---|
| `tools/check_hip_compat.py` | exit 0 (and the dev version run against this tree *fails* on sycl_compat — the skip at tools/check_hip_compat.py:104-106 is required, the HIP build never compiles that layer) |
| `tools/check_pre75.py` | exit 0 |
| `tools/saguaro/rename_upstream.py --check` | exit 0 (exceptions list as before; `MAYA_USE_SYCL`/`MAYA_LAUNCH`/`MAYA_ENABLE_SYCL`/`MAYA_SYCL_ONEMKL`/`maya_sycl_runtime`/`maya-onemkl` kept by design, said in the merge commit) |
| `ninja -C scratch/build-sm75` (sm_75, Release, tests ON) | up to date and green — all six engines (`saguaro-glm/ds4/mm3/hy4/ik2/ling`) + `ik2_kernels_test`, `ik2_off_test`, `glm_pack_graph_test` present; the always-dirty `build_id` step relinks 5 executables, no errors |
| `ik2_tier_test` (incl. the new `looped_order` block), `ik2_plan_test`, `ik2_cpu_test` (`CUDA_VISIBLE_DEVICES=""`) | ok / ok / all passed |
| tests.yml's five `c++` steps, its exact commands | `glm_memory_test`, `ds4_cpu_prepare_rows_test`, `ds4_cpu_prepare_stub_test`, `ling_unit_test`, `hy4_tp_summer_test` — all pass |
| tools suite (`-m unittest discover -s tools`) | 1657 tests, OK (84 skipped) — matches the report |
| serve suite (CI's discover + faulthandler) | 1388 tests, OK (16 skipped) — the "4 known one-process errors" did not appear, as reported |
| `tools/test_rename_upstream.py` / `tools/test_setup_intel.py` | 37 OK / 13 OK |

## Behaviour OFF / unchanged-path checks (all by reading the diff, file:line)

- `mla_attn_path` with `mfma` unset: identical chain (glm_prefill.cu:186-193); CDNA default stays
  F32 (glm_batch.cu:2781-2782).
- `serve/server.py:3335` `child_env`: `not in ("metal","intel")` — cuda/hip/metal unchanged;
  `serve/model_pull.py:243` tuple gains `"intel"` only; `serve/models.py:414` branch gated on
  `backend == "intel"`; `serve/telemetry.py:1014,1038` `intel=False` default keeps the old NVML path.
- `saguaro.py:1412-1421` `first_run_backend`: no-Arc PCs fall through to `"cuda"` exactly as before
  (and the test pins it, tools/test_setup_intel.py:112-118).
- `MAYA_LAUNCH*` on CUDA/HIP expand to the exact original `<<<...>>>` spellings
  (include/maya/gpu_kernel.h:27-33); `MAYA_GPU_PORTABLE` is defined for HIP too, so ik2_draft.cu's
  two `MAYA_USE_HIP`→`MAYA_GPU_PORTABLE` swaps keep HIP's old behavior and CUDA's untouched
  (ik2_draft.cu:762,1128).
- `lane_estimate`'s new `keep` defaults to 1.0f and short-circuits — bit-identical for existing
  callers (src/ik2/ik2_tier.hpp:126-131).
- CMake: the SYCL block is OFF by default; the CUDA/HIP ik2_kernels target only gains the `include`
  dir (CMakeLists.txt:1241) needed by the new `maya/gpu_kernel.h` includes (ik2_kernels.cuh:15,
  ik2_off.cuh:15); the MSVC `/arch:AVX512` fixup is gated on `MAYA_ENABLE_SYCL` (:2333-2347);
  `include(cmake/glm_dsa.cmake OPTIONAL)` is a no-op (the file stays deleted — confirmed).
- Locks/threads/stdout: no new mutexes anywhere in the diff; the telemetry sampler's lock and thread
  structure are untouched (the Intel readers are built in `__init__` and their `read()` returns
  pre-computed data); `offer_intel_onemkl` (saguaro.py:1683-1706) prompts only on a tty and never
  under `--yes`/`--check`, and its apt subprocess inherits stdout sequentially — no interleaving
  with the setup's own `say()`; no new threads.
- The two modify/delete files stay deleted (tests/ik2_mail_test.cu, tools/test_port_portability.py —
  absent, CI references neither).

## Open questions for the manager (the report's, restated with a review opinion)

1. The ik2 port (REPORT-u90-merge.md:148-151): the deviation is the right call for a merge that may
   not touch cards, but then finding 1 must be fixed before 1.2.7 ships — the SETTINGS rows currently
   sell the port's features as this build's defaults.
2. `--backend intel` as shipped (recognise, stop at the compiler): consistent with the CHANGELOG's
   Known-issues; keep.
3. Bare `IK2_*` → `SAGUARO_IK2_*` by rename: consistent with DIVERGENCE (docs/DIVERGENCE.md:769-773);
   keep.
4. `maya_sycl_runtime` / `maya-onemkl` kept upstream's names: fine — the loader looks the shim up by
   library name (CMakeLists.txt:135) and the rename gate passes.
5. The ctest incident (REPORT-u90-merge.md:108-120): disclosed, and nothing in the tree depends on
   that run; the serving-window check is the manager's.
