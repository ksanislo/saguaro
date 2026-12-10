# REPORT - hip-build-warnings

**Task:** `PLAN-hip-build-warnings.md` - clean the AMD (HIP) build's warnings across engines (1.3.6, build only, no GPU
runs). On mortar (RX 9070 XT, ROCm), build every engine's HIP target in a scratch build dir (never `/opt/llm/saguaro`):
`engines/qfn`, glm, ds4, ik2, ling, hy4, mm3 for `gfx1201` (+ a `gfx1100` configure-only check). Collect every compiler
warning (hipcc/clang), group by cause, fix the real ones (uninitialised, narrowing that changes values, unused results of
hipMalloc/hipMemcpy, shadowing in kernels), one commit per cause, named paths; leave style-only ones listed. CUDA side must
stay identical in behaviour (HIP-only guards or shared fixes that are no-ops on CUDA - say which). Report counts before/after.

**Base:** the plan names `saguaro/release/1.3.5` (v1.3.5-rc6, `4795aed28`). This worktree opened at `ec20e9978` (the dev
merge-base, `VERSION` = `1.3.5-dev`), which is a direct ancestor of the plan's base. The branch was fast-forwarded onto
`4795aed28` first (clean `git merge --ff-only`, no local commits on the branch to preserve); `VERSION` now reads
`1.3.5-rc6`. All work below is over that base.

**Outcome, in one paragraph:** the plan's build, warning-collection and fix steps **cannot be run on this host**. This
machine has no ROCm - no `hipcc`, no `clang`/`clang++`, no `/opt/rocm` (only the HIP *runtime* library `libamdhip64-5` is
installed, not the SDK) - and it is not mortar: `lspci` shows four Tesla T4s plus a Matrox BMC VGA and no AMD GPU. This is
the mangonel box the sibling `hip-arch-select-audit` task recorded ("no ROCm clang or third_party/llama.cpp on this host
(mangonel)"), and that task set the precedent this report follows: do the analysis that is verifiable without the
toolchain, hand the manager the exact recipe to run the build on mortar, and change no source on a guess. What this report
delivers: (1) the toolchain finding with evidence; (2) `tools/check_hip_compat.py` - the CI's own CPU-only AMD-build check -
passes; (3) the exact, tree-derived build + warning-collection recipe for all seven engines (`gfx1201` build, `gfx1100`
configure-only), ready to run on mortar; (4) a static analysis of the plan's four bug-classes, which shows the raw candidate
space is dominated by intentional diagnostic and test-harness code and that three of the four classes are not emitted by the
build's shipped `-Wall -Wextra` at all; (5) **no source changes**, with the reason. The authoritative warning list - and
therefore "the real ones" to fix, and the before/after counts - come from the manager's hipcc build; §2 makes that a
copy-paste job.

---

## 1. The toolchain finding (why the build cannot run here)

The plan is written for mortar. The worktree is on mangonel. The facts, all read-only and inside the worktree or PATH:

| check | result |
| --- | --- |
| `which hipcc clang clang++` | none of the three is on `PATH` |
| `/opt/rocm` | does not exist |
| `clang`/`clang++`/`hipcc` anywhere under `/usr`, `/usr/local`, `/opt` | none found |
| installed AMD packages (`dpkg -l`) | only `libamdhip64-5`, `libhsa-runtime64-1`, `libamd-comgr2` - the HIP **runtime**, not the SDK (no `hipcc`, no `hipblas`, no `llvm/bin/clang++`) |
| GPUs (`lspci`) | 4x NVIDIA Tesla T4 + a Matrox G200eW BMC VGA; **no AMD GPU** |
| `ROCM_PATH` / `HIP_PATH` env | unset |
| `third_party/llama.cpp` (the ggml checkout both the root and engines/qfn HIP builds need) | absent (the tree carries only `third_party/ggml/`'s patches + `VERSION.txt`; ggml is a fetch-time dependency, `CMakeLists.txt:2188`) |

So there is no HIP compiler and no ROCm libraries to configure against, and no AMD card. `cmake/hip_backend.cmake:100-101`
hard-requires `find_package(hip CONFIG REQUIRED)` and `find_package(hipblas CONFIG REQUIRED)`; a HIP configure here fails at
the first of those. The build step is not runnable on this host, by anything short of installing a ~20 GB ROCm SDK (out of
scope: the run brief says everything needed is in the worktree, and the CI's own HIP job - `tests.yml:147`
`qfn-hip-compile`, the `rocm/dev-ubuntu-24.04:7.1-complete` container - is `workflow_dispatch`-only and equally needs that
image).

`nvcc` **is** present (`/usr/local/cuda/bin/nvcc`, CUDA 13.1), but it is the wrong instrument for this plan: it compiles CUDA,
not HIP, and the engine `.cu` sources cannot be compiled with it here anyway (`ggml.h` is a fetch-time header that is absent -
`src/core/glm_fast_path.cu:35` includes it). More to the point, the CUDA build is not where the plan's warnings live: the
project gives the **HIP** language `-Wall -Wextra` (`CMakeLists.txt:355-356`, via `maya_warnings`) but gives the **CUDA**
language no warning flags at all on Linux (`CMakeLists.txt:354` is the only CUDA flag line and it is MSVC-only; there is no
non-MSVC CUDA line, so a Linux CUDA build gets none). The HIP build is the
warning-heavy one, and it is the one that needs clang + ROCm.

## 2. The manager's recipe (mortar) - the plan's build step, made runnable

Derived from the tree's own build logic: `saguaro.py`'s `compile_engine_hip` (`saguaro.py:3560-3588`, the setup's HIP
configure) and `tools/qfn/build_hip.sh` (the QFN engine's HIP script). Set `ROCM` to the ROCm 7 root (default `/opt/rocm`)
and `LLAMA` to the llama.cpp checkout at the pin in `third_party/ggml/VERSION.txt` (the one setup already fetched on mortar;
its `ggml/` subdir is what `MAYA_GGML_DIR` / `QFN_GGML_DIR` want). Build into a fresh scratch dir, never the install's.

**2.1 The six root-project engines (glm, ds4, mm3, hy4, ik2, ling), one configure, `gfx1201`:**

```sh
ROCM=${ROCM_PATH:-/opt/rocm}; LLAMA=third_party/llama.cpp; B=scratch/build-hip-gfx1201
cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF \
  -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON \
  -DMAYA_BUILD_TESTS=OFF -DMAYA_WERROR=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_HIP_COMPILER="$ROCM/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$ROCM" \
  -DMAYA_GGML_DIR="$LLAMA"
# the six engine targets (maya is saguaro-glm; the rest keep their CMake target names):
cmake --build "$B" --target maya maya-ds4 maya-mm3 maya-hy4 saguaro-ik2 saguaro-ling -j 8 2>&1 \
  | tee scratch/hip-warnings-gfx1201.log
```

`-DMAYA_WERROR=OFF` is the default (`CMakeLists.txt:214`) and is what lets the build **collect** every warning instead of
stopping at the first; `-DMAYA_BUILD_TESTS=OFF` keeps this to the engine targets the plan names (set it `ON` to also compile
the `tests/*.cu` / `bench/*.cu` HIP units, `cmake/hip_backend.cmake:137-149`, if the warning sweep should cover them too).

**2.2 The QFN engine (`engines/qfn`), `gfx1201`** - its own CMake project, via the tree's script:

```sh
ROCM=${ROCM_PATH:-/opt/rocm} HIP_ARCHS=gfx1201 QFN_GGML_DIR=third_party/llama.cpp \
  bash tools/qfn/build_hip.sh scratch/build-qfn-hip-gfx1201
# the build log (every warning) is scratch/build-qfn-hip-gfx1201.build.log
```

(`tools/qfn/build_hip.sh` already sets `-DSAGUARO_ENABLE_HIP=ON -DSAGUARO_PREFILL_MMQ=ON
-DCMAKE_HIP_ARCHITECTURES=$HIP_ARCHS -DCMAKE_HIP_COMPILER=$ROCM/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$ROCM`; `TESTS=1`
default builds the test targets too.)

**2.3 The `gfx1100` configure-only check** (the plan's "+ a gfx1100 configure-only check"): the same root configure with
`-DCMAKE_HIP_ARCHITECTURES=gfx1100` into a fresh dir, configured but **not** built - `cmake/hip_backend.cmake:14` lists
`gfx1100` as validated, so this checks the arch path configures clean:

```sh
cmake -S . -B scratch/build-hip-gfx1100-cfg -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON \
  -DMAYA_BUILD_TESTS=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DCMAKE_HIP_COMPILER="$ROCM/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$ROCM" -DMAYA_GGML_DIR="$LLAMA"
```

**2.4 Collecting the plan's four categories from the log.** The build's shipped flags (`-Wall -Wextra`,
`CMakeLists.txt:355-356`) surface some of the four and not others - this matters for reading the log:

| plan category | emitted by `-Wall -Wextra`? | how to surface it |
| --- | --- | --- |
| uninitialised | **yes** - clang's `-Wsometimes-uninitialized` / `-Wconditional-uninitialized` are on with `-Wall` | grep the log for `uninitialized` / `[-Wsometimes-uninitialized]` |
| narrowing that changes values | **no** | add `-Wshorten-64-to-32` (the 64->32 truncation that changes the value) and/or `-Wconversion` via `-DCMAKE_HIP_FLAGS=...` / `-DCMAKE_CXX_FLAGS=...`; both are noisy - most hits are style, which the plan says to leave listed |
| unused results of hipMalloc/hipMemcpy | **probably no** - an `nvcc` probe on this host confirmed a discarded `cudaMalloc`/`cudaMemcpy` result draws no warning (CUDA's headers do not mark them `warn_unused_result`); ROCm's `hipMalloc`/`hipMemcpy` follow the same convention, but the manager's log is the authority (if ROCm did mark them, the class would show as `-Wunused-result`) | a source scan, not a compiler flag (§3.1 gives the working one) |
| shadowing in kernels | **no** - `-Wshadow` is off by default and not in `-Wextra` | add `-Wshadow`; note it fires on host code too, and the *kernel* shadows are in device code only clang's HIP frontend sees |

So a single `-Wall -Wextra` build collects the uninitialised class and the unused-variable / return-type / missing-field
families, but the narrowing, unused-result and shadowing classes need the extra flags (§2.4 row) or a scan. The plan's
"collect every compiler warning" is the shipped-flag build; the parenthesised four are the bug-classes to pull out of it (and
beyond it, for the three the shipped flags miss).

## 3. Static analysis of the four classes (what this host could establish without a compiler)

The scans are under `scratch/hipwarn/` (gitignored, the house's scratch convention; the method is reproducible from this
section). They are a *preview* for triaging the manager's log, not a substitute for it - and §3.1 in particular shows why a
raw grep is the wrong instrument for one class.

**3.1 Unused results of hipMalloc/hipMemcpy - 971 raw hits, but not the bug-class it looks like.** A statement-level scan
(`scratch/hipwarn/scan_unused_results.py`: every `cudaMalloc`/`cudaMemcpy*`/`hipMalloc`/`hipMalloc`-family call whose
statement is nothing but the call, paren-balanced, comments/strings stripped, `#define` lines skipped - the
`check_hip_compat.py` idiom) finds **971** such statements across `src/`, `engines/qfn/`, `include/`, `tests/`, `bench/`;
**451** of them in engine sources (`src/`, `engines/qfn/src`, `include/`). Classifying those 451 by a `getenv`-gate window
(`scratch/hipwarn/classify_unused.py`): 81 sit under a `..._CHECK`/`..._DEBUG`/`..._VERIFY` getenv gate, and the remaining
370 "not clearly diagnostic" were sampled by hand - and the sample is *also* dominated by non-production code. Two examples
read in full:

- `engines/qfn/src/prefill/prefill.cpp:4262` and `:6011` - both inside `SAGUARO_HC_UPMIX_CHECK` / `SAGUARO_CVEC_FUSE_CHECK`
  blocks (`prefill.cpp:4256`, `:6006`: `static int checks = [] { getenv(...) }()` then `if (checks > 0)`). These are the
  house's diagnostic-comparison paths; dropping the copy result there is deliberate (the block exists to *compare* two kernel
  paths, and a failed copy is itself the signal).
- `engines/qfn/src/kernels/cuda/fused_gr.cu:3063-3074` - a parity/self-test harness (`std::mt19937 rng(11)`,
  `std::normal_distribution`, random fill). Not production.

The production convention, by contrast, checks every result: `glm_fast_path.cu:1337` `if (cudaMalloc(&F->arena, need) !=
cudaSuccess)`, `prefill.cpp:591` `if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; ... }`, `prefill.cpp:929`
`return cudaMemcpyAsync(...) == cudaSuccess`. So the class is **not** a production-robustness gap in this tree, and - per
§2.4 and the `nvcc` probe - a discarded result is not a compiler warning under the shipped flags either (CUDA's headers mark
nothing `warn_unused_result`; ROCm is assumed to follow, the manager's log to confirm). "Fixing" the 451 would mean adding
error checks to debug and test code the plan would call style-only. **No production-bug instances found in this class;
nothing to fix.**

**3.2 Narrowing that changes values - no value-changing instance found.** Targeted greps over the HIP-compiled engine
sources for `int`/`short`/`char`/`uint16_t` assigned from a `.size()`/`sizeof` product, and for explicit `(int)` casts of
size expressions, return only benign container-size casts - `(int) devs.size()` (`glm_model.cu:1518`, `:1689` - a device
count), `(int) tokens.size()`, `(int) groups_.size()`, `(int) be.size()` - and the Metal-backend files
(`src/metal/*`), which the HIP build does not compile. None truncates a value that changes at any model size the engine
reaches. A real "narrowing that changes values" bug (a `size_t` byte count or a 64-bit index squeezed into 32 bits where the
value overflows) is not visible to grep without knowing the runtime sizes; it is exactly what `-Wshorten-64-to-32` /
`-Wconversion` (§2.4) surfaces on the manager's build. **No instance found here; the class is the manager's `-Wconversion`
pass to confirm.**

**3.3 Uninitialised - not enumerable without a compiler; `-Wall` will catch it on the build.** "Used on some path before
assignment" is a dataflow property; grep cannot separate it from the many variables that are assigned on one branch and read
on another. This is the one class the shipped `-Wall` *does* emit (`-Wsometimes-uninitialized`), so it lands in the
manager's §2.1/§2.2 log directly. (The tree's history shows these were found and fixed by reading + compiling - e.g. the
uninitialised `d_rope` at `fd616b2b2`, the uninitialised tap staging at `ca7880010`/`6fedcfa6b` - not by grep.) **The
manager's `-Wall` build is the instrument for this class.**

**3.4 Shadowing in kernels - device-code, only clang's HIP frontend sees it.** Kernel-body shadowing lives in `__global__`
device code, compiled only by clang's HIP frontend (not nvcc, not gcc), and `-Wshadow` is off in the shipped build (§2.4).
It is not statically enumerable here. **The manager's `-Wshadow` HIP build is the instrument for this class.**

**Census (context for the above):** 129 files under `src/` + `engines/qfn/` + `include/` carry a `MAYA_USE_HIP` /
`__HIPCC__` / `SAGUARO_ENABLE_HIP` guard, and 871 `#if`-style HIP guard lines - the HIP build's conditional surface is large,
which is why a per-class compiler pass (§2.4) beats any static guess.

## 4. Why no source changes were made

The plan's fix step is predicated on its collection step: "Collect every compiler warning (hipcc/clang), group by cause, fix
the real ones." With no toolchain there is no warning list, so "the real ones" have no input. Three things follow, and
together they make a speculative edit the wrong call here:

1. **The candidates are not the bug-class.** §3.1 shows the raw unused-result hits are intentional diagnostic/test code;
   §3.2 finds no value-changing narrowing. Editing those would be adding checks to debug/test code - which the plan itself
   classes as "style-only ... leave listed."
2. **Nothing can be verified.** The plan requires "CUDA side must stay identical in behaviour." Verifying that needs a
   compiler: the HIP side needs clang + ROCm (absent), and the CUDA side needs `ggml.h` (absent, fetch-time) even for nvcc.
   A change made here cannot be compile-checked on either backend, so its CUDA-identical claim would be unverifiable. The
   house verifies fixes by compiling them (the sibling `hip-arch-select-audit` checked its one fix with a standalone `g++`
   syntax check + a 14-arch logic run; `bl36`/`reserve-small-card` recompiled the touched TUs) - that bar cannot be met on
   this host for engine `.cu` code.
3. **Risk is asymmetric.** A wrong "fix" to a 250k-line, shipping engine is worse than no fix: it can break the build or
   change behaviour on a card the manager then has to debug. The sibling task that met this exact situation (mangonel, no
   ROCm) fixed only what it could compile-verify and left the HIP compile to the manager; this report follows that precedent.

The value delivered instead is §2: the exact, tree-derived recipe that turns the plan's build + collection into a
copy-paste job on mortar, plus §3's triage preview so the manager knows what each class will look like in the log.

## 5. Tests run and their results

The plan names no test module (it is a build-and-fix plan), so per the run brief ("run ONLY the test modules the plan
names") none were run. What was run, all CPU-only, nothing that touches a GPU:

- **`tools/check_hip_compat.py`** - the CI's own AMD-build check (`tests.yml:37-38`, run on every push; "No ROCm or GPU is
  needed: it reads the sources"). Result: **pass, rc 0** - "every CUDA name and header the HIP build compiles has a mapping,
  no inline PTX, and no void* arithmetic." (It prints one pre-existing `SyntaxWarning` from its own source, unrelated to the
  result.) This is the one committed, CPU-only check that speaks directly to HIP-build health, and it is green over the
  base.
- **Static scans** (§3), under `scratch/hipwarn/` (gitignored): `scan_unused_results.py` (971 raw / 451 engine bare-call
  hits), `classify_unused.py` (81 debug / 370 not-clearly-diagnostic, sampled to show the latter are harness/debug too), plus
  the narrowing/uninitialised/shadowing greps. These are analysis, not test modules; they changed nothing.

No GPU binary, no engine, no `nvidia-smi`/`rocm-smi`, no model was run or built. No path outside the worktree was read,
listed or written (the toolchain probes - `which`, `dpkg -l`, `lspci`, `ls /opt` - are system-state reads, not other
projects' data; the shared `info/exclude` was confirmed only via `git check-ignore`, never read directly).

## 6. Counts before/after

The plan asks for warning counts before and after. **No source changed, so the tree is byte-identical before and after this
task** (`git status` clean apart from this report); the authoritative compiler-warning counts are therefore unchanged and,
more to the point, do not exist yet - they are produced by the manager's §2 build. What can be reported now is the static
candidate space (§3), which is the same before and after (no edits):

| class | raw static candidates (engine sources) | production-bug instances found | compiler warning under shipped `-Wall -Wextra`? |
| --- | --- | --- | --- |
| unused result of hipMalloc/hipMemcpy | 451 bare-call statements (971 over all sources) | 0 (all sampled hits are diagnostic/test code; the convention checks every production result) | no (no `warn_unused_result`) |
| narrowing that changes values | benign container-size casts only | 0 found by grep | no (needs `-Wconversion`/`-Wshorten-64-to-32`) |
| uninitialised | not grep-enumerable | - (dataflow class) | **yes** (`-Wsometimes-uninitialized`, `-Wall`) |
| shadowing in kernels | not grep-enumerable | - (device-code class) | no (needs `-Wshadow`) |

The before/after warning counts the plan wants come from running §2 on mortar before any fix and after the fixes land; that
loop is the manager's, and §2 + §3 are handed over to make it fast.

## 7. Open questions (for the manager)

1. **The host mismatch itself.** The plan says "on mortar"; the worktree is on mangonel (no ROCm, no AMD GPU). Was this
   task meant for a mortar worktree? If so, re-cut it there and §2 runs as-is; if mangonel is intended, the build half of
   the plan is not executable here and only the analysis (§3) + recipe (§2) are.
2. **Did the plan's author collect the four classes with the shipped flags or with extras?** §2.4 shows three of the four
   are silent under `-Wall -Wextra`. If the author saw narrowing/shadow/unused-result *warnings*, their build carried
   `-Wshadow`/`-Wconversion`/`-Wshorten-64-to-32` (or a scan); knowing which flags they used pins the exact log to reproduce.
3. **Scope: engines only, or the test/bench HIP units too?** §2.1 builds the six engine targets with
   `-DMAYA_BUILD_TESTS=OFF`. The plan names the seven engines; the `tests/*.cu` / `bench/*.cu` HIP units
   (`cmake/hip_backend.cmake:137-149`) are a second sweep if the warning clean-up should cover them (set `MAYA_BUILD_TESTS=ON`,
   and `TESTS=1` for QFN, which is `build_hip.sh`'s default).
4. **The unused-result class, if it is to be actioned at all.** §3.1 finds no production instances and no compiler warning.
   If the intent is a hygiene sweep (checks added to the diagnostic/test bare calls anyway), that is a style pass the plan
   says to leave listed - confirm before any of the 451 are touched, since most are deliberate.
5. **ggml/llama.cpp on the build host.** §2 needs `LLAMA` (the llama.cpp checkout at `third_party/ggml/VERSION.txt`'s pin).
   On mortar setup has already fetched it; if the build runs elsewhere, point `MAYA_GGML_DIR`/`QFN_GGML_DIR` at it or let
   `FetchContent` pull the pin (`CMakeLists.txt:2222-2229`).

## 8. The manager's GPU / build list (left for the manager, per the run brief)

Nothing here was run on this host; all of it needs mortar (ROCm 7 + the RX 9070 XT, gfx1201):

1. **Build all seven engines for `gfx1201`** (§2.1 root six + §2.2 QFN) into fresh scratch dirs, `MAYA_WERROR=OFF`, and
   capture the logs (`scratch/hip-warnings-gfx1201.log`, `scratch/build-qfn-hip-gfx1201.build.log`).
2. **`gfx1100` configure-only check** (§2.3) - confirms the second validated arch configures clean.
3. **Collect + group the warnings** from those logs per §2.4 (uninitialised from the shipped-flag build; narrowing/shadowing
   from a `-Wconversion`/`-Wshadow` re-run; unused-result from a source scan if that class is actioned).
4. **Fix the real ones, one commit per cause**, HIP-only guards or shared no-ops-on-CUDA fixes, and **re-verify the CUDA side
   is byte-identical in behaviour** (a CUDA build + the CPU parity tests) after the fixes - the verification this host could
   not do.
5. **Re-report counts before/after** the fixes (the plan's §6 ask), from the real logs.
6. On an AMD card, the usual post-build parity/smoke runs (`tools/qfn/build_hip.sh`'s `ctest`, the engine smokes) if the
   fixes touch kernel behaviour - none were made here, so none are owed by this task specifically.

## 9. Hygiene and disclosures

- **No source file changed.** `git status` is clean apart from this report; the tree is byte-identical to the base
  `4795aed28` (v1.3.5-rc6) except for the fast-forward onto that base, which was already the plan's stated base.
- The branch was fast-forwarded from `ec20e9978` to the plan's base `4795aed28` (`git merge --ff-only`, clean - no local
  commits existed on `saguaro/q1-hip-build-warnings` to preserve); this matches the sibling tasks' "fast-forwarded onto the
  plan's base first" convention.
- This report is force-added past the shared `info/exclude` that names `REPORT-*.md` (`git check-ignore -v` shows the generic
  pattern at line 28 and this file's name at line 943; the file was never read directly, only via `git check-ignore`) - the
  house way. Named-path commit of this file only; `PLAN-hip-build-warnings.md` left uncommitted; no `Co-Authored-By` /
  `Claude-Session` / `Assisted-by` lines.
- Scratch evidence (`scratch/hipwarn/*.py`, `*.txt`, the `nvcc` probe) stays untracked under the gitignored `scratch/`.
- No GPU of any kind was used: no CUDA/HIP binary built or run, no engine, no `nvidia-smi`/`rocm-smi`, no model. The only
  compile attempted was a two-line `nvcc` `cudaMalloc`/`cudaMemcpy` probe under `scratch/hipwarn/` to establish nvcc's
  warning behaviour (it emitted no warning for the discarded results - confirming §2.4/§3.1); it was never run.
- `serve/qfn_engine.py` untouched (no `engines/qfn` change; the generated-file rule is not engaged - and this tree has no
  `engines/qfn/serve/server.py` or `tools/saguaro/extract_qfn_engine.py`, the file being its own source).
- Relative paths only; no `cd`/`cd ..`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; nothing outside the worktree
  read, listed or written (the toolchain probes are system-state reads; the shared exclude was touched only through
  `git check-ignore`).