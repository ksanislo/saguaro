# REVIEW-RESULT — glm-hip-elastic-700: the HIP elastic zeroing fill runs in the grant's bounded spans, and the fill is bisectable (`SAGUARO_GLM_ELASTIC_ZERO`)

**Verdict: MERGE-WITH-NITS** — the fix is correct, minimal and well-evidenced; no correctness bug
found. Feature-OFF (the CUDA build) is byte-identical, the HIP default keeps the zero-fill's exact
coverage, the change adds no locks/threads/stdout, the generated-file check is moot, and the change's
two pure-function dependencies are pinned by a CPU test I rebuilt and re-ran green. The only findings
are one trivial inaccuracy in the report and three informational notes; none blocks the merge.

## Scope — the brief's range vs the task's work

The brief names `git diff 015264caea..HEAD`. That range carries **725** commits: `015264caea` is
**722** commits behind the plan's named base `28c1305200` (the int-136b / rc1 tip the report and the
failure's error strings live on; `git merge-base 015264caea 28c1305200` = `015264caea`, so it is a
straight ancestor). The 722 commits below `28c1305200` are already-reviewed integration/history — the
report's §6.5 discloses that the worktree was cut from `saguaro/dev` and fast-forwarded to `28c1305200`
before any work. The **task's work is `28c1305200..HEAD`** — three commits, three files:

| commit | file | what |
|---|---|---|
| `976f6a87f1` | `src/core/glm_multi.cu` (+47/-22) | the fix: `vmm_zero_fill()` + the bounded-span fill loop |
| `19d2339f32` | `CHANGELOG.md` (+1) | the 1.3.6 entry |
| `67ff1065f1` | `REPORT-glm-hip-elastic-700.md` (+207) | the record |

This review covers those three commits; every report claim is checked against the tree at HEAD. (This
mirrors the prior reviews' handling of a wide brief range — e.g. `b121348571`, `768a337bd1`.)

## The change, and what I verified (file:line)

**HIP-only containment — feature-OFF is byte-identical.** The whole edit sits inside
`#if defined(MAYA_USE_HIP) && defined(SAGUARO_GLM_HIP_VMM)` (`src/core/glm_multi.cu:156` … `:372`):
`vmm_zero_fill()` (`:208-211`) and the fill loop (`:327-349`) are both inside. The CUDA `vmm_back`
(`:119-142`) is byte-for-byte unchanged and zeroes nothing (no `memset` — create/map/grant only), so
the report's and CHANGELOG's "the CUDA branch is byte for byte unchanged / CUDA's `vmm_back` zeroes
nothing" holds. A CUDA build never sees the new code. ✓

**The fill's coverage is identical to the old single memset.** The old code did one
`hipMemset((char*)base + off, 0, bytes)` + one sync; the new code loops
`glm_vmm_grant_plan(off, bytes, gran)` (`:328`) and memsets each span `g` at `(char*)base + g.off`,
`g.bytes` (`:329`). The planner (`src/core/glm_memory.hpp:460-468`) covers `[off, off+bytes)` exactly
and in order, `g.off = off + done` is an absolute offset (`glm_memory.hpp:466`), and the grant loop
above already uses the same `(char*)base + g.off` (`:296`) — so the offsets agree and the union of the
chunked memsets is exactly `[base+off, base+off+bytes)`, the old range. The coverage invariant is
pinned by `check_vmm_grant_plan` (`tests/glm_memory_test.cpp:226`, called from `main` `:358`), whose
sweep (`:279-292`) asserts contiguous-from-`off`, whole-granule, under-cap spans. ✓

**The switch reads correctly and ships filling.** `vmm_zero_fill()` reads `SAGUARO_GLM_ELASTIC_ZERO`
through `glmfast::glm_env_default_on` (`:209`; `glm_memory.hpp:417-419`): unset ⇒ ON (so the default
start still fills, as before), and the explicit off-words — `""`, any leading `0`, `false`, `off`,
`no`, any case (`include/maya/platform/env_switch.hpp:11-23`) — skip it. Pinned by
`check_elastic_words` (`tests/glm_memory_test.cpp:176`, `:190-196` for `glm_env_default_on`). The
header is reachable: `glm_multi.cu:14` → `glm_fast_state.hpp:12` → `glm_memory.hpp` (the same header
that already supplies `glm_vmm_grant_plan` at `:295`). ✓

**`gran == 0` is unreachable** (the one case where the plan-driven fill would differ from the old
unconditional memset — an empty plan would zero nothing). Both `vmm_granule` callers bail before
`vmm_back`: `el_pool_alloc` (`:484-485`, `if (gran == 0) return nullptr`) and the elastic create
(`:770-774`). And the pre-existing k4b grant loop (`:295`) already treats `gran == 0` as "no grant,"
so the fill stays consistent with the grant. Non-issue. ✓

**Roll-back is correct on a mid-loop fill failure.** A span's `hipMemset` or sync failure calls
`roll_back` (`:333`, `:345`), which unmaps/releases exactly this call's granules (`:251-259`); every
handle of this call is already in `hs` by fill time (the map loop `:260-278` ran first), so a
partially-filled grow rolls back cleanly — the same shape as the pre-fix single-fill failure path. ✓

**No locks, no threads, no stdout.** The change adds a function-local static (`:209`, a thread-safe
magic static, the same idiom as `vmm_debug` `:197-200`) and a device loop; no mutex, no thread, no new
print. The failure path fills the caller's `why` string (`hip_why` `:160-166`), which `ElPool::grow`
prints to **stderr** (`:455`) — pre-existing, single-threaded per grow, no new line interleaving. ✓

**Generated file — moot.** `serve/qfn_engine.py` is untouched (not in the task diff), and the
`engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py` generator pair is **absent from
this tree** (only `serve/qfn_engine.py` exists), so nothing is owed to the generator — the
generated-file check is moot, as in the two prior reviews (`768a337bd1`, `b121348571`). ✓

**Hygiene.** Each commit names only its own files (`git show --stat`: `976f6a87f1` → glm_multi.cu
only; `19d2339f32` → CHANGELOG.md only; `67ff1065f1` → the report only); no attribution trailer lines
on any of the three. The diff adds no absolute paths and no secrets — the code adds no file access at
all; the mortar/ROCm/`build-glm700` paths in the report and CHANGELOG are documentation of the
manager's GPU repro, not code. ✓

## Checks I ran (CPU-only; no GPU, no engine, no ROCm, nothing built for a card)

- **`glm_memory_test` rebuilt and re-run** — the one test that pins the change's two dependencies.
  Built standalone (its own header says "CPU-only policy checks: no HIP/CUDA headers"):
  `g++ -std=c++20 -Wall -Wextra -Iinclude tests/glm_memory_test.cpp -o scratch/glm_memory_test` →
  **rc 0, no warnings**; `./scratch/glm_memory_test` → **rc 0, "GLM memory policy checks passed (CPU
  only)"**. That exercises `check_vmm_grant_plan` (the fill's arithmetic) and `check_elastic_words`
  (the switch's reading). The plan names no test module (it is the GPU repro plan); this is the CPU
  test the report itself names for a belt-and-braces pass (report §4). Run one at a time.
- **Not re-run, taken on trust from the report §4** (and provably unaffected by this diff, which I
  confirmed by reading): the coder's stub syntax check of the HIP block (rc 0 — I cannot do a real
  ROCm build here; the C++ is well-formed because the fill loop reuses the compiling grant loop's
  exact idiom and `glm_env_default_on` is used elsewhere in the tree); `tools/check_hip_compat.py`
  (rc 0 — the diff introduces **no new CUDA name**: only `hipMemset`/`hipDeviceSynchronize`/
  `hipSetDevice`, all already used in this file, plus `glmfast::` C++ helpers, so a CUDA→HIP mapping
  gate cannot change); `tools/check_pre75.py` (rc 0 — the change is **host-side only**, no
  `__device__`/`__global__` code, so the sm_70+ intrinsic guards it walks are untouched).

## Findings (by severity — all LOW/INFO; no correctness defect)

- **LOW-1 (report nit, no code impact).** Report §4 cites the CMake target as `CMakeLists.txt:1783`;
  in this tree `glm_memory_test` is defined at `CMakeLists.txt:2048-2050` (line 1783 is an unrelated
  "HIP on Windows has no hipMemCreate" comment). A stale line reference in the record; the task does
  not touch `CMakeLists.txt`, so it was already 2048 when the report was written. Cosmetic.
- **INFO-1 (coverage).** The fill loop body itself (`:327-349` — the chunked `hipMemset` + per-span
  `hipDeviceSynchronize` + roll-back) has **no direct CPU test**; it is HIP device code and cannot run
  without a card. Its two pure-function dependencies are pinned and I re-ran them green (above), but
  the loop's real verification is the mortar card batch, which no GPU-free test can substitute. This
  is disclosed in the report §4-5 and is inherent to a device-side change, not a gap the coder could
  close on this host.
- **INFO-2 (inherent load-time cost, disclosed).** A large grow — the elastic state's fixed part,
  ~1500 granules backed in ONE `vmm_back` — now does ~47 `hipMemset` + ~47 `hipDeviceSynchronize`
  instead of 1 + 1 (`:328-348`). That is the intended bounded-fill trade (every fill kernel MB-scale,
  a fault caught and named at the span that raised it), stated in the report §2-3 and the CHANGELOG.
  Single-granule grows are unchanged: the expert pool's `ElPool::grow` (`:453`, one granule a call)
  and `seq_grow` still do exactly one fill + one wait, as k4's guard always was.
- **INFO-3 (degenerate edge, unreachable).** Were `vmm_back` ever reached with `gran == 0` and
  `bytes > 0`, the plan-driven fill would zero nothing (empty plan) where the old unconditional
  memset would have zeroed. Both callers bail on `gran == 0` first (`:485`, `:771-774`) and the
  pre-existing grant loop already grants nothing at `gran == 0` (`:295`), so this cannot occur; noted
  only so the next reader does not have to re-derive it.

## Left to the manager (GPU — none run or built here)

This host has no `hipcc`, no `/opt/rocm`, no card and no `third_party/llama.cpp`, so no GPU code was
built or run (as the report states). The manager's steps are the report §5's:

1. The real **gfx1201 HIP build** (`-DMAYA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201 …`) and the
   **CUDA GLM build** (the byte-identical-branch gate) — report §5.1.
2. **Arm 0** — one start at the fix's defaults with `SAGUARO_GLM_VMM_DEBUG=1` under
   `AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1`; three decisive outcomes (loads / a named-span
   refusal / the same layer-4 refusal) — report §5.2.
3. **Arm 1** — the same start with `SAGUARO_GLM_ELASTIC_ZERO=0` to bisect the fill itself — report
   §5.3.
4. If a start loads in any arm: the standing answer/decode checks, a short conversation, and 10 clean
   starts — report §5.4.
5. Optionally re-run the two static gates tree-wide at the merge (`tools/check_hip_compat.py`,
   `tools/check_pre75.py`); both are unaffected by this diff (no new CUDA name, no device code).

`REVIEW-RESULT.md` is the only file written and committed (force-added past the shared `info/exclude`
that names it, the house way); no other file was edited, and nothing else was committed.