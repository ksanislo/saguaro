# REVIEW-RESULT - arch14-platform-dup

**VERDICT: MERGE-WITH-NITS**

Docs-only inventory task. The deliverable `docs/design/arch14/arch14-platform-dup.md` (171 lines, committed
`4fba0da0f`) plus `REPORT-arch14-platform-dup.md` (`a972945f8`) satisfy the plan: one new named-path doc,
committed, no code changes, no builds, no GPU runs. The inventory is well-organised and **highly accurate** - of
~85 `file:line` citations I checked, the large majority land exactly on the claimed symbol, and every structural
claim I tested reproduces. The findings below are accuracy nits in illustrative counts and a handful of line
numbers; **none affects the drift analysis or any 1.4 recommendation**, and the one wrong headline number
(cudaHost "252") *understates* the duplication, so the conclusion is if anything stronger than stated. Not
FIX-FIRST.

Reviewed range: `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` = exactly two added files
(`docs/design/arch14/arch14-platform-dup.md`, `REPORT-arch14-platform-dup.md`); nothing else changed.

## Brief checklist

- **Correctness bugs**: N/A in the code sense - no source file is touched by the diff (`git diff --name-status`
  shows only the two added docs). For an inventory doc the correctness axis is citation accuracy; see findings.
- **Behaviour with the feature OFF unchanged (byte-identical paths)**: N/A - no code, no build artefacts, no
  generated file touched. `serve/qfn_engine.py` and `tools/saguaro/extract_qfn_engine.py` are **not** in the diff
  (verified). The doc itself states "No code was changed for this inventory" (arch14-platform-dup.md:6-7), which
  is true.
- **Locks / threads / stdout interleaving**: N/A - no executable code added or changed.
- **Generated file changed only via source + generator**: N/A - `serve/qfn_engine.py` unchanged (not in diff).
- **Tests that really exercise the change**: N/A - the plan is inventory-only and names **no test module**
  ("No code changes, no builds, no GPU runs", PLAN-arch14-platform-dup.md:2). There is no code to test, so I ran
  no tests and no GPU/anything. The report's "Tests run: None ... no test module is named by the plan"
  (REPORT-arch14-platform-dup.md:31-33) is correct and consistent with the plan.
- **No paths outside the repo, no secrets**: clean. Scanned both the doc and the report for absolute/out-of-repo
  paths (`/home`, `/data`, `/opt`, `/Users`, `C:\`, `/tmp`, ...) and secret-like strings (api key, token,
  password, `AKIA...`, `ghp_...`, `sk-...`, PEM headers): **none found**. All citations are repo-relative.
- **Scope / commit hygiene**: each commit touches only its named path (`4fba0da0f` -> the doc only; `a972945f8`
  -> the report only). No attribution lines (Co-Authored-By / Claude-Session / Assisted-by) in either commit
  message or in the files. No stray files.

## What reproduces exactly (sampled, not exhaustive)

These were checked against the tree and are correct, which is why the verdict is not FIX-FIRST:

- The five build-time HIP-VMM CMake probes: `CMakeLists.txt:873-902` (`SAGUARO_GLM_HIP_VMM`), `:1048-1077`
  (`SAGUARO_DS4_HIP_VMM`), `:1238-1267` (`SAGUARO_HY4_HIP_VMM`), `:1498-1528` (`SAGUARO_IK2_HIP_VMM`),
  `:1672-1701` (`SAGUARO_LING_HIP_VMM`) - each range contains the define it is cited for (doc:99, report:39).
- QFN runtime HIP detection (no CMake probe): `engines/qfn/src/core/vmm.cpp:246,323,341` (doc:92, report:40).
- `granule_arena.hpp` open:70 / ensure:115 / release:145 / close:163 / reserve_:175 / unmap_:184 / back_:194 /
  unback_:205 (doc:44); `vmm_grow.hpp` :34/:44/:54/:84/:96 (doc:93); `ds4_elastic.hpp` Pool trio :81/:521/:788
  (doc:90); `hy4_model.cu` kv_reserve_rows:4370 / kv_grow_rows:4458 (doc:94); `mm3_os.hpp` ram_total:76 /
  read_stdin:89 / seek_cur:104 (doc:115); all of `ds4_os.hpp`'s direct-I/O family kDirectAlign:82 ...
  pread_par:221 (doc:59); all sixteen `aux_cpus.hpp` functions (doc:68); all five `give_back.hpp` rules (doc:33);
  the `ds4_os`/`ling_sys` function families (doc:30-32,43,46-51,72-73,77); `ik2_vmm`/`ling_vmm`/`mm3_vmm`
  internals (doc:87-89); the four literal `hip_alloc_step` copies glm_memory.hpp:416 / hy4_elastic.hpp:108 /
  ling_elastic.hpp:29 / ds4_elastic_hip.hpp:21 (doc:98); `mm3_kv_host_growth.hpp` kvh_* (doc:95); every section-F
  reading (commit_growth:31, dedicated_bytes:26, gpu_shared_memory_budget:37/113, total_physical_memory:155/229,
  proc_io_sample:268, env_switch/env_report/saguaro_env, fatal_trace:22/34, idle_gate:22/54-63, host_limits,
  mac_memory, LNGP/host_name) (doc:105-115); `ds4_peer_vmm.hpp` wanted:141 (doc:91); `glm_multi.cu` Vmm:52 /
  vmm_prop:87 / glm_hip_alloc_step:184 (doc:86); `src/platform/direct_file.cpp` now_us:26 / alloc_aligned:31 /
  free_aligned:40 / io_threads:62 + `SAGUARO_IO_THREADS` (doc:57).
- `src/kernels/cpu/pool.cpp` = 576 lines and `engines/qfn/src/kernels/cpu/pool.cpp` = 1502 lines (`wc -l`)
  (doc:75,143). QFN pool's inline Windows half of `name_this_thread` at :1485-1501 (doc:75).
- The PinnedArena twin "9 cudaHost* sites vs 10 in QFN's twin" (doc:36) = the cudaHost *line* counts of
  `src/core/pinned.cu` (9) and `engines/qfn/src/core/pinned.cu` (10). Correct.
- "maya's DirectFile is dead in the main tree - only tests/platform/direct_file_async.cpp uses it" (doc:57,123):
  the only main-tree includers of `maya/platform/direct_file.hpp` are its own `.cpp` and that test; the PLE reader
  uses strata's copy (QFN-only). Correct.
- "serve/ is Python and carries no platform code" (doc:22): `serve/` contains no `.cpp/.cu/.hpp/.cuh/.h`. Correct.
- Engine-map include relations (doc:13-20): ik2 includes `maya/platform/fatal_trace.hpp` only (ik2_main.cu:52);
  hy4 cross-includes `mm3_os.hpp` (hy4_pack.hpp, hy4_main.cpp); `mm3_os.hpp:15` includes `../ds4/ds4_os.hpp`;
  `ling_sys.hpp:5` includes `ds4_os.hpp`. Correct. "strata is a superset" of maya::platform (doc:29, report open
  Q1): strata's additions (lock_resident_ranges, gpu_shared_memory_budget, total_physical_memory, proc_io_sample,
  file_cache_keeps/file_tier_prefers_direct, read_ahead_enabled, advise_willneed, memlock_limit_text) all exist;
  the report appropriately hedges this as an open question rather than asserting it.
- `src/strata_fmt` (doc:22) and the per-engine `*_serve_wire.hpp` headers (doc:171) exist.

## Findings (by severity)

### No HIGH / BLOCKER findings

Nothing in the diff is a correctness bug, a behaviour change, a lock/thread/stdout hazard, a generated-file
violation, or a scope/secrets problem. The deliverable is mergeable as-is.

### MINOR

**M1 - The cudaHost call-site counts do not reproduce (doc:17, doc:37, doc:132-133).**
The doc's headline pin-alloc statistic - "252 call sites between them" (drift item 6, doc:132-133), with the
per-file breakdown `ds4_model.cu (63), hy4_model.cu (74), ik2_main.cu (72), mm3_model.cu (36), ling_model.cu (7)`
(doc:37) and "72 cudaHost* call sites in ik2_main.cu" (doc:17) - is not reproducible under any standard counting
method. Actual comment-aware `cudaHost*` counts in those five files:

| file | doc claims | actual occurrences | actual lines |
| --- | --- | --- | --- |
| src/ds4/ds4_model.cu | 63 | 64 | 40 |
| src/hy4/hy4_model.cu | 74 | 63 | 45 |
| src/ik2/ik2_main.cu | 72 | 135 | 73 |
| src/mm3/mm3_model.cu | 36 | 27 (36 incl. comments) | 14 |
| src/ling/ling_model.cu | 7 | 17 | 9 |
| **sum** | **252** | **~306** | **~181** |

Only `mm3=36` matches (and only if comments are counted); `ds4` is off by one; `hy4` (74 vs ~63), `ik2` (72 vs
~135) and `ling` (7 vs ~17) match neither occurrences nor lines. The *qualitative* claim - "the biggest pin-alloc
duplication: five engines, no shared wrapper", with hundreds of raw calls - is true and in fact **understated**
(~306 occurrences, not 252), so no 1.4 recommendation changes. But "252" and four of the five per-file numbers are
wrong, and they are checkable data in an inventory whose report claims every citation was verified. Suggested
fix: correct the five numbers and the total (or relabel them explicitly as approximate), since drift item 6 leans
on "252" as its headline.

**M2 - address_range.hpp's four primitives are cited to body lines, not signature lines (doc:45, doc:126).**
The doc gives `reserve_range :31, release_range :39, commit_range :48, discard_range :60` (doc:45) and the drift-3
range `address_range.hpp:31-63` (doc:126). The actual signatures are at
`engines/qfn/include/strata/platform/address_range.hpp:25` (reserve_range), `:35` (release_range), `:46`
(commit_range), `:56` (discard_range). The cited lines do fall *inside* the correct function bodies (`:31` is
reserve_range's closing `#endif`, `:39` its `munmap`, `:48` commit's `VirtualAlloc`, `:60` discard's
`madvise(MADV_DONTNEED)`), so a reader lands in the right function - but this departs from the doc's own
signature-line convention used everywhere else, and `:31`/the `31-63` range start on an `#endif`. This is the
"copy-paste twin of granule_arena's primitives" claim (drift item 3), so worth tightening. Suggested fix: cite
25/35/46/56 and the range `25-62`.

**M3 - Six off-by-one / "points just past the symbol" line citations.** All land within or immediately adjacent
to the intended symbol, so none misleads about what/where, but none is exact either:

- `include/maya/platform/direct_file.hpp:24` (doc:57) - `class DirectFile` is at `:23`; `:24` is `public:`.
- `engines/qfn/include/strata/core/gfx12_platform_defaults.hpp:11` (doc:113) - `gfx12_prompt_defaults_on` is at
  `:10`; `:11` is blank.
- `engines/qfn/include/strata/platform/host_limits.hpp:40` (doc:111) - `commit_verdict` is at `:41`.
- `src/mm3/mm3_vmm.hpp:186` (doc:87) - the no-op `struct Range` is at `:187`.
- `engines/qfn/include/strata/core/vmm.hpp:30` (doc:92) - `take_grown_chunk` signature is at `:29`; `:30` is its
  body.
- `engines/qfn/include/strata/platform/thread_name.hpp:29` (doc:76) - the inline `name_this_thread` definition is
  at `:24` (Windows decl `:22`); `:29` is the `#if defined(__linux__)` inside its body.

### NIT / INFO

**N1 - hy4_model.cu "43 VMM call sites" (doc:94) is definition-dependent and not exactly reproducible.** My
counts of `src/hy4/hy4_model.cu`: 36 explicit VMM API-name occurrences (cuMem*/hipMem* reserve/create/map/
set-access/unmap/release), 49 lines containing any `cuMem*`/`hipMem*`, 57 total `cuMem*`/`hipMem*` occurrences
(code-only). "43" sits between these, so it is plausible under some definition but cannot be confirmed. The
qualitative point (VMM inlined in the model `.cu`, no header) holds.

**N2 - The report's verification claim is slightly over-stated (REPORT-arch14-platform-dup.md:32-33).** The report
says "every file:line citation in the doc was checked against the tree before committing." Given M1-M3/N1, that is
not fully accurate: the large majority are exact, but the cudaHost counts and ~six line numbers are off. Noting
this so the manager knows the self-verification was partial, not that the doc is unreliable.

**N3 - "hip_alloc_step x5" is loose (doc:98).** Four literal copies are cited (glm_memory.hpp:416,
hy4_elastic.hpp:108, ling_elastic.hpp:29, ds4_elastic_hip.hpp:21) plus "QFN's chunk step in vmm.cpp"; QFN's is not
literally named `hip_alloc_step`, so "x5" counts four literal + one equivalent. Cosmetic.

## Notes for the manager

- No GPU code was built or changed and no GPU test is implied by this inventory-only task, so there is **nothing
  GPU-side to run**; the report's "GPU tests left to the manager: None" (REPORT-arch14-platform-dup.md:35-40) is
  correct. I ran no test module (the plan names none) and nothing that touches a GPU.
- The five open questions in the report (REPORT:44-62) are genuine 1.4 scoping decisions, not defects; M1-M3 do
  not change any of them.
- If the manager wants the nits fixed before merge, M1 (the cudaHost numbers, especially the "252" headline in
  drift item 6) and M2 (address_range signature lines) are the two worth a quick follow-up commit; M3/N1-N3 are
  cosmetic and safe to defer.