# REVIEW-RESULT - arch14-platform-dup (re-review after fixes)

**VERDICT: MERGE**

Docs-only inventory task, re-reviewed after the follow-up fix commits. The deliverable
`docs/design/arch14/arch14-platform-dup.md` plus `REPORT-arch14-platform-dup.md` satisfy the plan
(one new named-path doc, committed, no code changes, no builds, no GPU runs), and **every finding of the
previous review (M1-M3, N1-N3, FIX-REPORT.md:10-101) is fixed and re-verified by me against the tree -
all fix claims reproduce exactly**. No new findings at any severity. Nothing GPU-side is implied; no
tests exist to run (the plan names no test module). Not FIX-FIRST, not even MERGE-WITH-NITS: the
previous nits are gone.

Reviewed range: `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` = 9 commits, 4 added files,
all markdown: `docs/design/arch14/arch14-platform-dup.md` (172 lines), `REPORT-arch14-platform-dup.md`,
`REVIEW-RESULT.md` (previous round), `FIX-REPORT.md`. No source, build, CMake or generated file is in the
diff (`git diff --name-status` shows only these four `A` entries).

## Brief checklist

- **Correctness bugs**: N/A in the code sense - no source file is touched. For an inventory doc the
  correctness axis is citation accuracy; the previous round's inaccuracies are all corrected (see below).
- **Behaviour with the feature OFF unchanged (byte-identical paths)**: N/A - no code, no build artefacts.
  `serve/qfn_engine.py` and `tools/saguaro/extract_qfn_engine.py` are not in the diff (verified).
- **Locks / threads / stdout interleaving**: N/A - no executable code added or changed.
- **Generated file changed only via source + generator**: N/A - `serve/qfn_engine.py` unchanged (not in diff).
- **Tests that really exercise the change**: N/A - the plan is inventory-only ("No code changes, no builds,
  no GPU runs", PLAN-arch14-platform-dup.md:2) and names **no test module**. I ran no test module and
  nothing that touches a GPU; my verification was read-only (grep/sed) plus one CPU-only counting script
  under `scratch/` (git-ignored, .gitignore:22).
- **No paths outside the repo, no secrets**: clean. Scanned all four added files for absolute/out-of-repo
  paths and secret-like strings: the only matches are this review's own description of the scan pattern in
  the previous REVIEW-RESULT.md (now replaced). All citations are repo-relative.
- **Scope / commit hygiene**: clean. Each of the 9 commits touches exactly one file (`git log --name-only`):
  `4fba0da0f` doc, `a972945f8` report, `a9c578072` previous REVIEW-RESULT, then one commit per finding
  (`2ef535f28` M1, `c17985f2a` M2, `bc6dd8d51` M3, `c408f03e6` N1, `bfd805730` N2, `3f94f0f76` N3),
  `49e47e8ca` FIX-REPORT. No attribution lines in any commit message (grep for co-authored/claude/assisted/
  session: zero hits). Single author. `scratch/` helpers referenced by FIX-REPORT.md exist, untracked and
  ignored - nothing stray is committed.

## Fix verification (each previous finding re-checked against the tree)

**M1 - cudaHost counts (FIX-REPORT.md:12-31) - VERIFIED.** I re-counted with my own comment-stripping
script (`scratch/review_count.py`): occurrences (comment-stripped) / lines = ds4_model.cu 64/40,
hy4_model.cu 63/45, ik2_main.cu 135/73, mm3_model.cu 27/14, ling_model.cu 17/9, **sum 306/181** - exactly
the numbers now in the doc (arch14-platform-dup.md:17 "135 cudaHost* occurrences (73 lines)", :37
"64 ... 306 between them", :133-134 drift item 6 "306 comment-stripped occurrences"). The old "252" is
gone everywhere, including the report (REPORT-arch14-platform-dup.md:69). The untouched
"9 cudaHost* sites vs 10 in QFN's twin" (doc:36) is the raw cudaHost *line* count of
`src/core/pinned.cu` (9) vs `engines/qfn/src/core/pinned.cu` (10) - still correct.

**M2 - address_range signature lines (FIX-REPORT.md:33-37) - VERIFIED.** Signatures confirmed at
`engines/qfn/include/strata/platform/address_range.hpp:25` (reserve_range), `:35` (release_range), `:46`
(commit_range), `:56` (discard_range), body closing `:62`; the doc cites 25/35/46/56 (doc:45) and the
drift-3 range `address_range.hpp:25-62` (doc:126).

**M3 - six off-by-one citations (FIX-REPORT.md:39-49) - VERIFIED, all six exact now:**
`include/maya/platform/direct_file.hpp:23` = `class DirectFile {` (doc:57);
`engines/qfn/include/strata/core/gfx12_platform_defaults.hpp:10` = `gfx12_prompt_defaults_on` (doc:113);
`engines/qfn/include/strata/platform/host_limits.hpp:41` = `commit_verdict` (doc:111);
`src/mm3/mm3_vmm.hpp:187` = no-op `struct Range {` (doc:87);
`engines/qfn/include/strata/core/vmm.hpp:29` = `take_grown_chunk` signature (doc:92);
`engines/qfn/include/strata/platform/thread_name.hpp:22` Windows decl / `:24` inline definition (doc:76).

**N1 - hy4 VMM count (FIX-REPORT.md:51-58) - VERIFIED.** My independent comment-stripped count of
`cuMem*`/`hipMem*` in `src/hy4/hy4_model.cu`: **57 occurrences over 49 lines** - exactly what doc:94 now
cites ("57 cuMem*/hipMem* occurrences over 49 lines, comment-stripped"). The unreproducible "43" is gone.

**N2 - report verification claim (FIX-REPORT.md:60-66) - VERIFIED.** REPORT-arch14-platform-dup.md:33-35
now says self-verification was "partial, not exhaustive", names the follow-up review and points at
FIX-REPORT.md; the stale 252 was updated (REPORT:69) and scratch/ usage is noted (REPORT:75-76).

**N3 - hip_alloc_step (FIX-REPORT.md:68-74) - VERIFIED.** Four literal copies confirmed:
`glm_hip_alloc_step` at src/core/glm_memory.hpp:416, `hip_alloc_step` at src/hy4/hy4_elastic.hpp:108,
src/ling/ling_elastic.hpp:29, src/ds4/ds4_elastic_hip.hpp:21; QFN's equivalent is inline at
`engines/qfn/src/core/vmm.cpp:319-321` (2 MiB-floor rounding, not a named function). Doc:98 and drift
item 5 (doc:131) now say exactly that.

## Regression spot-checks (nothing broken by the fix commits)

- `include/maya/core/granule_arena.hpp` reserve_:175 / unmap_:184 / back_:194 / unback_:205 (doc:44).
- CMake HIP-VMM probes still contain their defines: `CMakeLists.txt:873-902` (SAGUARO_GLM_HIP_VMM),
  `:1672-1701` (SAGUARO_LING_HIP_VMM) - the other three verified in the previous round (doc:99, REPORT:41).
- QFN runtime HIP detection at `engines/qfn/src/core/vmm.cpp:246,323,341` (doc:92, REPORT:42).
- `src/kernels/cpu/pool.cpp` = 576 lines, `engines/qfn/src/kernels/cpu/pool.cpp` = 1502 (doc:75,144).
- The previous review's "what reproduces exactly" list (previous REVIEW-RESULT.md:38-73) was not touched
  by any fix commit and I re-sampled a representative subset above; it remains accurate.

## Findings (by severity)

### No HIGH / BLOCKER / MINOR findings

Every previous M1-M3/N1-N3 finding is fixed and verified. The doc's headline statistics (306 comment-
stripped cudaHost* occurrences, 57/49 hy4 VMM, seven VMM wrappers, five CMake probes vs QFN runtime
detection, the twin-pool 576/1502 split) all reproduce under the doc's own stated counting methods.

### NIT / INFO

- FIX-REPORT.md:14,53 cite helper scripts under `scratch/` (e.g. `scratch/count_cudahost.py`); they exist
  but are untracked (scratch/ is git-ignored, .gitignore:22), so they are not reproducible from the repo
  alone. Fine for a throwaway counting aid - the corrected numbers themselves are reproducible (I
  reproduced both independently) - noting only for completeness.
- The report's five open questions (REPORT-arch14-platform-dup.md:44-64) are genuine 1.4 scoping
  decisions, not defects; unchanged by the fixes.

## GPU tests left to the manager

None. No GPU code was built, changed or run anywhere in this branch (the diff is four markdown files),
and the plan explicitly forbids builds and GPU runs. The report's "GPU tests left to the manager: None"
(REPORT-arch14-platform-dup.md:37-42) is correct. I ran no test module (the plan names none) and nothing
that touches a GPU.