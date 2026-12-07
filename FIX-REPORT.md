# FIX-REPORT - arch14-platform-dup (review follow-up)

Input: `REVIEW-RESULT.md` (verdict MERGE-WITH-NITS) reviewing `docs/design/arch14/arch14-platform-dup.md`
against `PLAN-arch14-platform-dup.md`.

**No FIX-FIRST findings existed** (the review states "No HIGH / BLOCKER findings"; verdict MERGE-WITH-NITS).
All MINOR findings (M1-M3) and all NITs (N1-N3) were cheap doc-only fixes and have been fixed, one commit
each. The deliverable remains docs-only: no source file, no build, no generated file, no test module touched.

## Finding -> what changed

### M1 - cudaHost call-site counts did not reproduce (doc:17, doc:37, doc:132-133) - FIXED, commit 2ef535f28

Re-counted myself with a comment-stripping script (`scratch/count_cudahost.py`; output in
`scratch/m1-cudahost-comment-aware.txt`); my numbers match the review's exactly:

| file | doc claimed | actual occurrences (comment-stripped) | actual lines |
| --- | --- | --- | --- |
| src/ds4/ds4_model.cu | 63 | 64 | 40 |
| src/hy4/hy4_model.cu | 74 | 63 | 45 |
| src/ik2/ik2_main.cu | 72 | 135 | 73 |
| src/mm3/mm3_model.cu | 36 | 27 | 14 |
| src/ling/ling_model.cu | 7 | 17 | 9 |
| sum | 252 | 306 | 181 |

Changes: engine-map row now reads "135 `cudaHost*` occurrences (73 lines) in `ik2_main.cu`"; the section-A row
now lists 64/63/135/27/17 with "comment-stripped occurrences" and "306 between them"; drift item 6's headline
"252 call sites" is now "306 comment-stripped occurrences". The qualitative claim (biggest pin-alloc
duplication, no wrapper) is unchanged and, as the review notes, now states the duplication as larger than
before. The unrelated "9 cudaHost* sites vs 10 in QFN's twin" (src/core/pinned.cu line counts) was verified
correct by the review and left as-is.

### M2 - address_range.hpp primitives cited to body lines (doc:45, doc:126) - FIXED, commit c17985f2a

Verified signatures in `engines/qfn/include/strata/platform/address_range.hpp`: `reserve_range` :25,
`release_range` :35, `commit_range` :46, `discard_range` :56 (discard_range's body closes at :62). The
section-B row now cites 25/35/46/56, and drift item 3's range is now `address_range.hpp:25-62` (was 31-63).

### M3 - six off-by-one line citations (doc:57, :76, :87, :92, :111, :113) - FIXED, commit bc6dd8d51

All six re-verified against the tree before editing:

- `include/maya/platform/direct_file.hpp` `class DirectFile` :24 -> **:23** (doc:57).
- `engines/qfn/include/strata/core/gfx12_platform_defaults.hpp` `gfx12_prompt_defaults_on` :11 -> **:10** (doc:113).
- `engines/qfn/include/strata/platform/host_limits.hpp` `commit_verdict` :40 -> **:41** (doc:111).
- `src/mm3/mm3_vmm.hpp` no-op `struct Range` :186 -> **:187** (doc:87).
- `engines/qfn/include/strata/core/vmm.hpp` `take_grown_chunk` signature :30 -> **:29** (doc:92).
- `engines/qfn/include/strata/platform/thread_name.hpp` :29 -> **:22 (Windows decl), :24 (inline definition)**
  (doc:76), so both halves of the symbol are cited.

### N1 - hy4 "43 VMM call sites" definition-dependent (doc:94) - FIXED, commit c408f03e6

Re-counted with `scratch/count_hy4_vmm.py` (output `scratch/n1-hy4-vmm.txt`): comment-stripped
`cuMem*`/`hipMem*` occurrences = **57** over **49** lines in `src/hy4/hy4_model.cu` (the review's 49/57; its
"36 explicit API-name occurrences" differs slightly from my 32 depending on which API names count, another
reason the old "43" was unreproducible). The doc now cites the reproducible pair "57 cuMem*/hipMem*
occurrences over 49 lines, comment-stripped". The qualitative point (VMM inline in the model .cu, no header)
is unchanged.

### N2 - report's verification claim over-stated (REPORT:32-33) - FIXED, commit bfd805730

"every file:line citation in the doc was checked against the tree before committing" reworded to: the large
majority were checked, self-verification was partial not exhaustive, a follow-up review found a handful of
inaccurate counts/line numbers, all since fixed (pointing at this report). Also updated the report's stale
"252 raw cudaHost* call sites" to the corrected 306, and noted that scratch/ was used by the follow-up fixes
(it was not needed for the original task).

### N3 - "hip_alloc_step x5" loose (doc:98, drift item 5) - FIXED, commit 3f94f0f76

Verified: four literal copies (`glm_hip_alloc_step` at src/core/glm_memory.hpp:416, `hip_alloc_step` at
src/hy4/hy4_elastic.hpp:108, src/ling/ling_elastic.hpp:29, src/ds4/ds4_elastic_hip.hpp:21) and QFN's
equivalent is NOT a named function - the 2 MiB-floor rounding is inline in
`engines/qfn/src/core/vmm.cpp:319-321`. Doc row and drift item 5 now say "x4 literal copies + QFN's inline
equivalent (vmm.cpp:319-321)".

## Not fixed / not applicable

- No FIX-FIRST findings existed, so nothing was skipped for cost reasons.
- The review's "What reproduces exactly" list needed no changes (verified correct by the reviewer).
- The report's five open questions are 1.4 scoping decisions, not defects; untouched (the review agrees).

## Tests run

None - the plan is inventory-only and names no test module; these fixes touch only two markdown files.
Verification was read-only: grep/sed against the cited sources plus two throwaway comment-stripping counting
scripts under `scratch/` (CPU-only, no GPU, no builds).

## GPU tests left to the manager

None. No GPU code was built, changed, or run; nothing in this branch implies a GPU test (the review's
"Notes for the manager" confirms: "there is nothing GPU-side to run").

## Commits (this follow-up)

1. `2ef535f28` - M1: cudaHost counts corrected (doc).
2. `c17985f2a` - M2: address_range.hpp signature lines (doc).
3. `bc6dd8d51` - M3: six off-by-one line citations (doc).
4. `c408f03e6` - N1: hy4 VMM count made reproducible (doc).
5. `bfd805730` - N2: report verification claim + stale 252 (report).
6. `3f94f0f76` - N3: hip_alloc_step x4 + equivalent (doc).
7. (this report) - FIX-REPORT.md.

Each commit touches only its named path; no attribution lines; scratch/ helpers stay untracked under
`scratch/`.