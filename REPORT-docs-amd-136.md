# REPORT - docs-amd-136

**Task (PLAN-docs-amd-136.md):** from CARD-BATCHES.md take every 1.3.6 entry that touches AMD/HIP (ik3 Inkling 64K
on the 9070 XT, ik2-hip-moe-combine, hip-arch-select-audit's DS4 gfx list, glm-mortar-slowload's single-node
registered tier + start heartbeat, hip-build-warnings, ple-auto-hip-lowram) and update docs/AMD_SAGUARO.md
(+ TROUBLESHOOTING where a user symptom changes): what a user sees, switch names + defaults. No task names in the
docs. Commit named paths. Base: the worktree's branch `saguaro/q1-docs-amd-136` at `39e2655b4` (dev, 1.3.6-dev, on
top of the 1.3.5 merge - the plan's named base `saguaro/release/1.3.5` is in this branch's history through
`dca94ee62`). Docs only; no code, no GPU, no build, no test module (the plan names none).

**CARD-BATCHES.md was not readable and has no copy here.** The plan points at
`/data/llm/logs/opencode-dev/plans/q1/CARD-BATCHES.md` - outside the worktree, which this run must never read - and
the file has no copy in the worktree or in any git history (the pickaxe and `git log --all` are empty; the
rc135-cardplan, INT-136-LIST and c136-changelog-draft reports record the same finding, and two of their reviews
re-verified it). The substitution, disclosed up front: the plan itself enumerates the six AMD/HIP entries, so the
entry set was taken from the plan's own list and reconstructed from the in-repo sources - each named branch's own
commits, reports and reviews, read from git history (all six branches exist locally:
`saguaro/q1-glm-mortar-slowload`, `saguaro/q1-hip-arch-select-audit`, `saguaro/q1-ik2-hip-moe-combine`,
`saguaro/q1-hip-build-warnings`, `saguaro/q1-ple-auto-hip-lowram`, and the ik3 work merged at `970e24439`).

## What changed, per entry

### glm-mortar-slowload - single-node registered tier + start heartbeat -> documented

The user-visible facts, from the branch's own commits (`c11adb414` heartbeat, `eec44daf5` tier gate, `89efb0a05`
CHANGELOG lines) and its review (`2f5a77cf7`) + the nits pass (`f0449fc65`):

- On AMD's Linux the GLM RAM tier now pins through the registered path (mmap, fault-in, `cudaHostRegister`) on
  single-node machines too; 2+ NUMA nodes registered as always; NVIDIA builds byte-identical; `SAGUARO_GLM_NUMA=0`
  still refuses; a refused registration falls back to the allocator as before. The reason a user sees: the
  allocator's pages (`hipHostMalloc` under the shim) count against TTM's page limit (half the RAM by default) and
  swap past it - measured on the 91 GB RX 9070 XT box, a 69 GB tier swapping at 100-400 MB/s, the start never
  becoming ready. The registered path's log line says `arena pin ... cudaHostRegister` (glm_fast_path.cu:751/:834).
- The start's two quietest stretches (backing the expert pool, pinning the RAM tier) narrate themselves every
  `SAGUARO_GLM_START_HEARTBEAT_S` seconds (default 20, `0` off): `glm fast: CUDA0 <what> - still running (N s)`;
  silent when the stretch finishes first, so a normal start's log is unchanged.

Written into docs/AMD_SAGUARO.md's GLM-5.3-Flash-on-AMD section (two paragraphs after the RAM-tier sizing
paragraph) in commit `219efc6f5`, and into docs/TROUBLESHOOTING.md as the symptom entry "GLM's start on AMD goes
quiet for minutes after the expert profile's line" in `f5fd59dc7`. The review's I1 note (the registered path is NEW
on 2+ node HIP hosts too, the attribute check being HIP-only) is covered by the "hosts of two or more NUMA nodes
registered as always ... NVIDIA builds are unchanged" wording without the internal detail. The nits pass's SETTINGS.md
row for `SAGUARO_GLM_NUMA` is out of this plan's scope (AMD_SAGUARO.md + TROUBLESHOOTING only) and lives on
`saguaro/q1-glm-mortar-slowload` already.

### ik3 (Inkling 64K on the 9070 XT) -> documented

The fix is in this tree and shipped in 1.3.3 (`970e24439`, an ancestor of tag v1.3.3; CHANGELOG.md:118 under the
1.3.3 section); the 1.3.6 card batch entry is the 9070 XT card run, which passed (the ik3 report: p64k rc 0, a
65,024-token read at 634 tok/s; needle n64k rc 0; 0.33 GiB free after the grow, the tier giving 0.75 GiB against
the crash run's 0.44). The user-visible facts, verified against the tree (src/ik2/ik2_plan.hpp:76-94,
src/ik2/ik2_main.cu:680-693): the K/V grow keeps the BLAS first-use slack (`kKvGrowRoom` 64 MiB +
`kBlasFallbackSlack` 128 MiB = 192 MiB) plus, on HIP, the prompt chunk's AMD grouped expert rows
(`rdna_moe_bytes`), where it kept a flat 64 MiB; the hipBLASLt workspace is reserved before the free figure is
read; a tier that cannot free the floor fails the request with the existing message instead of crashing.

Written into docs/AMD_SAGUARO.md's Inkling 2 Mini section ("A 64K context runs on a 16 GB card too (since 1.3.3)
...") in commit `f693c1d05`. No TROUBLESHOOTING entry: the old symptom (a crash after a 64K grow) is gone and the
new failure mode is already covered by the existing "The card is too small for the context you picked" entry's
fail-with-a-message shape.

### hip-arch-select-audit (the DS4 gfx list) -> documented

The fix (`e8ffe319f`, on `saguaro/q1-hip-arch-select-audit`, not merged into this branch): `tc_ok()` in
src/ds4/ds4_iq.cu and its saguaro-hy4 twin gated the tensor-core `set_tc_kernel` on the `gfx11` / `gfx12`
gcnArchName prefix while that kernel's device pass is `__builtin_trap()` outside the exact DS4_ROCWMMA list
(gfx1100/1101/1102/1150/1151/1200/1201), so a `gfx1103` / `gfx1152` card on a hand-set mixed-WMMA build launched
the trap; now the exact list, the F32 `set_kernel` fallback, one line saying why. The audit's other verdicts (the
build side, the QFN / ik2 startup guards, every per-kernel guard) found no further wrong-pick path - the audit is
a report, nothing else changed.

Written into docs/AMD_SAGUARO.md's DeepSeek-V4.1-Flash-on-AMD section (the exact-list pick, the gfx1103 / gfx1152
F32 fallback, the Hy4 twin, and the Qwen3.8 / Flash-Next + Inkling 2 startup refusal `this build has no kernels
for ...` - verified against src/ik2/ik2_main.cu:11116) in commit `874a0ef17`, and into docs/TROUBLESHOOTING.md as
"DeepSeek or Hy4 dies at the first prompt on a `gfx1103` / `gfx1152` card" in `f5fd59dc7`.

### ik2-hip-moe-combine -> nothing to document (no user-visible change)

Test-only: the `moe_rows_combine` check's tolerance now scales with the outputs' largest sum of |wtr * y|
(`7457e759e`, tests/ik2_kernels_test.cu, under `#ifdef MAYA_USE_HIP`) and the test joins ctest's list in the
CUDA / HIP section (`b101501b0`, CMakeLists.txt). The review (`4465bd798`) verified the engine binary is
byte-identical by construction (no src/ik2 file, no compile flag). The kernel was right; the check was wrong.
A user sees nothing: no switch, no default, no symptom change. No doc edit.

### hip-build-warnings -> nothing to document (no change at all)

Report-only: the branch (`895bc4c86` + review `0d102c84b`) changed no source file - the tree is byte-identical to
its base; the HIP build and warning collection could not run on the host (no ROCm, no AMD GPU) and the census /
recipe are recorded in the report, the fix step handed to the manager's mortar build by design. No user-visible
change. No doc edit.

### ple-auto-hip-lowram -> nothing to document (no behaviour change)

Audit-only: the question was whether `--ple-io auto` counts the expert RAM correctly on AMD low-RAM boxes; the
answer is yes - the HIP build is the same tree under the cuda->hip shim, the accounting is platform-agnostic, and
the stock config's arena is counted by `expert_tier_want`'s arena arm. The branch's only code is a CPU test block
(`7fcefd954`, engines/qfn/src/core/ple_auto_test.cpp +40, a 32 GB AMD box regression guard; review `83bbd8cb9`).
The audit's HIP-specific finding (the resident complement's `hipHostMalloc` pages count against TTM's limit - a
residency/SPEED matter, the same shape as the GLM tier fix documented above) is already covered by the GLM
section's new paragraphs for the engine it concerns (GLM); for QFN it is a future speed candidate, not a user
symptom. `--ple-io auto` itself is documented from 1.3.5 (CHANGELOG) and needs no AMD-page change. No doc edit.

## Files changed

- docs/AMD_SAGUARO.md - three commits: `219efc6f5` (GLM: registered tier + heartbeat), `f693c1d05` (Inkling: 64K
  on a 16 GB card), `874a0ef17` (DeepSeek/Hy4: the exact WMMA list).
- docs/TROUBLESHOOTING.md - `f5fd59dc7` (the two symptom entries; amended once for a wording fix before any push -
  the swap-rate sentence).
- REPORT-docs-amd-136.md - this file, force-added past the shared exclude that names it (`.git/info/exclude:945`,
  the house way). PLAN-docs-amd-136.md left uncommitted (exclude `:944`).

No task or host names in the docs (the machine is "an RX 9070 XT box with 91 GB of RAM", as the docs already name
machines); no absolute paths; no secrets. serve/qfn_engine.py untouched; nothing generated.

## Tests run and their results

None - the plan names no test module and the change is docs-only; per the run rules no module was run. Checks done
by reading instead:

- tools/test_docs_new_engines.py's AMD assertion (`"16-23 GB RDNA 3 / 4"` must stay in AMD_SAGUARO.md) - the
  string is untouched (verified, count 1); its link-resolution regex sees only same-directory relative links in my
  additions (`AMD_SAGUARO.md`, matching the file's existing `[AMD_SAGUARO.md](AMD_SAGUARO.md)` links in
  TROUBLESHOOTING.md), both targets exist. Not run (the plan names no module); noted for the manager if the docs
  suite is re-run.
- The four commits' diffs re-read end to end (git diff 39e2655b4..HEAD -- docs/): wording, switch names and
  defaults exact against the branch commits cited above.

## GPU tests left to the manager (none run here)

Carried from the branches' own reports/reviews, verified sensible:

1. glm-mortar-slowload (`2f5a77cf7`'s list): the HIP build; the mortar A/B re-run (the heartbeat lines localise any
   slow stretch; the tier's `arena pin ... cudaHostRegister` line proves the registered path; the start reaches
   ready); the 2+ node AMD / single-node NVIDIA / Windows regressions - with the I1 note that the registered path
   on 2+ node HIP hosts is NEW, not unchanged; the optional `SAGUARO_GLM_START_HEARTBEAT_S=0` A/B; and the not-run
   CPU modules (ctest, glm_pack_test / glm_model_test, the serve load-progress modules).
2. hip-arch-select-audit (`71dd4ff54` §6): `tools/hip_syntax_check.py` on src/ds4/ds4_iq.cu and src/hy4/ds4/ds4_iq.cu
   for gfx1201 + gfx1100 on mortar (no runs), and the merge-target confirmation - the branch sits on the dev line,
   the two edited files are byte-identical on release/1.3.5, so `git cherry-pick e8ffe319f` lands it cleanly.
3. ik2-hip-moe-combine (`4465bd798`'s list): the mortar (gfx1201) HIP build with -DMAYA_BUILD_TESTS=ON and an
   ik2_kernels_test run (expect all passed, both combine types; `ctest -N -R ik2` listing it), the greedy A/B on
   mortar's Inkling config as the regression witness (engine byte-identical, answers identical by construction),
   and an optional CUDA-card run of the now-registered test.
4. ik3: none outstanding - the mortar card proof already passed at these commits (the report's p64k / needle
   figures); an optional re-run as a witness only.
5. ple-auto-hip-lowram (`83bbd8cb9`'s list): the HIP build + binary on a low-RAM AMD box (stock config: the
   decision line counts the arena, picks direct, starts without an OOM; the `--resident-budget-gib 8` shape), the
   TTM witness (speed only), the APU/UMA cache observation, and ple_auto_test in the tests-on tree.
6. hip-build-warnings: the plan's fix step is the manager's mortar HIP build by design (the host had no ROCm);
   the report's §2 recipe names the targets, flags and scripts.

## Open questions

1. The substitution above: the entry set came from the plan's own enumeration plus the branches' in-repo records,
   not from CARD-BATCHES.md itself. If the file surfaces with entries beyond the six named, the AMD docs pass needs
   one more look.
2. Three of the four documented fixes (the GLM tier + heartbeat, the DS4 gfx list) and the ik2 test work live on
   unmerged branches; the docs state them as 1.3.6 behaviour (the plan's target and the card batches' release). If
   a branch does not land in 1.3.6, the matching doc paragraphs (and the TROUBLESHOOTING entries) must be revisited
   before the release notes go out. The ik3 paragraph is safe either way - it shipped in 1.3.3.
3. `SAGUARO_GLM_START_HEARTBEAT_S` has no row in docs/SETTINGS.md (the glm-mortar-slowload review records that as
   correct - not in ENGINE_CHECKED, the dev-switch exemption applies); this plan's scope (AMD_SAGUARO.md +
   TROUBLESHOOTING) leaves it rowless there too. A future settings pass may want a row.
4. The audit's gfx1103 policy split stands: QFN's `gfx_arch_is_gfx11_wmma` includes gfx1103 while DS4's
   DS4_ROCWMMA and hip_backend.cmake's WMMA list exclude it. Both are internally consistent; the docs now say
   plainly that a gfx1103 / gfx1152 card runs the F32 path on DeepSeek / Hy4. Whether DS4's rocWMMA kernels in
   fact support gfx1103 (a perf win to add it) needs the silicon / rocWMMA support matrix - not a docs matter.
5. The "91 GB RX 9070 XT box" figure: the GLM branch's own reports say 96 GB of RAM for the same box in one place
   and 91 GB in another (the DS4 section of AMD_SAGUARO.md says 91 GB); the doc text follows the swap measurement's
   own source (the 89efb0a05 CHANGELOG line: "the 91 GB RX 9070 XT box"). Worth a consistency look in a future
   docs pass, not owed here.

## Hygiene

Docs-only; four named-path commits (one per step, plus the report), single author, zero attribution lines; PLAN
uncommitted per the shared exclude; REPORT force-added past the exclude naming it (the house way); scratch/ unused
(the run needed no temp files); nothing outside the worktree read, listed or written (CARD-BATCHES.md's path was
named by the plan and not followed); relative paths only; no cd, no git stash, no pkill -f / pgrep -f; no
sub-agents; no GPU of any kind - no CUDA/HIP test binary, no engine, no nvidia-smi / rocm-smi; nothing built; no
test module run (the plan names none); serve/qfn_engine.py untouched and no regeneration owed.