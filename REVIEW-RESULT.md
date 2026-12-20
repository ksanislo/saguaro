# REVIEW-RESULT.md - review of saguaro/q1-p4-split-map-4 (p4-split-map-4, the fourth map pass)

VERDICT: MERGE

The diff under review (`git diff 28355857e62976f730b1fbaf7f67e1ee9ae9b886..HEAD`) is one commit
(5605e2a8f) adding REPORT-p4-split-map-4.md (733 lines) and nothing else - a read-only survey, exactly what
the plan names. No source file, no generated file, no test touched; every plan- and preamble-named check
re-run first-hand here (gen_region_map --check, the CPU build, the HIP syntax check), all rc=0 and matching
the report's recorded results. No correctness finding, no nit against the diff; two INFO notes below (one is
post-pass drift the report could not have covered).

## Findings by severity

### INFO-1 - the recommended base (int-14k) has drifted to a FIX-FIRST review commit after the pass; the manager should know before picking the base (open question 6)

The map's section 5 records int-14k at tip 0517248b3 (CLEAN, R30:629 etc.) and section 11's Q6 recommends
int-14k as the base for the six units 20-25. Since the pass, saguaro/q1-int-14k has moved 0517248b3 ->
d7fb07fc1: that commit adds only BLOCKED.md + REVIEW-RESULT.md (no generate.cpp - verified; int-14k still
carries the same 6 unmerged generate.cpp commits against this base, so every map number built on it holds),
and it is the int-14k integration review: FIX-FIRST on its plan item 7 (the spec-pipe-default-check review
record unverifiable - a manager action, per that commit's own message). The report's tip-drift section
(REPORT-p4-split-map-4.md:386-391) lists the four tips that moved DURING the pass and could not have covered
a drift after it. Not a defect of this diff - the survey was correct when written - but the manager's base
choice for units 20-25 should weigh that the recommended base is now itself under a FIX-FIRST review on a
manager-action item. The report's own disclosure (REPORT-p4-split-map-4.md:704-707, Q6) frames int-14k as
"or its landing", which still covers the case.

### INFO-2 - scope notes: no CUDA build, no test modules, no GPU - all correct for this plan and diff

- The plan names two checks (gen_region_map --check, the CPU build) and no test modules; the report runs
  exactly those plus the preamble's HIP check and says why ctest was not run (REPORT-p4-split-map-4.md:641-642).
  The preamble names a CUDA build only "when the plan names them" - this plan names none, and the diff has no
  code to compile, so there was nothing to run. Verified here: nvcc is not needed and was not invoked.
- All three checks re-run first-hand, CPU-only, in scratch/review-p4map4/: gen_region_map.py --check rc=0
  (the 12 MOVED anchors resolve at their new homes); the `--file` quirk reproduced exactly as the report
  describes (relative --file path -> rc=1, the same 12 anchors MISSING; the `path == DEFAULT_FILE`
  comparison at tools/gen_region_map.py:285 - the report's open question 9 is accurate); the CPU build
  (CUDA OFF / HIP OFF, cache verified) rc=0, 155 targets, zero warnings, zero errors; the HIP syntax check
  run as the preamble writes it: rc=0, "97 of 97 HIP compiles clean for gfx1201".
- No GPU anywhere: no engine, no GPU test binary, no nvidia-smi. The report's section 10 lists the GPU work
  left to the manager (unit 19's G0, units 20-25's G0s, unit 16's pending report/checks, the CUDA sm_75
  builds of units adding src/ files, the 20 CONFLICT decisions) - correct, none run here.

### Clean (verified, file:line)

- Read-only: `git diff 28355857e..HEAD --stat` = 1 file, 733 insertions, the report; `git show 5605e2a8f
  --name-only` = REPORT-p4-split-map-4.md only. No code moves, no edits - the plan's "read-only survey" holds.
- Report facts spot-checked against the tree: generate.cpp = 32,367 lines, `int main` @2796 (REPORT:100-101,
  128-129 exact); the MOVED dict is 12 entries at tools/gen_region_map.py:256-271 with the R20 co-location
  comment (REPORT:146-147, 189 exact); the six unit-branch tips named in section 1 all resolve at the exact
  commits the report cites (947ba007f / f146f7114 / 3fc99a8ec / 9f7a64480 / 8568b6bf3 / bee9be192);
  q1-int-14j = 28355857e is this worktree's base and an ancestor of int-14k (REPORT:66-67's descendant claim
  holds); unit 13's merge d8d7a1556 is an ancestor of saguaro/q1-int-14k (REPORT:28-30 holds).
- Force-add justified: the shared exclude names this exact report (git check-ignore --no-index -v ->
  .git/info/exclude:2037), matching the report's claim (REPORT:106-107); the commit contains only that file.
- Commit hygiene: author Ken Sanislo <ken@intherack.com>, plain message, no Co-Authored-By / Assisted-by /
  session trailers (grep clean); branch saguaro/q1-p4-split-map-4 has no upstream (not pushed); scratch/
  artifacts under scratch/ per the constraint, untracked (the plan commits only the report).
- Sections match ref/REPORT-p4-split-map-3.md's method and section order 1-12 (headings compared); section 7
  gives each of units 20-25 its region(s), target dir under the ARCH units, size, symbols made visible,
  expected conflicts between the six (C1-C7), and the rank rationale; the remaining-lines count is updated
  (section 8: 32,367 -> 31,449 as-if, main() 28,765; ~33-43 further units).
- Behaviour with the feature OFF: vacuously unchanged - no code. Locks/threads/stdout interleaving: no code.
  serve/qfn_engine.py and its generator: untouched. No weakened or changed tests (none touched; the plan names
  no test modules). No secrets; the only paths outside the worktree are the two toolchain trees of the
  preamble's own HIP command, disclosed at REPORT:721-723.

## Plan conformance

The plan (PLAN-p4-split-map-4.md) has no numbered items; each requirement below is a plan clause. All done.

| # | plan requirement | status |
|---|---|---|
| 1 | Base int-14j (saguaro/q1-int-14j = v1.4.0-beta.10, units up to 13) | done - base is 28355857e = int-14j's tip; report section 1 records the base and the unit-13 exception (5605e2a8f) |
| 2 | Units 14-19's diffs read as-if-merged (git diff <their base>..saguaro/q1-p4-unit-N); units 16/19 may still change - record the line numbers taken | done - section 1 (REPORT:31-62) records each branch's tip/state and the R72/R71 line numbers taken at three bases; all six tips verified at this review |
| 3 | Read-only survey, no code moves | done - diff is the report only (verified above) |
| 4 | Same method and sections as ref/REPORT-p4-split-map-3.md: region map of generate.cpp as it stands | done - sections 3-4, headings 1-12 match map-3's |
| 5 | The collision landscape | done - section 5: 83 refs / 58 tips -> 51 active, merge-tree simulation, per-region union at HEAD coords, CONFLICT notes |
| 6 | The NEXT SIX units (20-25) ranked lowest-collision first, each with region(s), target dir under the ARCH units, size, symbols made visible, expected conflicts between the six for parallel runs on one base | done - section 7 + 7.1 (C1-C7) + 7.2 (units 20-25, all five fields each) |
| 7 | Prefer units that finish a target dir (map-3's section 8 count); update the count | done - section 7 updates the counts (conv/ 4-6, mem/ 5-6, sched/ 4-5, ...), discloses that no dir finishes with any six and why (the clean surface is exhausted; the rest is CONFLICT- or device-gated) |
| 8 | Avoid the device-heavy tail unless nothing else is left | done - the six are device-light (dev 1-16, zero `<<<` verified per region); the tail is explicitly successors (section 7's tail + section 6) |
| 9 | Update the remaining-lines count | done - section 8 (main() 29,572 -> 28,765 as-if; ~1,405 by the six; ~27,360 left; ~52-62 units for all of P4 item 1) |
| 10 | Check: gen_region_map --check | done - re-run here: rc=0; the report also reproduces the --file quirk as open question 9 |
| 11 | Check: the CPU build | done - re-run here: configure + build rc=0, 155 targets, zero warnings (CUDA/HIP OFF, cache verified) |
| 12 | REPORT-p4-split-map-4.md, git add -f | done - 5605e2a8f; exclude:2037 verified, force-add was required |
| 13 | Named paths, plain messages, no attribution, no push | done - verified (no trailers, no upstream, named-path add) |
| 14 | Preamble: the HIP syntax check is runnable here, never defer it | done - run first-hand: rc=0, 97/97 clean for gfx1201 |

No required item missing or deferred by the coder; no test changed from answered to refused or any weakened
assertion (no tests touched). GPU tests: none exist for this plan (no code); the GPU work owed to the manager
is listed in the report's section 10 and repeated in INFO-2 above.

Rules checked: none touched - plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are absent from this
worktree and its history (verified: both paths do not exist, as in the two prior reviews), and the diff is
report-only with no code behaviour, so no SPEC rule applies.

This review: REVIEW-RESULT.md written and committed (force-add, exclude:1841 names it); nothing else edited
or committed; all checks CPU-only in scratch/review-p4map4/; no GPU, no engine, no sub-agents, no push,
relative paths only, no cd, no git stash.