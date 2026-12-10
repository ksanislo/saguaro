# Staying based on upstream: how Saguaro takes Project Maya and Strata changes

> **Policy change (2026-12-05): Saguaro forks from upstream Project Maya at 1.4.0.** The last wholesale intake was upstream
> v1.1.90. From now on each upstream release is triaged (take / port / skip) and the parts that matter for Saguaro's engines and
> hardware are ported by hand onto our own code, with the same exactness checks as our own changes; new upstream model support is
> ported onto Saguaro's shared runtime. The history stays; the rename layer below retires with the 1.4 naming pass.


Goal (until the fork above): Saguaro stayed upstream Project Maya + our changes on top, with our own names (SAGUARO_*,
saguaro-*, Saguaro branding), each upstream release taken in full (the last: v1.1.90). From the fork on, sections 2
and 5 apply to the parts a triage takes, not to whole releases.

## 1. Branches
- `upstream/main` + upstream tags: a read-only mirror (git remote `origin` = mw00/project-maya).
- `main` on GitHub ksanislo/saguaro (the git remote `saguaro` in a working clone) is our main. Releases are tags on
  it (v1.3.1, ...); prereleases are `vX.Y.Z-rcN` tags ([RELEASE-CHECKS.md](RELEASE-CHECKS.md)).
- Our work: one topic branch per change, merged into main (fork-branch-layout rule). The integration branch for a
  release (today saguaro/dev) collects them before main.

## 2. The rename layer (the main source of pointless conflicts)
- Upstream code arrives with upstream names; ours are SAGUARO_* settings, saguaro-* programs, Saguaro branding.
- ONE command applies the layer: `python3 tools/saguaro/rename_upstream.py [--diff] [--paths] [paths...]`
  (tools/test_rename_upstream.py tests it; the table is tools/saguaro/rename_rules.py). It renames, in one
  idempotent pass: the internal names (include/strata, `strata::`, strata_* cmake words, STRATA_X options ->
  maya / MAYA_X, upstream's own v1.1.75 naming), the settings (`MAYA_X`/`STRATA_X` -> `SAGUARO_X` by pattern,
  so a new upstream setting is caught without being listed), the engines' log prefixes ("strata part:",
  "maya-ds4:", "ds4:" -> "saguaro ..."), the program, launcher and artifact names in text (maya.py ->
  saguaro.py, ./maya.sh -> ./saguaro.sh, START-MAYA.bat, maya-nightly*, the saguaro-* temp-dir prefixes,
  `[maya]` -> `[saguaro]`) and the brand words in user-visible docs ("restart Maya", "Maya checks ..." ->
  Saguaro). Inside engines/qfn (the QFN port of Strata), tools/qfn and serve/qfn_engine.py the one
  command runs the union of the two scripts that have always swept them - the settings and the engine-log-prefix
  passes (a new `MAYA_FOO` setting in a qfn source, a new "strata part:" prefix in a qfn engine log, are caught
  without being listed) - and nothing else there: the internal, name and brand families stop before that tree, so
  qfn's sources, its `namespace strata`, its `include/strata` and its CMake project's own STRATA_ options and
  program names deliberately stay. The explicit exceptions stay: credits and upstream URLs, LICENSE texts, vendored
  dirs, history files, the CMake targets' own names (maya, maya-ds4, maya-vision, maya_kernels, maya_mmq,
  -DMAYA_* options), the maya-*.json config file names (a setup writes `saguaro-<model>.json` since 1.2.2, and the generic
  `maya-<model>.json` / `run-maya-<model>.sh` placeholders rename with the family; the concrete maya-*.json names a
  running install points at stay and are found under both names, tools/config_names.py), `maya.` browser keys,
  ds4/hy4 internal names and the
  Maya quant names (Maya-S/M/L/XS/S24). The three earlier scripts (rename_env.py, rename_internal_maya.py,
  rename_log_prefixes.py) keep working; they read the same table, the same skip list and the same exception list.
- An intake uses it on a throwaway branch: check the release tag out -> `rename_upstream.py --paths` for the
  `git mv`s (maya.py, maya.sh, START-MAYA.bat, include/strata/) -> `rename_upstream.py` rewrites the tree ->
  `rename_upstream.py --check` says CHECK OK (it also reports what the exception list keeps, and --diff
  reviews everything before a write). That renamed copy is what gets merged, so the merge shows only REAL
  conflicts (resolved against docs/DIVERGENCE.md). After the merge, `--check` again on the integrated tree:
  a missed name is a tool bug - fixed in the rule table and its tests, never by hand in the tree.
- Optional later: a compatibility map so a user's MAYA_* setting still works (read as SAGUARO_*).

## 3. Divergence register (why we differ)
- docs/DIVERGENCE.md: per engine, each of our modifications - what, why, where (files/functions), its switch, its
  measured gain, and whether upstream could take it. Plus what we DROP from upstream on purpose (the Maya Qwen path:
  its hunks are dropped automatically by path). A conflict is resolved by reading the register, not by guessing.
- Every new topic branch adds its line when merged.

## 4. Keeping our changes easy to carry
- Prefer switch-gated additions in our own files/functions with a small hook in the shared code, over edits inside
  upstream's hot functions. Where we must edit upstream code, keep the edit small and marked (`// saguaro:` comment).
- Changes upstream might want stay as clean topic branches (PR-ready by construction), even though we don't send PRs.

## 5. Cadence
- Each upstream release: a triage within a day or two (take / port / skip, per the policy at the top); what is taken
  passes the gates below and ships in the next Saguaro release.
- Open upstream PRs: a triage pass about weekly (take anything supportable for ANY hardware; inexact ones opt-in or
  KL-checked). Each pass resumes from the last one recorded here: new PRs above its newest number, plus older open
  PRs updated since its snapshot.
- QFN (engines/qfn, our own port of Strata): a sweep of upstream Strata about every two weeks; `docs/DIVERGENCE.md`
  records the last swept Strata commit. Exact gains taken, inexact ones opt-in.

## 6. Gates for every intake
- Build all engines (CUDA sm_75 + the HIP syntax check for gfx1201 / gfx1100); tools + serve test suites = main's pass
  set + new tests.
- Where upstream says "same tokens": T4 SASS / output identity spot check. Where upstream changes answers: KL vs the
  previous release on our T4s (opt-in if it fails our bar). Q8_0 stays exact.
- Smoke every live profile (the T4 box, the AMD box); then it ships in the next Saguaro release.

## 7. Triage log (open upstream PRs)
| Date | Newest PR checked | PR list fetched | PRs | Report |
|---|---|---|---|---|
| 2026-11-24 | #1236 | 2026-11-24 23:38 UTC (16:38 MST) | 143 open | `docs/triage/TRIAGE-upstream-prs-20261124.md` |
| 2026-12-07 | #1608 | 2026-12-07 | 224 open (158 new/updated since 11-24) | `REPORT-up-maya-1207.md` (survey) + `REPORT-up1-upstream-intake-14.md` (up1's audit) |

Next pass, from the last row: `gh pr list -R mw00/project-maya --state open --search "updated:>2026-12-07"`
(new PRs and older ones changed since; a PR merged or closed since arrives with the next release intake).

The 12-07 row is the up-maya-1207 intake survey (453 upstream commits v1.1.90..origin/main and the 224 open PRs, each graded ALREADY-HAVE / NOT-APPLICABLE / PORT / LATER / IDEA with a top-10 PORT-candidate ranking; the qwen4moe engine's 211 commits are under the Project Maya Attribution License 1.0, so IDEA-only and no code crosses). up1's follow-up audit of the 12-05 intake plan's 26 takes (12-09) found 23 already IN the tree, 2 not-applicable / already-have on a different architecture (#1497 session cache, #1466 prompt memo), and the rest (Inkling's AMD kernels bl46/bl47, the CPU-lane self-tuning bl49) already on saguaro/int-135, the pending 1.3.5 integration; re-porting those onto dev would duplicate reviewed code and fight that merge. Both reports are REPORT-* task files, not carried in the tree; per the house rule they drop from the tree at merge and stay recoverable from history, on saguaro/q1-up-maya-1207 and saguaro/q1-up1-upstream-intake-14.
