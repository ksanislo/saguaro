# REVIEW-RESULT - C3: the 1.2.5 CHANGELOG draft refreshed with dev's merges since c2

Verdict: **MERGE-WITH-NITS**

The diff `624274f03..HEAD` is two commits (`db9bdf6b5` CHANGELOG, `edc435cfe` report):
`CHANGELOG.md | 23 +` and `REPORT-c3-changelog-refresh.md | 87 +`, insertions only. No code, no
`serve/qfn_engine.py` (nothing owed to `tools/saguaro/extract_qfn_engine.py`), no locks, threads or
stdout, no paths outside the repo, no secrets, no Co-Authored-By / Claude-Session / Assisted-by
trailers. All four hunks land inside the 1.2.5 draft (new lines 122, 142, 174, 204; the 1.2.4 section
starts at CHANGELOG.md:268 and is untouched). The plan names no test modules and the change is prose,
so nothing was run here either. Every switch name and number in the five new bullets traces to its
merge message or branch REPORT (details under "Verified"). One merge since c2 has no line and the
report's reason for skipping it is wrong - that is the one finding worth fixing before the draft is
called current.

## Findings

### Medium 1 - the README redesign merge has no line, and the report's coverage claim for it is wrong

REPORT-c3-changelog-refresh.md:48 lists the README redesign (`ed3d1fa61`) under "already covered":
"already the Docs bullet (added by c2)". Both halves of that claim are false:

- The Docs bullet (CHANGELOG.md:242-244) is not c2's. `git log -S 'short front page' -- CHANGELOG.md`
  names `217bed82e` (C1) as its author, and in c2's own diff (`cb401fcf0`) the bullet appears as an
  unchanged context line.
- It describes a different README change: "448 -> 242 lines", walks moved to `docs/USING.md` /
  `docs/TROUBLESHOOTING.md` - the shortening that predates C1 (README was 242 lines at `217bed82e`).
  The redesign merge is a separate, later change: README 291 -> 157 lines, the saguaro banner
  (light/dark), the "Big models. Everyday hardware." front page, measured speeds only, detail moved
  into `docs/MODELS/SETUP/MONITOR/BENCHMARKS` (`git show --stat ed3d1fa61`). It lands after c2
  (21:56 vs 21:11; README at `cb401fcf0` is still 291 lines), so nothing in the draft describes it.

PLAN-c3-changelog-refresh.md:7 skips only test-only, card-test-only and internal tooling merges; a
user-facing front-page change is none of those, so per the plan's one-line-per-merge rule the Docs
subsection (CHANGELOG.md:241) owed it a line - e.g. the front page rebuilt: banner, tagline, our own
measured speeds only, detail moved into docs/MODELS, SETUP, MONITOR, BENCHMARKS. The other 14 merges
are each either given a line or genuinely already covered (checked below), so this is the only gap.

### Low 1 - the report's bullet count

REPORT-c3-changelog-refresh.md:10 says "Four new bullets", but its own list adds five: item 2 is two
Hy4-Flash bullets (CHANGELOG.md:142-145 and 146-149), plus GLM (122-127), Inkling (174-177) and the
Monitor (204-207). "Four additions / five bullets" is what the diff shows (23 insertions).

### Info 1 - the g12 bullet compresses two measures into one sentence

CHANGELOG.md:149: "a 1M start that used to pin 8 GB of host RAM now differs from a 131K one by
73 MiB". The 8 GB is the pinned-host difference (REPORT-g12: 578.6 MiB at 131K vs 8643.0 at 1M,
"pinned RAM differs by 8049.2 MiB") and the 73 MiB is the 131K/1M RSS difference (merge message
"131K/1M RSS diff 73 MiB - was 8 GB"). The sentence follows the merge message's own compression and
reads true either way; no change asked.

### Info 2 - the "about 9%" open question is correctly left alone

REPORT-c3-changelog-refresh.md:81-83 flags CHANGELOG.md:237's "Hy4-Flash decodes about 9% faster on
NVIDIA" (C2 review `00f6a80ce`, Medium 1: the documented #1292 figure is +7.9% on a V100). That is
c2's wording, not a merge since c2, so it is outside this diff's remit; leaving it is right, and the
manager note is the correct route.

## Verified

- **Diff scope**: `git diff --numstat` = 23/0 CHANGELOG.md, 87/0 report; `git log` = exactly the two
  C3 commits. No engine, serve, tools or generated file touched; the generated-file rule is not
  engaged.
- **Hunks inside the 1.2.5 draft**: new lines 122 (new **GLM-5.3-Flash** subsection, between Pascal
  at 108 and Hy4-Flash at 129), 142/146 (Hy4-Flash), 174 (Inkling 2 Mini), 204 (Server, Monitor and
  tools); 1.2.4 (line 268) and every other section untouched.
- **All 15 merges of ref/merges-since-c2.txt accounted for**: five get new lines (g6 `b0d0c6981`,
  g11 `6a0170155`, g12 `624274f03`, p125u `dd31fd072`, the Monitor chain `998bbb4d5`); eight are
  genuinely already bullets - s6 terminal Monitor (CHANGELOG.md:208), s9 per-key priority (192-197),
  s10 desert colours (216-222), s11 QFN `SAGUARO_*` + sm_60/61/70 (114-120), s12 the two console
  bullets (223-233), u84c the Upstream intake (235-239, whose "section below" is the v1.1.79-84
  section at 374) plus the `minimal` 0.1 bullet (180-183), g9 the PAUSE half of the keepread bullet
  (58-62, from C1); two are skipped as tooling - t2 (`tools/card_tests/p40_sweep*`) and t1
  (`park_build.py`), a fair reading of the plan's skip rule. Only the README redesign (Medium 1) is
  mis-shelved.
- **New-bullet facts traced**: `SAGUARO_GLM_ELASTIC` unset = on (src/core/glm_model.cu:1843, :3875
  "on by default since 1.2.5"), the AMD config writes `=0` (saguaro.py:4185, comment "default ON and
  are CUDA-only"), menu reaches 1048576 (g6 report 1.2, saguaro.py CONTEXTS), 0.99x / 0 MiB (g6
  merge message); the bullet stays consistent with the still-open known issue "On AMD (HIP),
  GLM-5.3's latent cache is still pinned whole at load" (CHANGELOG.md:255). Hy4 HIP offer "like
  DeepSeek's and MiniMax's" - saguaro.py:10434 "hy4 was the last NO_ENGINE[\"hip\"] entry"; 9070 XT
  device pick, 445/17.3, 20K+78K reads (g11 merge message). Registration-proof pin where the driver
  refuses the attribute, ROCm VMM for rows and pools, 73 MiB / was 8 GB (g12 merge message +
  REPORT-g12 sections 1a/1b). Whole VMM units, coldest experts demoted, 60K / 299 / 1 GiB (p125u
  merge message; `4ab4bb71a` "moves the coldest slots' bytes to pinned host RAM"). Monitor chain:
  stable-width slots (`ec7a6a166`, `32abf219c`), Now "one layout for 0, 1 or N chats"
  (`ae88fd450`), fixed tables with Prio/Flags (`b95329395`), GPU table + six-tile System strip
  (`cc5b95188`, `7cdd9efd6`), legends + folded disclosures (`2b24c3b52`, `6177e5bf2`), H/N/L badge
  as the three-way control (`5af2c37d5`).
- **Plan's must-includes present**: terminal Monitor named `./saguaro.sh monitor` with no `saguaro
  top` / `.sh top` / `` `top` `` anywhere in lines 22-267 (grep); P40 sm_61 switches off by default
  (109-113); the Maya v1.1.79-84 intake line + headline items (235-239); Hy4-on-AMD with 445/17.3 on
  the RX 9070 XT, Inkling growth, GLM 1M elastic, per-key priority, console colours - all present.
  Speeds quoted (445/17.3, 0.99x, 73 MiB, 299, 1 GiB) are our own mortar measurements named in the
  merge messages; no mangonel-hardware notes added.
- **Hygiene**: no absolute paths, secrets or key material in the diff (the only `token` hits are
  "78K-token"); no trailers in either commit message.
