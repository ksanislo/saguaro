# REVIEW-RESULT-up1-upstream-intake-14

**VERDICT: MERGE-WITH-NITS** — the diff under review (`git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD`)
is one commit, e8360bc20, adding one file: REPORT-up1-upstream-intake-14.md (175 lines), the audit of the plan's
26/28 intake items. No code changed, so the correctness / feature-OFF byte-identity / lock / thread / stdout /
generated-file checks are vacuously satisfied (`git diff --name-only ec20e9978..HEAD` lists only the report;
serve/qfn_engine.py and engines/qfn/serve/server.py are untouched — 0 files). Every substantive claim in the
report that is checkable inside this worktree checked out; the four nits below are prose-precision issues in the
report's own summary lines, none touching code or a disposition.

## What I verified (all read-only, CPU-only, inside the worktree)

**Diff scope.** `git diff --stat ec20e9978..HEAD`: 1 file, 175 insertions, REPORT-up1-upstream-intake-14.md only.
Working tree clean; the report commit carries no Co-Authored-By / Claude-Session / Assisted-by lines (grep of the
raw message: 0). PLAN-up1-upstream-intake-14.md is untracked as the report claims (`git ls-files`: 0 matches).

**Ancestry.** All 55 commits the report cites as landings ("IN") are ancestors of HEAD
(`git merge-base --is-ancestor` per commit; the list is in scratch/review-up1/ancestry.txt). The three exceptions
are exactly where the report puts them: 3b2e6115b is the quoted PR-eval trail record on `saguaro/q1-pr-eval-2`
(quoted text matches verbatim), and e058597d7 / e91184597 / b441d3e88 are on `saguaro/int-135` as §4 claims.
Commit subject lines match the report's descriptions for every citation I pulled (18 fix-side + 10 upstream-side,
including 743a4c09c, daa55ac72, 7cb3a7b26, d51ccda49, 908a7698a, a86711b12, 3d19b5efc, eb1d2c429, 6c6908be0).

**Cited landing sites (file:line).** Every one I checked is where the report says:

- serve/server.py:4257 `render_ids` — stateless per request, `mark_literals` computed inline, no memo state;
  :964-965 `THINK_TINY_LIMIT = 1024`; :7500-7509 the ink_close reserve block; :981-984 SAGUARO_LATE_CLOSE on by
  default.
- src/ik2/ik2_main.cu:16158-16169 (`reach`), :16203 (`unpark(j, fork ? r_best : -1)`), :14991-14993 (unpark's
  contract), :15577-15591 (bl16 `slot_head_join` read-back); src/ik2/ik2_convs.hpp:87 (`Conv::points`).
- src/core/glm_window.cu:1651-1653 — the one `getenv("SAGUARO_GLM_WIN_PROV")` in the file (the file's other 22
  getenvs are other switches; the report's "(the one getenv)" reads as "the one place this env is read", which is
  true: 2 occurrences total = the comment at :1651 + the getenv at :1653).
- docs/SETTINGS.md:179 (PRESTAGE_PROP off), :215 (WIN_PROV on), :227 (WIN_FUSE_COMBINE on, "bit for bit the
  same"), :236-237 (DFLASH_FUSED/GRAPH on), :1003 (DS4_PIPE off), :1031 (READER_PIN on); :299-300 (HY4_RMS_SPLIT /
  HY4_HC_SPLIT on).
- docs/UPSTREAM.md:3-6 — the 1.4.0 hard-fork / per-release-triage / rename-layer-retirement policy block the plan
  asked for, present.
- CMakeLists.txt:591-595 (hy4_tp_summer_test, HY4_TP_HOST_ONLY), :491-493 (ds4_pipe_sched_test), :969-972
  (glm_cal_test); .github/workflows/tests.yml:58-59 (glm_verify_commit_test) and :93-96 (hy4_tp_summer_test,
  "CPU only"); the #1306 test at serve/test_server.py:3658; GlmLateClose at serve/test_server.py:4388;
  src/core/glm_dflash.cu:24 includes maya/core/glm_verify_commit.hpp; all seven cited test/header files exist.
- bl51's GPU-less-box FATAL_ERROR is in the tree at CMakeLists.txt:262. bl52's "five setup writers" = the five
  `vision_entry(` call sites in saguaro.py (:5417, :10693, :11365, :11788, :12988), with the not-a-card-this-PC-has
  refusal at :5185.

**Negative claims (the "not on dev / not applicable" dispositions).** All hold:

- No `Stash` / `stash_find` / `stash_take` / `IK2_SESSION_CACHE_GB` in src/ik2/ik2_main.cu (grep: 0) — the #1497
  "the deferred #1130 cache is not here" premise is true; and the u85 deferral is real: REPORT-u85-merge.md at
  2930f7d3e carries "## Upstream changes set aside (for 1.2.6)" listing the session cache, and the peer-direct ring
  was later taken (SAGUARO_IK2_PEER_DIRECT_SIGNAL: 2 hits in ik2_main.cu today).
- No `PromptMemo` / `LiteralMemo` / `prompt_memo` in any .py in the tree — the #1466 "no landing site" claim is
  true, and I read the actual upstream fix (743a4c09c: swaps the `_prompt_memo`/`_lit_memo` assignments in
  `Service.render_ids`, +33-line test): the bug it fixes has no counterpart in our stateless render_ids. N/A sound.
- No RDNA_PF / RDNA_IQ / RDNA_NV / LANE_TUNE symbols in any dev code file (.cu/.hpp/.inc/.cuh/.cpp/.py/.md — the
  only match anywhere is the report itself), and no ik2_rdna_iq/rg/at/pf.inc on dev. dev's src/ik2/ik2_rdna.inc is
  the pre-existing upstream-v1.1.74-era file (no IQ1_S/IQ2_XXS, 0 hits); the bl46/47/49 artifacts
  (ik2_rdna_iq.inc, ik2_rdna_pf.inc, ik2_rdna_rg.inc, ik2_rdna_at.inc, ik2_lane_tune.hpp, RDNA_NV) exist only on
  `saguaro/int-135` (`git ls-tree`, `git grep saguaro/int-135`). int-135 contains the base ec20e9978 and is 142
  commits ahead of it — as §4 says.
- #1397: eb1d2c429 (2026-11-22, before the 12-05 plan) carries the quoted rule in its body ("a tiny max_tokens
  with thinking on ..."); the tree's THINK_TINY_LIMIT/ink_close sites are as cited; upstream 908a7698a (2026-12-03)
  is the same rule arriving independently, as the report says.

**Upstream-object and survey claims.** origin/main = 0131599a9 ✓; aad6b12c5 is tag v1.1.90 ✓;
`aad6b12c5..origin/main` = 453 commits ✓; every upstream commit the report `git show`-ed exists in this repo's
object store (743a4c09c, daa55ac72, f16e5fbb2, 1ecc6bb4b, 13442e6a7, 7cb3a7b26, d51ccda49, 908a7698a). The audit's
scratch evidence is genuine: scratch/up1/daa55ac72.diff is byte-identical to `git show daa55ac72`, and
scratch/up1/survey-1207.md is there; scratch/ is gitignored (.gitignore:22). REPORT-up-maya-1207.md and
REPORT-u85-merge.md are absent from the tree (dropped at merge per the house rule) and recoverable at 0b342dd8e /
2930f7d3e as claimed. daa55ac72's description ("keeps up to 16 earlier snapshots", Stash/stash_* additions) matches
the commit's actual content.

**Open question 1 is accurate:** docs/UPSTREAM.md §7's triage log's last row is indeed the 2026-11-24 one (:81),
with the "Next pass, from the last row" line at :83.

## Findings by severity

**Critical / major / minor (code):** none — no code changed.

**Nits (report prose only, no action owed to land):**

1. REPORT-up1-upstream-intake-14.md:7 — "the plan lists 26 takes": the plan's take list (PLAN-up1-upstream-intake-14.md:4-12)
   enumerates 28 items (16 fixes + 12 speed/design), and the report's own two tables give 28 disposition rows
   (13 + 10 IN, 3 already-have/NA, 2 on int-135). The intro's "23 are already in the tree, 2 are not-applicable /
   already-have (#1497, #1466)" also drops #1397 (ALREADY-HAVE in the §1 table) from the non-IN count. The
   per-item tables are complete and correct; only the summary arithmetic is loose.
2. REPORT-up1-upstream-intake-14.md:26 — the quotation attributed to REPORT-u85-merge 2930f7d3e ("deferred:
   peer-direct signal ring, session cache, tier order + mode-A drafting ...") is not verbatim in that file: the
   actual heading is "## Upstream changes set aside (for 1.2.6)" with those items as bullets, and the commit's
   subject says "the take/defer lists (mail ring, session cache, tier order + mode-A drafting, ...)". The substance
   (session cache deliberately deferred at u85, peer-direct ring later taken) is verified true.
3. REPORT-up1-upstream-intake-14.md:13 — "saguaro/int-135 ... contains this HEAD": true of the base ec20e9978 at
   writing time (merge-base of this branch and int-135 is ec20e9978), but the report commit e8360bc20 itself is
   not on int-135. Trivially so — the sentence means the pre-commit HEAD.
4. REPORT-up1-upstream-intake-14.md:115-116 — the info/exclude line numbers (900/901) are not verifiable from
   inside the worktree (the gitdir is outside the paths this review may touch); the substance is corroborated:
   the report file is committed and PLAN is untracked, both as described.

## Tests

The plan names no test module, so none was run — by the coder (correct per the run rule: only plan-named modules)
and by me. The report's claims about where the verifying tests are registered were checked by reading (see above)
rather than by running; hy4_tp_summer_test, ds4_pipe_sched_test, glm_cal_test and glm_verify_commit_test are all
registered and CPU-only where they exist.

## GPU tests left to the manager

Nothing new from this run: nothing was built, nothing changed, and I ran no GPU anything — no CUDA/HIP test
binary, no engine, no nvidia-smi; only read-only git queries and greps. The report §8's standing card-batch list
(bl41 DS4_PIPE, bl42 DFLASH_FUSED/GRAPH, bl44 GLM CPU row, bl45 PRESTAGE_PROP, bl48 confidence drafting, bl50
HY4 splits, bl52 vision, int-135's bl46/47/49 list, the WIN_PROV same-answer witness) is cited by hash and stands
as written; none of it is engaged or altered by this run.

## Compliance

Read-only except this file and scratch/review-up1/ (ancestry.txt). No path outside the worktree was read, listed
or written (the info/exclude check-ignore step was deliberately not repeated for that reason — nit 4). No secrets
in the diff (the only added file is prose audit text; no keys, tokens or credentials). No cd .., no git stash, no
pkill/pgrep -f, no sub-agents, relative paths only.