# REPORT-changelog2-144: the 1.4.4 notes brought up to today

Base: `saguaro/q1-int-144` (branch `saguaro/q1-changelog2-144`, HEAD before this job `c648f3bfb1`). Plan:
`./PLAN-changelog2-144.md`. `ref/RULES.md` binds. Docs only: the one file changed is `CHANGELOG.md` (the
1.4.4 draft section, lines 14-159 now), committed as `cf05508ddc`; this report follows, committed with `-f`
(the brief names it a deliverable and the branch commits its reports the same way - `bb15a76774`, `4987a43416` -
past the shared git dir's exclude entry; the RULES 12-28 line against it is the known, manager-routed conflict).

## What changed

The 1.4.4 draft section was regrouped under the plan's six headings (New / Faster / Fixed / For AMD / For Macs /
For contributors) and brought up to `c648f3bfb1`. Every pre-existing item was kept word for word, moved under its
heading; two items were split so their clauses sit in the right group (the Mac picture-refusal clause to For Macs,
the HIP `--gpus 0` clause to For AMD). No released section (1.4.3-rc1 and older) was touched.

What was added, and where each claim came from (figures only from `docs/design/*-ON-HOST.md` or a commit message,
per the plan; no machine named):

- **New - the six ported families** (the plan's "engines on the model host behind their switches"): Inkling 2
  (`SAGUARO_IK2_HOST`), Ling-3.2-air (`SAGUARO_LING_HOST`), DeepSeek-V4.1-Flash (`SAGUARO_DS4_HOST`), GLM-5.3-Flash
  (`SAGUARO_GLM_HOST`), Hy4-Flash (`SAGUARO_HY4_HOST`), MiniMax-M3.1-Flash (`SAGUARO_MM3_HOST`). All off by default:
  `DEFAULT_HOST`/`HOST_DEFAULT` is False in every one of `serve/families/<fam>.py` ("the plan's default until the
  card tests pass"), and `host_port.py`'s `wanted()` sends the config to the old engine when the switch is unset or
  `0`. The setup pairing is from `saguaro.py`'s `HOST_PAIRED = {IK2, LING}` ("The rest are ported but not proven on a
  card: nobody compiles a second program for them yet", 19c70264ae) and the plain refusal with the way back from
  `host_port.py`'s `served()`. Per-family "what they do now": `IK2-ON-HOST.md`'s feature table (drafting, K/V
  streaming, pictures done; CPU lane, expert pairs, four cards, Strata packs refused), `LING-ON-HOST.md` (units 4,
  5 done: MTP drafter, pictures), `DS4-ON-HOST.md` units 2/4/6 + `serve/families/ds4.py`'s header (one card;
  DSpark drafter behind `SAGUARO_DS4_HOST_DRAFT`, off; the pack's own vision tower, 5c1ac0ef3c; TP, several cards,
  the RAM/SSD store refused by name), `GLM-ON-HOST.md` unit 6 (pictures done, own tower) and its draft chain,
  `HY4-ON-HOST.md` (MTP drafter behind `--draft`, default 0, off until measured, 587550656c), `MM3-ON-HOST.md`
  (CPU lane, pictures unit 4, DSpark unit 5, stages unit 6 on by default since 2026-12-28, 0db06da3fe).
- **New - Ling's pictures keep their positions** (ac655ea614, `src/ling/ling_mrope.hpp`): the existing "Ling reads
  pictures" item extended with the split-picture / stopped-read clause; the plan's item "Ling's pictures work and
  keep their positions" is this one item.
- **New - `sm61_prompt_mmq` (#57)** added to the Pascal block ("Three new settings" -> "Four"), Bg983HjPD992
  credited in the block's lead as before: 63be0849cf + 47d4eb8729 (Q8_0, Q6_K, Q5_K, Q4_K prompt products on the
  P40's own kernels, "compute 6.1 with 30 SMs" from the commit message), the dp4a interaction from 2baa9d26fa /
  `docs/SETTINGS.md`'s row. Off by default (`docs/SETTINGS.md`: `sm61_prompt_mmq | bool | false`).
- **Faster - Inkling's expert cache fills the card** (c6d01f04c4): the plan took `expert_max` for every cache slot
  and booked 15.8 GiB for 9.5 GiB of experts on a P40 (figures from the commit message); the diff is
  `ik2_spec.hpp`'s `cache_slot_bytes = g.expert_slot` (the average) instead of the largest rounded.
- **Faster - Qwen on the model host honours `--spec`** (3c6b00dbec + 0aaaa1fb6e): "without it every machine drafted
  3 for a chat alone whatever its config said" and "the setup's --spec 3 leaves room for three drafts, as in 1.4.3;
  the step takes fewer when they do not pay (P40, a chat alone: 5-10 % slower without it; T4 pairs: level)" - both
  commit subjects.
- **Faster - the measured lines** (Ling, MiniMax, Inkling): from the "Measured" tables of `LING-ON-HOST.md`
  (4a, Tesla T4, 2026-12-28), `MM3-ON-HOST.md` (two Tesla T4, 2026-12-28) and `IK2-ON-HOST.md` (Tesla T4,
  2026-12-28), plus the join figure in `IK2-ON-HOST.md` unit 4 and 5e1bfc3c9f's subject (20.7 vs 17.1 tok/s, on by
  default). The Ling "two cards, two chats at once: not served" row was deliberately left out (the old program's
  column says only "not served"; the claim was too blunt to carry into the notes).
- **Fixed - Qwen's next turn no longer re-reads the last answer** (c648f3bfb1): "Qwen's driver remembers the tokens
  of a finished answer, as saguaro-qfn's does, so a client that sends the reply back without its thinking goes on
  where the chat stands (1.4.3 on Linux read every last answer again)" - the commit message.
- **Fixed - #58** (73a17226bb, author StrikeDeader): "the first turn save copied all the K/V on the serve thread -
  4 s for 500K tokens, every slot stopped - though the file already held it" - the commit message. No switch in the
  diff (grep-verified), so no "off by default" note applies to it; the plan's "off by default" is carried by #57 and
  #59-#61 in the Pascal block's lead.
- **For AMD - Ling's `--ram-cap-gib`** (0ae9d82349 / 27810a3a7d, `REPORT-ports-hip-paths-144.md`): the host had no
  key for it and refused the setup-written config; now `expert_ram_gib` caps the plan's grant, the rest read from
  the drive. Placed under For AMD on the manager's own framing ("a config that answered the RAM question on an AMD
  card could not start there"); the question itself is not AMD-only in `saguaro.py`'s `ling_ram_question` (asked
  whenever the model does not fit the cards and it is no APU), so the item says "on an AMD card" as the case, not as
  the only case.
- **For AMD - HIP `--gpus 0`** (3ee0dd97e1): the clause split out of the Models-page/start-banner item.
- **For Macs - the Mac picture refusal** (7a8929f176): the clause split out of the refused-picture-file item.
- **For contributors - the AMD syntax check covers the six families** (fbc5bc75af, `tools/hip_syntax_check.py`'s
  `HOST_FAMILIES`).
- The plan's "the pictures' start fault fixed" is the pre-existing "Inkling with pictures starts again" item (from
  2407dd0bc1); kept under Fixed, unchanged.

## Files changed

- `CHANGELOG.md` - the 1.4.4 draft section only (99 insertions, 30 deletions; the deletions are the moved/split
  lines, every original item verified still present by a phrase grep after the edit).
- `REPORT-changelog2-144.md` - this file.

Nothing else. No generated file touched (`serve/qfn_engine.py` is not in the diff), no code, no tests, no docs
outside the changelog.

## Tests run and their results

None: the plan names no test module and the change is documentation only. What was done instead:

- a phrase grep over all 25 pre-existing draft items after the edit - all present (no item lost in the regrouping);
- the diff read hunk by hunk (2 hunks, both inside the 1.4.4 section; `git diff --stat` shows no other file);
- every new figure traced to its allowed source (listed above); no machine name in the section;
- `git status` clean after each commit; no `git add -A`, named paths only; no path outside the worktree; no scratch
  files were needed (all research was `git log`/`git show`/reads), `scratch/` stays empty.

## HIP and CUDA

None owed, and why: the branch changed no code file - `CHANGELOG.md` and this report are the whole diff. There is
no HIP part (no `.cu`/`.cpp`/`.hpp`/`.inc` changed, so no `compile_commands.json` entry applies) and no CUDA part;
the 668-file sweep belongs to the integration as always. No GPU anything was run: no test binary, no engine, no
`nvidia-smi`/`rocm-smi`.

## GPU tests left to the manager

None owed by this change (documentation only). The card tests for the features the section now announces are the
ones already written in `docs/design/IK2-ON-HOST.md`, `LING-ON-HOST.md`, `MM3-ON-HOST.md`, `DS4-ON-HOST.md`,
`GLM-ON-HOST.md` and `HY4-ON-HOST.md` and in the unit reports - they stand as they are; nothing here changes what
a card run must show.

## Commits left out, and why

Scanned: `git log --first-parent v1.4.3..HEAD` (380 commits) for coverage, and every first-parent commit after the
last changelog touch (`2407dd0bc1`, 104 commits, 23 of them code). Covered above: c648f3bfb1, ac655ea614,
587550656c, 0ae9d82349, c6d01f04c4, 0aaaa1fb6e, 3c6b00dbec, 2179f7e84f, 9e1ffe6478, 5e1bfc3c9f, 0db06da3fe,
2a063bf346, 5c1ac0ef3c, f552d57e71, fbc5bc75af, 19c70264ae. Left out:

- `9576d2f555`, `4995c35ceb`, `6d02e6e96a`, `7c350cf40a` (Qwen4 on the model host on Metal): built into
  `saguaro-model` but not reachable - `serve/qfn_host.py`'s `wanted()` returns False on darwin/metal even with
  `SAGUARO_QFN_HOST=1`, the commit itself says "Off on the Mac until its last checks", and `QFN-ON-HOST.md` still
  says "Not on the host: Metal". The plan's rule ("off by default unless serve/families/<fam>.py says otherwise")
  keeps an unrouted path out; see open question 3.
- `5cb18e6436` (Glimmer/NemoChonk restore points, points-gl-nc-144 step 3): completes the `SAGUARO_HOST_POINTS`
  switch the draft already announces; the ring/`ring_live` declarations are internal.
- `ef032184de` (DeepSeek's load line for its CPU workers): a log line at load, no user decision changes.
- `efef972056` (Inkling's plan books what is allocated; the prompt chunk by the card): internal planning fix, no
  user-visible symptom named in the commit.
- `74e9ebbea1` (GLM draft batching, `SAGUARO_GLM_HOST_DRAFT_BATCH`, off): off and unmeasured inside an engine that
  is itself off by default; the GLM sub-bullet carries GLM's host state.
- `0b5fb92852` (Ling: no drafting block with `--draft 0`; a lone chat reads in 16K calls): internal host behaviour.
- `f552d57e71`'s read/answer turn behaviour (its T4 figures are carried in Faster): internal scheduling.
- `2a063bf346`'s lane-thread fix (3.4 -> 5.6 tok/s on two T4): internal to the MiniMax host path; the measured
  table's figures already include the fixed lane, so the changelog carries the result, not the repair.
- All review/report/state commits (`417cd13a52`, `401595bdfc`, `bb15a76774`, `1d1c296503`, `34f05b67ad`,
  `78d25a34b3`, `f0dd73ff4d`, `c89945684c`, `c75e0e49b1`, `e3f2bbfcd9`, `0a8652c2ec`, `1d37d5e894`, `e22c5a69e1`,
  `6d4d6f657e`, `0ed06255c7`, `6e8585dc5d`, `b55bc98e41`, `417955327b`, `be06ef4116`, `b00237ba07`, `1acb507fa9`,
  `94189a97e6`, `6a9a7b87ef`, `f7a9ae52b0`, ...): no user-facing content of their own.
- Everything before `2407dd0bc1` was left to the draft section as it stood and to the released 1.4.3-rc1 section
  (untouched); see open question 2 for the one pre-rc1 gap noticed.

## Open questions for the manager

1. `docs/SETTINGS.md` has no rows for the six `SAGUARO_<FAM>_HOST` switches (`SAGUARO_MM3_HOST` appears only inside
   `SAGUARO_MM3_HOST_FREE`/`_STAGE`). RULES 12-28 asks for a SETTINGS.md row for a setting serve/ reads; these are
   read by `serve/families/*.py`. Backfilling them is a docs unit of its own, outside this plan's CHANGELOG scope.
2. The released 1.4.3-rc1 section never mentions Qwen-on-host's page-cache default (7db87d00f2,
   `SAGUARO_HOST_EXPERT_PAGES`, on by default, "a 60K read beside an answer with 42 GiB of RAM: 167 -> 105 s") nor
   the other pre-rc1 host features (short reads in one call, the 64-slot drive cache). I left the released section
   untouched; if the manager wants them, they belong in the 1.4.3 notes or as a 1.4.4 line - the manager's call.
3. Qwen4-on-Mac-Metal (9576d2f555) is built but unrouted (see above). If the manager wants it announced while off,
   a For Macs line would do it; as it stands the plan's family-file rule keeps it out.
4. MiniMax has T4 measured figures (0db06da3fe) yet is not in `saguaro.py`'s `HOST_PAIRED` ("not proven on a card");
   the changelog follows `saguaro.py` ("an install does not build a host that carries them"). If the stages
   measurement counts as its card test, `HOST_PAIRED` and this line should move together.
5. PR #58 carries no switch, so its item has no "off by default" note (the plan's phrase is carried by #57 and
   #59-#61); flagged in case a note was meant for #58 too.

## Rules and brief followed

Worktree-contained (relative paths only, no `/tmp`, no other folder); no `cd`, no `git stash`, no `pkill -f`/
`pgrep -f`; no sub-agents; no GPU command of any kind; commits after each step with named-path `git add` (never
`-A`); no Co-Authored-By / Claude-Session / Assisted-by lines; nothing pushed. No REQUIRED step was blocked, so no
BLOCKED.md.