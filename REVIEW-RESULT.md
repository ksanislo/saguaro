# REVIEW-RESULT.md - rel140-release-notes review (read-only)

VERDICT: MERGE-WITH-NITS

Read-only review of `git diff add599b899e2ce1a469424145e2bf1002c875fdb..HEAD` (3 commits: c53faa2cd
docs/RELEASE-1.4.0.md new; eafccff50 docs/UPGRADING-1.4.md +22/-2; 04c04eb4b REPORT-rel140-release-notes.md;
+277/-2, docs and report only - no code, no tests, no generated file) against PLAN-rel140-release-notes.md and
REPORT-rel140-release-notes.md. Every load-bearing claim re-verified first-hand at the source, the standing HIP
syntax check re-run here (rc 0, 646 of 646 clean for gfx1201 - the coder's tally reproduced exactly, log
scratch/review-hip-check.log), no CUDA build owed (the plan names none; the diff carries no CUDA source), the plan
names no test modules and none were run; nothing taken on the report's word.

## Findings, by severity

**MEDIUM-1 (report accuracy; a manager action hangs on it) - REPORT-rel140-release-notes.md:119-123.** Open
question 4 states the `saguaro/q1-foreign-saves-keep` branch "exists but carries no work: its reflog's only entry
is 'Created from saguaro/q1-int-14s', its tip (1929e4d48) is an ancestor of HEAD, and `git log
HEAD..saguaro/q1-foreign-saves-keep` is empty." Re-run here and true at the report's commit time: the branch tip
is b6030fe1b and carries THREE commits not in HEAD - 8c3dfd664 (04:03:29, "a save of another identity is kept
aside, not deleted"), 7129a12e0 (04:04:28, "docs: USING.md's Saved conversations, the ondisk-formats row, a
CHANGELOG 1.4.0 bullet"), b6030fe1b (04:42:13, its REPORT) - the reflog has four entries, and `git log HEAD..`
lists all three. All three predate the report commit (04c04eb4b, 04:55:48) and two predate the release-text commit
(c53faa2cd, 04:36:56, whose message repeats "the branch carries no commits"). The CONCLUSION survives and is
re-verified: the branch is not merged into this tree, and the engine still removes mismatched saves
(engines/qfn/src/core/session_dir.cpp:254-261 `fs::remove` + `note_locked(..., "foreign")`;
runtime/conv/src/store.cpp:822-827 "dropped (D-013)"), so RELEASE-1.4.0.md:46 and UPGRADING-1.4.md:28 ("has not
landed in this release") are true as written and the plan's question ("check whether it is merged in this tree and
say which") is answered correctly in both docs. Why it still matters: the report is the manager's integration
input, and "the branch carries no work" says there is nothing to reconcile - while 7129a12e0 already adds a
CHANGELOG 1.4.0 bullet and a USING.md "Saved conversations" section, so the moment that branch merges before the
cut, RELEASE-1.4.0.md:43-46 and UPGRADING-1.4.md:20-36 must be reconciled against it (the "has not landed"
sentence goes false). Why NOT FIX-FIRST: no plan item is missing or deferred (the docs answer the plan's question
correctly), no test touched or weakened; the defect is stale verification evidence in the report's open question -
the branch was moving under the run (a parallel agent committed at 04:03-04:42, between the coder's check and the
report's commit); the coder should have re-checked at commit time or flagged the time-sensitivity. Same class as
the prior reviews' disclosed-imprecision nits (the 9fe5e312e / 4ae228ef2 precedent): surfaced for the manager, not
merge-blocking.

**LOW-1 (report accuracy) - REPORT-rel140-release-notes.md:129-134.** Open question 6 says q1-int-14u is
"exactly two rc-owed-small review nits ahead (1274ee549 ...; 23a77845b ...)". False as of the report's commit:
q1-int-14u moved to 8b1d53ffb (merge of saguaro/q1-batch-slots-regrow) at 04:29:03, before the report commit at
04:55:48 (git reflog show saguaro/q1-int-14u). The substantive claim survives and is re-verified: `git diff
--name-only add599b89..saguaro/q1-int-14u` touches no CHANGELOG.md and no docs/ file (only CMakeLists.txt,
engines/qfn sources, serve/, tools/), so every CHANGELOG/docs citation in the notes holds on the moved base, and
the docs commits touch no file q1-int-14u has moved since - the merge is clean on either side. Base drift is
parallel-agent integration movement, not a coder omission; the manager integrates onto a q1-int-14u that is now
8b1d53ffb.

**NIT-1 (convention) - docs/RELEASE-1.4.0.md:99.** The file carries no trailing newline (the diff's last line:
"\ No newline at end of file"; `wc -l` 99 against the report's "100 lines"; od confirms the last byte is ".").
House convention: new files end with a newline - 1274ee549 added exactly the trailing newlines the rc-owed-small
review's NIT-1 asked for. No gate enforces it for .md (check_bash32 gates .sh only); a one-character fix, fold
into the cut or a follow-up. UPGRADING-1.4.md's edit is fine.

## What is right, checked first-hand

- **The five lines** (RELEASE-1.4.0.md:6-36): exactly five bullets, every figure digit-for-digit against
  CHANGELOG.md - NemoChonk at :64-70 (95B-A7B MXFP4; 4 x T4; up to 1M context; 19.9 tokens/s decode; 143 tokens/s
  a 512-token prompt read; KL 0.0037; top-1 97.9 % over 2K positions; "Decode speed is still being worked on"),
  the card hold at :112-123 (`--hold-cards` syntax, exit 75, own file per hold, 24 h ceiling, `card_hold.py
  guard`), the Mac at :96-111 (drafting off + `--drafting on` + the measure warning; the position fix wrong since
  1.3.4; per-slot positions + held-back indexer keys), settings.toml and the memory runtime at :14-33 (typed
  schema, old forms keep working with one naming line, no setting from the environment, `force_config` gone, one
  admission-and-give-way path, refusal as the last resort, over-allocation reported with the numbers and the load
  goes on). No new claims; no number the CHANGELOG does not state.
- **"Before you update" in the plan's order**, six items (RELEASE-1.4.0.md:40-65): the session-folder path
  (docs/USING.md:377, `var/models/<model>/sessions`, `--session-dir`); the identity-change/rollback deletion with
  the log line quoted verbatim from serve/qfn_engine.py:895 and the removal verified at session_dir.cpp:254-261 +
  store.cpp:822-827 + v1.3.13's identical removal (`git show v1.3.13:engines/qfn/src/core/session_dir.cpp`
  carries "foreign" at :236/:254); the Mac retired saves ("not continued, not deleted, not counted toward the
  cap; the folder is safe to clear by hand" - session_dir.cpp:277-281, CHANGELOG.md:104-111, commits d623ff5be /
  f25e7e913 in history); the Mac drafting default and how to turn it on (saguaro.py:13674-13681, D-056); the
  /run/saguaro root step quoted from USING.md:100-104 (the `d /run/saguaro 1777 root root -` tmpfiles line +
  `sudo systemd-tmpfiles --create`, the /tmp fallback "only your own holds and root's count" at :104-105); the
  llama-swap guard line quoted verbatim from USING.md:83-95 (the guard/check subcommands verified at
  tools/card_hold.py:695-725).
- **The identity claims**: session_identity.cpp:50-65 (the `--mtp` file is part of the model fingerprint),
  :73-111 (the config fingerprint: engine_version, backend, kv, max_context, kv_resident, mtp_window, kv_rot,
  rope, cvec + the 23-switch list - counted, 23), :112-118 (metal_rope_epoch added on Metal only, so a Mac
  rollback removes 1.4.0's saves and v1.3.13 has no retired-file logic - verified).
- **The rollback** (RELEASE-1.4.0.md:67-78): `./saguaro.sh --update --ref v1.3.13` (the tag exists, 115ebcfaa;
  CHANGELOG.md:159), the restart because the update "never start[s] a server (the supervisor restarts it)"
  (saguaro.py:4935-4950 do_update, :5225 "the server is not started - restart it in the supervisor"), the `.bak`
  copies, and the saves cost - all verified.
- **Known differences** (RELEASE-1.4.0.md:80-98): the short form of CHANGELOG.md:161-193 - the P40 grouped-expert
  item + `p40_expert`, the memory-runtime give-back pacing, the dead env names ("1.3.11's eighteen switches, plus
  the memory-runtime names 1.4 dropped" = CHANGELOG:173-176), the Mac drafting default + the NextN race + the
  pending A/B, T4/RX 9070 XT unexplained and owed the card checks, Turbo as the one lossy mode with declared
  options (CHANGELOG:187-193). The dead-name spot-checks re-verified: SAGUARO_SPEC_PIPE survives only in comments
  (engines/qfn/include/strata/core/verify.hpp:281, kernel_settings.hpp:26-28, engines/qfn/src/program/generate.cpp:6679 -
  the report abbreviated the paths but the line numbers are right); bare RAM_PRESSURE / VRAM_GIVEWAY have no
  whole-word hits in generate.cpp (`grep -nw` rc 1; the substring hits are the SAGUARO_-prefixed names and the
  live SAGUARO_VRAM_GIVEWAY_* tunables at generate.cpp:17209-17216 - different names; the report's claim holds as
  written about the bare 1.3.x-era names).
- **The CUDA/HIP rollback nuance** (REPORT OQ3) re-verified: STRATA_VERSION 0.1.49.2 on both sides
  (engines/qfn/CMakeLists.txt:18 `project(strata VERSION 0.1.49.2)` + :91 `add_compile_definitions(STRATA_VERSION=...)`;
  v1.3.13's :15 identical), the same identity inputs - the notes' conservative "back up first" warning is safe on
  either reading, and the Mac rollback is verified end to end.
- **UPGRADING-1.4.md** (eafccff50): the rollback paragraph gains the restart + a pointer; the new "## Saved
  conversations" section (UPGRADING-1.4.md:20-36) says the same three things as the release notes (back up; the
  identity-change deletion + "has not landed in this release" at :28; the Metal retirement; the rollback's cost to
  the saves - on the Mac every save 1.4.0 wrote); the #saved-conversations anchor resolves to the new heading;
  the rest of the page untouched (the diff's only hunks); the "Deleted: 13 setting names" section (:192) - the
  prior review's M1 rider - is untouched by this run, as the report says.
- **The Glimmer / Model-interface / shared-decode-step exclusion** (REPORT OQ1): CHANGELOG.md:14-193 carries no
  Glimmer bullet (the whole section read); docs/models/glimmer.md:5-6 ("It arrives in its own 1.4.x release; until
  it ships, Saguaro does not offer it") and README.md:21 ("On the way in a 1.4.x release") verified; CMakeLists.txt:3467-3468
  links nemochonk_model + glimmer_model into saguaro-model (verified). The plan's sketch contradicts its own
  binding clause ("from CHANGELOG.md's 1.4.0 section, no new claims"); the coder resolved it toward the binding
  source and disclosed - writing Glimmer into the release text would be a false offer claim and violate the plan's
  own source clause. NOT FIX-FIRST on the 4ae228ef2 NIT-3 precedent (disclosed, unblock path, the manager's
  overrule at the cut: the CHANGELOG bullet first, then the notes can follow).
- **The NemoChonk offer-status contradiction** (REPORT OQ2) verified real and pre-existing: CHANGELOG.md:64-70
  vs docs/models/nemochonk.md:13-14 + README.md:21 ("does not offer them" until the 1.4.x release); families/
  carries no nemochonk entry (deepseek, ernie, glm, hy4, ik2, ling, minimax, qfn, qwen4); docs/SETUP.md /
  docs/MODELS.md do not mention the family; tools/nemochonk/setup.py + tools/test_setup_nemochonk.py +
  tools/nemochonk/models.json exist. The release text follows the CHANGELOG - the plan's binding source - correct.
- **Hygiene**: no code, no generated file (serve/qfn_engine.py untouched; engines/qfn/serve/server.py and
  tools/saguaro/extract_qfn_engine.py do not exist in this tree - serve/qfn_engine.py is the source, as prior
  reviews recorded), no tests, no lock/thread/stdout surface; feature-OFF behaviour trivially unchanged (docs
  only); no repo-external paths in the new docs beyond user-facing runtime paths quoted from USING.md
  (/run/saguaro, /etc/tmpfiles.d, /tmp/saguaro, /path/to/saguaro); no secrets; three commits, named paths, no
  Co-Authored-By / Claude-Session / Assisted-by trailers (`git log --grep` clean); nothing pushed (the manager's).

## Plan conformance (binding)

The plan names no PLAN-UPDATE or RCA (none exists: PLAN-UPDATE-rel140*, RCA-rel140* absent from the worktree).

| Plan item | Status | Evidence |
|---|---|---|
| 1. Write docs/RELEASE-1.4.0.md (the release text) | done | c53faa2cd, docs/RELEASE-1.4.0.md new |
| 1.1 the five lines from the CHANGELOG's 1.4.0 section, no new claims, numbers only as the CHANGELOG states them | done | RELEASE-1.4.0.md:6-36, every figure digit-for-digit vs CHANGELOG.md:14-139; the sketch's three items (Model interface, Glimmer, one shared decode step) have no CHANGELOG counterpart and are excluded per the item's own binding clause ("no new claims"), disclosed in REPORT OQ1 for the manager at the cut - a plan-internal conflict, not a skipped item (see above) |
| 1.2 "Before you update" in the plan's order (backup; identity-change/rollback deletion + the foreign-saves-keep status; the Mac older-build saves; the Mac drafting default + how to turn it on; the /run/saguaro root step; the llama-swap guard line) | done | RELEASE-1.4.0.md:40-65, six items in the plan's order; the status is said ("has not landed in this release", :46) and verified true - MEDIUM-1 covers the report's stale branch evidence, not the docs |
| 1.3 Rollback: `./saguaro.sh --update --ref v1.3.13` + restart + what it costs | done | RELEASE-1.4.0.md:67-78; the v1.3.13 tag exists (115ebcfaa); saguaro.py:4935-4950/:5225 verified |
| 1.4 Known differences (the CHANGELOG's list, short) | done | RELEASE-1.4.0.md:80-98 vs CHANGELOG.md:161-193 |
| 1.5 Cross-check every statement against the tree; list anything unverifiable in REPORT | done | the REPORT's verification section + eight open questions; two carry stale branch-state evidence (MEDIUM-1, LOW-1), both conclusions re-verified here |
| 2. docs/UPGRADING-1.4.md says the same about saves and rollback | done | eafccff50; UPGRADING-1.4.md:15-36 |
| 3. The run's report committed | done | 04c04eb4b |

No required item absent or held back by the coder. No test changed from "answered" to "refused/fails"; no
weakened assertion (the run touches no test). The two report-accuracy findings are surfaced for the manager, not
merge-blocking, on the precedent above.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are both absent from this
worktree; the diff is docs-only, no SPEC rule governs it; tools/review_lint.py run on this file).

## GPU tests left to the manager

None owed by this run - the diff is docs only. The standing HIP syntax check was re-run HERE first-hand,
compile-only, no card touched: the brief's exact command
(`python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
/data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`) rc 0 - app 2 of 2, engines/qfn 264 of 264, ggml 56
of 56, models/ 35 of 35, runtime/ 14 of 14, scratch 6 of 6, src/ 192 of 192, tests/ 75 of 75, tools/ 2 of 2 = 646
of 646 clean for gfx1201, the coder's tally reproduced exactly (log scratch/review-hip-check.log). No CUDA build
owed: the plan names none and the diff carries no CUDA source; the brief's `-DCMAKE_CUDA_COMPILER` note has
nothing to configure. The CHANGELOG's own card items stand as they were and are not this run's to close: the
T4/RX 9070 XT greedy-cause investigation (REPORT-rel140-greedy-cause.md, named in CHANGELOG.md:186) and the
pending Mac A/B (CHANGELOG.md:181-182).

## Manager action items (surfaced, none blocking)

1. MEDIUM-1: when `saguaro/q1-foreign-saves-keep` merges before the 1.4.0 cut, reconcile RELEASE-1.4.0.md:43-46
   and UPGRADING-1.4.md:20-36 against it (the branch's 7129a12e0 already adds a CHANGELOG 1.4.0 bullet and a
   USING.md "Saved conversations" section; the notes' "has not landed in this release" sentence goes false at that
   merge). The REPORT's OQ4 told you the branch was empty - it is not (tip b6030fe1b, three commits).
2. REPORT OQ1: decide at the cut whether the release text should name Glimmer / the Model interface / the shared
   decode step; if so the CHANGELOG's 1.4.0 section needs the bullets first (the notes follow the CHANGELOG).
3. REPORT OQ2: reconcile docs/models/nemochonk.md + README.md's "does not offer" wording with the CHANGELOG's
   offer bullet at the cut (the contradiction is pre-existing, not introduced by this diff).
4. REPORT OQ5: the p6-delete-names merge-or-strike call (the prior review's M1, 94dfc603e) stands; this run did
   not touch UPGRADING's Deleted section.
5. Base drift: this branch sits on add599b89; q1-int-14u is now 8b1d53ffb (batch-slots-regrow merged, 04:29).
   The docs commits touch no file q1-int-14u has moved since - clean merge on either side.
6. NIT-1: the trailing-newline one-character fix for docs/RELEASE-1.4.0.md.

## Run rules (this review)

REVIEW-RESULT.md the only file written and committed (named-path `git add -f` past the shared exclude -
.git/info/exclude:1841 - the house pattern); no code edited; no BLOCKED.md (MERGE-WITH-NITS, nothing blocked); no
GPU, no engine, no nvidia-smi, no CUDA/HIP test binary - the HIP syntax check is compile-only and was re-run here
per the brief's exact command; the two /data/llm/toolchains paths appear only as that command's tool arguments; no
path outside the worktree read, listed or written (the Write tool's absolute-path parameter, inside the worktree,
disclosed per the house pattern); scratch/ for the log (gitignored, .gitignore:22); relative paths for every shell
command; no cd, no cd .., no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked; the plan names
no test modules and none were run; tools/review_lint.py run on this file; the first HIP re-run exceeded the tool's
15-minute timeout under two competing ninja builds from other sessions (170 files of progress, none of it mine to
keep) and was re-run to completion rc 0 - no process killed or signalled, the timeout ended it; no Co-Authored-By
/ Claude-Session / Assisted-by lines; no `git add -A`; nothing pushed (the manager's).