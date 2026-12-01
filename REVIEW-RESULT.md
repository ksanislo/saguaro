# REVIEW-RESULT - R2 release-notes 1.2.5 (ec560a76..7b7c4551)

MERGE-WITH-NITS

Docs-only change: two commits, one file each (b0c8e6d7c docs/release-notes-1.2.5.md, 7b7c45519
REPORT-r2-release-notes-125.md; `git diff --name-only` shows nothing else). No code, no build files, no
generated file touched, no test owed by the plan (PLAN-r2-release-notes-125.md:11 "No code"), no GPU touched
and none owed. The OFF-behaviour / lock / thread / stdout checks are vacuous here; what gets checked is that
the draft says only what the CHANGELOG says, and that the report's citations hold. Every claim in the draft
I re-read against the 1.2.5 section (CHANGELOG.md:22-356) and it holds; the report's own checks reproduce
(80 lines, max line 115, voice greps clean). One claim in the lead is not true of this tree - see M1 - and
it is already carried as the report's Q1, so the branch can merge as a draft, but it must be settled before
the manager pastes it.

## Medium

- **M1 - the lead claims an intake this tree does not have.** docs/release-notes-1.2.5.md:1 "with upstream
  v1.1.85 - v1.1.88 taken in". The 1.2.5 section records v1.1.87 (CHANGELOG.md:284), v1.1.85 - v1.1.86
  (CHANGELOG.md:313) and v1.1.79 - v1.1.84 (CHANGELOG.md:321); "v1.1.88" appears nowhere in CHANGELOG.md
  (grep: 0 hits), and the u88 merge efa119f1b + rename gate 223af311d are not ancestors of HEAD - they sit
  only on saguaro/q1-u88-merge (verified with `git merge-base --is-ancestor`). The plan mandated the
  v1.1.85 - v1.1.88 range (PLAN...:6) while its source-of-truth rule forbade claims the CHANGELOG does not
  make (PLAN...:3-4); the coder followed the range and flagged it (REPORT...:76-81). The notes as written
  also go silent on the v1.1.79 - v1.1.84 intake (CHANGELOG.md:321-325), which the 1.2.4 model would have
  shown. Either land u88 before release, or trim the lead to the intakes this tree holds.

## Low / nits

- **L1 - GLM AMD reads self-contradictory inside the draft.** docs/release-notes-1.2.5.md:44 "GLM-5.3's
  latent cache now starts empty at the load on AMD too (1.2.4 pinned it whole: 2.8 GB at 262K)" vs the known
  issue at docs/release-notes-1.2.5.md:80 "GLM's elastic state is CUDA-only (AMD configs keep the old
  whole-context carve)". Both are faithful to the source (CHANGELOG.md:340-341 and CHANGELOG.md:137-138's
  `SAGUARO_GLM_ELASTIC=0` carve - the CHANGELOG itself carries both statements), but a user of the notes
  sees "starts empty on AMD" next to "AMD keeps the whole-context carve". One clause at :44 ("the latent
  cache starts empty; the grow-as-used path is CUDA-only") removes the read.
- **L2 - "Update recommended:" is the 1.2.4 voice, not a 1.2.5 claim.** docs/release-notes-1.2.5.md:1
  copies ref/release-notes-1.2.4.md:2; the 1.2.5 draft makes no recommendation (CHANGELOG.md:24 only says
  "Draft of what is on dev since 1.2.4"). Report Q2 (REPORT...:82-83) already leaves it to the manager.
  Same family: the draft correctly does NOT copy 1.2.4's "Tested in real use for two days" line
  (ref/release-notes-1.2.4.md:1-2), which 1.2.5 cannot yet claim (REPORT...:94-96) - good call.
- **L3 - two defaults stated without their carve.** docs/release-notes-1.2.5.md:31-32 "DeepSeek-V4.1-Flash's
  caches grow by default" drops CHANGELOG.md:166-167's "where a card can lend them: CUDA virtual memory,
  one-GPU GGUF MXFP4 layers"; docs/release-notes-1.2.5.md:27-28 "ran at the 32K time" rounds CHANGELOG.md:136
  "0.99x the 32K time". Neither misleads badly; both over-generalise slightly.
- **L4 - one AMD item never made it into the draft, and one report check has no draft line behind it.**
  The Hy4 elastic K/V working on AMD and single-GPU ("a 1M start ... differs from a 131K one by 73 MiB",
  CHANGELOG.md:160-163) is absent from the AMD section and uncited in the report; conversely REPORT...:38
  checks "`--ssd-cache auto`" (CHANGELOG.md:176-177) but docs/release-notes-1.2.5.md never mentions it.
  Report-vs-draft mismatch, harmless to users; the Hy4 AMD-K/V sentence is the one worth adding back.
- **L5 - two off-by-one citations in the report** (the draft's claims themselves verify): REPORT...:20 cites
  the 181K figure at CHANGELOG.md:44 - it is at :43; REPORT...:30 cites the GLM menu's 1048576 at
  CHANGELOG.md:138 - it is at :137. REPORT...:65 says the 1.2.4 notes "wrap at ~116" -
  ref/release-notes-1.2.4.md maxes at 121; the draft's max is 115, so the wrap check passes either way.

## What was verified clean

- **Scope / generated file:** serve/qfn_engine.py and everything under engines/, serve/, tools/ untouched
  (`git diff --name-only ec560a76..HEAD` = the two .md files); the source+generator rule is N/A and met.
- **Numbers independently re-checked against the CHANGELOG:** 181K (CHANGELOG.md:43), 0.99x / 0 MiB /
  1048576 (:136-:137), same-bytes + "not tested yet" (:146-:147), 14.5 s -> 7.5 s (:189),
  160 / 619 / 1097 and 14-31 (:174-:175), 69 / 118 and 5.5 (:191-:192), 17.3 / 445 Maya-S IQ2_S
  (:155-:158, and docs/SPEEDS.md:11), 2.8 GB at 262K (:340-:341), #1416 (:301), #1411 (:285), ROCm allowlist
  (:309, :487), `layer_pause=1` (:62), `keepread` (:65-:69), expert tier first (:85-:88), memlock (:92-:93),
  Metal items (:101-:117), allow/`--allow`/`SAGUARO_ALLOW` (:214-:219), api_key priority object (:220-:225),
  monitor/stats (:236-:241, backed by saguaro.sh:4), llama-swap wake (:262-:265), SAGUARO_* rename
  (:125-:131) with saguaro.py:2392-2402 `fresh_qfn_build` dropping a `STRATA_*` cache exactly as the setup
  note at docs/release-notes-1.2.5.md:67-68 says, known issues (:343-:356).
- **Links resolve:** docs/SPEEDS.md, docs/MONITOR.md, docs/ROCM-DEVICE-ALLOWLIST.md all exist.
- **Voice / hygiene:** no "experimental", no U-numbers, no PR numbers, no "dev", no "maya-metal", no internal
  task names (grep clean); plan's structure and headline all present (PLAN...:5-10); plan's SPEEDS-link
  rule met at docs/release-notes-1.2.5.md:45 with inline AMD figures kept - report Q4 (REPORT...:89-91)
  argues it in-voice and 1.2.4 does the same (ref/release-notes-1.2.4.md:19-20), accepted; 80 lines
  ("under ~80" - exactly at the cap, fine).
- **No outside paths, no secrets:** no `/data`, `/opt`, `/tmp`, `~/` or key material anywhere in the draft
  (grep clean); the `api_key` sentence (docs/release-notes-1.2.5.md:56-57) shows the schema, never a value.
- **Commits:** one file per step-commit, messages carry no Co-Authored-By / Claude-Session / Assisted-by
  lines; the report is force-added past the shared `REPORT-*.md` exclude exactly as claimed (git reports
  the exclude rule behind it; other REPORT-*.md files are tracked the same way).

## Runs here

Reads + git queries only (diff/log/show/merge-base/check-ignore, wc/awk/grep on the two docs). No test
module run: the plan names none. **GPU left to the manager: none for this diff** - no code, build or
generated file changed; the report's own GPU list is empty (REPORT...:69) and stays empty.
