# REPORT-int-135d - the 1.3.5 merge finished

Run 2026-12-08, unattended, on `saguaro/q1-int-135d`. The plan (PLAN-int-135d.md): finish what int-135c started -
merge ALL ELEVEN remaining branches of its list (every one PASSED review), apply each review's small nits, drop
REPORT/REVIEW files, resolve conflicts keeping both sides' behaviour, CHANGELOG 1.3.5 one plain line per item, one
CUDA engine build into a NEW dir (nice -n 19), HIP via tools/hip_syntax_check.py, the full tools + serve suites
CPU-only at 0 errors, and the ancestor check for all 17 of int-135c's list.

No GPU was run (the cards serve other work): no CUDA/HIP test binary, no engine run, no nvidia-smi load. The CUDA
toolkit on this host was used to BUILD (compile + link) the engine and to syntax-check host code - never to run
anything. Nothing outside the worktree was read, listed or written (the plan's /data/llm/logs/... REVIEW location was
out of this run's bounds; every REVIEW file the merges needed was on its branch - ckpt-usage's - and was read from
git). Temp files and command output: scratch/ only.

## The base

The worktree's branch was 180 commits behind the plan's base; it was fast-forwarded to `saguaro/q1-int-135c`'s tip
(`89f6d6ffc`, the CHANGELOG 1.3.5 commit - the house pattern: the qfn-windows-nits task did the same to reach its
base). Everything below sits on that tip. From it, 15 commits of this integration (11 merges - one empty - 3
switch-classification commits and the CHANGELOG commit), then this report. The whole integration: 31 files,
+3074/-105 (`git diff --stat 89f6d6ffc..HEAD`, excluding the branches' own history the merges bring in).

## The eleven merges, in the plan's order

Each merge: the branch's code merged, its task artefacts (REPORT-/REVIEW-/FIX-REPORT and scratch/ files - the
test_repo_tidy rule: "task reports and scratch/ stay on the task branches ... drop them at the merge") dropped,
conflicts resolved keeping both sides, switch defaults verified, the merge committed with a named-path message, no
attribution lines. The branches' own REPORT/REVIEW/FIX-REPORT content is summarised here (it stays retrievable from
each task branch).

1. **ui-drafts-kept2** (`fe8d9ddc7`, EMPTY merge). Its code is already in the tree - int-135c merged it at
   `5f33a0682` with its nits (the per-answer completion line, the stat_run comment, the Speculation tooltip, the
   report addendum). The one commit the branch carries beyond that merge is its FIX-REPORT.md (round-2 review's
   findings all mapped to their fix or evidence; HIGH 1 verified a line-reference mix-up, not a code gap), a task
   artefact - so the merge lands empty and records the branch tip `7c6ef9294` as merged. No nit is owed: every
   finding the FIX-REPORT lists is discharged in HEAD (read against the tree).
2. **lowmem-docs-check** (`88652792c`). Docs only: MODELS.md's Qwen4 ladder lead-in and SETUP.md's --qwen4-quant row
   said 'the largest row RAM and VRAM hold' alone, the pre-floor rule; both now state 1.3.4's measured rule
   (`036f2dea9`): never under UD-IQ3_XXS where that runs, above the floor the page cache decides. Auto-merged clean.
   Its REPORT's four open questions ride below.
3. **qwen4-minp-05** (`053a25ebc`). Qwen4's drafting gate `--spec-min-p` 0.7 -> 0.5: write_config_qwen4 writes 0.5;
   the new `migrate_qwen4_spec_min_p` moves an existing Qwen4 config whose value is exactly the old default at its
   next start or `--update` (old copy kept as `.bak`; a hand-set value, a missing flag, Flash-Next's and
   CYBER-FROST's 0.7 all stay; idempotent). Measured on mortar: 0.5 is +3.7% over 0.7 with a third fewer wasted
   drafts. One conflict (CHANGELOG's 1.3.5 section) kept both sides. Its own CHANGELOG line rode the merge.
4. **eidle-nonblocking** (`de63023ae`). The elastic-idle save no longer blocks the batch (1.3.4 regression: mangonel,
   417 parks, 355 >= 3 s, 529 direct-to-disk writes, max 37.5 s, a 6.8 s all-card stall). `SAGUARO_ELASTIC_IDLE_FAST_S`
   defaults to 0 (the 300 s timer alone, 1.3.3 behaviour; the key still works when set); park_body gains an `eidle`
   mode - every refusal KEEPS the slot, the RAM floor's refusal after the capture hands the host image to the session
   folder's BACKGROUND writer; the pure room decision is `eidle_park.hpp`; `eidle_park_test` registered. Two
   conflicts (CMakeLists' test registrations, generate.cpp's park_body/persist_slot signatures) kept both sides:
   HEAD's no-hard-stalls BatchStallPhase markers stand beside the branch's `eidle` parameter (default false - every
   other caller byte-identical). The interaction with evict-skip-saved stands (persist_slot's already_saved skip runs
   before the write for every mode - the skip's design case). serve/qfn_engine.py edited directly (the generator rule
   is moot: 3b064de7d deleted engines/qfn/serve and the extractor - both verified absent).
5. **slot-takeover-stall** (`e71d81f79` + classification `af6ab7890`). The batch admission's handoff can run off the
   serve thread behind `SAGUARO_SLOT_TAKEOVER` (default OFF - the plan's rule: ON only if the card run proves exactness;
   with it off every path is the old code). Mangonel's all-card stalls, second cause: the whole handoff (host copies
   grown in steps, the cards' caches giving one by one, the 2.1 s solo -> slot copy) ran between two pump passes -
   the pump is the only thing that launches the batch windows. The pregrow, the parallel gives (one thread per card),
   the worker-thread restore, the queue cap (`_BUDGET` 1, `_QUEUE` 4) and the restore's try/catch are the branch's
   steps 1-7. One conflict (generate.cpp's draft_first site) kept both sides: HEAD's SOLO_IN_PLACE gating comment and
   the branch's `!takeover` condition (with the switch off the condition is always true - HEAD's path byte-identical).
   The three new env reads classified REVIEW-inert (repeatable pins batch 0 - no slots, the takeover never runs).
6. **batch-admit-fallback** (`45f44c836`). A memory-refused batch admission goes on in the solo session instead of
   ending after its first token (1.3.4 on Paul's P40: every conversation over ~130K ended with 'done: 1 tokens
   (length)' at --parallel 2). The engine classifies the refusal (`BADM <slot> 0 solo` for the VRAM / slot-budget
   refusals; the no-RAM marker keeps its shape; an unmarked BADM 0 ends the request as before - scoped deliberately);
   the server continues the request solo when nothing else decodes, else the retryable 503; the fallback books
   `main_held`; the setup refuses `--parallel N` on ONE card past the card's slot budget with the numbers and the way
   out. Two conflicts (both at the BADM admission site) kept both sides: slot-takeover's handoff block stands
   unchanged (its own fit/save refusals keep the takeover branch's markers - see open question 3) and the branch's
   classified serial branch stands, the BADM emission keeping HEAD's `if (!takeover)` gate with the branch's
   ram/solo suffix. Verified at the merged tree: serve.test_batch_admit_fallback 10 OK (the engine-source pin runs
   over the MERGED generate.cpp).
7. **save-write-volume** (`4f57b6875` + classification `d132fe2c6`). `SAGUARO_CKPT_LIVE_REUSE` (default off): the
   session log reuses a checkpoint state the file already holds as its previous commit's live state (the newest
   message-start checkpoint's state IS the previous turn's end state - ~112 MiB/turn rewritten under a different key
   because chunk hashes are seeded by the key). Exact by construction (the bytes decide), format unchanged, garbage
   per turn halves. One conflict (SETTINGS.md's rows after SAGUARO_TURN_SAVE) kept both sides. The branch's committed
   `scratch/save-write-volume/mine_saves.py` log miner and its REPORT are dropped (house rule; the miner stays
   retrievable from the task branch, `e83f1fd00`). The new read classified NEUTRAL (I/O-only).
8. **kv-priority** (`5deca5a62`). Ken's 12-07 RULE (context wins over caches): the solo host K/V copy's RAM relief
   takes from the PLE row cache (a pure cache, floored at 65536 rows) BEFORE the expert RAM tier - the P40's 'the
   expert RAM tier gave 0.00 GiB back (9.79 asked)' then failed the K/V grow while a cache that could give way went
   unasked. Auto-merged clean (the region sits beside the ple-disk-stalls probe block; the row-cache APIs are the
   same ones pressure stage 3 uses). No new env read.
9. **save-tuning** (`894dd005f` + classification `1110149ad`). The session folder's write policy: four switches, all
   off by default = today's behaviour - `SAGUARO_TURN_SAVE_DELAY_S` (write-behind; a save still queued when the
   conversation goes on/away is dropped and the next save RE-BASES onto the file as a delta - the track's `gapped` /
   `saved_tokens` / `rebased` machinery, the correctness core), `SAGUARO_TURN_SAVE_MIN_TOKENS`,
   `SAGUARO_WRITE_BUDGET_GIB` (the day's landed turn-save writes capped, oldest queued first), `SAGUARO_EXIT_SAVE=0`
   (the engine ends without writing the current conversation). New `sess_event=turn_dropped` and `ckpt_use`
   session-event lines; USING.md gains '### Disk writes' (the policy table + the per-workload recommendation - a
   recommendation; the setup's defaults stay until Ken picks); two stale SETTINGS.md defaults fixed on the way
   (SLOT_GRID's spread claim, --prompt-cache's 32768). One conflict (generate.cpp's switch block) kept both sides:
   HEAD's turn_save_quiet stands beside the branch's exit_save_on. The branch's four committed `scratch/save-tuning/`
   scripts (the replay harness, the card script and its two drivers) and its REPORT are dropped (house rule;
   retrievable from the task branch). The four new reads classified NEUTRAL. The plan's premise corrected on the
   branch and in USING.md: the other engines do NOT share the session-dir helpers.
10. **ckpt-usage** (`b215b3bc9`). Always-on checkpoint-use telemetry - one stderr line per checkpoint use (kind,
    sub, gap, age, source, serial, rewind) and an hourly `ckpt_summary`; the counters ride the serve thread's existing
    decisions, no behaviour change (logging only). The step 1 answer (1.3.4 restores '(live)' almost always because a
    segment encoder change - c4f0b3254, not an engine change - flipped it) is analysis, no files. Auto-merged clean
    against HEAD; verified site by site that the w_park/w_save/w_save stamps sit beside the merges below them (the
    w_save stamp at the turn save's write_turn hand-off and the spill's write_now; the w_park stamp at the RAM
    cache's put). The task's REPORT and the branch's REVIEW-RESULT.md (verdict MERGE-WITH-NITS) are dropped; the
    review's five nits ride open questions below with the review's own framing - none is owed at the merge (the
    review blocks nothing: N1 is a logging-only follow-up candidate, N2 an observation for reading logs, N3 report
    prose dropped with the report, N4/N5 INFO).
11. **conv-titles** (`f2898d539`). The Monitor's Conversations rows are labelled by the client (opencode's session id
    and metadata.title), one client session folds into one row: the client-identity collection behind
    `SAGUARO_LOG_CLIENT_META=1` (one line per NEW conversation, never the prompt's text), the label rule (client
    title > the session's known label - kept across compactions via the parent - > today's first words), the
    `<config>.conv-sessions.json` sidecar (NOT the engine's --session-dir, which the engine owns), /metrics'
    `live.conversation_sessions` grouping, and the Monitor's grouped rows / fold / expanded detail (every colour a
    token, both themes). One conflict (CHANGELOG's section head) kept both sides. Verified at the merged tree:
    serve.test_conversations 36 OK, serve.test_dashboard 102 OK (the no-session regression guard),
    serve.test_conv_titles_ui 7 OK.

## The ancestor check - all 17 of int-135c's list

`git merge-base --is-ancestor saguaro/q1-<branch> HEAD`, run 2026-12-08 at this report's commit:

| branch (saguaro/q1-...) | result |
|---|---|
| no-hard-stalls | OK (merged by int-135c, 848a22aac) |
| pascal-ple | OK (merged by int-135c, 97c5a2b96) |
| ple-disk-stalls | OK - see the note below |
| evict-skip-saved | OK (merged by int-135c, b85390a78) |
| ci-gpuless-1 | OK (merged by int-135c, 199791096) |
| win2-ik2 | OK (merged by int-135c, 8d3adb5d4) |
| ui-drafts-kept2 | OK (int-135c's 5f33a0682 + this run's empty merge fe8d9ddc7 records the tip) |
| lowmem-docs-check | OK (88652792c) |
| qwen4-minp-05 | OK (053a25ebc) |
| eidle-nonblocking | OK (de63023ae) |
| slot-takeover-stall | OK (e71d81f79) |
| batch-admit-fallback | OK (45f44c836) |
| save-write-volume | OK (4f57b6875) |
| kv-priority | OK (5deca5a62) |
| save-tuning | OK (894dd005f) |
| ckpt-usage | OK (b215b3bc9) |
| conv-titles | OK (f2898d539) |

16 of 17 pass the direct check. **ple-disk-stalls**: the branch's CODE is fully in the tree - its code tip
`e4e486bfd` (the review-fix cycle's last commit) is an ancestor of HEAD (int-135c merged it at `5f43fbf27`;
merge-base verified). The branch tip `846034be8` is ONE commit beyond that: a post-merge re-review's
REVIEW-RESULT.md (verdict MERGE-WITH-NITS), a task artefact the plan's drop rule removes - hence the direct
`--is-ancestor` on the tip fails while every line of code passes. The re-review was read from git: all prior findings
(H1, N1-N5) verified fixed against the tree (its own fresh runs: ple_auto_test 24/24, host_pressure_test 86/86, the
classification scan reproduced 675 reads clean); its one NEW nit (N6) is report-level prose - the dropped
REPORT's claim that `SAGUARO_PLE_AUTO_MMAP` 'still works behind an explicit --ple-io direct' is false (the knob's
`auto_mmap` branch is unreachable on every path now; the review: 'no code change is required to merge'). The knob's
fate is the manager's answer to the REPORT's open question 6 - open question 8 below.

## CHANGELOG 1.3.5

One plain-words line per user-visible item (`11b82fea2`), house format (switch named with its default, no
measurement the tree does not carry; the figures quoted are the branches' own log/plan evidence, as the section's
earlier lines do). Six new lines: slot-takeover-stall, batch-admit-fallback, save-write-volume, kv-priority,
save-tuning, ckpt-usage. No line for lowmem-docs-check (docs only - the house's reason for the docs-only branches).
ui-drafts-kept2, qwen4-minp-05, eidle-nonblocking and conv-titles carried their own lines through their merges
(verified in the section). The doc pins that read the CHANGELOG (test_docs_new_engines' speed figures) are
untouched - the additions remove no line; the full tools suite re-ran them green.

## Builds

- **CUDA: PASS.** `nice -n 19 python tools/build.py scratch/build-int135d-cuda` (a NEW dir; the recipe checked with
  --print first): rc 0, 13:05 min, `scratch/build-int135d-cuda/qfn/saguaro-qfn` built - 108,768,304 bytes, sm_75.
  The compilers' log (`build-engine.log`, the tool's own path, gitignored): 9 warnings, exactly the nine known
  pre-existing sites, none new, none in a merged range - layer.cpp x5 (3 misleading-indentation 611/3814/4256, 2
  unused n_kv 3743 / hcd 4106), verify.cpp x1 (unused f 3778), generate.cpp x1 (the unused `w` 18258, the pipelined
  timing line - pre-existing at the base, as the eidle/ckpt-usage branches recorded), conversation_file.cpp x2
  (missing-field-initializers 1395/1540, the variable named `error` - save-tuning's disclosure 4). This build is
  compile+link only; the binary was NOT run (no GPU).
- **HIP: BLOCKED on this host, substituted - disclosed.** `tools/hip_syntax_check.py` needs a ROCm install
  (`/opt/rocm/llvm/bin/clang++` or a 46 MB copy of it); this host has no ROCm (as int-135b/int-135c found, and as
  the plan itself states) - the tool exits `FileNotFoundError: /opt/rocm/llvm/bin/clang++ not found`. The house
  substitution int-135b used, both rc 0 CPU-only: `tools/check_hip_compat.py` (every CUDA name and header the HIP
  build compiles has a mapping, no inline PTX, no void* arithmetic) and `tools/check_pre75.py` (181 CUDA sources of
  the Pascal-tier engines - every sm_70+ intrinsic sits in a guard the sm_61 pass does not compile). The merges
  touched NO .cu file (eleven branches' diffs verified: generate.cpp and host C++ only), so the HIP-side risk is the
  host code's - compiled clean under CUDA with the same headers. The first real HIP build/syntax-check is the
  manager's (open question 9).

## Tests run and their results (CPU-only, one module at a time, CUDA_VISIBLE_DEVICES empty)

The plan names the two full suites; both at 0 errors:

- **tools: `python -m unittest discover -s tools -p "test_*.py"` - Ran 2491, OK (skipped=22), rc 0** (9:00 min;
  log scratch/tools-suite.log). Includes every module the merges touched: test_repeatable_switches (the three
  classification commits' subject - also run directly at the end: 5 OK), test_setup_qwen4 (qwen4-minp-05's +35),
  test_repo_tidy (green - no task file or scratch/ file tracked; this report is committed AFTER the suites, the
  house order, and is itself the known artefact the next merge drops - see open question 1), test_models_doc /
  test_docs_new_engines / test_settings_doc (the docs merges' pins), test_stall_gate / test_win4 (135c's).
- **serve: `python -m unittest discover -s serve -p "test_*.py" -t .` - Ran 1795, OK (skipped=24), rc 0** (16:02
  min; log scratch/serve-suite.log; the trailing ResourceWarnings are warnings, no failure). Includes the merges'
  own modules: test_batch_admit_fallback (10), test_conversations (36), test_conv_titles_ui (7, Node),
  test_dashboard (102), test_park_budget (save-tuning's +2).

Verification run at each merge (before the suites, all CPU-only):

- generate.cpp `-fsyntax-only` (g++ -std=c++20, the CUDA 13.1 includes, STRATA_VERSION defined) clean after every
  engine-touching merge (eidle, slot-takeover, batch-admit-fallback, kv-priority, save-tuning, ckpt-usage - rc 0,
  zero diagnostics each time); session_dir.cpp likewise (save-tuning, ckpt-usage); the new/changed CPU test sources
  (slot_takeover_test.cpp, host_pressure_test.cpp) syntax-clean.
- The switch-classification scans (the test's own logic, SRC/EXTS/READ imported from the module,
  scratch/classify_check.py) after every classification commit: unclassified empty, neither list stale, no overlap -
  the count grows 682 (at the base) -> 685 -> 686 -> 690; the final scan reads 690 engine reads, the eight new ones
  from these merges: three SLOT_TAKEOVER* REVIEW-inert, SAGUARO_CKPT_LIVE_REUSE and the four save-tuning switches
  NEUTRAL. (The save-tuning classification commit's message says '694' - a message slip, disclosed below; the scan
  and the code say 690.)
- The branch-named serve modules re-run at their merges (batch-admit-fallback's 10, conv-titles' 36/102/7) - all
  green above.
- The C++ unit-test modules the branches ran (eidle_park_test, slot_takeover_test, turn_save_test 126,
  session_dir_test 174, session_log_test 85, park_release_test 25, host_pressure_test 89, ple_auto_test 24,
  conversation_cache_test, session_log_test's new block) were NOT re-run here: the plan names no C++ module (its
  suite step names the tools + serve suites, both done), and the build configures MAYA_BUILD_TESTS=OFF. Each
  branch's report carries its own results (listed in its REPORT, retrievable from the task branch); the merged
  sources they exercise compile clean (above) and the full CUDA build compiled every one of them into the engine.

## Tests this run could not run - the manager's list

1. **The GPU runs every branch lists** (no GPU here, by rule). The consolidated set, per branch (each branch's
   REPORT carries the full list): slot-takeover-stall's card script (`scratch/slot-takeover/run.sh` on the task
   branch - the 90K-read-beside-8-slots gap before/after, the exactness check SAGUARO_SLOT_TAKEOVER=0 vs 1
   token-for-token including a 4-stage split and a --batch-mtp config, the 11:40 returning-agents shape, the
   BYIELD/BSTOP/QUIT interactions, and ONLY THEN the default flip - the plan's rule); batch-admit-fallback's live
   reproduction (P40-class --parallel 2 over ~130K: the solo fallback line and the answer COMPLETES), the 503 path,
   the ram-marker regression, the setup refusal's shapes; eidle-nonblocking's `scratch/eidle/run.sh` (the parked-in
   < 1 s gate, zero direct saves, the all-slot gap vs a 1.3.3 run) and the FAST_S=1 soak; save-write-volume's
   miner run over the production logs + the SAGUARO_CKPT_LIVE_REUSE=1 turn-save line check; save-tuning's
   `scratch/save-tuning/run.sh` (replay over the real logs, the seven-policy card A/B on mangonel CUDA and mortar
   HIP, the four new paths engine-level); kv-priority's P40 solo 1M and --parallel 2 reproductions + the lowmem-sim
   16/8 GB runs; ckpt-usage's engine-on-GPU line check (park/restore kinds, a shared prefix, a fork, a batch slot,
   an hour boundary) + the week of ckpt_use/ckpt_summary lines from production; conv-titles' live opencode request /
   live compaction / Monitor-over-a-live-session / restart-persistence checks; qwen4-minp-05's mortar A/B
   reproduction, the migration smoke on a real install, the --bench gate; eidle/ple-disk's card measurements.
2. **The real HIP build / hip_syntax_check.py** (no ROCm on this host - above).
3. **The C++ unit-test modules** in a build tree with tests on (`ctest -R ...`), if the manager prefers them over
   the branches' own g++ runs (the sources compile clean here; the counts are the branches').
4. **The engine binary itself** (`scratch/build-int135d-cuda/qfn/saguaro-qfn`): built, never run.

## Open questions

1. **This report is the known tidy artefact.** It is committed force-added past the shared info/exclude that names
   REPORT-*.md (the house way - 35d475ca4, a3aed541a, ecfa9f72d did the same; the plan's "never commit REPORT/PLAN
   files" line is the plan's, and the task instruction to write and commit this report wins, as every prior
   integration's did). test_repo_tidy will read it as tracked-fail until the next merge drops it - int-135c's
   `033d5b203` ("drop the base's task artefacts") is the precedent. The suites above ran BEFORE this commit, at 0
   errors, in the house order.
2. **The branches' own open questions** (each branch's REPORT, retrievable): lowmem-docs-check's four (the plan's
   '6 GiB VRAM' wording vs the code's host-RAM floor; SETUP.md:16's stale Disk range ~22.3-50.9; CHANGELOG 1.3.4's
   missing floors; SETUP.md:81's incomplete smaller-row sentence); qwen4-minp-05's three (TUNING.md states no Qwen4
   floor; the migration keys on qwen4_model so pre-1.3.0 Qwen4 configs are not matched - retired paths anyway; Mac
   configs write no explicit floor); eidle-nonblocking's five (the capture itself still on the batch thread - the
   chunked/side-stream capture is the next step if the card run still shows parked >= 1 s; ram_reclaim's park without
   the eidle mode; elastic idle with the cache off now keeps; the startup line's "(RAM, --session-dir)"; eidle_room
   duplicating conversation_memory_admit's arithmetic on purpose); slot-takeover-stall's six (plan item (b)'s
   restore half needs the whole request in the slot's session - a follow-up of its own; the other slots' one-step
   backings still inline; the pregrow's prefix-mode cost on piece-mode cards; draft_first at landing may differ in
   acceptance rate, not tokens; the pswpin sensitivity of the pressure rule is a policy question; the switch stays
   OFF until the card run passes); batch-admit-fallback's five (host-streaming batch slots - the structural fix,
   deferred for GPU verification; the setup check counts the budget alone, not the give path; unmarked refusals still
   end the request; the new-way admission's failures get no solo fallback either; the budget branch's message does
   not say whether the give path ran); save-write-volume's (the spread-slide identity reuse as the follow-up if the
   miner shows the slide; the spill skip needs a design pass; whether the box sets SAGUARO_CKPT_SPREAD); kv-priority's
   (why the P40 tier gave exactly 0; whether ram_reclaim should drain caches before parking; whether
   SAGUARO_ELASTIC_SLOTS_MIB should grow from the VRAM cache at runtime; the other engines' K/V growth paths);
   save-tuning's (the measured columns await the box runs; Ken's policy choice - USING.md recommends, the defaults
   stay; the other engines' save paths need the policy layer ported; the budget's day semantics); ckpt-usage's (the
   sub=first hash question - the engine logs serial= but not the prompt hash - a fair follow-up); conv-titles' (the
   sidecar location; the sidebar has no server-side surface; per-conversation disk attribution has no figure yet;
   the "What did we do so far?" continuation inherits the label without a mark).
3. **The takeover path's memory refusals keep the takeover branch's markers** (this merge's disclosure, in the
   merge commit): with `SAGUARO_SLOT_TAKEOVER=1`, a fit/save refusal at the handoff prints the takeover branch's own
   markers (ram only, no `solo`), so the batch-admit-fallback's solo continuation does not fire on that path - the
   request ends as the takeover branch specified. The switch is OFF by default until the card run passes, and the
   serial path (every default run) carries the full fallback. If the switch is ever flipped ON, extending the
   classification to the takeover's two failure sites is the small follow-up (neither branch wrote it; the merge did
   not invent it).
4. **ckpt-usage's five nits, left with the review's own framing** (MERGE-WITH-NITS, none blocking, none owed at the
   merge): N1 - the ram/disk `ckpt_use` line prints `incoming_tokens` before the paused-chunk cap lowers it
   (logging-only, the decision path untouched; "a follow-up could move the line below the cap or print both"); N2 -
   the hourly summary can slip past the hour mark under sustained load (self-correcting; noted so a week of logs is
   read with that in mind); N3 - the report's ~20595-vs-20585 hunk figure (report prose, dropped with the report);
   N4 - `rewind=` is always 0 but kind=chain (harmless; the hourly rewind= covers all cases); N5 - disk `age_s` can
   go negative on clock skew (cosmetic). Plus this run's observation on the merged tree: ckpt-usage's `w_save`
   counts a turn save at its write_turn HAND-OFF, so with save-tuning's `SAGUARO_TURN_SAVE_DELAY_S` on, a save
   dropped after the hand-off is still counted in the hourly summary's written-saves (the `turn_dropped` line says
   it; the switch is off by default, and the budget counter - note_rate_locked - counts landings only).
5. **The two `ckpt_use` channels now coexist by design** (verified at the ckpt-usage merge): this tree carries
   ckpt-usage's stderr `ckpt_use kind=...` lines + the hourly summary (telemetry for the policy decision) AND
   save-tuning's `INFO sess_event=ckpt_use` lines at rewind/disk_live/disk_ckpt/slot_grid (the server's session-event
   stream - session_event_text prints 'restore used ...'). Different formats, channels and purposes; save-tuning's
   own disclosure 3 already accepts two lines per restore (counts per-kind). A reader of both should know they are
   not duplicates.
6. **The generated-file rule stays moot**: engines/qfn/serve and tools/saguaro/extract_qfn_engine.py were deleted by
   3b064de7d; serve/qfn_engine.py is the source (its own header says so; docs/DIVERGENCE.md). Three branches edited
   it directly - eidle-nonblocking's direct-save wording, batch-admit-fallback's BADM handling, save-tuning's
   session_event_text, each disclosed (ui-drafts-kept2's STAT totals came in earlier via int-135c); the standing task
   rule ("change engines/qfn/serve/server.py and run tools/saguaro/extract_qfn_engine.py") names paths that do not
   exist in this tree.
7. **The scratch deliverables live on the task branches**: save-write-volume's mine_saves.py (`e83f1fd00`) and
   save-tuning's run.sh/replay.py/card_run.py/agent_replay.py (`66fc16b78` + `42e83afff`), eidle's and
   slot-takeover's uncommitted card scripts (their reports carry them), ple-disk's run.sh (135c). The manager runs
   them from the task branches or restores them (`git checkout saguaro/q1-<task> -- scratch/...`); test_repo_tidy
   keeps them out of the product tree.
8. **ple-disk-stalls' dead knob** (the re-review's N6): `SAGUARO_PLE_AUTO_MMAP`'s `auto_mmap` branch
   (generate.cpp's provisional-open region) is unreachable on every path now (--ple-io explicit sets
   ple_io_explicit; a non-explicit run is `auto`); the branch REPORT's 'still works behind an explicit --ple-io
   direct' claim was false and the REPORT is dropped. The manager's answer to the REPORT's open question 6: correct
   nothing (the report is gone) and either delete the dead branch + knob in a follow-up, or leave the retirement
   disclosed as it stands. No code change was required to merge (the review's own words).
9. **The HIP side is unverified beyond the substitutions** (above): check_hip_compat + check_pre75 rc 0, no .cu file
   touched, the host code compiled under CUDA - but the first real ROCm clang pass (hip_syntax_check.py with a
  --rocm copy, or a HIP build) is the manager's, on a box with ROCm.

## Run-rule compliance

Stayed inside the worktree (relative paths only; the one absolute path is the venv's python, the run rules' own
exception); no GPU run of any kind (the CUDA toolkit built and syntax-checked only); scratch/ for every temp file
and log (scratch/build-int135d-cuda, scratch/*.log, scratch/*-syntax.err, scratch/*-report.md, the survey files);
the named test modules only, one at a time (the two full suites the plan names, the four branch-named serve modules
at their merges, test_repeatable_switches directly once); no sub-agents; no cd, no git stash, no pkill/pgrep -f;
named-path commits (git add of the changed files only, never -A), no Co-Authored-By / Claude-Session / Assisted-by
lines; REPORT/REVIEW/FIX-REPORT and scratch/ files dropped from every merge; this report force-added past the
shared info/exclude that names it (the house way, disclosed above); PLAN-int-135d.md left uncommitted (the house
way). One commit-message slip, disclosed: the save-tuning classification commit (1110149ad) says '694 switches'
where the scan read 690 - the message's figure is wrong, the code and the scan are right (690 reads, unclassified
empty, verified again at the suites).