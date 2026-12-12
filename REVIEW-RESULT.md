# REVIEW-RESULT - int-137a, the 1.3.7 integration branch

**Verdict: MERGE-WITH-NITS.**

`git diff 5e3df4a14f..HEAD` (172 commits: the seventeen merges plus their nit/integration-fix commits plus the
merged branches' own history; 92 files, +8000/-1870) reviewed read-only against PLAN-int-137a.md and
REPORT-int-137a.md. No correctness bug found. Every hand-resolved conflict hunk verified sound. Every plan-named
off-card check re-run here and green - including a fresh CUDA build (rc 0, engine binary produced) and the full
serve suite (1919 tests, OK, skipped=24 - cleaner than the report's own final run, whose two environmental SIGINT
errors did not reproduce on this box). The one item that keeps this from a clean MERGE is disclosed and
deliberate: `serve/test_room_wait_bound.py` is unmigrated against the post-solo-loop contract, and CI's
"Server tests" step (.github/workflows/tests.yml:96-107) discovers the whole serve suite with no exclusion, so
this branch reddens that step as it stands (M-1). The rest are the report's disclosed follow-ups (N-1..N-4) and
three informational notes (I-1..I-3). Merge once the manager decides M-1 (migrate the module, or carry the
exclusion into the CI runner until the migration lands); nothing in the diff blocks on a code fix.

## 1. Plan/report conformance (verified, not taken on trust)

- **The seventeen merges, in the plan's order, all two-parent, each second parent exactly the plan's tip sha:**
  1 `99aaf92621`<-`7058916859`, 2 `354b0d5ccf`<-`a57cc3818e`, 3 `2c1662174c`<-`f4bca04c9a`, 4 `b25ca3d81e`<-`0160592961`,
  5 `2705c6fcdd`<-`c170f264be`, 6 `45f96bdb19`<-`48d8aeb0de`, 7 `9b94c742ae`<-`19754e22c8`, 8 `f2dd5886ae`<-`0ca0856942`,
  9 `212a8fa664`<-`64bcfc97dd`, 10 `06b1c14da1`<-`2dd6ac3ff1`, 11 `e22a9fc85b`<-`b4d71f83a9`, 12 `6d8ccfa9df`<-`8685f7bc05`,
  12b `92c0ac3b9c`<-`30806b1512`, 12c `a20630fb9e`<-`8941e39543`, 12e `ab2654e154`<-`ea6b12fe39`, 13 `e2586f74aa`<-`2948eaca00`,
  12d `512274e0de`<-`93a13157f6` (the follow-up, after 13 - checked: merge 13's generate.cpp diff mentions
  expert_cache/cap_auto nowhere, and 12d's only generate.cpp hunk is the cap call at :8470-8471, so
  `git revert -m 1 e2586f74aa` stays a one-commit operation with 12d on top). All seventeen tip shas resolve.
- **CHANGELOG:** one `### Saguaro 1.3.7 (unreleased)` section on top (CHANGELOG.md:22) with exactly 17 bullets;
  everything from `### Saguaro 1.3.6 (2026-12-11)` (CHANGELOG.md:110) down is byte-identical to v1.3.6
  (diffed against `5e3df4a14f:CHANGELOG.md` - zero difference). Zero conflict markers anywhere in the tree
  (`git grep -E '^(<{7}|={7}|>{7})'` clean).
- **VERSION:** `1.3.7-dev\n` - matches the topmost CHANGELOG heading, so serve/test_update.py's version pin holds
  (the pin test ran green inside the full-suite run, section 5).
- **Tree hygiene:** no FIX-REPORT*.md or REVIEW-RESULT*.md tracked (git ls-files: zero); REPORT-int-137a.md is
  committed (`1607919e7a`) - a disclosed deviation from the plan's line 10/11, justified in the report's section 10
  by the house precedent of force-adding the branches' own reports past the shared info/exclude (I-2);
  PLAN-int-137a.md and REVIEW-BRIEF.md stay untracked per the exclude (lines 1104/41).
- **Commit hygiene:** no Co-Authored-By / Claude-Session / Assisted-by trailers in any of the 172 commits
  (trailer scan clean; the four subject-line hits are the commits' own "no attribution lines" prose).

## 2. Findings, by severity

### M-1 (medium - the manager's decision owed before the merge; disclosed, deliberate)

`serve/test_room_wait_bound.py` is the one module the merged tree cannot run green: its scenarios encode the
removed main-context leg (the `eng.solo_leg` assertions at :227 and :256 name an attribute merge 13 deleted), and
no reviewed tree ever tested room-wait-bound against solo-loop-removal until this merge (the report's section 5
lineage checks out: the module landed in `fe7aaebbbb` between rc5 and v1.3.6; branch 13 is rc5-based and its tip
`2948eaca00` lacks the file). **The exposure is CI, not production:** .github/workflows/tests.yml:96-107's "Server
tests" step runs `unittest discover -s serve` with no exclusion, so this branch reddens that step - on an idle
machine the module FAILs 3 of 6 (verified here, section 5.9), under load it may hang (the report's run-3
observation; the step's 25-minute cap and faulthandler's 600 s dump are the only brakes). The report's handling is
sound and I verified its substance: the exclusion from its own final run is documented in the runner
(scratch/run_server_tests_137a_r4.py:4-8), the migration is deferred to follow-up 1 with a full scorecard and
lineage, the production contract is pinned by the migrated siblings (test_batch_admit_fallback, test_lone_in_main,
test_slot_solo - all green in the full-suite run), and the stated reason for not rewriting the module on top of
merge 13 (the plan's one-commit-revert requirement for 13; a test rewrite would make the revert a two-commit
operation, and the scenarios need a product-semantics decision - what the fake engines must simulate - that belongs
to the branch owner) is a judgment I agree with. **What the review adds: the CI consequence is not in the report's
follow-up list.** Before this branch merges, the manager must either migrate the module or carry the exclusion into
the CI runner (and say so in the merge record); merged as-is, CI's server-tests gate is red. See also I-3: the
report's "HANG" verdict for `SeveralWaiting` did not reproduce on this box (the test FAILs fast, 6/6 runs) - the
failure mode is environmental, the conclusion (module fails, migration owed) is not.

### N-1 (low - stale comments and dead machinery in serve/qfn_engine.py; disclosed as follow-up 3)

Verified present, all disclosed in the report's section 7.3: `_control`'s docstring (serve/qfn_engine.py:2021 -
"returns (\"done\", None) at DONE"; nothing returns that pair since merge 13 deleted the solo control mode);
"an elder waits for the main context" at :2306 and :2444 (the main context is no longer a home); the
"even in the main context alone" comment in `_leave_slot`'s ContextTooLong path at :2832-2833; and the dead carry
machinery - `carry_leg` defined at :4660 with no caller, `carry = {}` at :2407 never populated, so
`if carry and ...: add_carry(...)` at :2729-2730 is always false and `add_carry` (:4669) is dead weight. None
affects behaviour (the dead code is unreachable; the comments are comments). The report's reason for not fixing
them here holds: the file's generator pair was deleted by ancestor `3b064de7d9` (verified:
`git log --all -- tools/saguaro/extract_qfn_engine.py` ends there; `engines/qfn/serve/` does not exist; the file's
own header at :3 says "This file is the source: edit it directly"), and the integration brief forbids hand-edits
beyond conflict resolution.

### N-2 (low - the dead `pl_diag_print`; disclosed, deliberate)

engines/qfn/src/program/generate.cpp:2181 - defined, no caller (merge 13 deleted the pipelined decode loop that
held the only call). Verified as the ONE new warning in a fresh CUDA build (section 5.1); every other warning in
the build sits in files the merges did not touch or is pre-existing (dflash2.cu:321/:630, verify.cpp:4100's
unused-`f` - byte-identical to v1.3.6, diffed - and moe_fused_iq.cu:1605/:1613/:1616's gfx12-gated functions).
Leaving it is right while merge 13 stays revertable in one commit (the revert restores the caller); if 13 stays
after its card test, the one-line deletion is follow-up 5.

### N-3 (low - merge 13's nit 1, the spurious start-up WARNING; disclosed as follow-up 2)

Verified the mechanism in the merged tree: `apply_repeatable` pins `o.batch = 1`, and a one-shot run (no
`--serve`) enters the gate at engines/qfn/src/program/generate.cpp:6874, where `batch_gate::off_reason`
(engines/qfn/include/strata/program/batch_gate.hpp:17-19, `if (!serve) return "it needs --serve"`) turns batch
off and prints the WARNING naming a setting the run did not ask for. Cosmetic - every downstream read sees 0
either way - and the branch's own cycle-4 review deferred the one-line guard; carried here as disclosed.

### N-4 (low - the CHANGELOG's stale Mac clause; disclosed as follow-up 4)

Merge 13's bullet (CHANGELOG.md's 1.3.7 section, the 16th) keeps "on the Mac, whose slots do not draft yet"
verbatim per the plan's "every branch's bullets kept, user words" - but merge 12 enabled per-slot drafting on Metal
(verified: the batch-mtp gate at generate.cpp:6818-6846 carries merge 12's enabled path plus the branch's
`batch < 1` condition, no Mac refusal), so the clause is superseded. Kept-verbatim is the plan's own rule; the
wording cleanup is a next-pass item. The report flags the semantic consequence for the manager (a Mac with
`--batch-mtp` drafts again after this merge - merge 12's behaviour, not the branch's rc5-era one) in its section 2.

### I-1 (informational - a commit-message misattribution, disclosed)

`b5ee4b42cf`'s message attributes SAGUARO_SPLIT_POSTCACHE_MIB to merge 12c; the report's section 5 corrects it -
it is merge 1's Basalt StagePostCache port (`398fc2e75b`), as generate.cpp's own comment (:5851-5857) and the
CHANGELOG's first bullet say. The classification itself is unaffected (the switch is NEUTRAL, verified at its read
site generate.cpp:5857-5859: unset prices 96 MiB, `0` keeps the old shape). Commit history is immutable; the
report's correction is the record.

### I-2 (informational - REPORT-int-137a.md committed against the plan's wording)

The plan's line 10 says never carry REPORT-*.md into the tree and line 11 names the report "(uncommitted)"; the
run committed it (`1607919e7a`, force-added past the shared info/exclude line 1105). The report's section 10
discloses this as the run's recorded decision, citing the house precedent (the branches' own reports were
force-added the same way, cf. `3ed8498dad`). A disclosed deviation with a precedent behind it - the manager may
keep it or `git rm` it; either way nothing in the tree depends on it.

### I-3 (informational - the report's "HANG" verdict did not reproduce here)

The report's section 5 scorecard records `SeveralWaiting.test_several_refused_requests_are_answered_one_after_the_other`
as HANG (observed under run 3's load, via faulthandler). On this box the test FAILs fast instead - 6/6 runs
(including one under eight busy-loop cores): the request threads hit `_leave_slot`'s `not before` break
(serve/qfn_engine.py:2851-2852) and fail honestly with EngineOutOfVram; the whole module completes in 16.5 s with
3 of 6 failures, no hang. The failure mode is timing/environment-dependent (the merged `_leave_slot`'s wait loop
releases on any `before` slot's end, so a permanent wait needs a slot held forever, which the NO_ROOM fake never
does); the report's conclusion - the module cannot run green, migration owed - holds either way. Noted so the
manager is not surprised if CI shows a FAIL rather than a hang.

## 3. The brief's checks, with evidence

- **Correctness bugs:** none found. The hand-resolved hunks, the risk surface of a seventeen-merge integration,
  each verified in the merged tree:
  - merge 13's serve/qfn_engine.py (7 hunks): no dangling reference to any removed name -
    `to_main`/`to_solo`/`_claim_main`/`_left_alone`/`_end_solo_leg`/`lone_in_main`/`TO_MAIN_MIN_LEFT`/`solo_leg`
    appear nowhere in serve/qfn_engine.py or serve/server.py (the only tree hits are the unmigrated
    test_room_wait_bound.py:227/:256, M-1). `_leave_slot` (:2812) is coherent: it frees the slot, captures `before`
    under the lock, returns False when a `before` request ends (retry the slot), breaks to
    `raise_bad_finish("ram"/"vram")` when nothing runs (:2858 - the new contract's honest failure;
    raise_bad_finish at :384-391 maps vram->EngineOutOfVram, ram->EngineOutOfRam), and returns False on cancel
    (the `while ... else`); the docstring's "always returns False: a slot is tried again" matches the body (no
    path returns True), and both call sites (:2596, :2628) discard the return, which is safe for that contract.
    The room-wait-bound machinery the plan says to keep (ROOM_ELDER_TRIES/_WAIT_S, `_room_elder_set`/`_leave_slot`,
    `_leave_slot`'s room arguments with HEAD's signature and defaults) is intact and used.
  - merge 13's generate.cpp: the batch-mtp gate (:6818-6846) is merge 12's enabled path plus the branch's
    `batch < 1` condition with the stale Mac refusal dropped, as the merge message says; the fit carve
    (:7074-7093) keeps HEAD's `slot_buf` drop loop with the branch's `if (fit < 1)` wording and the cycle-3
    serve re-check (exit 2, :7088-7092).
  - merge 12's verify.cpp: the Metal `batch_launch_rows` (:4893-4913) keeps the defer-aware run/commit
    (`window_commit_rows(metal_, nullptr, err)` only when !defer) plus HEAD's `b_ar_.store(ar_on())` after it;
    the Metal `commit_deferred` branch (:5053-5062) reads no `b_ar_` - the two changes do not interact, as the
    merge message claims.
  - merge 9's qsa_prompt_attn.cu: both bank-conflict fixes kept with coherent guards - `pv_frags_hl2` defined
    under `#if !STRATA_PA_SM80` (:115-116) and called only under its `#else` (:964); `pv_frags_hl_t`
    `[[maybe_unused]]` (:134) called in the v1 kernel (:594); `pv_frags_hl` (:100) under the SM80 arms (:942,
    :1211).
  - the four integration fixes: `b5ee4b42cf` (the two new NEUTRAL entries at their verified read sites -
    qsa_prompt_attn.cu:2704, generate.cpp:5858 - and the seven stale PIPELINE entries deleted, the remaining seven
    each verified to still have a reader); `b0c2aea743` (the BADM terminator matches the engine's slot-read
    contract - generate.cpp prints DONE then BADM; the test's point unchanged); `0ea044da02` (the regenerated
    table adds exactly the eight names, `--check` rc 0); `8a35e3ad9f` (the `_turn_hist: 2` assertions match
    server.py's `_resumed_sampling` boundary field).
  - the nit commits: `dc654c57c1` (the week cap 604800 in `turn_save_delay_s`, include/maya/program/bg_writer.hpp;
    docs scoped to GLM/MM3's FIFO reality); `4019495215` (the fetch lambda gated on `KV_MODE == 4 && PREFETCH`,
    qsa_prompt_attn.cu - the dead O-B stores no longer instantiated); `051f093b84` (the ctest comment's 14-of-21);
    `3cee80b346` (expert_cache_cap_test.cpp ends with a newline - verified at the byte level).
- **Behaviour with the feature OFF unchanged:** the switch-gated features' off paths verified at their read
  sites - SAGUARO_DF2_FASTDRAFT off unless `=1` (engines/qfn/src/core/dflash2.cpp:370);
  SAGUARO_PA_Q4_PREFETCH (engines/qfn/src/kernels/cuda/qsa_prompt_attn.cu:2704, the gate mirrors mode 1's per the
  branch's review); the PF_FUSED_SM75_DN/_IQ/_KQ sub-switches on-unless-`=0` (moe_fused_iq.cu:1493/:1548/:1571)
  all under the existing off SAGUARO_PF_FUSED_SM75; SAGUARO_PF_FUSED_W8 off unless `=1` (:1695);
  SAGUARO_LOOP_GUARD_MEMO off unless set (serve/loop_guard.py:338); SAGUARO_DS4_LANE_LPT on by default via
  `saguaro_env("DS4_LANE_LPT")` (src/ds4/ds4_model.cu:13654/:13806). 12d's cap is byte-identical when not
  binding (engines/qfn/include/strata/core/expert_cache.hpp:91-95: `min(slots, n_layers*n_expert)` folded with a
  loaded profile's pairs - no profile + slots <= pairs returns slots; a well-formed profile returns the old
  `profile.size()`). Merge 13 is a structural removal with no switch - its off is the manager's card A/B and the
  one-commit revert (revertability verified, section 1). The branches' own reviews carry the per-feature
  feature-off proofs (each verdict recorded in this tree's history); my spot-checks agree with them.
- **Locks, threads, stdout:** no nested acquire of a non-reentrant lock anywhere in the diff. TurnReuse's
  `threading.Lock()` (serve/qfn_engine.py:945) is acquired in disjoint critical sections - `splice` copies the
  ring under the lock and updates its counters in separate `with self.lock:` blocks (:996-997, :1000-1002,
  :1029-1031, :1034-1035); `figures`/`remember`/`forget`/`ready` each take it once. loop_guard's `_Memo`
  (serve/loop_guard.py:351) takes hits lock-free (one dict read) and writes under the lock, with the benign
  lost/doubled-entry race documented in its docstring and covered by the branch's eight-thread test. The ds4
  store's `watch()` (src/ds4/ds4_store.hpp, `b438712b2e`) collects chunks under `mu_` and frees them after the
  lock goes - bookkeeping stays under it, the free does not. serve/file_cache.py's `resident_bytes` (:65-97)
  never raises (broad except -> None), closes its fd and munmaps in `finally`, and re-checks the file size after
  the measure (a file the engine moved reads as None). New serve-side output is single-call `print(..., flush=True)`
  (the repeatable parallel-ignored reword and the splice line, serve/qfn_engine.py / serve/server.py); the
  engine-side additions are single-call `fprintf(stderr, ...)` (the `_leave_slot` refusal line, the t75 start-up
  line per the branch's review). No new stdout line interleaving risk beyond the file's existing discipline.
- **Generated file (serve/qfn_engine.py):** the rule is moot here, verified rather than assumed - the file's own
  header (:3) says "This file is the source: edit it directly"; the generator pair the brief names
  (`engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py`) does not exist in this tree: the
  extractor was deleted by ancestor `3b064de7d9` ("QFN: serve/qfn_engine.py is the source; delete Strata's dead
  server") and `engines/qfn/serve/` is absent. Merge 13's seven hunks are conflict resolutions on the stated
  principle (drop the solo-leg machinery, keep the room-wait bound, context panel and conv-reuse); the branch's
  own conv-reuse content rode merge 8's clean auto-merge. No hand-edit beyond conflict resolution was owed or,
  so far as the diff shows, made.
- **Tests that really exercise the change:** the five plan-named CPU unit tests were rebuilt from the committed
  sources and run green here (section 5.4); expert_cache_cap_test pins 12d's cap (a regression to the
  profile-only cap fails its "a cache over the pair count is capped" check - the branch's review verified this,
  and the test's content matches); batch_gate_test's 17 checks pin merge 13's gate; admit_first_test pins 12e's
  rule; the serve-side contract tests (test_batch_admit_fallback's migrated "wait, retry, honest failure" pin,
  test_lone_in_main, test_slot_solo, test_qfn_turn_reuse's 28, test_context_panel) ran green inside the full
  suite. The card-only tests (expert_cache_segmented_test, prefill_fused_iq_test, kv_window_parity's fp16 arm)
  are built but not run here - the manager's (section 6).
- **No paths outside the repo, no secrets:** the added lines of the diff carry no secret-shaped assignment and no
  outside-repo path (scanned: `/home/`, `/Users/`, `/root/`, `/data/llm/`, `/opt/`, `/tmp/` - zero hits); the
  only external references are the credited upstream GitHub URLs in NOTICE.md and commit bodies, which is the
  house pattern.

## 4. The report's own claims, spot-checked

The report is accurate where it matters. Verified: the merge table (section 1); the CHANGELOG's 17-bullet /
byte-identical-1.3.6 state (section 1); the four latent-bug fixes and their commits (sections 2-3); the nit
commits and the deliberate not-fixes (section 4 - each disclosed item located in the tree at the cited line,
section 2 above); the nine new switches and their off values (section 9 - every read site checked, all nine
match); the CHANGELOG consolidation (the blank line restored, 1.3.6 byte-identical). Two claims needed a
correction or a nuance, both noted above: the SeveralWaiting "HANG" is environment-dependent (I-3), and the CI
consequence of the unmigrated module is not in the report's follow-up list (M-1). The report's section 5 numbers
for its own runs (1919 tests, 752.1 s, errors=2, skipped=24) are consistent with what I reproduced (1919 tests,
719 s, errors=0, skipped=24 - the two errors being the documented environmental SIGINT-deadline tests, which did
not fire on this idle box).

## 5. This review's runs (off-card, CPU only, one at a time, no GPU of any kind)

1. **Fresh CUDA build** (the plan's build check): `tools/qfn/build.sh scratch/review-137a/build-cuda --cuda
   /usr/local/cuda-13.1/bin/nvcc` - rc 0, `scratch/review-137a/build-cuda/qfn/saguaro-qfn` produced (114 MB).
   The first attempt was cut short by a host move at 5 of 8 engine files and resumed incrementally to green
   (the log: scratch/review-137a/build-cuda.log; the compilers' output: build-engine.log at the repo root,
   gitignored). The only new warning in the whole build is generate.cpp:2181's `pl_diag_print` (N-2); the
   warning-bearing merge-touched files otherwise carry exactly the pre-existing warnings the report names
   (dflash2.cu:321/:630; verify.cpp:4100's unused-`f`, byte-identical to v1.3.6 - diffed; moe_fused_iq.cu's
   gfx12-gated iqd_on/f16_gu/f16_d). My configure did not set SAGUARO_BUILD_TESTS (the report's did); the
   CPU-side test targets are covered by the standalone builds below and the branch reviews' registrations.
2. **tools/check_non_linux.py:** 31 of 31 sources, rc 0 (core/mtp.cpp included - the llama.cpp checkout is
   present), matching the report.
3. **tools/check_hip_compat.py:** rc 0, matching the report.
4. **The five plan-named standalone unit tests** (`g++ -std=c++20 -Wall -Wextra -I engines/qfn/include`, g++
   14.2.0, zero warnings): admit_first_test **ok**; batch_gate_test **17 checks OK**; repeatable_test **ok**;
   dflash2_vocab_band_test **ok**; expert_cache_cap_test **ok** (and the file ends with a newline - the
   `3cee80b346` nit verified at the byte level).
5. **tools/test_settings_doc.py:** 5 tests, OK.
6. **tools/test_repeatable_switches.py:** 5 tests, OK - the `b5ee4b42cf` fix verified (both new switches
   classified, the stale seven gone, the remaining seven PIPELINE entries each with a live reader).
7. **tools/gen_env_switch_table.py --check:** rc 0 - serve/env_switches.py is what the scan gives (the
   `0ea044da02` fix verified; its diff adds exactly the eight names, nothing removed).
8. **The three serve modules the integration fixes touched:** serve.test_qfn_control_cancel +
   serve.test_legacy_env_warn + serve.test_loop_guard - 94 tests, OK (the `b0c2aea743`, `0ea044da02` and
   `8a35e3ad9f` fixes verified; the control-cancel module no longer hangs).
9. **The full serve suite** (the plan's check, the report's documented final shape - scratch/run_server_tests_137a_r4.py,
   the whole suite minus test_room_wait_bound): **1919 tests in 719.1 s - OK (skipped=24)**. Zero failures, zero
   errors. The report's final run had errors=2 (the two SIGINT-deadline tests, test_load_crash.RealCrash and
   test_starting.RealStart); they passed here inside the full run, corroborating the report's environmental
   attribution (the 15 s subprocess-exit deadline under suite load). The 24 skips are the environment's own
   (pack tokenizers absent, the optional OpenAI SDK, Windows-only job objects - the same gates CI has).
10. **serve/test_room_wait_bound.py scorecard on this box** (the M-1/I-3 record): CancelWhileWaiting **2/2
    pass**; TooLarge's ContextTooLong test **passes**, its `test_a_prompt_within_the_context_still_waits_and_is_answered`
    **FAILs with EngineOutOfVram** (the new contract's honest failure - exactly the report's reading);
    NeverIdleServer's main-context test **FAILs**; SeveralWaiting **FAILs fast** (6/6 runs, idle and under load -
    the report's HANG did not reproduce, I-3); the whole module **6 tests, 3 failures, 16.5 s, no hang**. The
    report's per-class scorecard matches on every row except the hang-vs-fail mode, which is environmental.

## 6. GPU tests left to the manager

Nothing here ran on a card; the report's section 8 card-test list stands as written and complete for the merges
(merge 13's "nowhere slower than the release before" A/B gate plus the room-wait-bound interaction the off-card
phase could not test; merge 12's two-chat Mac A/B and the batch acceptance test; 12c's expert_cache_segmented_test
shrink/grow; 12d's expert_cache_cap_test via ctest in a GPU-enabled configure - its registration is in the
CUDA/HIP block, so a CPU-only configure does not run it; 12e's resume-first card run; 11's T4 A/B and the
_sm75_w8 variant; 9's SAGUARO_PA_Q4_PREFETCH A/B; 5's RX 9070 XT A/B with `SAGUARO_GFX12_DEFAULTS=0` as the off
arm; 4's DF2_FASTDRAFT acceptance; 2's Maya write-behind; 10's DS4/maya cards; 8's splice A/B; 3's DFlash2
Qwen4). This review adds nothing to the list: the engine build is verified off-card (5.1), and the card-only
test targets are built (the CUDA configure and the standalone builds) but unrun - their first run is the
manager's. If merge 13's A/B fails, `git revert -m 1 e2586f74aa` is the one-commit out (verified disjoint from
12d, section 1) - and with it, test_room_wait_bound.py's passing state returns untouched (the report's section 5
reasoning, which M-1's decision should weigh: migrating the module now ties it to a merge that may come back
out).

## 7. Boundaries of this review

Read-only against the diff: the only file written is this one (REVIEW-RESULT.md, committed by named path,
force-added past the shared info/exclude that names it at line 42 - the house way); no code, no test, no plan or
report file edited or committed. No GPU of any kind: no CUDA/HIP test binary run, no engine start, no
nvidia-smi; the CUDA build compiled and linked only (the binary was never executed). Relative paths only; no
`cd`, no `git stash`, no sub-agents, no questions asked; temp files and command output under scratch/
(scratch/review-137a/, the build log appended to the report's own build-engine.log at the repo root, which is
gitignored); the plan-named test modules run one at a time. Verdict line first, findings by severity, file:line
throughout.