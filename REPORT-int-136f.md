# REPORT-int-136f - the rc6 integration: thirteen branches onto v1.3.6-rc5

Role: coder. Plan: PLAN-int-136f.md. Worktree branch saguaro/q1-int-136f, base saguaro/q1-rel-136-rc5
(3e72339715, v1.3.6-rc5). No GPU work of any kind was done here: the engines were compiled, never run, and no card
was touched (no CUDA/HIP test binary, no engine start, no nvidia-smi). No sub-agents, no questions asked. Scratch
only under ./scratch (gitignored), relative paths only, named-path commits, no attribution lines.

## 0. The shape of it

Sixteen commits of my own on top of rc5: ten merges (one per branch that needed one), three review-fix commits,
two gate-fix commits, one CHANGELOG commit - and this report, force-added past the shared info/exclude that names
REPORT-*.md (the house way, cf. 3ed8498dad / 303dcafa5e; the plan's "never commit REPORT/PLAN" line and the run
brief's "commit it" conflict - the brief wins, disclosed as open question 1). All thirteen named branch tips are
now ancestors of HEAD (verified one by one at the end); no REPORT/REVIEW/PLAN/FIX-REPORT file is tracked; the tree
is clean; tools.test_repo_tidy was green before this report's force-add (it goes red on this file alone until the
next merge drops it, as int-136d/e disclosed).

The branch reports/diffs the plan names were copied in first, uncommitted: every named branch's tracked
REPORT-*.md / REVIEW-RESULT.md files are under scratch/reports/<task>/ (gitignored), read as the review record -
the plan's logs/q1-<task>-review-*.log are outside the worktree and were not read (open question 2).

## 1. The merges, one each, in the plan's order

The ancestor check (git merge-base --is-ancestor) ran before each merge, against the tree as it stood then.

1. **saguaro/q1-save-delay-default** (d2cb779c4a, based on rc5 itself) -> **0b93738615**. Clean. A finished
   turn's save waits 120 s by default (`so.turn_save_delay = std::chrono::seconds(120)` set before SessionDir's
   construction; the constructor's SAGUARO_TURN_SAVE_DELAY_S read still overrides it, =0 writes every turn),
   dropped when the chat goes on first; SETTINGS.md's row default 0 (off) -> 120, USING.md's policy table follows.
2. **saguaro/q1-monitor-all-resident** (105aff0d3f, based on rc4) -> **232abdd7de**. Clean auto-merge.
   stat_vram_hit() in tier_stats.hpp (hits/lookups, or 1.0 when every expert is in VRAM, else -1 leaves the STAT
   line's vram_hit= field out); the STAT printf takes the stored string; monitor.js's Tiers card says "All on the
   GPU" beside a full bar; file_expert_source_test pins the helper.
3. **saguaro/q1-loop-guard-repeats** (c05e963cf7, based on rc4) -> **4d40b61e82**. CHANGELOG conflict, resolved
   keeping both sides: the branch's new "### Saguaro 1.3.6 (unreleased)" section (its own creation, above the rc4
   heading) stands above this tree's rc5 section; the branch's rc4 heading is not carried (this tree renamed it
   rc5 - 3e72339715 is a one-line rename). The loop guard's collapse keeps a correct repeated answer (asked/q_at
   keep-exception, _answerless/pend floor), test_loop_guard's RepeatedQuestions (6) comes with it; 73 tests OK.
   REPORT-loop-guard-repeats.md + REVIEW-RESULT.md dropped per the house rule.
4. **saguaro/q1-room-wait-bound** (fe7aaebbbb, based on rc4) -> **7bde2558a6**. Clean auto-merge. The room wait
   is bounded (ROOM_ELDER_TRIES 3 / ROOM_ELDER_WAIT_S 60 s, then new requests wait behind the elder - room_elders,
   _room_elder_set/leave, _leave_slot's tries/since/plen), and a prompt too large for the context even alone is
   refused at once (ContextTooLong); test_room_wait_bound's fake-engine tests come with it. One judgment call,
   disclosed: the CHANGELOG line auto-merged into the RELEASED rc5 section (beside the room-wait line it extends);
   I moved it to the unreleased section - the bound is rc6 work, not rc5's. serve/qfn_engine.py is the source in
   this tree (the run brief's engines/qfn/serve/server.py + tools/saguaro/extract_qfn_engine.py pair does not
   exist here - its header says so, docs/DIVERGENCE.md, and int-136e's review recorded the same), edited as
   merged, py_compile green.
5. **saguaro/q1-port-piped-loan-graph** (83413fc4c7, based on rc4) -> **48cc9d8d9d**. CHANGELOG conflict, resolved
   keeping both sides: the branch's bullet (its window ran the wrong graph while a prompt read borrowed expert
   slots; 4 x T4: 17 of 50 benchmark jobs failed) joins the one unreleased section; the branch's separate
   "release candidate, unreleased" heading and its rc4 heading are not carried. The #9342 port: the pipelined and
   batch windows' zero-doorbell verdict is taken once at launch and served by the stored decision (window_graph.hpp,
   Verifier::pl_launch / service / batch_launch_rows / batch_serve / batch_poll, window_graph_test's 14 checks).
   NOTICE.md gains the Strata PR 9342 credit (MIT). REPORT dropped per the house rule.
6. **saguaro/q1-int-136e** (c8b006ca28 - the int lineage's tip: int-136d's base with the one-mode candidate, rc4
   merged on top, the 1.3.6 unreleased section's twenty-five bullets) -> **0e50fdf3cb**. The big one: the merge
   base is rc4 (cb90505ea7), so rc5's two commits and the five merges before it sit beside the int lineage's 261.
   Only CHANGELOG.md conflicted. Its resolution: one unreleased section on top holding our three new bullets beside
   the int lineage's twenty-five; the Monitor and save-delay bullets MOVED UP from the rc5 section (clean merges
   had placed them there, but they are post-rc5 work - the rc5 section stays exactly as released); the branch's
   rc4 heading not carried. VERSION stays 1.3.6-rc5 (ours; the int lineage's rc4 predates it). Verified past the
   markers (the int-136e report promised a later merge of its newer head would stay simple - it did): the three
   generate.cpp hunks of ours survive the one-mode rewrite in place (so.turn_save_delay before SessionDir's
   construction at :19374, stat_vram_hit's STAT field at :16311, the rc5 window-restore fix's adm_fill/slot_settles
   family at :16353/:16883/:17628/:20592); qfn_engine.py is the int lineage's version with the room-wait bound
   layered on exactly; SETTINGS.md carries the save-delay row's 120 default beside their one-mode rows; CMakeLists
   carries window_graph_test beside their test targets; file_expert_source_test carries the stat_vram_hit pins;
   NOTICE carries the #9342 credit beside theirs; one-mode symbols intact (window_plan, slot_drafter_rows at
   generate.cpp:7229, fit_solo_windows at :12207 - the review's own call sites); no solo_in_place /
   piped_mtp_on / PIPED_MTP_GROUP_HOLD reference back anywhere; py_compile green; gen_env_switch_table.py --check
   rc 0. REPORT-int-136e.md + REVIEW-RESULT.md dropped per the house rule (the DESIGN-qwen4-dflash2*.md and
   docs/design/arch14/ files are design docs, kept - the int lineage's content).
7. **saguaro/q1-port-small-fixes-1211** - SKIPPED: already an ancestor (its tip IS rc4, cb90505ea7; the plan's
   rule, checked before the merge).
8. **saguaro/q1-port-turing-qsa-gdn** (888cc31e50, based on rc4) -> **d138219a38**. NOTICE.md conflict, resolved
   keeping both credits: the #9342 window-graph credit beside the #9295 credit. The #9295 port: the prompt block
   scorer's per-call CTA range (scores_thread_br, SAGUARO_SCORES_THREAD_BR - 128..512, the smallest giving about
   4 CTAs per SM of work) and the prompt attention's Turing conflict-free probability pairs (Smem2T's p2
   (even, odd) pairs, rotated q.k partials), bitwise per the branch's report; qsa_scores_parity covers the new
   small-context range; test_repeatable_switches pins the switch (module OK). CHANGELOG's Turing bullet moved from
   the rc5 section (auto-merge placement) to the unreleased section - post-rc5 work. REPORT dropped per the house
   rule. This merge is what made the generated switch table a name behind (section 3).
9. **saguaro/q1-stall-disk-wait** (b3b93c0900, based on the int-136d tip 303dcafa5e) -> **ce9d4ad739**. The only
   conflict was REVIEW-RESULT.md's modify/delete (deleted here in the int-136e merge, modified there by the
   branch's review commit) - resolved as deleted, the house rule; the copy is in scratch/reports/. Their three
   generate.cpp hunks sat on the PRE-one-mode base and auto-merged into the one-mode tree with the fetch site
   byte-identical: step 2a's gate (best_tokens(ids) <= beat skips the folder's I/O the fetch would do no work on,
   generate.cpp:24537, inside the sdir && prompt_cache block the review checked) and step 2b's watchdog D-thread
   signal (disk_wait_thread_count() at :2071, WatchdogSample's d_threads, tick()'s IO-allowance hold). Our four
   hunks re-verified in place after the merge. session_dir_test pins the gate's contract, watchdog_test the
   D-threads block. REPORT-stall-disk-wait.md dropped; REPORT-int-136d.md stays dropped.
10. **saguaro/q1-context-panel-idle** (1f8e8534b6, based on the int-136d tip) -> **7e5f9acc16**. Same modify/delete
    on REVIEW-RESULT.md, resolved as deleted; REPORT-context-panel-idle.md dropped; REPORT-int-136d.md stays
    dropped. Auto-merged into the one-mode tree with no content conflict: ConversationCache's tokens_live_ atomic
    beside every bytes_ site with parked_tokens_live(); both VRAM lines carry parked_tok= (generate.cpp:15594,
    :15921) and the beat's fingerprint tracks it; the server's _engine_context sums only the rows with a turn and
    never claims past the engine's kv + kv_ram; _convs_list's idle rows carry no cache claims; gpu_map.py's
    ENGINE_WIDE takes parked_tok. Our generate.cpp hunks re-verified in place.
11. **saguaro/q1-p40-identity-136** (363a521fc3) -> **dc3c40747f**. A docs-only branch: its two commits are the
    P40 identity diff's report (the 1.3.5-vs-rc1 figure difference is a run-state confound, not a code diff) and
    its review (MERGE, one cosmetic path-naming nit). Both files are task reports, dropped in the merge commit per
    the house rule - the merge's tree change is empty; the branch joins the ancestry for the record, the copies in
    scratch/reports/p40-identity-136/.
12. **saguaro/q1-glm-hip-elastic-700** - SKIPPED: an ancestor by the time its turn came (int-136d merged its tip
    703f36b18f as fbb8ec6782, and int-136e carries int-136d). Ancestor-checked again after merge 6, as the plan's
    rule reads at merge time.
13. **saguaro/q1-session-hash-cost** - SKIPPED: an ancestor by the same route (int-136d merged its tip 158862324e
    as c180e4cde7).

## 2. The review nits, fixed in follow-up commits

The plan's review logs (logs/q1-<task>-review-*.log) are outside the worktree; the in-tree REVIEW-RESULT.md files
on the branches are the review record I could read (open question 2). Their findings, graded by the reviewers
themselves:

- **stall-disk-wait** (REVIEW-RESULT b3b93c0900, MERGE-WITH-NITS) -> **cb07ab7300**. The MEDIUM taken as the
  review's own one-line fix: tick() held the IO allowance on a thread in state D alone, so a real hang with threads
  stuck in D aborted at the IO allowance's 600 s instead of the plan's 60 s; now the D-thread signal needs the
  drive to be moving bytes (s.activity > activity), so a lone-D-thread hang aborts at the limit while the
  slow-drive shape the signal exists for (bytes moving under the 16/s busy threshold) is unchanged. watchdog_test's
  moving-bytes block passes as written; a new block pins the fix (8 threads in D, nothing read: Keep under the
  limit, Fire at it). The NIT taken: the NoteSlow line names the state-D threads beside the file tier. The LOW not
  taken: pinning the serve loop's gate directly needs the serve loop - the manager's card run.
- **context-panel-idle** (REVIEW-RESULT 1f8e8534b6, MERGE-WITH-NITS) -> **d295711b3b**. NIT-1: the two "not held
  now" skip lists share one constant NOT_HELD_NOW = ("idle", "on_disk") - the dead "on_disk" value (no row state
  carries it today; it is the session-file dashboard's own state) stays as the forward-compat name, written once.
  NIT-2: the held cap sums kv AND kv_ram over the merged lines instead of kv summed + kv_ram max'ed over the raw
  lines - kv_ram is a per-card BYTES field like kv (gpu_map.merge adds a card's split parts; server.py:4776 sums
  it too), and on this tree's QFN, whose kv_ram rides the primary card only, the two readings are the same figure.
  NIT-3: the proportional trim floors vram_pos and takes ram_pos = used - vram_pos, so the split still sums to
  used after a trim. INFO-1 (no kill switch) not taken - the plan named no flag, disclosed by the branch.
- **loop-guard-repeats** (REVIEW-RESULT c05e963cf7, MERGE-WITH-NITS) -> **c34ee753d5**. collapse()'s docstring
  enumerates its None returns completely (the "a loop was seen but nothing cuttable" case was unnamed); the
  cut_n += f == "content" line says what it counts (only the text pieces come back with the restored answer;
  paras -= n counts what returns). The other three nits are not code changes: the report naming two engine paths
  outside this worktree (the report is dropped), asked recording cut paragraphs' turns (documented, deliberate),
  the floor keeping a single-paragraph answer to a different question (documented collision resolution).
- **int-136e** (REVIEW-RESULT c8b006ca28): both nits are in that report's phase-2 prose (the warnings sentence,
  the layer.cpp shift +6 not +8) - report-level, nothing in the tree; the report is dropped.
- **glm-hip-elastic-700** (REVIEW-RESULT 703f36b18f): LOW-1 is a stale CMakeLists cite in the report (report-
  level); INFO-1/2/3 are disclosed facts (the fill loop has no direct CPU test - device code; the bounded fill's
  ~47 memset+sync per large grow is the intended trade; the gran==0 edge is unreachable). Nothing in the tree.
- **p40-identity-136** (REVIEW-RESULT 363a521fc3): one cosmetic path-naming nit in the report - report-level,
  dropped with it.
- The branches with no in-tree review artifact (save-delay-default, monitor-all-resident, room-wait-bound,
  port-piped-loan-graph, port-turing-qsa-gdn, session-hash-cost, port-small-fixes-1211): their review logs were
  unreachable, so any nits they carry are unknown here (open question 2). port-piped-loan-graph's REPORT carries
  its own follow-up candidates (the pipelined path's unchecked h_plan_err_ - a pre-existing gap, #871's
  per-window refresh's job, Q3; batch_serve's entry PLE-flag raise timing, Q4) - left as the report leaves them.

## 3. The gate fixes (the CPU gates' reds, both merge-caused or pre-existing-red)

- **683466edd9 - host_pressure_test's stale block.** The qfn CPU suite's first run failed it: the
  slot-takeover-stall block (added by 5a466dae17 AFTER a933b562c1 set kSwapinBarPages = 256) expects
  pressure_now() true for ONE swapped-in page between two 1 Hz samples - the rule a933b562c1 deliberately retired
  (PLAN-ple-disk-stalls item 3: the 12-07 11:56:24 incident's lone pswpin page entering the ladder on a 146 GB-
  available box and halving the PLE row cache for nothing; the same file's own bar-1/bar-256 checks and
  generate.cpp's stage line pin the rate). Red on rc5 itself - NOT merge-caused (the merges touched neither file;
  it surfaced because this run configured the suite with SAGUARO_BUILD_CONVERSATION_TESTS=ON, which earlier
  subsets did not). The block now pins the bar's rule both ways: one page is no pressure, the bar's rise (256
  pages a sample) is; 92 checks pass.
- **477df25c7f - the serve suite's five reds.** (1) serve/env_switches.py regenerated (tools/gen_env_switch_table.
  py, --check rc 0, 1871 switches, the diff one line in): the port-turing-qsa-gdn merge added the engine's read of
  SAGUARO_SCORES_THREAD_BR and the generated table was a name behind - the same merge-caused class int-136d fixed
  in b46c62ec34 and int-136e in cdb46a1315; test_legacy_env_warn's table-vs-scan check passes. (2)
  serve/test_qfn_admit_order.py's engine_without_process factory gains room_elders/room_blocked - the
  room-wait-bound merge's _ctl_wait reads them and the factory builds the admission state by hand, so its four
  tests timed out (AttributeError in the worker thread - latent on the branch, which ran only its own module);
  the real engine's __init__ sets both, the factory now mirrors it.

## 4. The CHANGELOG and NOTICE

- The plan's "one CHANGELOG line under 1.3.6 in user words" -> **082f590579**: one bullet in the unreleased
  section covering the two merged branches that deliberately left their line to the manager (stall-disk-wait's
  report, context-panel-idle's report section 5): a slow drive no longer gets the engine killed mid-request, and
  the Context panel counts what the engine holds now. The unreleased section now carries a line for every
  user-facing change merged here: the five rc5-base branches', the int lineage's twenty-five, the Turing port's,
  and this one.
- The CHANGELOG's shape, disclosed: one "### Saguaro 1.3.6 (unreleased)" section on top (loop-guard's creation,
  kept), then the rc5 section EXACTLY as released - the Monitor and save-delay bullets that clean merges had
  placed in it moved up (post-rc5 work), the room-wait and Turing bullets likewise (section 1). No rc4 heading
  carried (this tree renamed it rc5).
- NOTICE.md: the two new port credits came with their merges (#9342 at :18-23, #9295 at :24-29, both Strata MIT)
  beside the int lineage's credits (+116 lines from int-136e). No Project Maya Attribution License code was
  ported here; both new ports are MIT and credited in NOTICE.md and the merge commit bodies. The new switch is
  ours: SAGUARO_SCORES_THREAD_BR.

## 5. The gates run, all CPU-only, one at a time (venv python, nice -n 19, CUDA_VISIBLE_DEVICES= hidden)

- **sm_75 CUDA build** (tools/build.py --backend cuda --arch 75, the new scratch/build-int136f-sm75; llama.cpp
  fetched at the pin 3cf03257f into third_party/llama.cpp by the build's own getter): GREEN, rc 0, 8:05,
  **saguaro-qfn = 111,404,992 bytes** (scratch/build-int136f-sm75/qfn/saguaro-qfn) - compiled, NEVER run. The
  8 host warnings are int-136e's count and kinds, all pre-existing: 5 layer.cpp, 2 conversation_file.cpp,
  verify.cpp:4100 (unused variable 'f' - the review's own cite). The device/kernel warnings are the pre-existing
  family (native_mmvq 147, native_bf16 32, iq_kernels ~27, qsa_decode_attn 2, qsa_select 2) - the two qsa_select
  ones sit in regions the #9295 port did not touch (its hunks are at 1669/1693/2122/2241; the warning lines only
  shifted, verified against rc4). No new warning from any merged hunk.
- **qfn CPU test modules** (engines/qfn configured standalone, no CUDA: -DSAGUARO_BUILD_TESTS=ON
  -DSAGUARO_BUILD_CONVERSATION_TESTS=ON - both default OFF because tests/CMakeLists.txt is not committed;
  288/288 targets, 0 warnings, the new scratch/build-cpu): **135 of 137 ctest tests pass**. The 2 failures are
  pool_tasks_test (Timeout) and pool_cores_test (Failed) - the two NUMA-split pool tests .github/workflows/
  tests.yml's own comment (0789010472, 12-07) documents as "assume a single-node topology and fail on a multi-
  node host" (this box has 2 NUMA nodes, the tests' own output says so; docs/design/arch14/gpuless-ci.md). Pre-
  existing and environmental: no merged commit touched engines/qfn/src/kernels/cpu/ (the pool sources) or the
  tests. The third failure of the first run (host_pressure_test) was the pre-existing-red fixed in 683466edd9
  (section 3); the suite's second run: 135/137, the two documented.
- **serve/ unit tests** (unittest discover -s serve): first run 1881 tests, 5 failed (the two merge-caused reds of
  section 3); after the fixes, the full re-run: **1881 tests, OK, 24 skipped** (rc 0).
- **tools/test_settings_doc.py**: 5 tests OK.
- **HIP syntax** (tools/check_hip_compat.py): rc 0 - every CUDA name and header the HIP build compiles has a
  mapping, no inline PTX, no void* arithmetic, no CUDA-only declaration the HIP build uses.
- **check_non_linux** (tools/check_non_linux.py - run because the int-136e merge touched shared core): rc 0,
  31 of 31 sources (the Linux and non-Linux worlds compile and define the same strata:: symbols).
- **tools/gen_env_switch_table.py --check**: rc 0 after the regeneration.
- **tools.test_repo_tidy**: OK (green before this report's force-add).
- During the merges, one at a time: test_loop_guard 73 OK (the branch's count), test_repeatable_switches OK,
  test_context_panel 22 / test_park_budget 18 / test_conversations 37 / test_dashboard 102 / test_conv_titles_ui +
  test_right_now 14 OK (every count matching the context-panel review's re-runs), test_legacy_env_warn 13 +
  test_qfn_admit_order 4 + test_room_wait_bound 6 OK after the fixes, watchdog_test standalone (g++ -std=c++20
  -Wall -Wextra -Werror) builds clean and passes with the new block, py_compile green on every touched serve file.

## 6. What differs from the sources

- Nothing in the merged branches' code was rewritten: every merge took the branch's side whole except the files
  listed in section 1's conflicts, and the three review-fix commits (section 2) are the only deliberate changes
  to merged code - each one the review's own suggested resolution, each disclosed above.
- The CHANGELOG's section shape (section 4) is the one judgment the integration made: the rc5 section stays
  exactly as released, post-rc5 bullets live in the unreleased section.
- The p40-identity-136 merge is empty in the tree (its only content is task reports, dropped per the house rule).
- The int-136e merge carries the int lineage's 261 commits (int-136b/c/d's work, the one-mode candidate, rc4) -
  reviewed and reported by int-136c/d/e themselves; this report does not re-review them.

## 7. The manager's card list (the GPU work left to the manager - nothing here ran on a card)

1. The merged binary's first start: scratch/build-int136f-sm75/qfn/saguaro-qfn (111,404,992 bytes, compiled
   never run) - the standing candidate gate (release-gate smokes, the 4 x T4 split, the RX 9070 XT box).
2. #9342's own list (the branch's REPORT): ctest -R window_graph_test on the build, the 50-job
   SLOT_ADMIT/PIPED_CONCURRENT scenario on the 4-T4 split that failed 17 of 50 before, the loan A/B and the VRAM
   diff; the sm_75 + gfx1201 builds (the sm_75 one is done here; the gfx1201 HIP build is not - no ROCm on this
   host) and the HIP syntax check on a ROCm host (check_hip_compat passes here, source-only).
3. #9295's T4 A/B: the scorer's per-call CTA range (upstream's Quadro RTX 6000: 170.6 -> 70.3 ms on a cold 16.5K
   Qwen4 read; the T4 figure is owed), SAGUARO_SCORES_THREAD_BR unset against a fixed value, top-1 agreement and
   prompt tok/s.
4. The int lineage's carried card items (int-136e's list, unchanged by this integration): the gfx1201 HIP build
   and the on-card arms of SAGUARO_GLM_ELASTIC_ZERO (mortar's load refusal, the bounded fill), SAGUARO_PF_FUSED_IQD
   and SAGUARO_PF_FUSED_SM75 (top-1 vs FP16, the KL gate, prompt tok/s), SAGUARO_DF2_QWEN4 / SAGUARO_DF2_HEAD_Q4
   (acceptance, A/B, VRAM), SAGUARO_PCIE_FAST_LINK (the per-host A/B, tools/card_tests/pcie_fast_link_ab.py),
   SAGUARO_DS4_COPY_PART (the PR 1649 card run's repeat), SAGUARO_GLM_PREFILL_ATTN_TILED / SAGUARO_GLM_PASCAL_MMQ
   (the P40 sm_61 builds need a CUDA 12.x toolkit), SAGUARO_BATCH_SLOT_RECLAIM (the reclaim A/B, including on
   one-mode), SAGUARO_CUDA_STACK_BYTES (the stack-frame A/B), the Mac lone-in-main run, and the gate's first real
   run over the mangonel unload path.
5. room-wait-bound on card: a request no slot has memory for becomes an elder after 3 refusals or 60 s and gets
   the main context; a prompt too large even alone is refused at once with its sizes (ContextTooLong reaches the
   client as context_length_exceeded).
6. save-delay-default on card: the 120 s default's write-behind under real traffic (~1/5 of mangonel's writes
   before), a returning chat's next save covering both, SAGUARO_TURN_SAVE_DELAY_S=0 restoring the old shape.
7. stall-disk-wait on card: the slow-storage scenario (the incident's shape), the watchdog's D-thread signal
   holding the allowance on a slow drive and the new one-page-is-noise rule (683466edd9) not entering the ladder,
   the NoteSlow line's new wording, and the fetch-site gate under a new chat's first read.
8. context-panel-idle on card: the mortar reproduction (the page shows the engine's held figures, 690K not 3.73M;
   Parked shows parked_tok=), the cap's trim under a genuine over-claim, and the other engines' absent parked_tok=
   reading "-".
9. loop-guard-repeats: optionally a served-chat smoke on any card (the review's own note; none owed - pure Python
   prompt construction).
10. The two documented multi-node pool test failures (pool_tasks_test, pool_cores_test) are the gpuless-ci
    follow-up's - not card work, but the manager's if a green CPU suite on this box is wanted.

## 8. Open questions

1. The plan says the report is not committed; the run brief says to commit it - the brief wins (the house
   precedent: int-136c/d/e, rc1-soak-mac, session-hash-cost), so this file is force-added past the shared
   info/exclude that names REPORT-*.md, and tools.test_repo_tidy is red on it alone until the next merge drops
   it, as int-136d/e disclosed. The PLAN stays uncommitted per both.
2. The plan's review logs (logs/q1-<task>-review-*.log) are outside the worktree and were not read; the in-tree
   REVIEW-RESULT.md files served as the review record. The seven branches with no in-tree review artifact have
   no readable review here - if their logs carry nits, they are unfixed.
3. The CHANGELOG's section shape (section 4) is a judgment: the rc5 section stays as released and post-rc5
   bullets live in the unreleased section, including two (Monitor, save-delay) that clean merges had placed in
   the rc5 section. If the manager prefers the cumulative reading (the rc lineage's rc4->rc5 rename pattern),
   the move is one commit to revert.
4. pool_tasks_test / pool_cores_test fail on this 2-NUMA-node host exactly as tests.yml documents; the gpuless-ci
   follow-up (docs/design/arch14/gpuless-ci.md) owns making them topology-aware. Not addressed here.
5. stall-disk-wait's review LOW (the serve loop's gate pinned only through the SessionDir contract) needs the
   serve loop - the manager's card run, not a worktree test.
6. port-piped-loan-graph's REPORT follow-up candidates stand: the pipelined path's unchecked h_plan_err_ (a
   pre-existing gap, #871's per-window refresh's job - Q3) and batch_serve's entry PLE-flag raise timing (Q4).
7. The int-136e review's two report-level nits (the phase-2 warnings sentence, the layer.cpp shift +6 not +8)
   and glm-hip-elastic-700's stale CMakeLists cite are report-level facts about dropped reports; noted here so
   they are not lost, nothing in the tree changes for them.
8. The carried int-136d/e design questions (the generate.cpp fallback budget's P124x cap - LOW-2;
   pin_cache_complement's kv>0 CPU test - LOW-1; the context panel's per-conversation attribution and the cap's
   looseness) stand as their reports leave them.

## 9. Boundary

No GPU touched: no CUDA/HIP test binary run, no engine started, no nvidia-smi, no card read. Builds only (the
sm_75 engine, the CPU test programs), every test CPU-only with the GPU hidden, one at a time, under nice -n 19.
No sub-agents, no questions asked. Nothing outside the worktree read, listed or written (the venv python is the
run brief's named exception; the llama.cpp fetch is the build's own getter into third_party/ inside the worktree;
the manager's build in /opt/llm/saguaro left alone). Scratch only in ./scratch. Named-path commits throughout,
one per part, no attribution lines.