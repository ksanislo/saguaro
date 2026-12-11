# REPORT-int-136e - int-136d on top of the one-mode candidate, then on top of the released rc4

Role: coder. Plan: PLAN-int-136e.md (its ADDED 12-11 08:45 line included). Worktree branch
saguaro/q1-int-136e. No GPU work of any kind was done here: the engines were compiled, never run, and no
card was touched. No sub-agents, no questions asked. Four commits: the phase-1 merge, its env_switches
follow-up, the phase-2 merge, and this report (committed with -f past the shared exclude - see section 6).

- phase 1: `git merge saguaro/q1-onemode-rc3` (985152f4f8) into 303dcafa5e (the int-136d tip) ->
  **df42ddcae0** (62 files against the first parent: 8 added, 4 deleted, 50 modified), follow-up
  **cdb46a1315** (serve/env_switches.py regenerated).
- phase 2: `git merge v1.3.6-rc4` (cb90505ea7, the released one-mode head = 985152f4f8 + 13 commits,
  16 files +679/-86) -> **6ca649b692**.
- VERSION after phase 2: **1.3.6-rc4** (the plan's ADDED line; our 1.3.6-dev gives way - the one named
  rule-2 exception). CHANGELOG keeps both sides (section 2).

## 1. Phase 1 - the one-mode candidate (985152f4f8), the plan's rules 1-3

### 1.1 The conflicts and the choice made

The plan listed six candidate files; only four actually conflicted, one hunk each. verify.cpp and
native_qsa_indexer.cu did not conflict: our net change to them since the merge base (0f8aac4cf1, rc1) is
zero, so theirs was taken whole.

- **CHANGELOG.md** - kept both sides: their two one-mode lines and our SAGUARO_NUMA_CARD line (rule 2;
  the section restructuring came with rc4 in phase 2, section 2).
- **docs/SETTINGS.md** - took their rewritten SAGUARO_BATCH_MTP row (one-mode: on with 2 or more slots,
  the window_plan.hpp rule - rule 1, the one-mode side decides the decode path's documentation) and kept
  our SAGUARO_BATCH_SLOT_RECLAIM row (rule 2).
- **engines/qfn/include/strata/program/batch_groups.hpp** - kept Strata PR 8765's two guards our side had
  (`slot_drafter_rows`, `struct SoloWindows` / `fit_solo_windows`), took their one-line SAGUARO_PIPED_MTP
  comment, and dropped `piped_mtp_on` - one-mode retires the switch and nothing calls the helper any more
  (rule 1; verified: no reference to it, or to solo_in_place, PIPED_MTP_GROUP_HOLD or SAGUARO_PARALLEL_SOLO,
  survives anywhere in the tree).
- **tools/test_settings_doc.py** - dropped the SAGUARO_SOLO_IN_PLACE expectation (the switch is retired by
  one-mode), kept SAGUARO_BATCH_SLOT_RECLAIM, and left SAGUARO_STALL_WARN_MS in the shared engine block
  only (our move from int-136d, not duplicated - rules 1 and 2).

Rule 3: `git rm REPORT-int-136d.md REVIEW-RESULT.md` - the tracked agent task files of both sides, in the
merge commit itself (tools/test_repo_tidy.py's pattern; the shared .git/info/exclude keeps new ones out).
rc4's tree carries none (checked at every depth), so phase 2's rule 3 was a no-op.

### 1.2 Rule 1 audit - the decode path is theirs, and every int-136d fix survived

Their side rewrote generate.cpp (~2235 diff lines) to the one-mode window pump (one pump, window_plan.hpp,
reads and restores in the slot, resting slots, one slot exit); our side had 29 hunks in the same file.
Compared hunk by hunk (`git diff saguaro/q1-onemode-rc3 -- ...generate.cpp`, 555 lines): all 29 survive
1:1. They sit in the regions their rewrite kept - start-up, the drafter load, the RAM tier, the NUMA-card
bind, the session-save paths. Nothing of ours lived in a deleted path (the serial batch step, the paired
verifier/drafter entry points, solo_in_place), so no fault fix needed bringing to the new path - the plan's
"say where" has nothing to say. The symbols our hunks call are all present after the merge: split_same,
shared_expert_arena, tier_room, committed_kv_bytes, set_taps_mix (verify.hpp:395, prefill.hpp:352),
MtpDrafter::load/set_max_drafts/set_ple_session/kv_state, window_plan::Limits::mtp_alone/mtp_shared.

Rule 2: every other int-136d change stays. The both-sides files were audited past the conflicts:
serve/qfn_engine.py (our EngineStuck / err_pump / lifecycle hunks and their routing rewrite are disjoint;
py_compile green; their seven serve modules and our nine all pass), engines/qfn/CMakeLists.txt (our three
test targets + the kq comment rename beside their changes), expert_source.cpp, peer_experts.cpp,
batch_groups_test.cpp, docs/FEATURES.md, tools/test_repeatable_switches.py. No reformatting or moving of
their code (the plan: a later merge of its newer head must stay simple) - phase 2 confirmed the promise:
rc4 merged onto this tree with two conflicts, neither in engine code.

### 1.3 Follow-up cdb46a1315 - serve/env_switches.py regenerated

One-mode retired four switches (SAGUARO_PIPED_MTP_GROUP_HOLD, SAGUARO_SLOT_KEEP, SAGUARO_SLOT_KEEP_MIN,
SAGUARO_SOLO_IN_PLACE) and added three (SAGUARO_KV_VERIFY_FILE, SAGUARO_TEST_YARN_REFUSE,
SAGUARO_WAIT_GUARD). The generated table (1870 switches) was regenerated with
tools/gen_env_switch_table.py (--check rc 0 after). Phase 2 needed no such follow-up: rc4 adds and removes
no switch (the --check passes on the merged tree, rc 0).

## 2. Phase 2 - tag v1.3.6-rc4 (cb90505ea7), the plan's ADDED line

rc4 = 985152f4f8 + 13 commits: a lone request drafts in the main context where the slots cannot (Mac's
batch slots draft nothing - the serve side of b0becb4761), a request no slot has memory for waits for room
instead of failing, a read's host buffers grow by powers of two, a whole-device wait off the serving thread
gets its turn between two windows, fresh_room reads the picture encoder's share, slots take VRAM nobody
uses before an idle chat rests or an expert leaves, the read queue's thread leaves the host thread's core,
a std::min<size_t> for the CPU rows cap, the release gate unloads mangonel's model through llama-swap's own
unload call and never stops llama-swap (333f5b46d9 - it carries live sessions to the other hosts), and the
release notes.

### 2.1 The conflicts and the choice made (two)

- **VERSION** - stays 1.3.6-rc4 (rc4's side). The plan's ADDED line names it; our 1.3.6-dev gives way.
  This is the one rule-2 exception, and it is the plan's own.
- **CHANGELOG.md** - keeps both sides, in the file's own conventions: our "### Saguaro 1.3.6 (unreleased)"
  section (the int-136d/int-136c entries) on top, then rc4's release section exactly as released (its
  heading, its five bullets, the "#### Since 1.3.5 (rc1, 2026-12-10)" subheading), then the rc1 list under
  that subheading. One move was needed: the rc1 list's own first bullet (the host RAM plan / locked-PLE-table
  line) had been left in the middle of our block by the phase-1 auto-merge (our branches had inserted
  entries around it); it goes back to the top of the rc1 list it belongs to, followed by a blank line and
  "The HIP build takes gfx90a", as in the base. rc4's Mac bullet merged in its own place further down,
  untouched. The next release's notes will restructure the top (as cb90505ea7 did for rc4); nothing here
  forecloses that.

### 2.2 The auto-merged files, audited

- **engines/qfn/src/program/generate.cpp** and **serve/qfn_engine.py**: our int-136d hunks and rc4's new
  hunks do not textually overlap. Rule 1 holds - rc4 is the released one-mode head and decides the decode
  path, and nothing of ours sat in a path rc4 deleted (rc4 deletes nothing; it adds), so again no fix needed
  porting. Verified past the auto-merge: the merged generate.cpp carries rc4's new lines (six distinctive
  ones grepped, all present) and the merged-vs-rc4 diff is exactly our 29 hunks - nothing lost from either
  side. In qfn_engine.py rc4's lone-in-main family is in (_claim_main, _left_alone, _end_solo_leg,
  _leave_slot) and the function rc4 replaced (_leave_slot_or_fail) is gone with no reference left;
  py_compile green; our lifecycle hunks (EngineStuck, err_pump) are exercised by test_exit_save below.
- **tools/release_gate.py** and **tools/test_release_gate.py**: rc4's mangonel-unload block takes its side
  as the plan's line says (MANGONEL_UNLOAD - the llama-swap unload call, the key file, the restore block
  with no systemctl) and our win-host block (the Windows 11 VM on mortar, +440 lines from int-136c's
  reviewed merges) stays beside it under rule 2 - the two never touch the same lines. 109 gate tests pass.
- The ten rc4-touched files our side never touched (window_guard.hpp, capture_lock.hpp, slot_idle.hpp,
  layer.cpp, prefill.cpp, slot_idle_test.cpp, window_guard_test.cpp, docs/RELEASE-CHECKS.md,
  serve/test_lone_in_main.py, serve/test_batch_admit_fallback.py) are byte-identical to rc4 (diff 0).

## 3. The compile gates (no GPU)

- phase 1: the sm_75 engine build (tools/build.py scratch/build-int136e-sm75 --backend cuda) - green in
  7:09, the binary compiled and never run. Its 8 host warnings are all pre-existing: the merged layer.cpp,
  verify.cpp and conversation_file.cpp are byte-identical to their tip (diff 0 - our side never touched
  them), and the expert_source.hpp hunks do not reach the prefetch declarations at 699/1390 that draw the
  #611-D remarks. The nvcc #128-D/#20058-D remarks sit in kernel files the merge does not touch.
- phase 2: the compile check the ADDED line asks for - on mangonel (this host), `nice -n 19`, `--parallel 8`,
  incremental in the same tree (scratch/build-int136e-sm75/qfn, SAGUARO_BUILD_TESTS=ON so rc4's changed test
  sources compile too): 581/581 steps, **saguaro-qfn 111,404,456 bytes**, ~5.5 min, green, never run. The
  only host warnings are the same five pre-existing layer.cpp ones (same kinds as phase 1, line numbers
  shifted by rc4's +8 lines); none in generate.cpp, prefill.cpp, window_guard.hpp, slot_idle.hpp or
  capture_lock.hpp. The manager's own build running in /opt/llm/saguaro at the time was left alone (our
  build ran at nice 19 under it, as instructed).

## 4. Tests run and their results (all CPU, one at a time, the venv python)

### 4.1 Phase 1 - python modules (all OK)

tools.test_settings_doc 5; tools.test_repeatable_switches 5; tools.test_repo_tidy 1;
tools.check_hip_compat rc 0 (its SyntaxWarning predates both sides); serve.test_legacy_env_warn 13;
serve.test_exit_save 24; serve.test_slot_solo 3; serve.test_batch_admit_fallback 11; serve.test_priority
101 (122.7 s); serve.test_qfn_read_beats 2; serve.test_qfn_slot_alloc 15; serve.test_qwen4_yield 2;
serve.test_turn_metrics 14.

### 4.2 Phase 1 - engines/qfn (CPU-only build scratch/build-qfn-cpu, -DSAGUARO_NATIVE_EXPERTS=OFF, later
-DSAGUARO_BUILD_CONVERSATION_TESTS=ON; 94 tests registered)

Built and run rc 0, by name: admit_reuse_test, batch_groups_test, batch_read_test, conv_cache_test,
coupled_draft_test, df2_pack_gate_test, draft_policy_test, eidle_park_test, fast_lane_test, gpu_numa_test,
loan_room_test, mtp_prefill_elision_test, numa_cpus_test, pcie_fast_link_test, prefill_plan_test,
read_gap_test, read_progress_test, repeatable_test, resident_policy_test, session_log_hash_test,
slot_grid_test, slot_idle_test, slot_persist_test, slot_takeover_test, stall_watch_test, suffix_drafter_test,
vlen_pause_test, vlen_preempt_test, window_evict_test, window_plan_test - then, for the touched-file
coverage the first pass had left open: br_gate_test, conversation_cache_test, conversation_host_copy_test,
conversation_split_failure_test, idle_reclaim_test, layer_pause_test, platform_numa_test, session_opts_test.
Plus engines/qfn/tests/core/guarded_waits_test.py (rc 0 - registered only in the CUDA CMake section, run
directly) and window_guard_test built standalone (g++ -std=c++20 -Wall -Wextra, the CPU-only test by its own
terms): all passed.

### 4.3 Phase 1 - one pre-existing link gap, disclosed, not a regression

**expert_multi_test does not link under -DSAGUARO_NATIVE_EXPERTS=OFF**: the `if(SAGUARO_NATIVE_EXPERTS)`
block at engines/qfn/CMakeLists.txt:2070 keeps q2_avx1.cpp (and its siblings) out of strata_kernels_cpu,
while expert_layout.cpp - in the library unconditionally - calls q2_0_gguf_rows_multi_avx1_legacy (the
burst-b1 chunking call, d20b5ac15d, present on both sides since before either merge; the file is not in the
merge's diff at all). The branch's own build (NATIVE_EXPERTS on) links and skips it (exit 77, no AVX-512
here). It is not a test of a merge-touched file and neither side's change could have caused it; left as it
is (the plan is a merge, not a fix), noted as a follow-up candidate in section 6.

### 4.4 Phase 2 - the touched parts (all OK)

serve.test_lone_in_main 14 (rc4's new module, 38.4 s); serve.test_batch_admit_fallback 14 (was 11 - rc4
added three); tools.test_release_gate 109 (rc4's mangonel-unload tests beside our win-host tests);
serve.test_exit_save 24 (our lifecycle hunks against rc4's +138 routing lines); serve.test_slot_solo 3;
serve.test_qfn_slot_alloc 15; tools.test_repeatable_switches 5; tools/gen_env_switch_table.py --check rc 0.
C++: window_guard_test rebuilt standalone against rc4's 44-line header change and its +27 test lines -
all passed, exercising the new whole-device-wait refusal ("CUDA3 had no moment between two windows for
0.1 s"); slot_idle_test, layer_pause_test and prefill_plan_test rebuilt from the merged sources (rc4 changed
slot_idle.hpp +8, layer.cpp +8, prefill.cpp +26) and run rc 0. The engine compile gate is section 3.

## 5. The manager's card list (the GPU work left owed)

No GPU work of any kind was done here, per the plan. Left to the manager:

- **The merged sm_75 engine binary** (scratch/build-int136e-sm75/qfn/saguaro-qfn, 111,404,456 bytes) -
  compiled twice here (phase 1 fresh, phase 2 incremental), never run. A first start on a card is the
  manager's; it is the first build that carries one-mode + rc4 + int-136d together.
- **rc4's own card items** (owed by the released head, now merged): the Mac lone-in-main drafting run
  (b0becb4761 - engines whose slots draft are sent the same commands as before; the Mac answer path is the
  change), the wait-for-room behaviour under a full slot grid, the read-buffer growth fix on a long prompt,
  the whole-device-wait turn on a busy engine, slots taking free VRAM before an idle chat rests, and the
  read-queue thread's core move.
- **The one-mode candidate's standing gate** (the candidate's own process, still owed on the merged tree):
  the window pump, resting slots, slot admission and the fast lane - the 12-10 A/B figures in the candidate's
  REPORT-solo-mode-flag-3 (in its history at 912118e498) are what the card run reads.
- **int-136d's four branch items** (from its REPORT, dropped per the house rule - working copy in the
  history at 303dcafa5e; all still owed, now on top of the merged tree): session-hash-cost - the on-card run
  that decomposes the 561 MiB hashed / 282 MiB written turn save, the cold-cache check, the standard
  conversation tests; qfn-ram-tier-overcommit - the file_expert_source_test ctest (needs the CUDA toolkit)
  and the gate re-run on a Paul-like box (`./saguaro.sh --setup --yes --no-start --ram-budget-gib 12` on
  31 GB RAM + P40 with Qwen4-35B-A3B UD-Q4_K_XL: the shrunk tier loads, `"gpu": [1]` keeps, no OOM) plus
  the LOW-2 P124x-cap nod; glm-hip-elastic-700 - the gfx1201 HIP build (no ROCm here) and the on-card arms
  (defaults with SAGUARO_GLM_VMM_DEBUG=1; SAGUARO_GLM_ELASTIC_ZERO=0 bisect) and the 10-clean-starts proof
  if a start loads; rc1-soak-mac - the live soak run over mac's production log (tools/soak_report.py, the
  section-2 command) and the reading of its section 5.
- **The merge-interaction A/B**: SAGUARO_BATCH_SLOT_RECLAIM on top of one-mode slots - the reclaim frees the
  carves of the slots that are not kept, and one-mode changes which slots those are; unset against =1 on a
  card, tok/s and the expert count.
- **The release gate's first real run** exercises rc4's mangonel unload path (the model comes off through
  llama-swap's unload call, llama-swap stays up and keeps carrying the other hosts' sessions) and - whenever
  a Windows VM on mortar is reachable - our win-host steps.

## 6. Open questions

- **The report's own commit** - the plan says "REPORT-int-136e.md (not committed)"; the operator's
  instruction for this run says to write it and commit it. The operator instruction wins, and it is the
  house way when asked (cf. 4335a9de9 and the burst-b1 report, both added with -f past the shared exclude).
  Consequence, disclosed as int-136d disclosed it: tools/test_repo_tidy.py is red on this one tracked file
  until the next merge drops it under rule 3. PLAN-int-136e.md stays untracked, as the exclude intends.
- **expert_multi_test's NATIVE_EXPERTS=OFF link gap** (section 4.3) - pre-existing on both sides; a
  follow-up would either put q2_avx1.cpp (and siblings) in the library unconditionally or gate
  expert_layout.cpp's q2 legacy call behind the same option. Not done here: the plan is a merge.
- **The serve suite's known flakes under full-suite load on this shared box** (int-136d's RealCrash /
  RealStart 15 s shutdown timeouts, session_dir_test's timing-dependent cap) - untouched by either merge;
  noted for recurrence, not reproduced here (the modules above pass in isolation).
- **Carried from int-136d, for the manager, none blocking**: session-hash-cost's four design questions (the
  engine-side keep-mask extension over the deterministic re-read region, the production split,
  SAGUARO_CKPT_LIVE_REUSE's hash side, the spread-slide identity keying); qfn-ram-tier-overcommit's INFO-1
  design points (the empty-rank fallback on profile-less configs, the named-budget clamp unchanged) and
  LOW-2's cap nod; rc1-soak-mac's seven open questions including the group-steps label rename.
- **The CHANGELOG's top section** will want the next release's restructure (as cb90505ea7 did for rc4);
  the unreleased entries here are kept whole and in order for it.

## 7. Boundary disclosure

No GPU touched: the engines were compiled (sm_75, twice), no binary was run, no nvidia-smi, no card test.
No sub-agents were used; no questions were asked. Scratch lives in ./scratch (gitignored); the root
build-engine.log and third_party/llama.cpp are gitignored (written by tools/build.py). No file outside the
worktree was opened, except the venv python the brief allows (/opt/llm/saguaro/.venv/bin/python) and
/tmp/opencode for test outputs; the manager's build in /opt/llm/saguaro was observed through ps and left
alone. Commits: df42ddcae0 (phase-1 merge), cdb46a1315 (env_switches), 6ca649b692 (phase-2 merge), and this
report's commit - each named-path, no attribution lines.