# REVIEW-RESULT - int-136e: the one-mode candidate and v1.3.6-rc4 merged onto the int-136d base

MERGE-WITH-NITS

Reviewed `git diff 303dcafa5e..HEAD` (69 files: the phase-1 merge df42ddcae0, its follow-up cdb46a1315, the phase-2
merge 6ca649b692 and the report 3ed8498dad) against PLAN-int-136e.md (its ADDED 12-11 08:45 line included) and
REPORT-int-136e.md. Read-only: no code edited, no GPU touched (the engines were compiled, never run here, no
nvidia-smi), the CPU tests of the touched parts re-run one at a time. Every claim below was recomputed, not read off
the report.

## Verdict

MERGE-WITH-NITS - the merge integration is clean and no correctness bug was found in either side's code or in any
resolution; the two nits are in the report's phase-2 compile-gate paragraph (REPORT section 3), not in the tree.

## Nits (report only, no code change)

1. **REPORT section 3, the phase-2 warnings are under-inclusive.** "The only host warnings are the same five
   pre-existing layer.cpp ones" - scratch/build-sm75-rc4.log also carries the pre-existing verify.cpp:4100 warning
   (`volatile long* f` unused; verify.cpp was taken whole from one-mode and the warning is present in 985152f4f8 and
   in rc1 0f8aac4cf1:4084, so neither merge caused it) and 25 more in test/parity sources the merge never touched
   (conversation_validation_test 6, split_lend_complement_test 8, conversation_snapshot_test 4, memory_test,
   rope_parity, gdn_parity, gdn_chunk_parity, iq_multi_parity, pf_wmma_parity, ple_parity - the incremental build's
   SAGUARO_BUILD_TESTS=ON compiled them where the phase-1 tools/build.py run did not). All pre-existing on both
   sides; the report's own list of files with NO warnings (generate.cpp, prefill.cpp, window_guard.hpp,
   slot_idle.hpp, capture_lock.hpp) is right, and the phase-1 claim is exact (build-engine.log: 8 = 5 layer.cpp +
   2 conversation_file.cpp + 1 verify.cpp).
2. **REPORT section 3, the shift figure.** "line numbers shifted by rc4's +8 lines" - the observed shift is +6
   (rc4's layer.cpp is +7/-1: warning lines 3841->3847, 3912->3918, 4204->4210, 4354->4360; 614 sits above the
   insertion and did not move). Same kinds, same count - the claim's substance stands.

## Observations (no action needed here)

3. **The brief's generated-file rule names serve/qfn_engine.py, but in this tree that file is the source.** Its
   header (serve/qfn_engine.py:3) says "This file is the source: edit it directly"; docs/DIVERGENCE.md:667 records
   it as hand-maintained with "the generator and engines/qfn/serve ... gone" and :716 records the deletion - commit
   3b064de7d9 "QFN: serve/qfn_engine.py is the source; delete Strata's dead server", an ancestor of HEAD. The
   operator instruction's pair - engines/qfn/serve/server.py and tools/saguaro/extract_qfn_engine.py - does not
   exist in this worktree (the instruction matches the main checkout's layout, not this one; the previous review at
   303dcafa5e found the same). The diff's only generated file is serve/env_switches.py, regenerated via
   tools/gen_env_switch_table.py: `--check` rc 0, and its diff is the claimed 3 in / 4 out (SAGUARO_KV_VERIFY_FILE,
   SAGUARO_TEST_YARN_REFUSE, SAGUARO_WAIT_GUARD in; SAGUARO_PIPED_MTP_GROUP_HOLD, SAGUARO_SLOT_KEEP,
   SAGUARO_SLOT_KEEP_MIN, SAGUARO_SOLO_IN_PLACE out). The stale "generated serve/qfn_engine.py" comments at
   tools/saguaro/rename_rules.py:384 and tools/saguaro/rename_upstream.py:20 predate this diff.
4. **tools/test_repo_tidy is red on the tracked REPORT-int-136e.md** - disclosed in REPORT section 6 (the
   operator's instruction to commit the report against the plan's "not committed"; the house way, cf. int-136d's
   303dcafa5e), and green again when the next merge drops it under rule 3. The only failure; not a finding against
   the merge.
5. **expert_multi_test's link gap under -DSAGUARO_NATIVE_EXPERTS=OFF** - disclosed in REPORT section 4.3 and
   verified pre-existing on both sides: the `if(SAGUARO_NATIVE_EXPERTS)` block at engines/qfn/CMakeLists.txt:2070
   keeps q2_avx1.cpp out of the CPU library while engines/qfn/src/kernels/cpu/expert_layout.cpp:368 calls
   q2_0_gguf_rows_multi_avx1_legacy (defined in q2_avx1.cpp:217, from d20b5ac15d, present since before either
   merge; the file is not in the diff). A follow-up candidate, as the report says - not this merge's.

## Checks that came back clean (the evidence)

- **Merge structure.** df42ddcae0's parents are 303dcafa5e (the int-136d tip) and 985152f4f8 (one-mode rc3);
  6ca649b692's are cdb46a1315 and cb90505ea7 (tag v1.3.6-rc4). Phase 1 against its first parent: 62 files = 8 A +
  4 D + 50 M, as the report says. rc4 = 985152f4f8 + 13 commits, 16 files +679/-86, as the report says. Rule 3:
  REPORT-int-136d.md and REVIEW-RESULT.md dropped in df42ddcae0; rc4's tree carries no task file at any depth
  (git ls-tree -r: 0). cdb46a1315 touches serve/env_switches.py alone.
- **generate.cpp (rule 1's audit).** The merged-vs-rc4 diff (555 lines, 29 hunks) has +/- lines byte-identical to
  our side's rc1..tip diff (0f8aac4cf1..303dcafa5e, 555 lines, 29 hunks): every int-136d hunk survives 1:1 and
  nothing else differs from rc4. Since rc4 carries all of one-mode, both sides are whole. The merge base of the two
  sides is 0f8aac4cf1 (rc1), as the report says.
- **The six phase-1 both-sides auto-merged files** (docs/FEATURES.md, engines/qfn/CMakeLists.txt,
  engines/qfn/src/core/expert_source.cpp, engines/qfn/src/core/peer_experts.cpp,
  engines/qfn/src/program/batch_groups_test.cpp, tools/test_repeatable_switches.py): each side's change survives
  byte-identical in both directions (ours-vs-base == merged-vs-theirs, and theirs-vs-base == merged-vs-ours, as
  sorted +/- line sets).
- **The ten rc4-only files** (window_guard.hpp, capture_lock.hpp, slot_idle.hpp, layer.cpp, prefill.cpp,
  slot_idle_test.cpp, window_guard_test.cpp, docs/RELEASE-CHECKS.md, serve/test_lone_in_main.py,
  serve/test_batch_admit_fallback.py): byte-identical to rc4 (diff 0), as the report says.
- **The phase-2 both-sides files.** CHANGELOG.md keeps both sides in the file's own conventions: our unreleased
  section on top (CHANGELOG.md:22), rc4's release section exactly as released (:53), the rc1 list under its
  subheading (:64) with the host-RAM-plan bullet back at the top of the list it belongs to, followed by a blank line
  and "The HIP build takes gfx90a"; the merged-vs-rc4 diff adds our section, our NUMA_CARD bullet and our
  update-prev-backup bullet's kq-naming edit, and deletes nothing of rc4's. generate.cpp and qfn_engine.py as above
  - the merged-vs-rc4 qfn_engine.py diff is exactly our lifecycle hunks (EngineStuck, err_pump, the ValueError
  catches, the Windows pipe/close fixes; 65+/13-), and rc4's lone-in-main family is in (_claim_main:2668,
  _left_alone:2676, _end_solo_leg:2681, _leave_slot:2688) with _leave_slot_or_fail gone (no reference left).
  release_gate.py and test_release_gate.py take rc4's side for the mangonel block (MANGONEL_UNLOAD,
  MANGONEL_KEY_FILE, the restore with no systemctl - the merged-vs-rc4 diff deletes no rc4 line; the 3 "-" lines
  are our win-host docstring edits) with our win-host block beside it (+446 lines). The plan's ADDED line is
  honoured: mangonel's model unloads through llama-swap's own call, llama-swap is never stopped.
- **The four phase-1 conflicts.** batch_groups.hpp keeps Strata PR 8765's two guards - slot_drafter_rows
  (batch_groups.hpp:83, live call site generate.cpp:7229, the slot drafter's load) and SoloWindows/fit_solo_windows
  (batch_groups.hpp:90-94, live call site generate.cpp:12207, the serve's window fit) - plus their one-line
  SAGUARO_PIPED_MTP comment, and drops piped_mtp_on; both guards are min()-shaped, so an in-range ask is
  byte-identical and each fires only where the unguarded shape ended the start or the server. piped_mtp_on has no
  reference left: git grep over solo_in_place, piped_mtp_on, piped_mtp_layout, PIPED_MTP_GROUP_HOLD,
  SAGUARO_PARALLEL_SOLO, SAGUARO_SOLO_IN_PLACE, SAGUARO_SLOT_KEEP, _leave_slot_or_fail, _may_go_solo, SOLO_AGAIN
  finds only CHANGELOG history, docs/FEATURES.md:233's retired note, the report, and an unrelated local variable in
  src/core/glm_fast_path.cu:2392. docs/SETTINGS.md takes their rewritten SAGUARO_BATCH_MTP row and keeps our
  SAGUARO_BATCH_SLOT_RECLAIM row; SAGUARO_STALL_WARN_MS stands once in test_settings_doc.py's shared engine block
  (our int-136d move, not duplicated). test_settings_doc.py drops the retired SAGUARO_SOLO_IN_PLACE expectation.
  VERSION stays 1.3.6-rc4 - the plan's ADDED line and the report's one named rule-2 exception.
- **Feature-OFF behaviour.** SAGUARO_BATCH_SLOT_RECLAIM's slot_drop returns before touching anything when the
  switch is off (generate.cpp:6907-6909), reclaim_n stays 0 and no line prints (generate.cpp:7047) - off is today's
  bytes; the same shape for the other int-136d opt-ins (SAGUARO_PCIE_FAST_LINK, SAGUARO_DF2_QWEN4,
  SAGUARO_CUDA_STACK_BYTES - all read once, all default off/unset). One-mode's own default changes (SLOT_ADMIT on,
  BATCH_MTP on with 2+ slots, FAST_LANE on with one group) are the candidate's feature, merged whole - not this
  merge's doing. No merge markers anywhere (git grep).
- **Locks, threads, stdout.** qfn_engine.py's lifecycle hunks join err_pump/ready_pump/pump with bounded timeouts
  (timeout=2) and hold no lock across a join - no nested acquire of a non-reentrant lock; close() (qfn_engine.py:3190)
  takes no lock at all. capture_lock.hpp (rc4's, byte-identical) guards its thread_local shared_lock with
  owns_lock (capture_lock.hpp:26) and forbids device_sync() inside a capture (capture_lock.hpp:23,50-59). Every
  print in the merged serve code carries flush=True - no new stdout interleaving.
- **No secrets, no outside paths.** The diff's added lines carry no key/token/secret material and no absolute path
  outside the repo; the only such strings are the report's own boundary disclosure and test_lone_in_main.py:206's
  fake "/tmp/pictures" argument (rc4's file, a stubbed test's fixture string, never read).
- **py_compile green** on serve/qfn_engine.py, serve/env_switches.py, serve/server.py, serve/frontend.py and every
  serve/*.py (test_dashboard.py's SyntaxWarning predates both sides and the file is not in the diff).

## Tests re-run (CPU only, one at a time, the venv python)

tools.test_settings_doc 5 OK; tools.test_repeatable_switches 5 OK; tools.test_release_gate 109 OK;
serve.test_lone_in_main 14 OK (38.4 s); serve.test_batch_admit_fallback 14 OK; serve.test_exit_save 24 OK (our
lifecycle hunks against rc4's routing); serve.test_slot_solo 3 OK; serve.test_qfn_slot_alloc 15 OK;
serve.test_legacy_env_warn 13 OK; tools/gen_env_switch_table.py --check rc 0; tools.test_repo_tidy red on
REPORT-int-136e.md alone (the disclosed one, observation 4). C++, by name: batch_groups_test (the conflict
resolution's own test - both guards' checks among its passes) and window_plan_test all passed (their binaries newer
than the headers they test, which the phase-2 merge did not change); the report's post-merge rebuilds re-run from
scratch/build-int136e-sm75/qfn - slot_idle_test, layer_pause_test (60 checks) and prefill_plan_test - and the
standalone scratch/window_guard_test (rc4's new whole-device-wait refusal line present) - all rc 0. The engine
compile gate is the report's; the binary it names exists at the claimed size
(scratch/build-int136e-sm75/qfn/saguaro-qfn, 111,404,456 bytes, built after the phase-2 merge commit, never run).

## GPU work left to the manager (REPORT section 5's list, confirmed accurate)

- The merged sm_75 engine binary's first start on a card (the first build carrying one-mode + rc4 + int-136d
  together).
- rc4's own card items: the Mac lone-in-main drafting run (b0becb4761) above all, the wait-for-room behaviour under
  a full slot grid, the read-buffer growth fix, the whole-device-wait turn, slots taking free VRAM before an idle
  chat rests, the read-queue thread's core move.
- The one-mode candidate's standing gate (the window pump, resting slots, slot admission, the fast lane - the
  12-10 A/B figures in its REPORT-solo-mode-flag-3 at 912118e498).
- int-136d's four branch items, now on the merged tree: session-hash-cost's on-card run + cold-cache check + the
  standard conversation tests; qfn-ram-tier-overcommit's file_expert_source_test ctest + the Paul-box gate re-run +
  the LOW-2 P124x-cap nod; glm-hip-elastic-700's gfx1201 HIP build + the on-card arms + the 10-clean-starts proof;
  rc1-soak-mac's live soak run over mac's production log.
- The merge-interaction A/B: SAGUARO_BATCH_SLOT_RECLAIM unset against =1 on a card (the reclaim frees the carves of
  the slots one-mode does not keep, and one-mode changes which slots those are).
- The release gate's first real run over rc4's mangonel-unload path (llama-swap stays up, keeps carrying the other
  hosts' sessions) and our win-host steps whenever a Windows VM on mortar is reachable.

## Boundary

REVIEW-RESULT.md is the only file written, and committed with -f past the shared exclude that names it (the house
way, cf. 303dcafa5e); nothing else edited or committed. No sub-agents; no questions asked. No GPU of any kind: no
CUDA/HIP test binary run, no engine run, no nvidia-smi. Relative paths only; temp files and command output under
scratch/.