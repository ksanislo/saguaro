# REVIEW-RESULT.md - read-only review of git diff 115ebcfaa..HEAD (int-1314) against PLAN-int-1314.md + REPORT-int-1314.md

VERDICT: MERGE-WITH-NITS

No correctness bug found. The four merges carry their branch tips faithfully; every plan-required item is
done; the checks I re-ran first-hand are green; the failures the coder records are all proven
pre-existing-at-base or load flake, none a merge regression. Five nits, none blocking (N1-N5 below).
No test was weakened: session_dir_test gains 111 lines of retire checks, conversation_file_test gains the
identity pin, the win branch's renames keep semantics (its own check_win_macros gate green over 1221
files), and no assertion anywhere changes from answering to refusing.

## What I re-ran myself (CPU only, nice -n 19, cards hidden, logs in scratch/review/)

- CUDA sm_75 build, FRESH tree (scratch/review-build-cuda), the plan item-1 condition and the tree's GPU
  gate: rc 0, 100%, saguaro-qfn links at 117,016,648 B - byte-size equal to the coder's final build;
  the warning set (line numbers normalized) is identical to the coder's step-1 full build
  (scratch/review/cuda-warnings{,-step1}.txt diff empty); 0 errors (cuda-build.log).
- HIP syntax check, final tree: rc 0, "91 of 91 HIP compiles clean for gfx1201" (hip-syntax.log) - the
  coder's result reproduced.
- The CUDA/HIP identity pin (plan item 1's "a test pins it"): conversation_file_test 279 checks OK,
  including base == 0xef0d1863379a8d36 (engines/qfn/src/core/conversation_file_test.cpp:625); with
  session_dir_test 235 OK, session_log_test 86 OK, and the #31 pass test mtp_prefill_pass_test PASS
  (scratch/review/*.log; the build tree verified current at HEAD first - ninja no work to do).
- Root CPU ctest: 85/86 - the one failure triaged in N1 (load flake, proven not a regression).
- gen_env_switch_table.py --check rc 0; check_win_macros.py rc 0 clean over 1221 files;
  check_non_linux.py rc 0: 32/32 sources, the one documented SKIP (kernels/cpu/pool.cpp, the tool's own
  named skip), 641 declared / 564 called entry points all defined in every backend (scratch/review/*.log).
- Verified from the coder's logs rather than re-run (the suites' substance and their failure triage):
  serve suite 115/115 modules rc 0 (scratch/int1314/serve-summary-clean.log - all 115 lines "0");
  tools suite 3081 tests, 3033 ok / 44 skipped / 4 failed (tools-suite.log) - the 4's base evidence
  checked: rename-base.log prints the identical 3-file finding as rename-head.log (pre-existing at base),
  rerun-setup-ling-base.log fails with the identical assertion on the base copy (pre-existing), the win4
  claim race passes solo (load flake), and the two serve collided-run modules pass on solo re-run
  (serve-mod/test_priority-rerun.log, test_starting-rerun.log). The NVML stub verified first-hand:
  4 weak dynamic symbols, 0 NVML symbols (nm -D).
- Merge fidelity, per merge: 30c3449cb's tree is 8ac8f6b11's tree byte-for-byte (git diff empty);
  ce0cafe36 carries the kv-stream branch's files identical to tip 03b4ffb50 (layer.cpp, mtp.cpp,
  mtp_prefill_pass.hpp, mtp_prefill_pass_test.cpp); 68d78222a carries all 54 win-branch-unique files
  identical to tip a3c05ba82; bcfb1c08c carries verify.cpp and batch_rows_parity.cpp identical to the
  reviewed tip 4a29bb393. The two files branches 1 and 3 both touched auto-merged with both intents
  verified in the diff (generate.cpp: the Metal retired_fp logic and the far/small renames both present;
  conversation_file_test.cpp: the fingerprint pin and the small->lean rename both present).
- Papers: 590c9e27c + d9add567a out the three branch task files; git ls-files names no agent task file
  except REPORT-int-1314.md itself (tracked with git add -f past the shared exclude - disclosed, N4).
- Hygiene: no secrets or outside-repo paths in the diff (scan clean); serve/qfn_engine.py untouched and
  its source untouched; the one generated file that changed (serve/env_switches.py) changed via its own
  generator's flow (gen-check-pre.log rc 1 stale -> gen-check-final.log rc 0, re-verified at HEAD).

## Correctness review of the merged content

- #31 (kv-stream, reviewed branch): the drafter's prompt pass now grows the host registration and drops
  staled graphs before the first replay (mtp.cpp:2271-2283 prepare) and launches each group through
  host_gated_launch (mtp_prefill_pass.hpp:44-63), so no graph replays against a dead alias; a pass the
  copy cannot back is skipped, not failed (mtp.cpp:2287-2299 refused; mtp_prefill_pass.hpp:30
  request_continues) - the target answers as before. The per-group-sync path's synchronize stays outside
  the gate (mtp.cpp:2367-2373, the guard never spans a sync); fill_records' rope_off is the reviewed E-4
  fix (draft acceptance only). drop_host_graphs re-stamps directly (mtp.cpp:2445) matching
  stamp_on_capture's documented rule (mtp_prefill_pass.hpp:78-81). The new test drives the same schedule
  with a fake prefix-mode pool and covers the remap-between-capture-and-launch, the stale-set stamp, the
  skipped and refused outcomes and the rope_off records (tests/core/mtp_prefill_pass_test.cpp - PASS).
  SAGUARO_KV_HOST_PREFIX (layer.cpp:769-779) is opt-in: off, the alias_changed expression is textually
  the old one (layer.cpp:968). The feature-OFF path is unchanged.
- #32 (gdn, reviewed MERGE-WITH-NITS): verify.cpp:1951/1955 - the grouped launch takes keep_rows as the
  commit flag with gg.keep[i] = keep_rows ? one_ : nullptr; each switch alone unchanged by the argument
  equivalence the branch's review verified; batch_rows_parity's keep-window cases mirror the engine's two
  calls and memcmp state AND logits (its GPU run is the manager's).
- Mac retire (8ac8f6b11): SessionFileIdentity.retired defaults 0 and session_file_retired short-circuits
  on it (conversation_file.cpp:1570) - non-Metal behaviour byte-identical; retired files are left on
  disk, not indexed (session_dir.cpp:246-250), not counted toward the cap (session_dir.cpp:1435-1436) and
  not deleted; both write paths refuse to replace one (conversation_file.cpp:1247, session_log.cpp:568).
  The session_dir_test retire block exercises kept/not-offered/rotate/refused/cap-exclusion for both the
  plain and the YaRN identity, file and log modes. No nested lock: open() takes mu_ only in short scopes
  (session_dir.cpp:248), never while holding it.
- Metal window/qsa (e04c5dd9c, e2bff7a46): reviewed by reading; not compilable or runnable here. The hold
  mechanism is self-consistent: tail grows to 4 + MAXT rows (qsa_tail.hpp:11, window.cpp:735/1880 sized by
  tail_bytes(MAXT)), held keys land at tail rows 4 + t (qsa.metal:114), block pooling reads this window's
  rows from ikraw and earlier ones from the tail (qsa.metal:121-124), commit moves the kept ones
  (qsa_tail.hpp:13-15, window.cpp:2151), and the per-group M-RoPE stretch is bound and filled at the same
  row0 coordinate (window.cpp:1150 vs 2016, mrope0 = pos0 & ~3). The slot_rope definitions moved from the
  stub into window.cpp:4069-4080 (stub removed to avoid duplicate symbols); slot_rope_at has no caller in
  any world, so the Metal link is whole on paper - the Mac build itself is the manager's (below).
- win-far-small (reviewed branch): the pascal->pascal60 / far->out_of_reach / small->min_reserve /
  OUT->WRITE_OUT / OUT->OUTB renames are nominal (verified by scanning every non-rename line of those
  files: none); NOMINMAX guards are #ifndef-wrapped; the top project sets NOMINMAX on WIN32
  (CMakeLists.txt:24-28); check_win_macros.py + its test + the tests.yml step ride in.

## Plan conformance (every numbered item; done = commit)

1. Merge saguaro/q1-mac-mtp-width-13 (8ac8f6b11) - DONE (30c3449cb; tree == tip verified; paper out
   590c9e27c). Its condition "build CUDA sm_75 + HIP syntax check and confirm the CUDA/HIP identity is
   unchanged (a test pins it)" - DONE, re-run first-hand by this review (all three green above).
2. Merge saguaro/q1-kv-stream-28672 (03b4ffb50) - DONE (ce0cafe36; branch files identical to tip).
3. Merge saguaro/q1-win-far-small (a3c05ba82) - DONE (68d78222a; 54 win-unique files identical to tip).
4. Merge saguaro/q1-gdn-groups-keep-rows (4a29bb393) - DONE, and only under the manager's 12-22 addendum
   quoted in PLAN-int-1314.md's last two lines, which is the authority the plan conditions it on
   (bcfb1c08c; fix files identical to the reviewed tip; papers out d9add567a). Its CHANGELOG bullet -
   DONE (e6034796e).
5. VERSION 1.3.14-rc1 - DONE (e6034796e; trailing newline preserved).
6. CHANGELOG 1.3.14 section, one bullet per fix, Mac ones first, then #31, Windows build - DONE: six
   bullets, the three Mac ones first, then #31 (drafter crash), then #32 (the addendum's, wherever the
   addendum places it - after #31, before the win bullet which the plan puts last), then the win
   branch's own bullet untouched as reviewed.
7. Checks - CPU ctest DONE (coder 86/86 cpu-ctest-top-2.log; reviewer re-run 85/86, the one failure N1,
   a load flake proven not a regression); CUDA sm_75 build DONE (reviewer fresh build, rc 0); HIP syntax
   DONE (reviewer, rc 0 91/91); check_non_linux DONE (reviewer re-run, rc 0); env_ban - the tool
   (tools/check_env_ban.py) does not exist on this lineage: verified absent at base 115ebcfaa and at HEAD,
   and no allowlist/settings.toml/ref/ in the tree; the coder ran its substance instead and disclosed it
   (REPORT 4.3): the whole merged diff's env surface carries exactly one new getenv (SAGUARO_KV_HOST_PREFIX,
   layer.cpp:769) and one comment-only setenv-shaped line in a GPU bench file; the read is carried through
   the tree's own flows (serve/env_switches.py regenerated by the tool's own flow, rc 1 stale -> rc 0;
   NEUTRAL classification tools/test_repeatable_switches.py:341; the 5-module test green). Ruled DONE-by-
   substance-plus-disclosure, NOT a missing item: the tool is a 1.4-lineage tool whose allowlist config
   this lineage never had - the coder cannot fix it, and the gdn review treated env_ban the same way
   ("1.4 only, per the plan"). Whether 1.3 adopts the 1.4 tool before the final is the manager's open
   question (REPORT 4.3), not a code finding. gen_* --check DONE (reviewer re-run, rc 0; the 1.3 lineage
   has exactly one generator, gen_env_switch_table.py). Serve suite per module DONE (115/115 logs
   verified; the two collided-run failures disclosed and green on solo re-run). Tools suite DONE (3081/
   3033/44/4; all 4 triaged with base evidence verified above).
8. REPORT-int-1314.md - DONE (49ec263cb).

Nothing missing, nothing deferred by the coder. No test changed from answered to refused/failing; no
assertion weakened.

## Nits (none blocking)

- N1 (environmental, pre-existing test design): hy4_tp_summer_test's watchdog is a 15 s WALL-CLOCK
  budget (tests/hy4_tp_summer_test.cpp:27-35). Under the plan's mandated nice -n 19 on this busy box the
  process CPU-starves and the watchdog fires: my solo re-runs failed at real 15.19 s with user 0.85 s;
  at normal priority it PASSes in 1.55 s. The test and src/hy4/hy4_tp.* are 0-line in the merged diff
  (hy4's only change is a parameter rename, src/hy4/hy4_kernels.cuh:337-341), and the coder's two runs
  passed (2.53 s, 12.04 s). A load flake, not a regression - but the house record should note that this
  test can flake under nice -n 19 on a loaded machine, so a 1.3.14-final ctest run that trips it is not
  evidence against the release.
- N2 (manager's call): env_ban - see conformance item 7. The coder's open question stands: adopt the
  1.4 env_ban tool + allowlist on 1.3 before the final, or let this run's disclosed scan stand as the
  record.
- N3 (pre-existing at base, disclosed): arch_kernel_map_test's sm_61 pin (engines/qfn/src/kernels/
  arch_kernel_map_test.cpp:122, == 6) is stale against the 7-entry table 3ad2cfefe/PR #22 left in 1.3.13;
  the coder proved it fails identically at base (its whole compilation set 0-line in the merged diff,
  reproduces under env -i). Left as found, correctly; the one-line pin fix is the 1.3.13 owner's follow-up
  - the manager should schedule it before the 1.3.14 final so the engine suite is green at the release.
- N4 (disclosed house practice): REPORT-int-1314.md is tracked with git add -f past the shared exclude,
  and test_repo_tidy's regex (tools/test_repo_tidy.py:12) would flag it if the tools suite ran at HEAD
  (the coder's suite run predates the report's commit). The rc-final untracking is the manager's call, as
  the gdn review's REVIEW-RESULT.md precedent.
- N5 (pre-existing tool gap, disclosed): the 1.3 HIP syntax tool sweeps src/ only (91 files); the
  engines/qfn HIP shape is not in its sweep (REPORT 6.4; the gdn review's N2 named the same; the 1.4 tool
  covers engines/qfn). The merged tree's engines/qfn GPU side rests on the CUDA sm_75 build (green, twice)
  and the branches' own review records.

## GPU / Metal / Windows tests left to the manager (this review and the coder are CPU-only)

- batch_rows_parity on a CUDA card and on the AMD side (the #32 fix's parity harness; the keep-window
  cases memcmp state AND logits against the per-slot reference).
- The #32 P40 check (reporter's 1-chat x1500 / 8-chats x500 loads, both switches, greedy; the
  both-switches run's token hashes must equal the SELF_COMMIT-alone per-slot reference's - note the gdn
  review's N1: the P40 needs a CUDA 12.x card-host build, 13.1 dropped Pascal).
- The #31 P40 crash repro (reporter's loads; SAGUARO_KV_HOST_PREFIX=1 is the Linux prefix-mode knob this
  merge adds).
- The Metal fixes (drafter race, verify-window positions/raw keys) on a Mac with Metal and a model, and
  the pre-fix-save retirement on a pre-fix save on hand (the branch's own report, saved at
  scratch/int1314/REPORT-mac-mtp-width-13.md, lists what needs a model).
- The MSVC Windows build itself (the win branch's purpose; check_win_macros is green but the C4005/-Wmacro-
  redefined class is proven by the build).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this tree; tools/review_lint.py
absent - the line included by hand, as the gdn review's did).

Process: read-only review - no code edited, nothing committed except this file (git add -f past the
shared exclude, the report's precedent); relative paths only; scratch/ for every log and build tree; no
push, no tag (pushing is the manager's job); no GPU contact (cards hidden for every run, the serve suite's
NVML contact is the verified empty stub, no nvidia-smi load); no sub-agents; no questions asked.