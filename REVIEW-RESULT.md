# REVIEW-RESULT: hy4-tiers-145 - HY4_HOT's learned placement on the shared residency, the dead GPU fetch and HY4_PSTREAM deleted, the Lane left engine-local with the reason said

verdict: MERGE-WITH-NITS

The diff (aaf2475337..HEAD: the three step commits 28d6663c5b / fbfad7399d / 1e27fc79c2, the gates commit
bef42152b1 and the report 4257182e5b) read against PLAN-hy4-tiers-145.md and REPORT-hy4-tiers-145.md, and every
gate the plan names re-executed here CPU-only with no GPU of any kind (builds only, no GPU test binary built or
run). No correctness bug found; every required plan item done on a commit; six nits, none blocking. serve/qfn_engine.py
is untouched; the generated serve/env_switches.py matches its generator (gen_env_switch_table --check rc 0).

## What I verified myself (all CPU-only, logs in scratch/)

- CPU build + ctest: the build (scratch/build-step1) is fresh on this tree (rc 0, nothing to do); ctest 290/290
  (scratch/review-ctest-rerun.log). The first parallel run's one failure (#153 host_loop_test, 111.55 s under -j6)
  passed in isolation (98 s, scratch/review-ctest-hostloop.log) and on the full re-run - a timing flake of that
  loop test, not this branch's (it passed the coder's 290/290 too); the branch touches no code it exercises.
- The change-carrying tests, re-run here: hy4_hot_residency_test 217 checks ok (the transcribed reference and the
  shared policy make the same choices - load placement, every replay round's swaps and the standing set, one list
  with a lent expert pinned); hy4_lend_test ok; hy4_spec_test 263 checks 0 failed; experts_residency_test and
  experts_residency_sim_test passed inside ctest (the swap_margin guard's other engines).
- CUDA build of the changed targets (nvcc 13.1, arch 75, the toolchain's ggml, SAGUARO_HOST_HY4=ON, tests off):
  saguaro-model and maya-hy4 both linked, rc 0 (scratch/review-build-cuda.log), with every changed TU force-
  recompiled (residency.cpp, hy4_lane.cpp, hy4_main.cpp, hy4_model.cu, hy4_family.cpp); the only warnings are the
  pre-existing hy4_model.cu:9654/9726 pair in the untouched experts_streamed region.
- HIP -fsyntax-only of the changed files through the one-time configure's database (scratch/hip-syntax, the brief's
  full sweep not run): rc 0 for hy4_model.cu (the branch's one changed .cu), hy4_main.cpp, hy4_family.cpp,
  hy4_host_check.cpp and residency.cpp (scratch/hip_changed.py run). The changed headers are reached through those
  units (hy4_model.hpp and hy4_lane.hpp at hy4_model.cu:15/18, hy4_lend.hpp at :19, hy4_spec.hpp at hy4_family.cpp:6,
  residency.hpp at residency.cpp:5). The three changed test targets (hy4_spec_test.cpp, hy4_hot_residency_test.cpp,
  hy4_lend_test.cpp) and the deleted hy4_pstream.hpp carry no database entry - pure-CPU, no HIP part - and are
  covered by the CPU build and ctest instead, as the report says.
- tools/check_env_ban.py: rc 1 on the one site that is the base's (tools/gate/small_ram.py:677 SAGUARO_IK2_SLOT_DIR;
  tools/gate/small_ram.py has no diff on this branch) - as documented. gen_env_switch_table --check and
  gen_settings_doc --check: both rc 0.
- Correctness reads: the policy's swap order equals the old rule's pairing (hottest miss against the coldest
  unpinned resident; the old break-on-failure and the policy's continue agree because miss heats are non-
  increasing and the coldest is unchanged while no swap runs); a zero-heat miss can never pass either guard
  (hot.margin is clamped >= 0, hy4_model.cu:8377, and the policy skips h <= 0, residency.cpp:248); a fill is
  refused by HotMover (last_freed < 0 -> false, hy4_model.cu:8474-8476) so the policy falls through to the swap
  and the choices stay the old rule's even where a hole stands; a drop's freed slot is always the one the upload
  takes (the policy's slot numbers are internal, the engine's slot_of is the truth); swap_margin 0 by default
  leaves the guard exactly multiplicative (residency.cpp:291), so qfn/ling/nemochonk/ds4 do not move. Feature-OFF
  paths are byte-identical: stage_slots() == kStage when PSTREAM is off (the three kStage sites, hy4_model.cu:3004,
  6256, 6417), fx.mode was always 0 where the deleted guards stood, routed_token's nullptr/nullptr is the kernels'
  plain path (hy4_model.cu:7669/7680), and the fetch/PSTREAM deletions left experts_streamed/stream_pipe/
  route_start untouched. No new locks, threads or stdout lines (HotMover runs synchronously on the idle thread;
  the hot.log line is unchanged). No paths outside the repo, no secrets, no card-product-name decision (D-069).
- The report's numbers: src/hy4 33,696 -> 32,649 (net -1,047; my recount is the same net), hy4_model.cu
  15,239 -> 14,241, step 1 +121/-85 and step 2 +51/-1,085 - all verified against the commits.

## Findings by severity

No FIX-FIRST and no blocking finding. Nits (none requires a change here; each is noted for the record):

1. NIT (dead code) - src/hy4/hy4_model.cu:8572: HotMover::err is never assigned, so the `if (!mv.err.empty())`
   branch can never fire. Harmless; wire it or drop it at the next touch.
2. NIT (performance, choices unchanged) - src/hy4/hy4_model.cu:8481-8488: HotMover::upload gathers, copies and
   synchronizes per expert on the calling thread; the code it replaces batched the gather over the lane workers
   (parallel_for over up to kStage swaps) and synchronized once per batch. A HY4_HOT round with many swaps will
   spend longer in the bytes' half; the plan requires the same choices, not the same speed, and the owed decode
   measure would show it.
3. NIT (precision, undisclosed) - the swap guard moved from float to double: the old engine compared in float
   ((float)ratio * sc[res] + (float)margin), the policy computes in double (runtime/experts/src/residency.cpp:291).
   tests/hy4_hot_residency_test.cpp:150 transcribes the float form for the reference, so parity is pinned on the
   synthetic visit lists, but a 1-ulp boundary case could flip one swap decision in the field. The consequence is
   placement and the answers' last bits - which HY4_HOT already permits and the owed byte-check measures - so this
   is a note, not a defect; the report does not mention the float-to-double shift.
4. NIT (report arithmetic) - REPORT's branch-wide count "19 files: +557 / -1,411" is in fact 20 files,
   +559 / -1,413 (excluding the report file itself). The src/hy4 net, hy4_model.cu's before/after and both
   per-step deltas are exact (above); only the branch-wide pair is off.
5. NIT (stale comment) - src/hy4/hy4_lane.hpp:125 still labels the CpuExperts pinned-blob fields "(HY4_PSTREAM:
   ...)". The fields stay (ling is built on them - the report's table says so), but the comment names a mechanism
   this branch deleted; refresh it with the ling-remove-old-145 re-pointing.
6. NIT (one-time re-measure) - draft_key (src/hy4/hy4_model.cu:14144) and the route memo key (:8056) dropped the
   fetch field, so verdicts saved under the old key no longer match: the first start after this change measures
   the q4x copy and the prompt route once more. Inherent to the deletion, one-off cost, no correctness impact.

## Plan conformance

| # | the PLAN's item | state |
|---|---|---|
| 1 | HY4_HOT's learned placement becomes runtime/experts' residency - the same choices on a recorded visit list, a test with the numbers of both | done (28d6663c5b): hot_rebalance's decision body is the shared policy with the engine's own numbers (ratio 1.25, margin 2.0 as swap_gain/swap_margin, the folded scores as the live counts, re-seeded from slot_of every round, lent experts pinned, a fill refused); tests/hy4_hot_residency_test.cpp pins it - 217 checks ok re-run here (no recorded trace being in the tree, the fixed-seed synthetic visit list with the numbers of both is the stand-in, as the report discloses) |
| 2 | The q4x copies and the lane's RAM story through the RAM tier and cpu_lane.hpp; the dead GPU fetch and HY4_PSTREAM (2.9) go | done (fbfad7399d) under the plan's own item-9 clause ("if a step does not fit in one piece: say the exact dependency and do the largest part that deletes code"): the fetch and PSTREAM deletion - hy4_model.cu -1,034 in that step, hy4_pstream.hpp and its test gone, nine env reads out of config/env_reads_allow.txt with serve/env_switches.py regenerated - is the part that deletes code, and the q4x/RAM-tier part's exact dependency is stated in the commit and the report and verified here (the shared tier's Mover/placement carry no NUMA placement - residency.hpp is pure host policy - and the engine's q4x budget, hy4_model.cu:7757-7761, differs from ram_budget.hpp's clamp_resident_budget, which leaves 256 MiB more when it clamps, ram_budget.hpp:37, so moving the resident bytes would move the answers' last bits, which ref/RULES.md 7 requires a switch and a measure of its own) |
| 3 | Ling uses hy4_lane.hpp's Lane: move it once to the shared place and re-point Ling, or leave it and say why | done (1e27fc79c2): left engine-local with the reason said - the shared lane tier is decisions only by its own statement (runtime/experts/include/saguaro/experts/cpu_lane.hpp:1-2), Lane is the engine's threads, and ref/MAP-hy4.md's open questions put the re-pointing on ling-remove-old-145; comment-only change, verified |
| 4 | CPU build + ctest, CUDA build of saguaro-model and the old program (arch 75), HIP syntax of every changed file, tools/check_env_ban.py, settings docs regenerated; no GPU use of any kind | done (bef42152b1) and re-executed here, all green (above); the settings docs' two hand-written rows corrected and both generators' --check rc 0; the nine removed envs are named nowhere in docs/ outside the one design-doc line the report discloses (docs/design/HY4-ON-HOST.md:151 - the design intent survives, the mechanisms do not; the refresh belongs to the map's next job) |
| 5 | A step deletes the old code in the SAME commit that replaces it; no wrapper, no second copy; the old program must still build and run | done: step 2 deletes fetch/PSTREAM with their replacements in one commit (no wrapper - the call sites pass nullptr/nullptr and kStage directly); the old program builds here (the CUDA gate) and its CPU tests pass; its run on a card is owed and listed below |
| 6 | One commit per step; REPORT with old lines before/after and card runs owed | done (4257182e5b): four commits, one per step plus the gates; the report carries the before/after lines (verified, nit 4) and the card runs owed (below) |

## GPU runs owed (the manager's - none run here, no GPU of any kind in this worktree)

Per ref/PORTS.md:18's Hy4 row (mortar or one T4, never mangonel's four cards) and the report's list: the
byte-check - the answers against the old engine's over the same pack in the give-way's shape, now carrying step 1's
placement; decode of one chat and two, then prompt reads (ref/RULES.md 3); hy4_experts_test, hy4_kernels_test,
hy4_vision_test; the two hand-built attention checks (tests/hy4_attn_flash_check.cu, tests/hy4_attn_tc_check.cu);
hy4_host_check; the full HIP sweep (the integration runs it once); and the SAGUARO_HY4_HOT_SWAPS measure if that
switch is ever set (the cap's subset may differ from the old gain-sorted top-N when it bites - default 1<<30:
never; the report states it).

Rules checked: ref/RULES.md 3-4 (build only the targets the change touches at most 6 jobs; HIP only the changed
files through compile_commands.json, never the full sweep; say in the report exactly what a card run must show),
7 (every change behind its switch, OFF until measured, bit-identical or say why and the check owed - HY4_HOT keeps
its switch and meaning, the last-bits consequence is stated and the byte-check is owed), 12 (the nine removed env
reads: env_reads_allow.txt, gen_env_switch_table, docs/SETTINGS.md, check_env_ban - all verified);
plans/arch-next/SPEC-saguaro.md is not in this worktree, so no SPEC rule ids are named.

The review file is named in the shared git-dir's exclude (the standing pattern for this task's review); it is
committed here by named path -f past it, as the ds4 review's commit did. No paths outside the worktree but the
brief's three (the tools' python3, nvcc 13.1 with the toolchain's ggml, the HIP toolchain's args); scratch/ for
every log and driver; no sub-agents; no git add -A; no Co-Authored-By/Claude-Session/Assisted-by lines; nothing
pushed.