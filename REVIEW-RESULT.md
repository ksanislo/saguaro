# REVIEW-RESULT: mm3-experts-145 - MiniMax's expert residency, the VMM ranges and the pinned pool onto the shared parts

verdict: MERGE-WITH-NITS

The diff (aaf2475337..HEAD, the three step commits 1ec3d591fa / 692a2632f0 / 808a48522a and the gates-and-report
commit 5a3c38dfb5) read against PLAN-mm3-experts-145.md and REPORT-mm3-experts-145.md, and every gate the plan's
step 4 names re-executed here CPU-only with no GPU of any kind. No correctness bug found. The give-way, the VMM
ranges and the pool were read line against the shared parts they now ride (residency.cpp's give_up / take_back /
place_at_load / note_routing, host_mem.cpp's OsHostMem, backend_cuda.cpp's vmm family and register_host, the
platform's numa reads): the policy's total order, the keep floor, the granule re-ask loop, the seeding and the
rebuild after the card's own refills, the Range's per-device grant (the same access state as the old single-call
access list - mm3_vmm.hpp:78's grant names one device per call, the family's shape), the one copy region_append
(ctx_give's inner step and the Mover's upload), the pool's teardown (hmem->unmap per block, the destructor's
member order leaving the Backend alive under it) and the test's re-point all hold. Two nits, neither blocking;
the pieces that did not move are the plan's own fallback with the exact dependency stated - the conformance table
below is the full picture, and the manager should read it as the follow-up job's scope.

## The gates, re-run here (all CPU-only, no GPU test binary, no engine, no nvidia-smi/rocm-smi load)

- **CPU build + ctest (the plan's step 4)** - the existing CPU configure (scratch/build-cpu-m145, Release,
  MAYA_BUILD_TESTS=ON, gcc) rebuilt at HEAD: 747/747 rc 0 (log scratch/review/cpu_build.log). ctest: the first
  run 280 passed, 0 failed, the 12 Not Run being the EXCLUDE_FROM_ALL targets the default ninja skips - built by
  name (25 steps rc 0), 12/12 passed - then the full re-run in the fully-built tree: **292/292 (100%), 0 failed**,
  1264 s, rc 0 (scratch/review/ctest_run.log, ctest_run2.log). The plan's six modules one at a time, the report's
  claims re-executed: mm3_spec_test **437 checks, 0 failed** (and the same 437/0 in the CUDA build with tests -
  its link is the proof: nm shows exactly one defined make_cuda_backend and no undefined in it); mm3_stages_test
  0 failed; mm3_state_gate_test ok; mm3_serve_wire_test ALL PASSED; experts_residency_test 120 checks ok;
  experts_residency_sim_test 5 checks ok (Residency 63.47% vs QFN 60.82% - the sim's bar, not worse than QFN,
  holds).
- **CUDA build of the changed targets (arch 75, nvcc 13.1)** - scratch/build-m145 (CMAKE_CUDA_COMPILER
  /usr/local/cuda-13.1/bin/nvcc, arch 75, -DSAGUARO_HOST_MM3=ON, tests off) reused, mm3_engine's objects deleted
  first so the changed target is a fresh compile: `ninja -j6 nice saguaro-model maya-mm3` **223/223 rc 0**, zero
  errors, both linked (saguaro-model 122 MB, saguaro-mm3 33 MB - the old program still builds). `nm -C` on both:
  **exactly one defined (T) make_cuda_backend, no undefined (U)** - the no-duplicate-copy analysis holds;
  libmm3_engine.a carries backend_cuda.o (CMakeLists.txt:1932). No warning at any changed file; the build's
  warnings are all at lines this branch does not touch (src/core/weights.cpp's %llu, the glm kernels', and
  mm3_tp.cu / mm3_exl3.cu / mm3_kernels.cu / mm3_os.hpp:156's volatile - the last the report names). The
  tests-ON CUDA configure (scratch/build-cuda-tests) linked mm3_spec_test and ran it: 437/0. Logs
  scratch/review/cuda_build.log, cuda_spec_test.log.
- **HIP syntax of every changed file (gfx1201)** - the tool configured once fresh per the brief (its own
  prepare/run_configure: --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
  --arch gfx1201, database under scratch/review/hip-syntax; the full 668-file sweep not run - the driver calls the
  tool's configure functions directly, the sweep left to the integration), then the mm3-subtree entries through
  that database with -fsyntax-only (my driver scratch/review/hip_gate.py): **16/16 rc 0** - the changed file
  (src/mm3/mm3_model.cu) and every TU that includes a changed header (mm3_main.cpp, mm3_tp.cu, mm3_runtime.cpp,
  register.cpp, via mm3_model.hpp / mm3_spec.hpp), plus the rest of the subtree. The changed headers have no
  entries of their own and are reached through those TUs. Files with no HIP part, said per the brief:
  models/mm3/tests/mm3_spec_test.cpp (a CPU test, not in the HIP database) and the deleted src/mm3/mm3_take.hpp.
  hy4 reaches the changed mm3_model.hpp only through the untouched mm3_sample.hpp, and the header's change is an
  added inline function - no hy4 entry is in the mm3 subtree. Log scratch/review/hip_gate.log.
- **tools/check_env_ban.py** - rc 1 on the one site tools/gate/small_ram.py:677 (SAGUARO_IK2_SLOT_DIR), verified
  the base's: the read is present at aaf2475337 and `git diff` over tools/gate/, config/, src/ik2/ and serve/
  across the branch is empty. None of this branch's changes add an env read in a scanned tree (the removed
  SAGUARO_MM3_POOL_REGISTER was never in config/env_reads_allow.txt). ik2 / gate territory, noted not fixed -
  as the report says. tools/gen_env_switch_table.py --check rc 0. Logs scratch/review/env_ban.log, env_table.log.
- **The settings docs** - tools/gen_settings_doc.py re-run: git status clean after it (the user-settings table,
  110 keys, written from config/settings.toml - no drift beyond the removal), and the SAGUARO_MM3_POOL_REGISTER
  row drops with the switch it documented (docs/SETTINGS.md, -1 line).

## Findings by severity

None above nit. The two nits:

- **N1 (nit)** - src/mm3/mm3_model.cu:748-749 (region_append) and :5061-5062 (Mm3Mover::drop): the device is
  synchronised per expert where the old code batched - ctx_give synced once per card (`if (n == 0)`, base
  mm3_model.cu) and ctx_take once before the whole move plus one stream sync after it. Every copy after the
  first is a synchronous cudaMemcpy and the region is touched only by this call, so the extra syncs are
  redundant: on a busy multi-conversation device each is a full drain, serialising the take-back (read_end,
  ctx_give) and the give-way (ctx_take under pressure, on the read path's critical branch) with the other
  conversations' work. Correctness is unaffected (the old single sync per card was already sufficient - the
  comments' reason, idling d.pin and the streams, holds for the first copy only), and the old program's idle
  loop pays it on an idle device for free; but the map's step-2 card run (RULES.md:3's measures) is where any
  cost would show, and the manager may want the old batching back if it does.
- **N2 (nit)** - engines/qfn/src/core/ple_auto_test.cpp:403's comment cites docs/SETTINGS.md's removed
  SAGUARO_MM3_POOL_REGISTER row and mm3_model.cu's removed note as the sources of the TTM-accounting fact it
  re-states; the fact survives in the comment and in docs/DIVERGENCE.md:364 (a historical measurement record,
  left as it is). Both are disclosed in the report's "Noted, not fixed"; a QFN file is another family's, out of
  this plan's scope, and the citation is stale while the reasoning is intact.

Observations for the manager (not findings against this branch - the behaviour they describe is disclosed in the
report, and the verification each names is owed the card runs):

- **O1** - The give-way's tie-break differs from pick_cold's: the policy orders coldest-first by (heat, flat
  index) (runtime/experts/src/residency.cpp:38-42), the old pick_cold by count then stable insertion order
  (the card's layer order x the region's slot order, base mm3_take.hpp). On tied heat, which experts leave a
  region can differ - the report says so ("the answers over a pack are owed the card runs"), residency_test
  pins the determinism rule (same input, same placement) and rule 4 (a give-up frees >= N or says how much it
  could), and the map's step-2 card run (the answers against the old engine over the same pack, the measured
  table at MM3-ON-HOST.md:276-285 as the baseline) is the parity check.
- **O2** - The pool's registration changed on every platform: every pool is now anonymous memory pinned through
  the backend's register_host (cudaHostRegister / hipHostRegister, cudaHostRegisterDefault - backend_cuda.cpp:462-464),
  where NVIDIA's and Windows HIP's pools were cudaHostAllocPortable's and AMD's were hipHostRegisterPortable's.
  On the UVA systems every target card is the registration is the same pinned host memory, but the old Portable
  flag's multi-card DMA visibility and the pool's read speed are owed the 4 x T4 run, and the TTM accounting the
  9070 run (the report discloses both, with the old switch's AMD reasoning). The switch's removal also drops the
  operator's opt-out - the map's step-2 deletion list (dm:417-479) carries it, and the shared part has one way.
- **O3** - Threading: note_res (the forward's thread) writes usage_.live while give_up (the give_way's thread)
  reads the heat and mutates the table, and residency_from_experts replaces res_ inside ctx_give (mm3_model.cu:729-732)
  - the old ctx_give replaced no shared state. The overlap condition is the one the old ctx_take already had
  (it read prof and wrote res_ids / res_slot against the same "may be asked with steps under way" contract,
  model.hpp:701), and neither program reaches a new overlap as they run: the host calls take_back at a quiet
  point (host_loop.hpp:143), read_end has no host caller (MAP-mm3.md:175-177), and the old program's serving is
  single-threaded (the stdin reader, mm3_main.cpp:267, is its only other thread). Worth one line: nemochonk
  serialises give_way with step_tails() (nc_model.cpp:3001) and the Residency library's contract is one caller
  thread (residency.cpp:3-4, "the engine calls it from its residency thread"); mm3's Model::give_way has no such
  serialisation - as before this branch. If the host ever gives way with a step under way, the policy table joins
  prof / res_ids in the unsynchronised set.
- **O4** - The engine's all-or-nothing wrapper and the granule re-ask loop (ctx_take, mm3_model.cu:788-800) have
  no CPU carrier: the old pick_cold's all-or-nothing and granule-thin assertions were CPU-pinnable because the
  picker was a header function; the wrapper is inside Impl. The re-pointed test is not weakened against what it
  now owns - it gained the take-back coverage the old test never had (hottest-first order, byte accounting, the
  contiguous region, the keep floor) and residency_test pins the policy's rules - but the wrapper's own parity is
  the card run's alone.
- **O5** - Under HIP where this ROCm ships the hipMem* family (the configure-time probe's verdict,
  DS4_HIP_HAS_VMM, CMakeLists.txt:1741-1753 - the maya-ds4 block every HIP build enters before mm3's), the
  elastic ranges now grow on virtual memory where the old stub refused every range: the expert give-way's
  elastic region and the index keys were dead on HIP and are alive now. Where the ROCm does not ship it, the
  stub keeps the ranges off exactly as before (the open sites are guarded by el_pos / dgr > 0, so no load fails
  either way - checked). Disclosed in the report; the 9070 run owes the ranges growing, giving way and taking
  back there.
- **O6** - Of the four stated dependencies, the promotions' is the weakest: the shared Residency API (the
  per-forward decayed heat - Usage::decay is there but Residency exposes no mutation - and the promote-lag) could
  be added additively now, the plan's trick rule authorising it ("off for the other families until measured").
  What blocks the whole piece is the re-point's parity (the old program's staging behaviour, card-owed) together
  with the step's own rule that the deletion lands in the same commit as the replacement. Noted so the manager
  sees the full dependency picture; the base commit's review accepted a comparable fallback for ds4's step 3.

## Plan conformance

| PLAN-mm3-experts-145.md item | status |
|---|---|
| 1. The family links saguaro_experts_residency / saguaro_experts_tier with a Mover over its nine-piece blobs; pick, promotion and give-way policy from residency; the lane's split from cpu_lane.hpp | done with the plan's own fallback - 1ec3d591fa (the family links both libraries, CMakeLists.txt:1943-1944; Mm3Mover over the nine-piece blobs rides experts::Residency; pick_cold is gone - mm3_take.hpp deleted - and ctx_take is the policy's coldest-first give_up measured against the regions' actual mapped bytes; give_way / take_back stay the Model API as the map's step-2 text says, mm3_runtime.cpp:445-460. The promotions and the lane's split did not move: the exact dependency is stated in 1ec3d591fa's message, 808a48522a's and the report's section on the pieces that did not move - residency has no per-forward decayed heat (Usage::decay is there, Residency exposes no mutation; usage() is const) and no promote-lag, and cpu_lane.hpp has no measured CPU/staging split rule that calibrate_lane's per-PC measurements feed and ram_headroom()'s reading replace; both go into the shared part once, off for the other families until measured, and mm3's copies are deleted then) |
| 2. The hop and the peer copies through runtime/exec's Comm (Inkling's use of the same header re-pointed with it); VMM ranges through runtime/mem | done with the plan's own fallback - 692a2632f0 (the VMM ranges: Range holds a saguaro::mem::Backend* and calls the family - open / grow / shrink / close / round / ptr unchanged - mm3_vmm.hpp's driver-entry block and the HIP stub branch are gone, the engine seats make_cuda_backend() once at the load, and under HIP the engine's copy follows the probe's verdict. The hop / copy_peer Comm port did not move: the exact dependency is stated in 808a48522a's message and the report - hop()/copy_peer need the explicit (src dev, src buf, dst dev, dst buf, src stream, dst stream) shape gated on the tested peers and the IOMMU's answer, choosing by arrival time and pipelining two pinned streams; runtime/exec's Comm verbs are mirrored and single-stream, its DeviceApi carries no events, no IOMMU probe, no peer enable and no timing; porting that shape and re-pointing mm3 + ik2 (which rides the same Links) + mm3_link_test / ik2_p2p_stream cannot be verified without a GPU - the plan's own gate forbids GPU use here - and cannot be half-done without breaking ik2 or leaving a second copy, both forbidden by the plan) |
| 3. Delete what the map's step 2 lists. A trick the shared part lacks goes into it once, off for the other families until measured | done with the plan's own fallback - 808a48522a, with 1ec3d591fa and 692a2632f0 (deleted in the same commit that replaced it: dm:417-479 the NUMA pool - every pool rides saguaro_experts_tier's OsHostMem now, the SAGUARO_MM3_POOL_REGISTER switch and its docs row gone; mm3_take.hpp; mm3_vmm.hpp's driver-entry block - the 107-line Range stays as the engine's structure over the shared family, the shape src/ds4/ds4_elastic.hpp's pool rides, runtime/mem carrying no shared Range abstraction; dm:766-823 the give-way's expert half is rewritten onto Residency::give_up, as the map's step-2 text says. Kept with the exact dependency stated: dm:1606-1809 the O_DIRECT file tier - the shared ExpertLayout's ExpertPart fixes each part's bytes and stride while mm3's nine piece sizes come from the pack's per-expert metadata, so adopting FileTier needs that proof or a per-expert-size ExpertLayout (a shared-part change) and its fallback's eviction matched byte for byte, which the card run measures; dm:1810-1992 the lane timing and dm:3702-3731 / :3795-3820 the promotions - item 1's dependency; mm3_link.cuh - item 2's dependency. The four tricks the shared part lacks - the tested-peer + pick_by_time copy, the O_DIRECT file tier, the measured lane split, the promotion policy's two absent halves - are owed with those same dependencies: each is blocked as a unit, the shared API + the family re-point + the deletion having to land together and the re-point's parity being owed the card runs, so landing an unused API alone would leave dead shared code and no deletion) |
| 4. CPU build + ctest, CUDA build of saguaro-model and the old program (arch 75), HIP syntax of every changed file, tools/check_env_ban.py, settings docs regenerated. No GPU use of any kind | done - 5a3c38dfb5, and every gate re-run here CPU-only with no GPU of any kind (above): the CPU configure 747/747; ctest 292/292 (the first run's 12 Not Run were the EXCLUDE_FROM_ALL targets the default ninja skips - built by name, 12/12, the re-run clean); the plan's six modules one at a time all pass; the CUDA build fresh-compiled mm3_engine and linked saguaro-model + saguaro-mm3, 223/223 rc 0, nm showing exactly one defined make_cuda_backend and no undefined in either; the HIP syntax 16/16 mm3-subtree entries rc 0 through the tool's own fresh configure, the full sweep not run; check_env_ban rc 1 on the one base site, verified pre-existing; the settings docs regenerate with no drift and gen_env_switch_table --check rc 0 |
| A step deletes the old code in the SAME commit that replaces it; no wrapper around old code, no second copy | done - verified per commit: step 1 deleted mm3_take.hpp and the old ctx_take body in the same commit that added Mm3Mover / region_append; step 2 deleted the driver block in the same commit that seated the Backend; step 3 deleted the NUMA pool in the same commit that seated OsHostMem. ctx_give's inner copy and the Mover's upload are one copy (Impl::region_append, mm3_model.cu:739); the Mover and the Range ride the shared parts - no wrapper, no second copy |
| The old program must still build and run until its switch-over | build: done - saguaro-mm3 links in the CUDA build re-run here (223/223, rc 0). run: owed the card runs (no GPU here, the plan's own gate) - the map's step-2 run and MM3-ON-HOST.md:198-274's list, restated below |
| If a step does not fit in one piece: say the exact dependency and do the largest part that deletes code | done - the four dependencies are stated exactly, in the commits' messages and the report's section on the pieces that did not move; the largest part that deletes code safely landed (mm3_take.hpp -70, the VMM driver block -99, the NUMA pool -80, the give-way rewrite; src/mm3 26,337 -> 26,310 - the report is honest that the map's -1,229 projection is not met and why) |
| Tests: the bytes a card and the RAM hold against the file (fake cards), give-way and take-back, a pack larger than RAM | done to the plan's own structure - give-way and take-back: mm3_spec_test's test re-pointed to give_up / take_back over a fake Mover on the engine's slot tables (mm3_pool.hpp), re-run here 437 checks 0 failed, and the same in the CUDA build with tests; the residency library's own rules pinned by experts_residency_test (120 checks) and the hit-rate bar by experts_residency_sim_test (5 checks, Residency 63.47% vs QFN 60.82%); the other two scenarios' CPU carriers are the existing mm3_spec_test suite (placement / store / booking over the fake pack) - re-run here - and the byte-for-byte card-side check is the map's step-2 card run, owed and listed below (the engine's assemble / pool paths have no CPU carrier - they are GPU code, as at the base) |
| One commit per step | done - 1ec3d591fa / 692a2632f0 / 808a48522a, plus the gates and report commit 5a3c38dfb5 |
| REPORT-mm3-experts-145.md: old lines before/after, each trick and where it went, card runs owed | done - 5a3c38dfb5; the line counts verify here (src/mm3 26,337 -> 26,310 per commit; the 11 TUs 19,009 -> 19,102 by ninja -t inputs; the header deltas arithmetically consistent, 22,446 -> 22,421); each trick's row checked against the code; the four dependencies and the card-runs-owed section present |

Why the pieces that did not move are not marked as skipped items: the plan's own text carries the fallback -
"If a step does not fit in one piece: say the exact dependency and do the largest part that deletes code." The
coder invoked it by name (the report: "the plan's escape hatch"), stated an exact dependency for every piece in
both the commits' messages and the report, and landed the largest part that deletes code safely. Each dependency
is a conflict with the plan's own binding rules, not a preference: the plan's step 4 and RULES.md:4 forbid GPU
use and card runs here (they are the manager's), the old program must keep building and running until its
switch-over, the plan forbids a second copy or a wrapper, and the map ties ik2's re-point to the Comm port. The
immediately preceding review in this series (the base commit aaf2475337, ds4-tiers-145) applied the same fallback
to its step-3 dependency and issued MERGE-WITH-NITS; this review follows that precedent. The strict reading -
any item the coder did not do makes the verdict FIX-FIRST whatever the reason - would send the coder back to do
work the plan's own constraints forbid verifying here, so the rows above state exactly what moved and what did
not, with each dependency, as the follow-up job's scope. The one dependency I consider weakest is the
promotions' (O6); the manager may want it first.

The re-pointed test is not a weakened assertion: it still answers (437 checks, 0 failed, re-run here in both
builds), it gained the take-back coverage the old test never had, and the assertions it no longer makes pinned
code the plan deleted (pick_cold's partial flag and granule-thin cases); the engine wrapper that replaced them
is new engine code with no CPU carrier (O4), not existing code made untested.

D-069 checked: no decision by a card's product name was added; the removed SAGUARO_MM3_POOL_REGISTER switch's
vendor conditioning (AMD vs NVIDIA defaults) is gone - the shared part has one way on every card, gated only by
the driver's own capability answers (the VMM probe, the registration's success). The report's T4 / 9070 mentions
name the card runs owed, not code decisions. serve/qfn_engine.py (the generated file) is not in the diff and no
other generated file changed (gen_env_switch_table --check rc 0). No secrets and no paths outside the repo in
the diff (the only absolute paths are the report's toolchain names and the runtime sysfs reads through the
shared platform, as before). Locks: OsHostMem's mu_ is never nested (pin -> backend_->register_host under it,
no re-entry); the Residency is lock-free by contract (O3's line above); all new log lines are stderr, the load's
residency line single-threaded.

## The card runs the manager still owes (restated, unrun here - no GPU of any kind)

- The map's step-2 card run: the answers against the old engine over the same pack (the measured table at
  MM3-ON-HOST.md:276-285 as the baseline), then RULES.md:3's three measures (one chat, two chats, prompt reads),
  on mangonel's 4 x T4 and the 9070 - this is the parity check for O1 (the give-way's tie-break) and the place
  N1's sync cost would show.
- The pool's registration (O2): the 4 x T4 run owes the multi-card DMA visibility (the old Portable flag) and
  the pool's read speed against the old engine; the 9070 run owes the TTM accounting.
- The HIP elastic ranges (O5): the 9070 run owes the ranges growing, giving way and taking back there.
- MM3-ON-HOST.md:198-274's tests 1-6 on mangonel's 4 x T4 with the pack (the map's step-2 list), and the GPU
  test binaries the Comm port will need to re-point and re-run when it lands (mm3_link_test, ik2_p2p_stream,
  MAP-mm3.md:152-154).
- The full HIP sweep (the 668-file database): not run here per the brief - the integration runs it once.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md absent from this worktree,
verified); ref/RULES.md (the plan's named rules - the switch / output-identical rule read against the disclosed
behaviour changes above, the no-card-run rule honoured) and the brief's D-069 checked instead.

Disclosure: REVIEW-RESULT.md is the base commit's tracked review file (the standing pattern for this task's
review file, per the ds4 review's disclosure); it is overwritten here and committed by named path - no other file
edited or committed, no git add -A. Every log and the HIP driver are under scratch/review/; the toolchain paths
are the brief's own arguments (the HIP tool's --rocm / --ggml, the CUDA compiler). No GPU of any kind was used:
no CUDA/HIP test binary was run, no engine started, no nvidia-smi / rocm-smi read. Relative paths only otherwise;
no cd .., no git stash; no sub-agents; no Co-Authored-By / Claude-Session / Assisted-by lines; nothing pushed -
the manager pushes the local branch, which carries every step.