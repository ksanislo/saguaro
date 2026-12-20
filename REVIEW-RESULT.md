VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT.md - mu-6a-step-seam: the QFN model step behind one Step interface (MU-6 first half, Linux side)

Read-only review of `git diff 44f97cb4954dfb861b45b3327f7fd1c4ab5464ca..HEAD` (8 commits on the base: the
foundation 45ab6e84e, the six seam-group rewires 85613c840 / 2eb5ba169 / 04add52d7 / 3e3490351 / 0f8eab533 /
de0f646b2, the report 69ea14af3; 16 files, +967/-42, of which REPORT-mu-6a-step-seam.md is +194) in this worktree
against PLAN-mu-6a-step-seam.md, REPORT-mu-6a-step-seam.md and the binding inputs they name (ref/DESIGN-metal-unify.md
MU-6 row :405, section 1's seam table :57-65, section 2 rules 1-2 :121-139; ref/DECISIONS-ken-metal-unify.md Q1/Q8/Q9).
Every plan-named check was re-run first-hand by this review, CPU-only or compile-only: no GPU test binary, no engine
run, no nvidia-smi/NVML load as a command (the serve suite ran against the 0-symbol NVML stub with the cards hidden,
CUDA_VISIBLE_DEVICES= empty); the worktree only, the two plan-named toolchain paths only as arguments to the
plan-named tools; every log under scratch/. Verdict MERGE-WITH-NITS: no correctness bug found, every plan item done,
the nits and the one scope note (S1) below are informational - the manager should read S1 before merging.

## Findings

### S1 (scope note for the manager, not a blocker): CudaStep is a seat - the CUDA/HIP host code is not routed through it yet, and on this plan's own constraints it cannot be

The plan asks to "move today's CUDA/HIP path behind CudaStep with NO behaviour change". What landed (45ab6e84e):
CudaStep (engines/qfn/include/strata/core/step_cuda.hpp, src/core/step_cuda.cpp) is the CUDA/HIP implementation of
the Step interface and the seat `model_step()` returns on a CUDA/HIP build (src/core/step.cpp:23-26), but its methods
are documented seats - each returns a safe value and the ones that can report a failure set `err` to a naming message
(kSeat, step_cuda.cpp:18) - and they delegate to no CUDA host code. The report states this openly ("CudaStep is a
seat", REPORT:63-84; "the rest of MU-6 ... is NOT this branch", REPORT:192-194).

The seat is the only reading of the plan that satisfies its own binding constraints, and the report's grounds are
verified fact, not excuse:

- The seam's signatures do not carry the CUDA host entry points'. `window_init` (step.hpp:109-110) takes
  `(void*, const ModelGeometry&, SessionState&, int, int64_t, int64_t*, string&)`, but `Verifier::init`
  (verify.cpp:885) needs a `WeightTable` and a `VerifyHits`; `window_run` (step.hpp:112-113) takes no pool, but
  `Verifier::run` (verify.cpp:3753) takes a `PoolMultiFn` (verify.hpp:74) and a `void* user`; generate.cpp holds
  several Verifier instances. Binding the host code behind the interface needs either signatures the plan forbids
  ("the 28 functions as the design names them") or a restructure of the compiled CUDA/HIP path the plan forbids
  ("NO behaviour change").
- The design itself places the full routing in the whole MU-6 unit (DESIGN:405 is an L x2 row; rule 1 :125-126 has
  the seam "disappear: the shared code calls the Model" - the complete MU-6, whose Metal half is mu-6b on the Mac).
  This plan is explicitly the first half, and its own checks ("NO behaviour change", "Greedy output must not
  change") are exactly what the seat keeps provable.

So the item is done as "CudaStep is the CUDA/HIP Step behind which `model_step()` hands the host on a CUDA/HIP
build", with the Verifier/ModelGeometry binding as MU-6's next unit (the report names it, with its own checks owed).
The manager merges with that scope known: on CUDA/HIP today `model_step()` is dead code - the sole callers of every
Step method are the rewired `#if defined(SAGUARO_GPU_METAL)` arms, which a CUDA/HIP build compiles out (verified,
I1). If the manager reads the plan as requiring the delegation itself, this is a scope decision only the manager can
make - the coder cannot do it inside this plan's constraints.

### N1 (nit): step.hpp:174 calls make_step() "the factory model_step uses", but model_step() (step.cpp:19-27) constructs its static directly and make_step() has no caller anywhere in the tree (verified). A seeded factory for MU-6's routing unit; comment inaccuracy only.

### I1 (info, verified): the "NO behaviour change" claim holds structurally and by build

All 42 rewired call sites are inside `#if defined(SAGUARO_GPU_METAL)` arms - guard-state checked over all seven
files including the `#ifdef SAGUARO_GPU_METAL` variants (verify.cpp:203/215, generate.cpp:1988/5907;
scratch/check_metal_guards2.py, 0 unguarded) - which a CUDA/HIP build compiles out, so the CUDA/HIP compiled code is
the base's. The only new code in a CUDA/HIP build is step.cpp + step_cuda.cpp, and nothing on a CUDA/HIP path calls
them. The CUDA sm_75 build re-proves it: the seven rewired files compile with the arms excluded, `qfn/saguaro-qfn`
links (117,741,008 bytes), never run. Feature-OFF byte-identity: there is no runtime flag here; the invariant is the
compiled CUDA/HIP path, which the structural check plus the build carry. No test file is in the diff, so no test was
changed, refused or weakened (the brief's FIX-FIRST trigger does not arise).

### I2 (info, verified): the rewiring is complete - no direct seam call remains

No `strata::metal_engine::<seam function>` call is left in the shared sources. The only direct calls remaining are
the three load-time context-check hooks the report excludes (generate.cpp:12182-12183 `window_ctx_figures` +
`metal_ctx_check`, :16730/:16744 `window_ctx_figures` + `ctx_room`): pure arithmetic over the Metal-only
`CtxFigures`/`CtxCheckVerdict` types of engines/qfn/metal/src/engine/ctx_check.h (inline header functions,
ctx_check.h:40/58), not window.cpp state, not among the design's 28 (DESIGN:57-65), and listed by the report so the
Mac does not mistake them for an oversight. The declaration blocks the seven files carried are left in place and are
harmless (consistent duplicate declarations on the Metal build; compiled out on CUDA/HIP).

### I3 (info, verified): MetalStep's forwardings match window.cpp's definitions one for one

step_metal.cpp:32-86's declarations match window.cpp's definitions (window.cpp:3733-4027) signature for signature,
including the multi-line `window_init` (:3786), `window_checkpoint_restore` (:3896), `window_run_rows` (:3917),
`prompt_run` (:3972), `mtp_prefill` (:4018), `mtp_draft` (:4024) - the Metal build (mu-6b) will link them exactly as
it linked the direct calls. check_non_linux compiles the rewired shared files with `SAGUARO_GPU_METAL=1` in both the
Linux and non-Linux worlds (35 of 35 sources - the base's 33 plus step.cpp/step_metal.cpp; generate.cpp's SKIP is the
base's, a header only the Mac's SDK provides), so the rewired arms' compilation is proxied here; the real Metal build
and test are the Mac's (mu-6b), as the plan requires.

### I4 (info, verified): the state parts are declarations, per the plan

StatePart's eight parts in the design's order (step.hpp:61-90 vs DESIGN:128-135), the per-cell figures the design's
rule-2 numbers (kKvQ8 512+512, kKvScale 16+16, kPooled 128/4 per cell; window.cpp's `kv_cell_bytes` :3425-3433
carries the window's own total-cell accounting, the design's table the per-part figures), and nothing consumes
`state_parts()`/`state_part_bytes_per_cell()` yet (verified) - the store's save/restore of parts through mem copies
(ARCH 3) is MU-6's later unit, as the plan's word "declared" says.

### I5 (info, verified): no generated file, no lock/thread/stdout change, no secrets, no outside paths

serve/qfn_engine.py is not in the diff and neither its source (engines/qfn/serve/server.py) nor the generator
changed; the five gen_* --check pass (generator-consistent). No locks added: `model_step()` is a function-local
static (thread-safe init, C++11); the pressure-thread lambdas (generate.cpp:17302-17311) make the same window calls
through one virtual dispatch - same thread context, no new lock ordering; no stdout line changes anywhere in the
diff. No secrets, no paths outside the repo in code (the toolchain paths appear only as tool arguments in the
report). Commits: named paths only, one seam group per commit plus the foundation, no attribution lines (grep over
the range), local branch saguaro/q1-mu-6a-step-seam - pushing is the manager's.

## Plan conformance

| # | Plan item (PLAN-mu-6a-step-seam.md) | Status |
|---|---|---|
| 1 | Read the binding refs (DESIGN-metal-unify.md MU-6 row + the 28-function seam section; DECISIONS-ken-metal-unify.md Q8/Q9) | done - the report cites both; the interface follows the design's seam table grouping (step.hpp:6-22) and Q8's one-runtime rule (step.cpp:30-36, metal/CMakeLists.txt) |
| 2 | Define the Step interface the QFN model step sits behind (the 28 functions as the design names them) | done (45ab6e84e) - step.hpp's Step declares the design's seam functions grouped as DESIGN:57-65 groups them; the design's 28 include vram_parts/arena_keep, which today's code no longer carries (verified: no such symbols remain; metal_vram_parts is a static helper at generate.cpp:576, arena_keep is saguaro::mem's) and the interface carries their evolved forms (window_unified_used/free, window_arena_give/grow, plus the kv give-way hooks) - 36 seam methods + kind(), the seam's own signatures |
| 3 | Move today's CUDA/HIP path behind CudaStep with NO behaviour change | done (45ab6e84e) under the report's documented reading - CudaStep is the CUDA/HIP Step and `model_step()` returns it on a CUDA/HIP build; the compiled CUDA/HIP path is byte-for-byte unchanged (I1). The Verifier/ModelGeometry binding through the interface is the design's next MU-6 unit (REPORT:192-194), which this plan's own constraints put out of this half's reach - see S1, the manager's scope note |
| 4 | Replace the #if sites on the shared path with calls through the interface | done (85613c840, 2eb5ba169, 04add52d7, 3e3490351, 0f8eab533, de0f646b2) - 42 sites across the seven shared files; verified no direct seam call remains (I2) |
| 5 | MetalStep: declare + wire the existing Metal functions behind it, minimal, not buildable here; every unbuilt Metal edit listed in REPORT | done (45ab6e84e) - step_metal.hpp/step_metal.cpp (forwardings, signatures verified against window.cpp, I3) + metal/CMakeLists.txt's SAGUARO_METAL_HOST_SOURCES line; REPORT:154-171 lists every unbuilt edit for the Mac (mu-6b) |
| 6 | State parts declared per the design's section 2 rule 2 | done (45ab6e84e) - step.hpp:61-90 (I4) |
| 7 | Check: CUDA sm_75 ninja | done - re-run by this review (below) |
| 8 | Check: CPU ctest | done - re-run by this review (below) |
| 9 | Check: HIP syntax check | done - re-run by this review (below) |
| 10 | Check: check_non_linux (must stay clean) | done - re-run by this review (below) |
| 11 | Check: env_ban + gen_* | done - re-run by this review (below) |
| 12 | Check: serve suite | done - re-run by this review (below) |
| 13 | Greedy output must not change: say which existing tests prove it; the manager runs G1 on a card | done - REPORT names sampler_greedy_temp_test / host_sampler_test / slot_logit_bias_test; all three pass in this review's ctest run; G1/G3 listed as the manager's |
| 14 | Split into commits per group of seam functions | done - six group commits (rows 4's commits) plus the foundation |
| 15 | Commits on the local branch (the manager pushes); plain messages, no attribution lines | done - verified (I5); the branch is local, the manager pushes |

## Checks re-run first-hand (this review; all CPU-only or compile-only)

1. **CUDA sm_75 ninja - rc 0.** The configured tree build-mu6a/ (the setup's own line: Ninja, nvcc 13.1.115,
   -DCMAKE_CUDA_ARCHITECTURES=75, -DMAYA_ENABLE_CUDA=ON -DMAYA_NATIVE_EXPERTS=ON -DSAGUARO_QFN=ON -DMAYA_BUILD_TESTS=ON,
   ggml at the plan-named pin /data/llm/toolchains/llama.cpp-3cf03257 as MAYA_GGML_DIR/SAGUARO_QFN_GGML_DIR), up to
   date at HEAD with a clean tree: all-targets `ninja` rc 0 (6 edges left, the ik2 stamp ones), `qfn/saguaro-qfn`
   rc 0 "no work to do" - the binary links at 117,741,008 bytes (the report's figure exactly), built and never run.
   The seven rewired files and step.cpp/step_cuda.cpp are in that build with the seam arms excluded (I1).
2. **CPU ctest - 370 of 372 passed (99%), serial, the cards hidden, TMPDIR under scratch/.** The coder's ldd
   classification (scratch/gpu-tests.txt, 149 GPU-linked left to the manager; 372 + 149 = 521 registered) reproduced:
   the same two failures, both environmental and both untouched by this diff (no mm3, cmake or tq source in it):
   - `mm3_lane_test` (ILLEGAL, 0.09 s): SIGILL - CMakeLists.txt:1812 compiles it `-mavx2 -mfma -mf16c`
     unconditionally and this box has f16c only (/proc/cpuinfo); the trap family is documented
     (docs/design/arch14/D-cpu-dispatch.md:364). Pre-existing.
   - `ggml_tq_overlay` (Failed, 0.45 s): the CMake 3.31.6 script-mode CONFIGURE_DEPENDS error at
     engines/qfn/cmake/strata_ggml_tq_overlay.cmake:73, unchanged since b1988bf4a. Pre-existing.
   The three greedy tests the report names pass here: sampler_greedy_temp_test (#316), host_sampler_test (#317),
   slot_logit_bias_test (#318). Greedy-output preservation on the compiled paths is thus carried by the structural
   argument (I1) plus these; the card-side proof is the manager's G1.
3. **HIP syntax check - clean, rc 0.** `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
   /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`: "src/ 101 of 101, engines/qfn 82 of 82 HIP
   compiles clean for gfx1201" - the report's counts exactly.
4. **check_non_linux - clean, rc 0, and it covers the new Metal-side sources.** `tools/check_non_linux.py --ggml-dir
   /data/llm/toolchains/llama.cpp-3cf03257`: 35 of 35 sources checked (the base's 33 plus src/core/step.cpp and
   src/core/step_metal.cpp, which the metal/CMakeLists.txt edit added to SAGUARO_METAL_HOST_SOURCES) in the Linux
   and non-Linux worlds with SAGUARO_GPU_METAL=1; the two SKIPs are the base's two (kernels/cpu/pool.cpp,
   program/generate.cpp - the latter a header only the Mac's SDK provides). Phase 2: 642 entry points declared,
   564 called, all defined in every backend (CUDA, HIP, Metal) - the report's figures exactly. This compiles the
   rewired shared files' Metal arms (I3); the real Metal build is the Mac's (mu-6b).
5. **check_env_ban - clean, rc 0.** 3126 reads, all in the allowlist (2275 pairs) - the int-14o shape exactly; this
   branch adds no env read.
6. **The five gen_* --check - all rc 0:** gen_env_switch_table, gen_kernel_registry, gen_region_map,
   gen_settings_doc, gen_tuning_table (generator-consistent; no generated file in the diff, I5).
7. **serve suite - Ran 2527, skipped=24; two wall-clock flakes under this box's load, both pass alone.** Run as the
   house pattern (`unittest discover -s serve -p "test_*.py" -t .` on the venv python) against the 0-symbol NVML
   stub (scratch/nvml-stub), the cards hidden, TMPDIR under scratch/. The box was at load average ~65-70 from other
   tenants' work (a serving engine and CUDA compiles - not this review's). The two failures are both
   wall-clock-bound serve tests and the diff touches no serve code (Python-only suite, I5):
   - `serve/test_disk_stall_writes.py:113` (done-event bound 0.2 s, got 0.216 s) and
     `serve/test_priority.py:2593` (queue-order bound missed by ~1.2 ms).
   Re-run alone both pass ("Ran 2 tests ... OK"). The report's own flake (test_peak_decode_speed) passed in this
   run. This is the house-recorded load-flake class, not a regression.

## GPU / card work owed to the manager (the report's list, confirmed)

- The 149 GPU-linked ctest entries (scratch/gpu-tests.txt) from this tree's build, and the engine binary's first
  run on a card box (saguaro-qfn linked here, never run).
- The design's G1 gate (greedy-identical on the Mac's fixed set - short, 32K, 120K, picture) and G3, on a card.
- The Metal build and the MetalStep test (mu-6b) on the Mac - the plan's unbuilt-Metal list is REPORT:154-171.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree - no plans/ dir; the diff
adds no runtime/engine/spec surface: the rewired arms compile only on the Metal build and the CUDA/HIP compiled path
is unchanged, I1).

Process: REVIEW-RESULT.md the only file written and committed (named-path `git add -f` past the shared exclude, the
house pattern); no code/plan/report/config/test/fixture/generated file edited; no test run that touches a GPU;
scratch files and logs only under the gitignored scratch/; relative paths only (the toolchain paths only as
arguments to the plan-named tools); no cd, no git stash, no pkill -f/pgrep -f; no sub-agents; no questions asked;
no attribution lines; no `git add -A`; no push. tools/review_lint.py: OK (rc 0).