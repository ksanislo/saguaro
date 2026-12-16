# REVIEW-RESULT - hc-fuse-solo-regress

VERDICT: **MERGE-WITH-NITS**

Read-only review of `git diff 99770deb6e9fd4c7e676e65518ae9bb6542e8340..HEAD` against
PLAN-hc-fuse-solo-regress.md and REPORT-hc-fuse-solo-regress.md. The fix is correct and achieves its goal: with
`SAGUARO_HC_FUSE` off - the production setting on both cards - the verifier's device arena is byte-for-byte the
pre-merge one, which is the one GPU-visible change the merge's switch-off replayed window carried and what the
4x T4 solo-decode regression (78 -> 39.7 tok/s) traced to. No correctness bug, no feature-OFF regression, no
generated-file, secret, or out-of-repo-path issue. One NIT (the change's own carve gate has no committed off-card
test - inherent, disclosed, the card A/B is the gate) and a few INFOs; nothing blocks the merge.

## Scope note (read this first)

The range `99770deb6e..HEAD` carries two kinds of content, and only the first is this task's:

- **The hc-fuse-solo-regress work** (the plan/report's subject): `174ca28c24` the fix (`verify.cpp`),
  `9ce76eaec1` the `hc_router_fuse_check` buffer-slack fix (`fused_gr.cu`), `7aeacdff52` the CMake
  OBJECT_DEPENDS build fix, `b9953be640` the REPORT. These are reviewed in full below.
- **Several already-reviewed task merges** folded into this branch (`saguaro/q1-card-1215b`): ds4-dspark-1214-cal,
  rdna-followup, rdna-mall-residency, hip-fp-atomics-flag, sm61-grp-default, sm61-grp-sm75-optin,
  p40-sweep-batch - each with its own committed REVIEW-RESULT (`55be43b917`, `42aca707cb`, `e8e6742939`,
  `9512c7b94b`, ...). Those were **not** re-reviewed; a cross-cutting scan over the whole range was run for the
  brief's secrets / out-of-repo-path / generated-file concerns (results in checklist item 6).

The base `99770deb6e` is the tip of `saguaro/q1-qwen4-hc-fuse` (the second parent of the merge `9703645950`;
`git merge-base 99770deb6e HEAD` = `99770deb6e`). So the **original hc-fuse feature** - `FusedGrArgs`' five router
fields, `gr_up_router_kernel`, and the merge's *unconditional* `r_acc_`/`r_cnt_` carve that caused the regression -
is in the base, **not** in the range diff. It was read as the regression source (the plan's
`git diff b5aba12ee0 7aeacdff52 -- engines/qfn`) to verify the fix against it. The range diff's `engines/qfn`
content is exactly the fix (`verify.cpp` +10/-3), the check-slack fix (`fused_gr.cu` one line), and the CMake
block; `fused_gr.hpp` / `verify.hpp` are not in the range diff (the feature's declarations are in the base).

## What the change is

The merge carved the SAGUARO_HC_FUSE router accumulator/counter (`r_acc_`, `r_cnt_`) out of the verifier's device
arena **unconditionally** (`verify.cpp:1113-1114` at `7aeacdff52`, between `ids_` at :1110 and `splitk_` at
:1117). With the switch off - the production setting - every arena buffer after `ids_` (`nat_xq_`, `staging_`,
`parts_`, `shared_`, `hit_out_`, `head_logits_`, ...) moved 16640 B to a new deterministic set of device
addresses (`r_acc_` = T*n_expert*8 = 8*256*8 = 16384 B at the arena's T 8 / n_expert 256, plus `r_cnt_` rounded
to 256 B; the 256-B rounding is `Bump::take`, `verify.cpp:261`). That arena shift is the only GPU-visible change
the switch-off replayed window graph carries, and it is the regression. The fix (`174ca28c24`,
`verify.cpp:1118-1121`) puts the two takes under `if (strata::kernels::hc_router_fuse_enabled())`, mirroring the
`splitk_` carve a few lines below (`verify.cpp:1124-1127`), so off, the two stay at their `verify.hpp:893-894`
nullptr defaults and the arena's layout - every buffer's device address - is byte-for-byte the pre-merge one.

## Verification against the brief's checklist (file:line for each)

1. **Correctness - no bug found.**
   - *The gate is the right one, and the buffers can never be used while null.* The two takes are now under
     `hc_router_fuse_enabled()` (`verify.cpp:1118`). The only place `r_acc_`/`r_cnt_` are read is
     `a.r_acc = r_acc_; a.r_cnt = r_cnt_;` (`verify.cpp:1720-1721`), inside `if (half == 1 && hc_router_fuse)`
     (`verify.cpp:1717`). The local `hc_router_fuse` is `hc_router_fuse_ok() && ...` (`verify.cpp:2389`), and
     `hc_router_fuse_ok()` returns false the moment `hc_router_fuse_enabled()` is false (`fused_gr.cu:2875`). So
     the buffers are carved **iff** the switch is on, and used **only** when `hc_router_fuse` is true, which
     requires the switch on - no path can dereference a null `r_acc_`/`r_cnt_`.
   - *The counting and real carve passes agree* (the fix's own claim, verified). The arena is carved by one lambda
     (`carve`, `verify.cpp:1079`) run twice: a counting pass over a null-based `Bump` (`Bump count; carve(count)`,
     `verify.cpp:1147-1148`) whose `take` advances `used` but returns nullptr (`verify.cpp:259-263`), then
     `cudaMalloc(&arena_, count.used)` + `cudaMemset` (`verify.cpp:1149,1153`), then the real pass
     (`Bump real; carve(real)`, `verify.cpp:1194-1196`). The gate sits inside the lambda, and
     `hc_router_fuse_enabled()` is a `static const` env read evaluated once per process (`fused_gr.cu:2870`), so
     both passes see the same value: `count.used` always equals what the real carve needs. No over/under-allocation.
   - *The ON path is unchanged and internally consistent.* Switch on -> the buffers are carved exactly as the merge
     intended. The merge's `hc_router_fuse` predicate (`verify.cpp:2389`) requires `wd[1]/wu[1]` `q8_scale` and
     `hc_q8` null; `a.s_down`/`a.s_up` are set from `q8_scale` (`verify.cpp:1709`), so when the fusion engages
     `s_down`/`s_up` are null and the read's field validation (`fused_gr.cu:2483-2501`) passes - the fields are
     carried, `gr_up_router_kernel` (`fused_gr.cu:651`) runs, and the router GEMV is skipped
     (`if (!hc_router_fuse)`, `verify.cpp:2433/2449`). A read that cannot carry them clears the fields
     (`fused_gr.cu:2497-2501`) and the plain read + the caller's own GEMV run. The v3 (`fused_gr.cu:2551-2554`)
     and gfx906-split (`fused_gr.cu:2592`) reads step aside on `a[0].r_logits == nullptr`. No skipped-GEMV-but-no-
     logits path exists.
   - *The MTP drafter is untouched.* Its own `FusedGrArgs fa[]` (`mtp.cpp:1244`) never sets the router fields, so
     they stay at their `fused_gr.hpp:64-68` defaults (nullptr/0) and the drafter's reads take the plain kernel;
     its arena (`mtp.cpp:595-627`) is separate and unchanged by the merge or the fix.

2. **Feature-OFF behaviour unchanged (byte-identical path) - the fix's goal, achieved.**
   - Switch off -> the two takes are skipped (`verify.cpp:1118`), `r_acc_`/`r_cnt_` stay nullptr
     (`verify.hpp:893-894`), and no buffer between `ids_` and `splitk_` is carved, so every later buffer keeps its
     pre-merge device address. This removes the *only* GPU-visible switch-off change the merge carried.
   - The merge's other switch-off edits are behaviour-preserving: the moved `w_router` / `has_gate_l` / `nat`
     (`verify.cpp:1689-1690`, `:2387-2388`) are pure host-side capture-time queries (a `WeightTable` lookup and two
     predicate calls, no launch, no side effect); `hc_router_fuse` computes false (`verify.cpp:2389`), so the
     `if (!hc_router_fuse)` GEMV guards (`verify.cpp:2433`, `:2449`) run the GEMV exactly as before; the router-field
     assignment is gated off (`verify.cpp:1717`); and `hc_router_fuse_check()` returns at its first line
     (`fused_gr.cu:2889`), so the `Verifier::init` call beside `fused_gr_check` is inert off. The dispatch
     (`fused_gr.cu:1450`), validation (`:2483`), v3 (`:2551`) and split (`:2592`) guards all key on
     `r_logits == nullptr`, true off, so they reduce to the pre-merge conditions.
   - The `GrMulti` parameter block grew 40 B (five router fields, `fused_gr.hpp:64-68`), but a CUDA graph bakes its
     kernel parameters at `cudaGraphInstantiate`, so a larger block costs nothing per replay, and it is
     platform-neutral - consistent with the unchanged HIP solo the report measured.

3. **Locks / threads / stdout interleaving - nothing introduced.** The fix adds no lock, no thread, no global, no
   output: it wraps two existing `take` calls in an `if` inside `Verifier::init`, which runs single-threaded at
   load. `hc_router_fuse_enabled()` is a function-local `static const` (`fused_gr.cu:2870`) - thread-safe
   initialization, then a plain bool read. The switch-off path prints nothing new (the `hc_router_fuse_check`
   stderr lines are ON-path only and pre-existing in the base). The check-slack fix (`fused_gr.cu:2913`) changes one
   constant, also ON-path only.

4. **Generated file changed only via its source + generator - satisfied.**
   - `git diff 99770deb6e..HEAD -- serve/qfn_engine.py` is empty: the generated `serve/qfn_engine.py` is untouched.
     The fix is host-side C++ (`verify.cpp`), and `serve/qfn_engine.py` is extracted from `serve/server.py`
     (`tools/saguaro/extract_qfn_engine.py`), which the fix does not touch - no extractor re-run is owed, as the
     report says (section 4).
   - `serve/env_switches.py`: `SAGUARO_HC_FUSE` is present and matches its source read
     (`std::getenv("SAGUARO_HC_FUSE")`, `fused_gr.cu:2870`); it was added by the merge (step 2, in the base). The
     range's two additions to that file (`SAGUARO_RDNA_MALL`, `SAGUARO_SM61_EXPERT_GRP_SM75`) belong to the
     already-reviewed rdna-mall / sm61-grp-sm75 tasks, not to this fix.

5. **Tests that really exercise the change - partial; see NIT-1.** The plan's named module,
   `hc_router_fuse_test` (`engines/qfn/src/kernels/hc_router_fuse_test.cpp`, CMake target at
   `engines/qfn/CMakeLists.txt:455-457`), was rebuilt standalone exactly as the report did
   (`g++ -O2 -Wall -Wextra -Iengines/qfn/include ...`, **zero warnings**, rc 0) and re-run: **36 checks OK** (rc 0),
   reproducing the report's figures - the router against the double dot at 8.20e-7 / 1.17e-6 and against the GEMV at
   9.54e-7 / 1.43e-6, Qwen4-35B-A3B and Flash-Next shapes, T 1..3, apply and no-apply. It is pure CPU (includes only
   `strata/kernels/bf16_bits.hpp` + stdlib; the only `cuda`/`nvcc`/`gpu` tokens in the file are comments), so no GPU
   was touched. **But** it mirrors the fused-read kernels, not the arena, so it confirms the fix left the numerics
   untouched; it does not exercise the carve gate itself (NIT-1).

6. **No paths outside the repo, no secrets - clean.** Scanning every added line of the range diff: the only
   absolute-path hits are report/review prose recording the *absence* of a GPU toolchain ("no /opt/rocm, no hipcc,
   no nvcc"); the only secret-token hits are prose stating "no api_key" / "no secrets". The fix's own comment cites
   the repo-relative `REPORT-hc-fuse-solo-regress.md`. No credential, token, or out-of-repo path is introduced.

## The two context fixes in the range (both correct)

- **`9ce76eaec1` - the check buffer's slack** (`fused_gr.cu:2913`): the slack was `1024` B; `hc_router_fuse_check`
  carves its scratch with a 256-B-rounding `take` (`fused_gr.cu:2922`) across **24** pieces (8 weight/norm at
  `:2923-2930` + 12 for the two Sets at `:2933-2937` + 4 logits/`racc`/`rcnt` at `:2938-2941`), worst-case rounding
  waste 24*255 = 6120 B plus the 64-B `rcnt` (which the `bytes` formula omits) = 6184 B. HIP's range-checked
  memset/memcpy refused the last pieces at a 1024-B slack ("setting up the check failed" on gfx1201). The new slack
  `32 * 256` = 8192 B > 6184 B, so the allocation now covers every piece with room to spare. ON-path only (the check
  returns at `fused_gr.cu:2889` when off), so the OFF path is unaffected. Correct.
- **`7aeacdff52` - CMake OBJECT_DEPENDS** (`engines/qfn/CMakeLists.txt:3130-3134`): the per-model geometry copies
  (`<name>_qwen4.cu`, thin `#define SAGUARO_KGEO_QWEN4 1` + `#include "<name>.cu"` wrappers such as
  `fused_gr_qwen4.cu`) now declare their base `.cu` as an OBJECT_DEPENDS, because the depfile did not carry the
  included `.cu` and an update linked a stale copy (undefined `geo_qwen4::` symbols). A build fix only; it changes
  no kernel source. The Qwen4 copy therefore inherits every `r_logits` gate in `fused_gr.cu` automatically, so the
  report's "fused_gr.cu/fused_gr_qwen4.cu are unchanged by the fix" holds and the ON path works on the Qwen4 shape.

## Report accuracy (cross-checked against the tree)

Every file:line the report cites resolves, and it is explicit about which commit each cites:
- Cause (pre-fix, `7aeacdff52`): `verify.cpp:1113-1114` (the unconditional takes), `ids_` at :1110, `splitk_` at
  :1117, the moved `w_router`/`has_gate_l`/`nat` at :1682/:2380-2381 - all confirmed at `7aeacdff52`.
- Fix (this branch, `174ca28c24`): `verify.cpp:1118-1121` and the `verify.hpp:893-894` nullptr defaults - confirmed
  at HEAD. (The report cites `7aeacdff52` line numbers for the cause and HEAD line numbers for the fix; each is
  accurate for the commit it names. A reader checking the cause's lines at HEAD directly will find them shifted by
  the fix's comment+gate - the report's commit labels keep this unambiguous.)
- The 16640 B figure is correct: the arena's T is `max_t`, capped at `kVerifyMaxT` = 8
  (`verify.cpp:921`, `verify_kernels.hpp:22`), n_expert 256 -> `r_acc_` 16384 B + `r_cnt_` 256 B. The plan's
  "T = 4 rows with --spec 3" is the solo window's *occupancy*; the arena is sized for the max T 8 - the two are
  consistent, and the carve size (what the fix changes) uses T 8.
- The `hc_router_fuse_ok` short-circuit, the `r_logits` dispatch / validation / v3 / split guards, the
  `bf16_gemv` include used only by the check (`fused_gr.cu:2993`), the MTP drafter's `fa[]` defaults
  (`mtp.cpp:1244`) and its untouched arena (`mtp.cpp:595-627`), and Qwen4's `hc_q8` (`native_dense.cpp:59-60`) -
  all confirmed.
- The test's 36-checks figure and the router/GEMV error figures reproduce exactly (re-run above).

## Findings by severity

**Blocking (FIX-FIRST): none.** The fix is correct, the switch-off path is byte-identical to the pre-merge one, and
the ON path is unchanged and internally consistent.

**NITs (should fix, non-blocking):**
- **NIT-1 - the change's own carve gate has no committed test; the card A/B is its only gate.**
  `hc_router_fuse_test` mirrors the fused-read kernels, not the arena, so it confirms the numerics are untouched
  but does not exercise the carve gate (`verify.cpp:1118`) - the thing the fix actually changes. A dedicated
  off-card test is genuinely not feasible: the carve lives in `Verifier::init`, which needs a CUDA device
  (`cudaMalloc`/`cudaMemset`, `verify.cpp:1149,1153`), and the report discloses exactly this (sections 5-6) and
  makes the card A/B (section 7) the gate. **No code fix is possible or owed off-card** - this is flagged so the
  manager treats the card A/B as the binding check and knows that no CI test guards this gate against a future
  regression (e.g. someone dropping the `if` would not fail any off-card test). This is the one gap in the
  change's verification story; it is inherent to an arena-layout change, not a defect in the fix.

**INFO (for the record / the manager):**
1. *The carve is gated on the switch, not the per-card check.* The fix gates on `hc_router_fuse_enabled()`
   (`verify.cpp:1118`), not `hc_router_fuse_ok()`. So a card with `SAGUARO_HC_FUSE=1` whose check fails
   (`hc_router_fuse_ok()` false) still carves `r_acc_`/`r_cnt_` (~16.6 KB) but never uses them (the fusion cannot
   engage). This is harmless, matches the merge's unconditional carve for that case, and gating on the switch is
   the safe choice: it guarantees the buffers exist whenever the fusion *could* engage (`hc_router_fuse_ok()` is a
   subset of `hc_router_fuse_enabled()`). Gating on `hc_router_fuse_ok()` instead would also work (the per-card
   check `hc_router_fuse_check()` runs at `verify.cpp:853`, beside `fused_gr_check`, ahead of the carve) but would
   deviate from the merge's ON layout for no gain. Not a defect.
2. *The report's cause/moved-code line numbers cite `7aeacdff52`, the fix cites HEAD.* Accurate and explicit about
   the commits (see Report accuracy above), but a reader checking HEAD directly will see the post-fix line numbers
   (+7 after the carve region). No action; noted so the citations are not mistaken for stale.
3. *The review range also carries several already-reviewed task merges* (scope note above). Their code was not
   re-reviewed; only a cross-cutting secrets/paths/generated-file scan was run over the range (clean). The manager
   merging this branch is merging those already-reviewed tasks too.
4. *The CUDA sm_75 build and the solo-decode A/B are the manager's* (no GPU here): the fix is host-side C++ and
   `fused_gr.cu`/`fused_gr_qwen4.cu` are unchanged by it, but the arena-layout claim can only be confirmed on a
   card. The report's section 7 list stands; the `nvcc -Xptxas -v` register comparison (its item 3) is the
   backstop if solo does not recover to ~78 tok/s.

## GPU owed to the manager (none run in this review)

Confirmed against the report (section 7); all are card/engine work, left untouched here (no CUDA/HIP binary, no
engine, no nvidia-smi load, no nvcc/hipcc invoked):
1. The CUDA sm_75 build of `engines/qfn` at this branch (the fix is host-side C++; `fused_gr.cu`/`fused_gr_qwen4.cu`
   are unchanged by it).
2. **The gate:** the solo 512-token decode A/B on the 4x T4 box with `SAGUARO_HC_FUSE` off - solo should be back to
   ~78 tok/s (2/4-chat and 8K should not move; they never regressed). If solo stays at ~40, the arena was not the
   cause and item 3 is the next step.
3. `nvcc -Xptxas -v` register/occupancy comparison of the read kernels, `b5aba12ee0` vs `7aeacdff52`, sm_75 (settles
   the report's open question 6.1 - the larger `GrMulti` parameter block reaching the default read kernels).
4. A confirmation arm with `SAGUARO_HC_FUSE=1` on a card (the fusion still engages, `hc_router_fuse_check` passes -
   note the `9ce76eaec1` slack fix is what lets it run on gfx1201 - and solo with the switch on).

## Process notes

- Ran only the plan's named test module, once, CPU-only: rebuilt `hc_router_fuse_test` standalone with
  `g++ -O2 -Wall -Wextra` (zero warnings, rc 0) into `scratch/` and ran it - **36 checks OK** (rc 0). No GPU, no
  engine, no nvidia-smi load, no nvcc/hipcc. No sub-agents. No questions asked.
- Stayed inside the worktree: relative paths only, no `cd`/`cd ..`, no `git stash`, no `pkill`/`pgrep -f`, no path
  outside it. Temp artifacts (the test binary and its build log) are under `scratch/` (gitignored), nothing under
  `scratch/` is committed.
- `REVIEW-RESULT.md` is the only file written. It is tracked in HEAD (it held the p40-sweep-batch review) and is
  named by the shared `info/exclude`, so it is committed force-added past that ignore - the house way the precedent
  reviews used. No code edited, no other file staged or committed (`git add` named-path, never `-A`), no
  attribution lines.