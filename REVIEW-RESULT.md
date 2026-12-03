# REVIEW-RESULT — u92b (1.2.9): the v1.1.91 / v1.1.92 Inkling 2 engine changes re-ported onto our ik2

Verdict: **MERGE-WITH-NITS**

Reviewed `git diff c2690d70e..HEAD` (12 files, +1691/-124 — 11 product files +1545/-124, matching the
report's file list; the 12th is the branch's own report) against `PLAN-u92b-ik2-port.md` and
`REPORT-u92b-ik2-port.md`, hunk by hunk (all 54 hunks of `src/ik2/ik2_main.cu`, plus the kernels, the
drafter, the two `.inc` files, the CMake block, SETTINGS and CHANGELOG). No correctness bug found: the
conf kernel's math, the sub-vocabulary's row/token aliasing, the `Pool::at()/lend_room()` piece
arithmetic, the pin-budget marking and page give-back, and the lane trial's round machinery all check out
(details under "Verified"). With every new switch unset the shipped answers and decisions are unchanged
— on NVIDIA more unchanged than the report claims (L1). The nits are report-accuracy and
opt-in-feature edges; none blocks the merge to dev. Nothing was edited; the CPU gates were re-run here
green; nothing GPU was built or run (this box has no nvcc/hipcc, and none was used).

## CPU runs I made (one module at a time, no GPU, outputs under scratch/)

| What | Result |
|---|---|
| `g++ -std=c++20 tests/ik2_tier_test.cpp -Iinclude` + run | ok (the report's baseline/HEAD claim confirmed at HEAD) |
| `g++ -std=c++20 tests/ik2_plan_test.cpp -Iinclude` + run | ok |
| `g++ -std=c++20 -pthread tests/ik2_cpu_test.cpp src/ik2/ik2_cpu.cpp -Iinclude` + run | all passed |
| `g++ -std=c++20 -Wall -Wextra -Werror -Iinclude tests/win_pin_plan_test.cpp` + run | pass (shared header, untouched by the ports) |
| `tools/check_hip_compat.py` | exit 0 (its one pre-existing SyntaxWarning aside) |
| `tools/check_pre75.py` | exit 0, 167 sources — the wired `.inc` did not join the count, as the report says |
| `tools/saguaro/rename_upstream.py --check` | exit 0 — no new MAYA_/bare IK2_ names in the branch's lines |
| `tools/test_settings_doc.py` | 5 tests OK with the round's rows in |

## Findings by severity

### Low

**L1 — the one "live default change" the report and CHANGELOG announce does not fire on NVIDIA with
the defaults; on AMD it does — the manager's expectations should read it that way.**
`src/ik2/ik2_main.cu:9134` gates `plain_meas` on `!plain_meas && !warm`, and `warm` (`:9303`) is true by
default on every non-AMD build regardless of `SAGUARO_IK2_DRAFT_CONF` (with the knob ON the handover sets
`plain_meas` itself at `:9325`). So: NVIDIA, everything unset — the first measured plain token never
resets the unmeasured widths, and the unset smokes are byte-identical to 1.2.8 *including* window
decisions; AMD (the 9070 XT), everything unset — `warm` is false and the reset does fire, so the first
tokens' window choices there can differ from 1.2.8 (tokens stay the model's). `REPORT-u92b-ik2-port.md`
§"Engine smokes" #5 and open question 1, and the CHANGELOG's "one live part ships as upstream has it",
state it as a flat live change ("upstream-shipped ungated" describes e2981325a; the shipped rule is
`ccbdcbb73`'s, which gates it on `!warm` — our code is faithful to that). The code needs nothing; say
"AMD builds only" where the flip table lists it, and let the manager expect exact 1.2.8 timing lines on
the T4/P40 unset runs.

**L2 — the bcb7e31ca port is a default-ON change to the Linux `--gpus 2` load, and the manager's smoke
list has no unset entry that expects it.** The early split our `611567283` ran unconditionally is now
Windows-NVIDIA-only (`src/ik2/ik2_main.cu:14442-14481`, `g_split_early` at `:14476`), and Linux runs
`split_unpin_plan` again at `:14515` with `two_setup` at the lane's entry — v1.1.90's shape, as the
report's delta 3 and the CHANGELOG say. That is the point of the ported commit, but it moves a default
path: on 2x T4 with a looped model the load lines and the decode-mode choice (lane parity becomes
possible again where the base forced mode A) differ from the base's, with the answers required identical.
The plan's card list says the manager tests 2x T4 `--tp`; the report's own manager list (its §"Not built
here") covers single-card smokes and the flip rows but never names the 2x T4 unset load — add it, and
don't judge a changed `the split:` / decode-mode line there as a regression.

**L3 — `SAGUARO_IK2_LANE_TUNE=1` on a box where the auto-sized lane already has `logi - 1` participants
runs a trial that cannot work.** `lane_tune_setup` calls `set_threads` only when the size must grow
(`src/ik2/ik2_main.cu:7182`); the untouched auto lane can be in the measured core-reserve mode, where
`Lane::set_active` returns without applying anything (`src/hy4/hy4_lane.cpp:429`) — the trial would then
measure candidate sizes it never switches to, and the kept size written to the calibration would never
apply on later starts either. Correctness (answers) is unaffected and the feature is OFF here; upstream
is shaped the same, so this is an A/B watch-item, not a delta: on the T4 hosts watch the `lane size:`
lines — a kept size that never changes the printed `lane parity:` worker activity says it hit this.

### Nits

**N1 — the new logic has no CPU coverage; the plan's green CPU tests guard untouched code.**
`ik2_tier_test` / `ik2_plan_test` / `ik2_cpu_test` / `win_pin_plan_test` exercise files this branch does
not change; the one test that really exercises the change, `tests/ik2_rdna_at_test.cu` (a genuine bit-for-bit
check: every split's partials + the combine, modes 0/1/12/13/16, ring, ragged, up to 16 splits —
`tests/ik2_rdna_at_test.cu:173-203`), is HIP-only. The lane trial's statistics, `SpecCtl`'s conf rule and
the pin-budget marking rest on reading plus the manager's runs — as the report's open question 3 already
says. Accept; worth the GPU `argmax_gemv_i8` conf case the report asks for the next time the kernels test
is touched.

**N2 — the lane line printed by `lane_init` changed meaning.** `src/ik2/ik2_main.cu:7631` now prints
`lane->active()`, not
`threads()`. Equal at lane-init time on the default (measured-reserve) lane, but with `HY4_LANE_RESERVE=1`
the load line prints fewer threads than 1.2.8 did — worth knowing before calling a smoke "as 1.2.8
shipped" on a box that sets it.

**N3 — `fold_impl`'s draft-vocabulary allocations (`src/ik2/ik2_draft.cu:870-880`) are never reset.**
A second `fold()`/`fold_q8()` call on the same drafter would re-gather `sub_ids`/`sub_head` and re-point
`d->n_rows` (old pieces stay tracked in `d->mem`); unreachable today — `fold` runs once per drafter and
`set_vocab` is only called on the FP16-head path (`src/ik2/ik2_main.cu:14137`), and the Q8-head path's
`lm_f16 &&` guard (`ik2_draft.cu:870`) makes the combination fall back to the full vocabulary safely.
Say "call before fold(), once" in `ik2_draft.hpp` if the SYCL port ever re-folds.

**N4 — `lane_tune_setup` re-opens `SAGUARO_IK2_LANE_TUNE_LOG` without closing a previous FILE***
(`src/ik2/ik2_main.cu:7196`). One call per process start today; harmless, but close-if-open if `lane_init`
ever grows a second caller.

## Verified correct (the parts the brief calls out)

- **OFF = unchanged, per knob.** `DRAFT_CONF`: `want_conf` off leaves `argmax_gemv_i8`'s conf/ids inert —
   same launches, same arithmetic (`src/ik2/ik2_kernels.cu:5868-5877`, `:8637` — the `noisy` path computes
  `lt` then adds the noise, the identical expression), `conf`/`conf_h` only +128 B device +32 B pinned;
  `gives_conf` false ⇒ `took_spec` gets `cf=nullptr`, `split` stays false, `took_width(B, t)` as before
  (`ik2_main.cu:17131`); `choose()/pick()` now divide by `wc(b)` — `split` false ⇒ `wc(b) == c[b]`
   (`:9308`). `LANE_TUNE`: unset ⇒ `lane_tune_setup` returns at `:7171` with `g_lt` reset; the only
   ungated calls are `lane_tune_break()` (`:8509`, `:10211`, `:16301`, `:16543`) which write one never-read
  field; `lane_tune_token` is gated by `g_lt.on` (`:7650`). `LANE_WAIT`: `g_lane_wait` false skips the
  wait block whole before the unchanged `cudaStreamSynchronize` (`:7687-7700`, CUDA-only via
  `MAYA_GPU_PORTABLE`, defined for AMD/Intel in `include/maya/gpu_kernel.h:22`). `RDNA_AT`: unset ⇒ env 0
  ⇒ `attn_flash_rdna_g` returns false before the original launch (`ik2_rdna_at.inc:199-204`,
  `ik2_rdna.inc:369`); `attn_flash_rdna_set` and the whole `.inc` exist only under `MAYA_USE_HIP`
  (`ik2_kernels.cuh:158-161`, `ik2_kernels.cu:7802`). `WIN_PROF`: `wp_lap` first line returns; the
   `fast_block` graph condition adds `g_wprof` (`:8526`) — false, unchanged. `SPLIT_EARLY` / pin budget:
  the early block is `_WIN32 && !MAYA_USE_HIP`-guarded; `pin_budget_left` (`:843`) is false on Linux
  unless `PIN_BUDGET_GB` is set ⇒ `file_b == 0`, `left_b = file_b` (`:14640`), `room = pin_budget_room()`
  as before; the de-guarded #1378 plan block at `:14205` needs a budget it cannot read on Linux.
  `ARC_TUNE`/pools/staging/headroom: all inside `MAYA_USE_SYCL`; non-SYCL `dalloc` and `Pool` keep the
  exact old expressions (`first = n_slots`, `more` empty ⇒ `at(s) == data + s*slot_bytes`,
  `lend_room() == n_active` — `:1305-1311`, `:1548`, `:1746`, `:10917`), and the VMM pools keep their one
  range.
- **The conf kernel.** `g_argmax_v` grew in place to 3 rows of 1024 (`ik2_kernels.cu:5683-5684`) — no
  device-variable slot moves, and the conf rows cannot collide with the partials (B ≤ 512 at `:8633`).
   The thread-local online LSE (`:5868-5877`) sees every row exactly once (the two strided loops tile
   [0, n)), the block merge and `lse_merge` (`:5914-5922`) handle empty threads/blocks
   (`s == 0` adds nothing, no NaN), and `argmax_conf_kernel`'s argmax (`:5930-5935`) uses the same
   `argmax_better` as `argmax_final_kernel`,
  whose tie rule (lowest index) is order-independent — so the row whose noise it removes is always the
  row taken; sampled conf subtracts the key's Gumbel noise (the sub-vocab's `ids[idx]`), greedy divides by
  the plain softmax. `fminf(1, …)` bounds it.
- **The draft sub-vocabulary.** `set_vocab` truncates to a multiple of 32 (`ik2_draft.cu:1149`) and main
  caps at 65504 (`ik2_main.cu:14136`) — under grid.y's 65535 for `gather_rows_f16_kernel`; `fold_impl`
  replaces `lm_f16`/`n_rows` before every sizing (`ik2_draft.cu:870-882`), so `fold_w/fold_b/base`'s row
  stride, the int8 fold (`n_rows % 8` holds) and `propose_launches`' `ld` all describe the same
  sub-n table; `argmax_gemv_i8` gets `ids` so the noise keys on the token (`ik2_draft.cu:1070-1072`) and
  `map_id_kernel` maps the row back after each draft (`:1077`) — consistent with the conf kernel's key.
  The shortlist branch never reaches the conf gemv, and its D2H copy matches `gives_conf`
  (`:1080`, `:1148`); `conf` is in `d->mem` and `conf_h` is freed (`:1159`).
- **The takeover (`ccbdcbb73` half).** `took_spec` learns from position-rule windows behind
   `cf && B >= 2 && cf[0] >= 0` (`:9153-9157`); the handover (`conf_live`, `:9318-9333`) subtracts the
  drafter's step with a quarter-floor, keeps unmeasured widths on the measured ratio, and is the only
  place `split` turns on — after which `took_conf`'s `took_width(B, tw)` (tw excludes the drafts, they
  ran before the window) and `choose_conf`'s `e - L*c[b]` are on the same verify-only basis, while the
  position rule's `wc(b)` keeps adding `c_draft` back. `lam` falls back to `1/c_plain` before its warm-up
   (`:9375`). Tokens never depend on the rule — the window only changes what gets verified, and
   `spec_step`'s accept logic is untouched. The serve hookups gate on
   `adapt && drafter && g_drem.dev < 0 && gives_conf` (`:16518`) — remote drafters answer conf −1
   (drafter_propose, `:2168`), exactly the report's delta 7.
- **The lane trial is one-thread code.** `g_lt` is touched only from the serve thread (token loop, and
  `lane_tune_setup` at load); `set_active` is the lane's documented between-jobs call and `set_threads`
  happens at `lane_init` before any job, with the polling thread only reading the mailbox until then
   (`src/ik2/ik2_lane.cpp:765-768`, `loop()` at `:880`). No new mutexes; the only lock entered is hy4's own
   `set_limit` mutex, never nested. The `out << …` calibration append and stderr lines run on the serve
   thread; `SPEC_LOG` is line-buffered (`:16520`) and stdout's token lines keep their `fflush` — no new
  writer can interleave them. The give-back floor is `max(half, phys-1, pick-need)` (`:7369`) — the
  series' final rule; `load_pick` stays informational (`:7264`), as `fbec109ea` intended.
- **The pinning block.** The refusal die line only runs where no budget/cap explained the partial
  (`:14865-14880`: `!by_budget && !(cap_e && *cap_e)`, then the 1 MiB probe); held-to-budget skips the
  let-go room (`:14827`) since that room was never pinned; `unp` marks only layers whose pieces were
  refused, one vector per layer and one thread per layer, joined before the give-back loop reads them;
  the madvise/VirtualFree ranges round to whole pages strictly inside runs of unp experts, so a pinned
  piece's registered pages are never touched, and an expert whose two pieces split the verdict is left
  in RAM conservatively. `nopin` then routes those experts to the files' mapping through the mechanism
  our #1378 cache path already uses; `SAGUARO_IK2_PIN_KEEP_RAM=1` skips it. Linux default: nothing
  marked, `pin_ram_check` counts what it counted before.
- **The `.inc` wiring compiles as a unit.** The forward declaration (`ik2_rdna.inc:360-363`) and the
  definition (`ik2_rdna_at.inc:196`) sit in the same unnamed namespace of `ik2::k` (all unnamed
  namespaces of one TU are one namespace; the include at `ik2_rdna.inc:425` is still inside `namespace
  ik2::k` of `ik2_kernels.cu:25`), `check`/`kRf*`/`wmma_*` all precede it, `g_ra_set` is single-TU, and
  shared memory per RB (≈23/31/43 KiB) matches the comment. `kLseM`'s sibling claim (no SYCL twin here)
  verified: no `g_lse_m`/`g_lse_s` in this tree.
- **Generated file: nothing owed.** `git diff` for `serve/qfn_engine.py`, `engines/qfn/` and
  `tools/saguaro/extract_qfn_engine.py` is empty — correctly not re-run.
- **Hygiene.** No secrets; the only paths the new code opens are its own calibration/log env files and
  (SYCL-gated, read-only) `/proc/sys/kernel/osrelease` + `/sys/bus/pci/drivers/i915/*` — runtime system
  reads, nothing outside the repo written; `rename_upstream --check` exit 0 with every new name
  `SAGUARO_*` (the driver's `NEOReadDebugKeys`/`EnableDirectSubmission`/
   `SYCL_PROGRAM_APPEND_COMPILE_OPTIONS` stay raw by necessity); no conflict markers; no
  Co-Authored-By / Claude-Session / Assisted-by trailers on the 19 commits; one commit per named upstream
  commit, the two nothing-to-do commits verified (`rq_down`/`rq_gu` are not in this tree's
  `ik2_kernels.cu`; `a9c98bff6`'s shape is what `611567283` landed).

## GPU work that stays the manager's (not built or run here — no nvcc/hipcc, none used)

Per `REPORT-u92b-ik2-port.md` §"Not built here", which matches what this review found owed: the sm_75
(T4) and sm_61 (P40) `saguaro-ik2` builds (main.cu grew ~1270 lines never compiled on this box — the
first CUDA compile is the real gate on this branch), the gfx1151 + gfx1201 HIP builds (`ik2_kernels.cu` now compiles
`ik2_rdna_at.inc`) and `tools/hip_syntax_check.py`'s configs; the GPU tests `ik2_kernels_test` (the
existing `argmax_gemv_i8` cases at `tests/ik2_kernels_test.cu:3346-3376` pass `conf`-less through new
defaults — they must stay bit-identical), `ik2_off_test`, the new `ik2_rdna_at_test` (its own
`ctest`, and `SAGUARO_IK2_RA_TIME=1` for the timing table), the tier/plan/cpu trio under ctest; the
unset smokes on the T4, the 9070 XT and the P40 with L1's reading (NVIDIA byte-identical decisions; AMD
may move first-window choices); the four flip rows' A/B; the Linux `SAGUARO_IK2_PIN_BUDGET_GB=N
SAGUARO_IK2_TIER_CACHE_MIN=2` rehearsal of the whole marking/give-back path; the 2x T4 `--gpus 2` unset
load per L2 (expect v1.1.90-shaped `the split:` lines, answers identical); and the Windows pin/split
code on a Windows+NVIDIA box if the manager's is up — never on our fleet. `test_repo_tidy` remains red
on the tracked `REPORT-*`/`REVIEW-RESULT` files as it was at the base (they are dropped at the dev
merge; not one of this plan's named modules, so not run here).
