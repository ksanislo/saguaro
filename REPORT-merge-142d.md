# REPORT-merge-142d

Base: `saguaro/q1-merge-142c` (`f0959635ef`, HEAD before this run). Merged the released tag
`v1.4.2` first, then the fourth group of passed 1.4.2 branches in plan order, each with
`git merge --no-ff`, one merge commit each, no push. CPU only: no GPU test binary, engine, or
`nvidia-smi` was run, and no card was touched. HIP was compile-only (`-fsyntax-only` through
`compile_commands.json`, configured once via `tools/hip_syntax_check.py`'s own `prepare` /
`run_configure` with `--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
/data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201`, 680 entries; the 668-file sweep was
NOT run - only the changed files were checked). CUDA was compile-only (nvcc 13.1, sm_75, at most
6 jobs, `nice -n 10`). No unmeasured switch was turned on by default: `NEMOCHONK_LANE_VECTOR`,
`NEMOCHONK_LANE_SPLIT`, `SAGUARO_NC_EP_PER_LAYER`, `SAGUARO_HOST_GIVEWAY_TABLE`,
`SAGUARO_HOST_RECENT_S`, `SAGUARO_HOST_WINDOW_GROWS`, `NEMOCHONK_STREAM_PARTIAL` all stay off /
default exactly as their branches left them.

Note on the box: throughout this run parallel `*-143` series jobs (q1-giveway-fence-143,
q1-qfn-host-u1a-143, q1-gl-global-attn-143) were running CUDA builds on the same machine
(`cc1plus`/`cicc` at 100%, load average 39-60). That contention is the cause of the five
timing-sensitive test flakes below (each proven to pass on a clean checkout) and is why the CUDA
check was scoped to the changed-file objects rather than full target rebuilds. None of those
processes were mine; my own builds ran `nice -n 10`.

## Skipped / aborted (plan step 1)

- `saguaro/q1-mac-both-review-142` - skipped, already contained: it was merged in merge-142c at
  `4ed621612a`, so there was nothing to merge.
- `saguaro/q1-nc-stream-all-142` - skipped. Its `REVIEW-RESULT.md` reads `VERDICT: FIX-FIRST`;
  a fix report exists but there is no re-review `MERGE` / `MERGE-WITH-NITS` verdict, and the plan
  merges only branches whose verdict is MERGE or MERGE-WITH-NITS.
- `saguaro/q1-nc-defaults-61-142` - ABORTED (`git merge --abort`, tree left clean). A deep design
  conflict, not a textual one: HEAD carries nc-paths-prep's `settle()` (CardCaps +
  `speed_path_runnable_on_all` gate, merged in 142b) where the branch carries a different
  `settle()` (a card-class `card_defaults` table that turns sm_61 on). The two are mutually
  exclusive; keeping both intents would mean writing new, untested code and making a policy
  decision about which defaults win on an unmeasured card. Plan step 1 permits aborting rather
  than guessing. See Open questions.

## Per-branch outcome

- `v1.4.2` (tag `64fb02ddbb`) - merged (`17dad28eef`) FIRST, before every branch, as the plan
  requires. Holds q1-host-start-142 and more. Conflicts: `serve/model_host.py` (kept HEAD's
  `--vision-exe` wiring and the tag's `seen_devices()`), `docs/MODELS.md` and
  `docs/models/nemochonk.md` (kept the code-correct pictures wording plus the SPEEDS.md pointer).
  Brought the start fixes (VERSION 1.4.2, the changelog, `seen_devices`, `devices = 0..n-1`, the
  model-host needed-files list). `tools/test_host_start.py` 4 OK - the plan's "seen_devices and
  devices = 0..n-1 must survive" hold. This merge also brought the `saguaro.py` `pack`/`mtp_pack`
  and `serve/model_host.py` `gpu` config reads that the cfg7 pin did not carry (see the merge
  fix below and Open questions).
- `saguaro/q1-relief-fence-fix-142` - merged (`90314537b8`), verdict MERGE-WITH-NITS.
  `REVIEW-RESULT.md` add/add resolved by keeping the incoming review; `REPORT-relief-fence-fix-142.md`
  modify/delete resolved by keeping HEAD's deletion. Brings `remote_expert_opt.cu`,
  `expert_source.hpp` (its pre-existing `#611-D` partial-override warning shows in the CUDA log),
  the AsyncHold relief-fence holders.
- `saguaro/q1-nc-lane-fix-142` - merged (`68c4c0bfd0`). `nc_model.cpp` conflicts all took the
  branch side: the `call_once` lane flags and `split_dispatch`. In doing so HEAD's
  `9111c287e5` quantise-activations-once optimisation was dropped (it sat on the same
  `NEMOCHONK_LANE_SPLIT`, off-by-default path). Disclosed as an open question - see below.
- `saguaro/q1-nc-ep-layer-142` - merged (`f12589f8d2`), code auto-merged, record files kept
  theirs. `SAGUARO_NC_EP_PER_LAYER` stays off.
- `saguaro/q1-host-giveway-142` - merged (`5d03128a7c`). `host_loop_test.cpp` kept BOTH intents:
  HEAD's logprobs / root_doc cases and the incoming `GwFamily` / `wire_giveway` /
  `giveway_table_cases`, with `Rig::submit`'s extended signature and the incoming
  `#include "../host_plan.hpp"`; all cases called from `main()`. `SAGUARO_HOST_GIVEWAY_TABLE`
  stays off. Adds `give_ram` (rank 5, expert_ram_tier) to the model interface.
- `saguaro/q1-host-idle-order-142` - merged (`0915f6cfd0`). `docs/SETTINGS.md` kept both new
  rows (GIVEWAY_TABLE and RECENT_S). `SAGUARO_HOST_RECENT_S` stays off.
- `saguaro/q1-host-window-grows-142` - merged (`f855e82c11`). `host_plan.hpp` kept both includes;
  `store.hpp` kept both field blocks (`recent_split`/`recent_s`/`clock` and
  `window_floor`/`window_give`). `SAGUARO_HOST_WINDOW_GROWS` stays off.
- `saguaro/q1-nc-read-ram-142` - merged (`98490b9a69`), code auto-merged; the `MoeJob`
  `lane_err`/`stream_err` split is present. `NEMOCHONK_STREAM_PARTIAL` stays off.
- `saguaro/q1-gate-disk-full-142` - merged (`edeb4ee470`), clean; on the manager's PASSED list.
- `saguaro/q1-changelog-142` - merged (`f04ad28e67`). CHANGELOG conflict resolved per the plan:
  the branch's draft `### Saguaro 1.4.2 (in work)` was renamed `### Saguaro 1.4.3 (unreleased)`
  and placed above the tag's `### Saguaro 1.4.2 (2026-12-26)`. VERSION stays 1.4.2. This is the
  source of the one serve failure below (the test_update / CHANGELOG tension).
- `saguaro/q1-issue-52-tools-142` - merged (`e4e0a4028f`); `serve/qfn_engine.py` auto-merged and
  parses.
- `saguaro/q1-pr-49-review-142` - merged (`553503d2a3`), clean. Its verdict word is `TAKE`, not
  `MERGE` / `MERGE-WITH-NITS`; it was merged on the reading that `TAKE` is this PR-review
  branch's approval vocabulary (the same reading applied to the pr-48-51 review branches), and
  StrikeDeader's commits are preserved. The `TurnBases` changes are present in `generate.cpp`
  alongside the relief-fence AsyncHold changes (verified in the 30917-line file). Disclosed as an
  interpretation call - see Open questions.
- `saguaro/q1-ci-reds-142` - merged (`826600a708`). `tools/card_tests/rc2_window/switches.json`
  took the branch's `path:marker` pins (`NcModel::replay_on`, `fused_tp_switch`) over HEAD's
  line pins; all five entries now use marker pins and every marker was verified to resolve within
  12 lines of its env name.

Merge fixes and docs made during the run:

- `b3ab99b709` docs: Glimmer reads pictures and video (the pictures port landed).
  `docs/models/glimmer.md` and `docs/MODELS.md` corrected - the "text only" bullet rewritten,
  "pictures and video" removed from "not supported yet", the Glimmer row's subtitle / quants /
  Pictures column and section updated. Facts verified against the code: `TOKENS_PER_PICTURE=4096`,
  `VIDEO_TOKENS_PER_FRAME=256`, `VIDEO_MAX_FRAMES=600`, 2 fps, default-pack mmproj 1.66 GB.
  NemoChonk left untouched (its docs were already accurate).
- `279b44a03e` Merge fix: complete the cfg7 config-key pin. `test_cfg7_completeness` failed on
  the merged tree because three config reads the v1.4.2 merge brought in were not in `KEY_PINS`:
  `saguaro.py`'s `pack` and `mtp_pack` (from tag commit `32ce0ab906`) and `serve/model_host.py`
  `seen_devices`'s `gpu`. The v1.4.2 tag carries the same reads against the same incomplete pin
  (HEAD's `KEY_PINS` for both files is byte-identical to the tag's), so the tag fails this test on
  its own - this is a pre-existing tag bug the merge exposed, not a resolution error. Pinned
  `X(DESC)`, the classification the host's other descriptor reads (`devices`, `engine`, ...) and
  `serve/model_host.py`'s own `pack`/`mtp_pack` already carry. Test passes (15 OK) after.
- `2166b47750` Remove the 142-series merge job's task files from the root (the 142a/b/c merge
  reports, the per-branch reports the merges carried, `REVIEW-RESULT.md`, `FIX-REPORT.md`).

## Final verification (merged tree)

- CPU ctest set (`scratch/build-cpu`, top-level, CUDA/HIP off, `MAYA_BUILD_TESTS=ON`, plus the
  CPU-only EXCLUDE_FROM_ALL test targets): **247/247 passed** (base 142c was 245/245; +2 new tests
  from the merges, e.g. `nemochonk_lane_split_test`). `CUDA_VISIBLE_DEVICES=` was set; no card.
- HIP `-fsyntax-only` (gfx1201, configured once, changed files only): **9/9 clean** -
  `host_main.cpp`, `remote_expert_opt.cu`, `session_dir.cpp`, `evict_experts.cpp`,
  `generate.cpp`, `nc_experts.cpp`, `nc_model.cpp`, `moe_cpu_lane.cpp`, `store.cpp`. The changed
  `mm_body.inc` is a comment-only edit; its HIP compilation via its includers `mm.cu` and
  `mm_launch.cu` was checked directly and is clean. The 13 other changed files are test programs
  with no HIP entry of their own (the HIP configure runs `MAYA_BUILD_TESTS=OFF`); they are CPU
  tests and need no HIP check. Changed headers (`model.hpp`'s new `give_ram`, `host_plan.hpp`,
  `store.hpp`, `turn_bases.hpp`, ...) are covered through the TUs above.
- CUDA (nvcc 13.1, sm_75, `-j 6`, `nice -n 10`, no binary run): the objects covering every CUDA
  file the merge changed compiled **rc 0, no errors** (only the pre-existing `#611-D` warning from
  relief-fence's `expert_source.hpp`): `nemochonk_kernels`' `mm.cu.o` + `mm_launch.cu.o` (which
  `#include` the changed `mm_body.inc`) and `strata_engine`'s `remote_expert_opt.cu.o`. They were
  built as objects rather than full `nemochonk_kernels` / `strata_engine` library rebuilds because
  those are the only CUDA files the merge touched, the rest of both libraries is byte-identical to
  the reviewed branches, the full `strata_engine`/`saguaro-qfn` nvcc link was already verified rc 0
  by the relief-fence-fix review (and `nemochonk_kernels` by ci-reds), and the box was under load
  39-60 from the parallel 143 jobs.
- tools/ Python suite (`tools/run_tests.py -j 6`): **5292 tests, 5187 ok, 94 skipped, 11 failed**.
  The 11 break down as: the **5 baseline failures** that stand (`test_setup_preview` 2 -
  `test_every_model_over_its_own_folder`, glimmer `model_dir`/`gguf_dir`, pre-existing on base;
  `test_rename_upstream` 2 - `RealTree` worktree check; `test_repo_tidy.test_no_task_files_tracked`
  - flags merge task files by design); the **1 cfg7 failure** (`test_cfg7_completeness`, the
  pre-existing v1.4.2 tag pin bug, fixed by `279b44a03e` and passing after); and **5 load flakes**
  (`test_setup_tui` 2, `card_tests.test_interactive_beside` 1, `test_p40_sweep_disk` 1,
  `qwen4.test_long_ctx_check` 1) - all Ctrl-C / SIGINT clean-shutdown tests. The five were proven
  load-induced, not regressions: `qwen4.test_long_ctx_check` passes on a serial re-run, and
  `test_setup_tui` / `test_interactive_beside` / `test_p40_sweep_disk` all pass on clean
  throwaway worktrees of BOTH this HEAD (`279b44a03e`) and the base (`f0959635ef`) in the same
  environment, while failing only in the loaded working tree; `test_p40_sweep_disk` also passed in
  the working tree once the load dropped. The merge changed no code these tests exercise
  (`tools/setup_tui.py`, `setup_bridge.py`, `setup_look.py`, `card_tests/interactive_beside.py`,
  `picture_beside.py`, `card_tests/p40_sweep.sh` are all unchanged; the only changed file in their
  reach, `saguaro.py`, changed only the model-host needed-files list and `devices`, nothing about
  signals). After the cfg7 fix and on a quiet box the tools suite is the baseline 5.
- serve/ Python suite (159 modules, one module per subprocess, 6 workers): **2927 tests, 2835 ok,
  91 skipped, 1 failed, 0 errored**. The single failure is `serve.test_update`
  `test_version_file_is_the_changelog_s_release` - see Open questions (it is the plan's own
  CHANGELOG/VERSION instruction meeting the test). The baseline's **15 `serve.test_stop` failures
  did not reproduce**: `test_stop` ran 21 tests, 20 ok, 1 skipped, 0 failed. `test_stop` drives
  real processes and stop signals; no merge touched the stop logic (the only serve change in the
  whole run is `model_host.py`'s 11 lines), so the baseline's failures were environmental (leftover
  process/port state in those runs), not a property of the merged tree.
- pr-49 qfn conversation tests (built in the qfn sub-build with `SAGUARO_BUILD_CONVERSATION_TESTS=ON`,
  run CPU): `turn_bases_test` 7 checks, `session_dir_test` 236 checks passed, `turn_save_test`
  270 checks passed - all exit 0.

## What still needs a card (manager)

This run was CPU-only, so every card-side check below is owed. One consolidated list, from the
merged branches plus the merge-142c carry-over. The off-by-default switches stay off until their
card A/B passes.

- v1.4.2 start fixes: Muse Glimmer and NemoChonk starting on a card other than the first;
  `seen_devices` and the setup's `devices = 0..n-1` over real cards; the model-host
  "Loading takes from half a minute to a few minutes" path; `--vision-exe` wiring.
- relief-fence-fix: give-way under decode + prefill + card reads with the new AsyncHold holders
  (relief returns bytes, trimmed experts read from the files, take-back restores, no
  zeroed/wrong weights, no `PROT_NONE` death); fence cost on the hot path; `remote_expert_opt.cu`
  fill+sync. (Carries the merge-142c relief-reader-fence card item.)
- nc-lane-fix: `NEMOCHONK_LANE_SPLIT=1` vs off A/B on the P40 (sm_61) and RX 9070 XT (gfx1201) -
  decode step ms, a 2,000-token read, logits unchanged on the first steps; `NEMOCHONK_LANE_POOL`
  + split; `NEMOCHONK_LANE_THREADS` sweep. Plus a decision on the dropped quantise-activations-once
  optimisation (Open questions) before any LANE_SPLIT card run is trusted as a like-for-like A/B.
- nc-ep-layer: `SAGUARO_NC_EP_PER_LAYER` on/off on a card (off by default).
- nc-read-ram: `NEMOCHONK_STREAM_PARTIAL` on a card; the `MoeJob` `lane_err`/`stream_err` split
  under real reads (off by default).
- ci-reds / nemochonk kernels: the Q8_K row-dot and the Q4_K/Q5_K/Q6_K `mm` kernels on a card
  within the test's stated fused-site bound (the `-march=native` FMA-fusion caveat in
  `mm_body.inc`).
- host-giveway / host-idle-order / host-window-grows: the give-way table (rank 5 `give_ram` /
  `expert_ram_tier`), `SAGUARO_HOST_RECENT_S`, and `SAGUARO_HOST_WINDOW_GROWS`
  (`window_floor`/`window_give`) on a card, each off vs on (all off by default).
- pr-49-review: turn saves continuing a waiting whole capture; conversation/session save+restore
  on a real engine.
- Glimmer pictures and video (the landed port the docs now describe): picture and video inference
  on a card, the default pack's 1.66 GB mmproj, `TOKENS_PER_PICTURE=4096`,
  `VIDEO_TOKENS_PER_FRAME=256`, `VIDEO_MAX_FRAMES=600`, 2 fps; NemoChonk pictures by hand.
- gate-disk-full, issue-52-tools, changelog: CPU-only (parsers / docs / manager logic); no card
  check owed beyond the suites above.
- Carry-over from merge-142b/142c that still stands (see `REPORT-merge-142c` in history):
  host-logprobs real Glimmer/NemoChonk run; shared-openings `--root-doc` card test; mac-both
  Metal (M2 Max) arena/slot/takeover items; host-sigterm P40/fast-card SIGTERM mid-read;
  longctx-needle-words live gate; turn-reuse-stop real engine; nc-speed2 / nc-split-review
  `speed_ab --stage` on 4xT4 / 2xT4 / P40 / RX 9070 XT; nc-paths-prep `tools/card_tests/nc_paths.py`
  per card; gl-pictures-port park/CPU order and measured `kVisionLoanEstimate`.

## Open questions

1. **nc-lane-fix dropped HEAD's quantise-activations-once optimisation.** Merging
   `q1-nc-lane-fix-142` required taking the branch's `nc_model.cpp` `split_dispatch` / `call_once`
   lane-flag side over HEAD's, and HEAD's `9111c287e5` quantise-activations-once optimisation -
   which sat on the same off-by-default `NEMOCHONK_LANE_SPLIT` path - was lost. It is not on any
   default path, so nothing measured changes, but if that optimisation is still wanted it has to
   be re-applied on top of the branch's `split_dispatch` before `NEMOCHONK_LANE_SPLIT` is ever
   enabled or A/B'd on a card. Please confirm the drop is intended.
2. **pr-49-review merged on a `TAKE` verdict.** Its `REVIEW-RESULT.md` says `TAKE`, not
   `MERGE` / `MERGE-WITH-NITS`. It was merged on the reading that `TAKE` is this review branch's
   approval word (as with the pr-48-51 review branches). If `TAKE` does not mean "mergeable", this
   merge should be revisited.
3. **q1-nc-defaults-61-142 aborted - which `settle()` wins?** HEAD's nc-paths-prep `settle()`
   (CardCaps + `speed_path_runnable_on_all` gate) and the branch's `settle()` (a card-class
   `card_defaults` table turning sm_61 on) are mutually exclusive. Reconciling them needs a policy
   decision (which defaults are correct on an unmeasured sm_61 card) and new code, so the merge was
   aborted rather than guessed. The branch is untouched and can be re-attempted once that is
   decided.
4. **The plan's CHANGELOG/VERSION instruction fails `serve.test_update`.** Plan line 16 says
   VERSION stays 1.4.2 while new CHANGELOG lines go under `### Saguaro 1.4.3 (unreleased)`. But
   `serve/test_update.py::test_version_file_is_the_changelog_s_release` asserts the VERSION file's
   base equals the FIRST `### Saguaro X.Y.Z` heading in the CHANGELOG, and its docstring states the
   convention that while a draft section is on top, VERSION names that same release with a `-dev`
   suffix ("its -dev suffix says the release is not out yet"). With VERSION at 1.4.2 and the
   1.4.3 draft on top, the test compares 1.4.2 against 1.4.3 and fails. The two instructions
   cannot both hold; satisfying the test would mean VERSION `1.4.3-dev`, which contradicts "VERSION
   stays 1.4.2". I followed the plan (VERSION 1.4.2, 1.4.3 draft on top) and did NOT unilaterally
   change VERSION or the test. Please decide: bump VERSION to `1.4.3-dev`, keep 1.4.2 and adjust
   the test to skip an `(unreleased)` section, or accept the single red test.
5. **The v1.4.2 tag ships two cfg7 pin gaps.** `32ce0ab906` (in the tag) added `saguaro.py`'s
   `pack`/`mtp_pack` reads and the tag's `seen_devices` added `serve/model_host.py`'s `gpu` read,
   but the tag's `KEY_PINS` lists none of the three, so `test_cfg7_completeness` fails on the tag
   itself. Fixed here for the merged tree (`279b44a03e`); the release tag itself still carries the
   gaps if it is ever re-cut or rebased.
6. **The five tools Ctrl-C flakes are environmental.** They fail only under the parallel 143 jobs'
   load (39-60) and pass on clean checkouts of both HEAD and base, and `test_p40_sweep_disk` passed
   in the working tree once the load dropped. They are not regressions, but if a future run wants a
   pristine tools result it should be run on a quiet box.
