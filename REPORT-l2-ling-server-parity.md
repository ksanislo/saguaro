# L2 - Ling-3.2-air: pause, stack print, saved conversations (Saguaro 1.2.5)

Base: the u84b-ling line (tip 79c236a23, the L0 merge record). The audit worked from is
`ref/REPORT-a1-engine-parity.md`; the three gaps this task lands are its Ling items 1 (L, the fake
`pause`), 8 (M, no fatal-signal stack print) and 9 (S, conversations not kept by default).
House rules kept: results unchanged (no kernel, sampler or wire-format change - a cut read simply
stands where it already snapshotted instead of re-reading), the server features ride on the READY
words the driver reads (serve/server.py:1595-1613), nothing GPU was run (list for the manager at
the end), everything lived under `scratch/`.

## What changed

### Step 1 - the announced PAUSE is real (commit 6d8409024, wording follow-up a531d0362)

The audit's break (its Ling row): READY said `stop pause` (ling_main.cu:924 at base) while
ServeLines parsed only STOP/WRAP - a PAUSE line answered `ERR unsupported command`
(ling_main.cu:615-625, 1012 at base), and a STOPped prompt read ended with
`live_tokens.clear(); live_pics.clear(); model.reset()` - the state the server's
`keeps_stopped_read` (serve/server.py:1602, derived from the `pause` word) already assumed was
thrown away.

Now, all in `src/ling/ling_main.cu`:

* **ServeLines** (:618, parser :651-656) parses `PAUSE` and `PAUSE keep`. The cut itself lands through
  the existing `stop` flag - that is what the prefill `stop_flag` (ling_model.cu:3467, checked at
  :3790/:3910/:3918/:4019) and the decode tick (emit_token, ling_main.cu:1385) already
  watch - and `pause` is the word that says the state stays. GLM's shape (src/program/generate.cpp
  :1320-1322: `PAUSE` = `pause_req` + the stop path), in the one place Ling's loop can take it.
  The flags reset at every request start (:1090-1093) as `stop`/`wrap` do; DONE keeps printing
  `cancel`, so the wire does not change and the server reads the pause from the fact it sent one.
* **The cut read keeps state** (:1277-1299): instead of clearing, the serve loop finds the deepest
  restore point that is a prefix of this prompt (`ling::sys::deepest_prefix_snap`,
  ling_restore.hpp:727 - since the review round one function for both uses, deepest wins and the
  newest entry wins an equal-depth tie, called at ling_main.cu:1153 for normal reuse and :1282
  here), restores the model to it
  (`Model::restore_kda_snapshot`, ling_model.cu:4903 - self-contained: KDA states, MLA rows,
  rope_delta, mtp_tokens) and leaves `live_tokens`/`live_pics` there. That is DS4's `keepread`
  semantic ("the same prompt re-reads only the rest", ds4_main.cpp:750-757): the keep point is the
  read's own cut marks (shared start / last user turn / marks / every 16K, pushed at
  ling_main.cu:1237-1245) or an earlier turn's snapshot - never a dirty mid-block position, so
  multi-GPU pipeline aborts (ling_model.cu:3788-3830, where one GPU's stages can pass another's)
  cannot poison it. A read cut before its first restore point still clears and resets as before,
  with one stderr line either way when the cut was a PAUSE.
* **The cut answer** already kept the live conversation at the token reached (the decode feeds
  every token it writes; cancel falls through to the `push_snap` + `DONE ... cancel` at :1558-1567
  without a reset) - unchanged, now logged at :1570-1572 on a pause. `PAUSE keep`'s set-the-prompt-aside
  is what the snapshot every full read takes at its end (:1309 `push_snap(live_tokens...)`) already
  is; the flag is parsed and documented (struct comment :624-630) rather than doing extra work.
* **READY** (:994) prints `READY <ctx> stop pause` and adds `keepread` only where restore points
  exist at all (`max_snaps > 0 || !rdir.empty()`) - without a single snapshot a cut read starts
  over, so the word would lie (the ik2 precedent the server comment cites at server.py:1657-1658:
  the word is printed only where the keep is real). The serve usage line (:996) gained PAUSE.

No test reads Ling's READY words yet (nothing in tests/ or serve/ cites them); serve/server.py
needs no change - it reads `pause`/`keepread` generically (:1599, :1611-1613).

### Step 2 - fatal-signal stack print (commit ed010710e)

`saguaro_fatal_trace`, copied from QFN (engines/qfn/src/program/generate.cpp:2833-2843) into
`src/ling/ling_main.cu:43-62` and registered at main's start (:1594-1597) on Linux for
SIGSEGV/BUS/ABRT/FPE/ILL: the frame list goes to stderr (the engine log) via
`backtrace_symbols_fd`, then `SIG_DFL` + `raise` so the exit code and the server's death handling
are unchanged. QFN's caveats (not formally async-signal-safe, no sigaltstack, a 3-frame trace
means the stack itself was the damage) ride along in the comment, with the `addr2line`/`nm`
resolve line for `build/saguaro-ling`. The serve loop's SIGINT/SIGTERM handler and the
watchdog's stall report are untouched - the audit's "watchdog names a stage then aborts, no
signal handler" (its Ling row) is now half of it closed for real crashes.

### Step 3 - conversations kept by default (commit daae526cc)

* `ling::sys::default_restore_dir` (`src/ling/ling_restore.hpp:691-699`): the folder a serve run
  keeps its `.lingrp` points in when nothing named another - `<gguf folder>/saguaro-ling/restore-points`.
* `src/ling/ling_main.cu`: main remembers whether `--restore-dir` was named (:1708,
  `restore_dir_named`), and a serve run that did not name one defaults it (:1745-1751); an
  explicit `--restore-dir ""` stays memory-only, the old state. `Options::restore_dir`'s comment
  (ling_model.hpp:107-108) and the serve_loop section comment follow. Writes are already safe:
  `save_restore_file` creates the folder (ling_restore.hpp:343) and skips a directory it cannot
  write with the log line the serve loop already prints (:1002, :1032-1037).
* `saguaro.py` `write_config_ling`: every Ling config now names `--restore-dir
  <model folder>/saguaro-ling/restore-points` (:10161) - beside the tokenizer and calibration file
  the setup writes there - so a new or re-run setup keeps conversations across engine restarts by
  default (QFN's `--session-dir`, saguaro.py:8488, is the precedent). A hand-set folder from the
  config before wins through the existing `LING_KEPT_FLAGS` + `keep_args` replacement
  (:10090-10092, :4353-4371 - since the review round `keep_args` keeps the LAST occurrence of a
  named flag, so an appended user entry wins over the setup-written default) - which is what
  `test_a_setup_again_keeps_the_users_choices` checks
  and still passes its `--restore-dir /r` line unchanged. The cap is the engine's own
  `--restore-dir-max-mb` (2 GiB default, oldest `.lingrp` first); the disk points stay
  model-keyed and validated (the fingerprint/ctx/KV checks in ling_restore.hpp).
* `tools/test_setup_ling.py`: `test_the_config` asserted `--restore-dir` is absent ("off by
  default") - the behaviour this step replaces; it now asserts the folder the setup writes
  (`<td>/saguaro-ling/restore-points`). Not run here (not a module the plan names) - see open
  questions. `docs/LING.md` §7 rewritten for the default.

### Step 4 prep - the HIP check's missing arm (commit 03bb04ada)

L0's report (:155-176) recorded that `tools/hip_syntax_check.py` could not check Ling: its
`variants()` returned bare `[[]]` for `src/ling/*` (no defines, no include dirs - it could not
even find `hy4_kernels.cuh`). It now has the arm L0 spelled out
(`tools/hip_syntax_check.py:43-45`): MIN_FORMS + `-DMAYA_LING_SWIGLU` +
inc(src/ling, src/hy4, src/ds4, src/mm3, src/kernels/cuda), mirroring the saguaro-ling target
(CMakeLists.txt:1167-1174). The run itself did not happen here: the box has no ROCm copy
(nothing like `llvm/bin/clang++` exists on it, and reading outside the worktree is refused), so
it stays a manager run - CPU work, no card needed:
`python tools/hip_syntax_check.py --rocm <toolchain> --ggml <llama.cpp> --arch gfx1100 src/ling/*.cu src/hy4/ds4/ds4_iq_cpu.cpp`
and the same for `gfx1201`. Until it is green, `LING_HIP_PENDING` stays what an AMD PC is told.

## Files

`src/ling/ling_main.cu` (steps 1-3), `src/ling/ling_restore.hpp`, `src/ling/ling_model.hpp`
(step 3), `saguaro.py`, `tools/test_setup_ling.py`, `docs/LING.md` (step 3),
`tools/hip_syntax_check.py` (step 4 prep). `serve/server.py`, `serve/qfn_engine.py` and
`src/program/generate.cpp` were read, never edited; `engines/` untouched.

## What ran (nothing on a card; one module at a time)

Build dir `scratch/l2-cfg` - `cmake -S . -B scratch/l2-cfg -G Ninja -DCMAKE_BUILD_TYPE=Release
-DMAYA_ENABLE_CUDA=ON -DMAYA_ENABLE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON
-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` (configure rc=0, `scratch/l2-configure.log`).

| what | result | log |
| --- | --- | --- |
| `ninja saguaro-ling` (sm_75, 103 steps; rebuilt rc=0 after the step-1 wording fix) | rc=0, 0 `error:` lines, links `scratch/l2-cfg/saguaro-ling` | `scratch/l2-engine-saguaro-ling.log`, `scratch/l2-engine-rebuild.log` |
| the six ling test targets built (parity/kernels/mixed_gu for the card, not run) | rc=0, 0 `error:` | `scratch/l2-tests-build.log` |
| `ling_unit_test` | `ALL ling_unit_test PASSED`, rc=0 | `scratch/l2-unit-test.log` |
| `ling_mv_heads_test` | `ALL ling_mv_heads_test PASSED`, rc=0 | `scratch/l2-mv-heads-test.log` |
| `ling_gu_clamp_test` | `480 cases (0 types not run), 0 results differ from ggml-cpu's dot - OK`, rc=0 (the same 480 as L0) | `scratch/l2-gu-clamp-test.log` |
| `python -m unittest serve.test_server` (venv python, mock engine) | Ran 197 tests, OK, rc=0 (the same 197 as L0) | `scratch/l2-test-server.log` |
| `saguaro-ling --help` / `--serve` with no gguf (usage/env paths only, no CUDA call) | usage, rc=0 / usage + rc=1 | console |
| `tools/check_hip_compat.py` | "every CUDA name and header ... has a mapping, and no inline PTX", rc=0 | console |
| `tools/hip_syntax_check.py` | the check itself not run (no ROCm here, see step 4); `variants()` verified by import for the ling + hy4 + ik2 arms | console |
| `py_compile` | `saguaro.py`, `tools/test_setup_ling.py` clean | console |

## What a card test must check

1. **The pause, end to end** (first, needs the 37 GB pack): start a Ling config through the server
   and check `READY <ctx> stop pause keepread` appears in the engine log; force a fair slice /
   priority preemption (`SAGUARO_PRIORITY_*` or two overlapping chats) and confirm the log lines
   `ling pause: answer cut at N written tokens; the conversation stands at M` (mid-answer) or
   `ling pause: read cut; ... restore point` (mid-read), that the engine answers ERR to nothing
   (no `ERR unsupported command 'PAUSE'` - the base's symptom), and that the continuation's PP
   line shows `reused` > 0 - the slice continued instead of re-reading.
2. **The keep point is exact**: cut a long prompt read (STOP mid-read at >16K tokens with
   marks/tail), then send the same prompt: its first PP must resume from the deepest cut mark
   (16K / shared / tail), not from 0; and a cut below the first mark must lose the read as before.
   Results must be bit-identical to an uninterrupted run - a keep that continues from a wrong
   state would show as changed tokens, so compare one full multi-turn chat with and without cuts.
3. **Default restore points**: after the step-3 config runs, `<model folder>/saguaro-ling/restore-points`
   holds `.lingrp` files; restart the engine, re-send a chat's history and watch the first turn
   reuse (`reused=` from the snapshot - the disk points are the ones validated against the model
   fingerprint); check the 2 GiB cap evicts the oldest, `--restore-dir ""` writes nothing.
4. **The fatal-signal trace**: `kill -SEGV` a serving engine: the log must show
   `saguaro: FATAL signal 11 - stack (N frames), saguaro_fatal_trace at 0x...` plus frames before
   the death, and the server's crash page must still see its exit code (a handler that ate the
   signal would hang the restart instead).
5. The card tests L0 already owed and this round rebuilt rc=0 (unchanged code, unchanged duty):
   `ling_mv_heads_parity_test` (first - minutes), `ling_kernels_test`, `ling_mixed_gu_test`, the
   end-to-end generation check; plus the HIP syntax-check command in step 4 on gfx1100/gfx1201.
6. Multi-GPU (2 cards): the pause's read-keep deliberately stands at the last snapshot boundary,
   not at the block the pipeline aborter left - worth one T4-pair run of case 2 to confirm the
   two-GPU cut and continue matches the single-GPU answer.
7. CPU, with the card pass: `python -m unittest tools.test_setup_ling` - the review round's
   `keep_args` fix targets exactly this module (finding 1); 33 OK (1 skip) is the expected count.

## Review round 1 (REVIEW-RESULT 79c236a23..eff85f49e -> fixes)

* Finding 1 (HIGH) - `keep_args` kept the FIRST occurrence of a kept flag, so with the setup now
  writing `--restore-dir` into every config, a user's appended pair was dropped and
  `test_a_setup_again_keeps_the_users_choices` failed. The engine's argument loop lets the last
  named flag win, so `keep_args` now keeps the LAST occurrence (saguaro.py:4353-4371); the module's
  assertions hold again (replayed in `scratch/fix-keep-args-check.py`).
* Finding 2 (MEDIUM) - the default folder makes every `push_snap` carry the per-token MLA rows, so
  up to 24 slot-capped snapshots could stand at many times the KDA-only bytes the RAM headroom was
  measured with. The serve loop now budgets the cache in bytes too (  `ling::sys::restore_snapshot_ram_bytes`,
  `ling_main.cu:968-980` + `:1038-1059`): the oldest give way first when a push would pass the
  budget, and one deeper than the whole budget is not held in memory (disk only, said once).
  Ready words unchanged - `keepread` still says what a cut read really keeps.
* Finding 3 (LOW) - the cut-read prefix scan picked the OLDEST of an equal-depth tie; the rule moved
  into `ling_restore.hpp` (`pics_match_prefix` :715, `deepest_prefix_snap` :727) as the reuse loop
  had it (newest wins) and both serve_loop sites call it.
* Finding 5 (LOW) - CPU unit tests for the two pure paths: `tests/ling_unit_test.cpp` gains
  `test_default_restore_dir` and `test_prefix_snap_rule_and_ram_bytes` (the tie case fails against
  the pre-fix header - not tautological); 14 PASS lines, was 12. Findings 4 (the documented, unread
  `pause_keep`) and 6 (fatal-handler precedent) left as the review accepted them; nit 7 is this
  file's refreshed line references.

| what re-ran (CPU, one module at a time) | result | log |
| --- | --- | --- |
| `ninja saguaro-ling` + `ling_unit_test` (sm_75 build) | rc=0 each | `scratch/fix3-engine-build.log`, `scratch/fix2-engine-build.log`, `scratch/fix5-unit-build.log` |
| `ling_unit_test` | 14 PASS, `ALL ling_unit_test PASSED`, rc=0 | `scratch/fix-unit-test.log` |
| `ling_mv_heads_test` / `ling_gu_clamp_test` | PASSED / 480 cases 0 differ, rc=0 | `scratch/fix-mv-heads-test.log`, `scratch/fix-gu-clamp-test.log` |
| `python -m unittest serve.test_server` | Ran 197, OK, rc=0 | `scratch/fix-test-server.log` |
| `tools/check_hip_compat.py` over the changed sources | rc=0 | `scratch/fix-hip-compat.log` |

## Open questions

1. `tools.test_setup_ling` was not run here (the plan names only the unit tests and
   `serve.test_server`); `test_the_config` changed with the mandated default, and round 1's default
   broke `keep_args` (finding 1 above, fixed) - the manager's CPU run should see 33 OK (1 skip)
   again with the two touched assertions.
2. The read-keep is deliberately coarse: the exact abort position is known only to the PP line
   (`done_abs`) and is not a state the model can be trusted in after a multi-GPU pipeline abort,
   so the keep point is the deepest snapshot (16K/marks granularity, like DS4's keep points). If a
   card run shows the pipeline always quiesces at block boundaries where all stages agree, the
   keep could move to the last `on_progress` position on single-GPU; not attempted here.
3. `keepread` is printed from the startup RAM headroom (`max_snaps > 0`) or the disk folder; with
   the step-3 default folder a serve run always says it. A folder the engine cannot write still
   says `keepread` at READY (it is decided before the first save fails) - the saves log their
   skips; making the word conditional on a probe write was left out as startup cost/complexity.
4. L0's open questions stand: the AMD Models-page listing (its OQ2) and the
   `hip_syntax_check.py --ggml` default (`third_party/llama.cpp` does not exist in this tree) -
   the manager's HIP run must pass `--ggml` explicitly, exactly as L0 wrote (:163-165, :174).
5. `serve/test_new_engines_ui.py` and the rest of the serve suite were not run (not named); the
   step-3 config change could touch a UI expectation the same way `test_the_config` did - a full
   serve-suite pass on the manager's list would say.
