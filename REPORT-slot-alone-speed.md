# slot-alone-speed - report (SAGUARO_SOLO_IN_PLACE)

The PLAN's implement step, done: a conversation alone in its batch slot now decodes at solo speed IN PLACE, behind
`SAGUARO_SOLO_IN_PLACE=1` (default off). The survey and the design are in `DESIGN-slot-alone-speed.md` (commit
2b220bf5e); this report is what changed, what was checked, and the manager's card list. No GPU was used, no engine
was run, nothing outside the worktree was written (the engine build and the test builds are under `scratch/`).

## 1. What changed

The mechanism, in one paragraph: with the flag on, `batch_step`'s window for a slot that is ALONE (the only active,
unheld slot) is the solo loop's chain - the slot's token plus the proposals its own MTP drafter kept last round
(`--spec-min-p` gated at draft time, reported back as `n_draft`) - verified in one window on the slot's own sessions
and committed by accepted prefix; the next round's drafts chain from the last accepted row, as wide as the solo
windows (min(`--mtp-max-t`, `--spec`), capped at `kVerifyMaxT`). When a second conversation arrives the shape drops
back to the ordinary batch windows IN PLACE - it is per-window bookkeeping, nothing of the conversation moves either
way (no BSTOP, no copy). With the flag off, every shape, rule and statistic is today's, byte for byte (the two-row
`--batch-mtp` window, the two-row keep expression, `draft_off += 1`, the fixed two-row residual copy, `min_p = 0`,
no `n_draft`).

Files (all commits named-path; the two code commits are 2b220bf5e's follow-up, `8bcf56ac8`):

* `engines/qfn/include/strata/program/solo_in_place.hpp` (new, pure - no GPU, no env, the `batch_groups.hpp`
  pattern): `chain_drafts(n_draft, max_drafts, left, p, max_context, free_rows)` - the proposals a lone slot puts in
  its next window, capped by the drafter's chain, the tokens left to its `max_new` (keeping k rows emits k), the
  context (`piped_mtp_layout`'s rule: the window's last row at p + k needs p + k + 2 <= max_context) and the
  window's free rows; `keep_prefix(out, fed, eos, T, produced, max_new, p, max_context, stop)` - the accepted prefix
  of a chain window, the `--batch-mtp` two-row rule (keep 2 when `out[0] == fed[1]` and the bounds hold, keep 1
  otherwise - generate.cpp's old expression at :16509) generalised row by row: draft j commits while `out[j] ==
  fed[j+1]`, the pick is not an end-of-turn token, the slot is not stopped, `produced + j + 2 <= max_new` and
  `p + j + 3 <= max_context`. At T = 2 it IS the old expression (tested).
* `engines/qfn/src/program/generate.cpp`, the sites:
  - the flag (:6299-6306): `SAGUARO_SOLO_IN_PLACE` read at the `--batch-mtp` gate, implies `batch_mtp` on
    `--batch >= 2`; the gate below decides for both and says so. Off with a message when the slot drafters did not
    load (:6335-6338) and when the pipelined groups run their own drafts (:6538-6541 - on the 4xT4 split
    `SAGUARO_PIPED_MTP` already chains each slot's window, so the flag is for the SERIAL batch path, which is where
    mortar's gap is).
  - `solo_s_mtp` (:6542-6545): `min(mtp_max_t > 0 ? min(mtp_max_t, spec) : spec, kVerifyMaxT)` - the solo loop's
    own `S_mtp` (:14594) clamped for the slot's 8-entry draft buffer.
  - the slot drafter's chain (:6707-6709): `set_max_drafts(piped_mtp ? pm_drafts : solo_in_place ? max(0,
    solo_s_mtp - 1) : 1)` - was `1` for every serial window (the whole gap: one proposal per ~23 ms window).
  - `batch_step` (:16335-16600): `win_need` backs the slot's cells for the widest window it can be (:16355-16366);
    the row plan (:16369-16412) grows the lone slot's window by `chain_drafts` and keeps every other slot's
    ordinary shape - a slot whose drafts `--spec-min-p` gated all out takes a one-row window even in a multi-slot
    window (nothing to verify), and a live slot with no draft still ends the window as today; `nrow[]` carries each
    slot's rows. The keep (:16495-16512) is `keep_prefix` for a chain window, a one-row window commits its token
    alone (the two-row expression would read a row that is not there), everything else is the old expression. The
    draft stats (:16529-16535) count the window's own proposals (`nrow - 1`). The non-finite scan (:16542) walks
    `nrow[t]` rows. The post-window draft (:16577-16597) copies THIS window's residual rows (`nr`, was the fixed
    two) and chains with `--spec-min-p`, reporting `n_draft` - the next window is as wide as those drafts are.
  - the admission's first draft (:26370-26376): `draft_first` is `--spec-min-p`-gated as the solo loop's is
    (:27632 passes `o.spec_min_p` the same way), so the first chain after an admission is gated too.
  - the INFO word (:14207-14209): ` solo_in_place=1` rides the batch words of the `INFO logit_bias=1 ...` line, the
    shape `slot_admit=1` / `slot_keep=1` already ride; the driver reads INFO as a key-value dict
    (`serve/qfn_engine.py:1116-1123`), so an unread word changes nothing there.
* `engines/qfn/tests/program/solo_in_place_test.cpp` (new) + `engines/qfn/CMakeLists.txt` (:400-403, next to
  `batch_gate_test`, header-only, no GPU): 24 checks - the caps (the drafter's chain, `left - 1`, the context rule,
  free rows, nothing drafted), the two-row equivalence of `keep_prefix`, the bounds row by row mid-chain (max_new,
  max_context), an end-of-turn pick and a rejected draft ending the prefix, row 0 committing on its own.
* `docs/SETTINGS.md`: the row after `SAGUARO_PIPED_MTP` (off (opt-in); what it does; "The same tokens" - greedy
  output is unchanged: a slot row's arithmetic is the single-token window's and the commit is by accepted prefix,
  the same argument the solo path's speculation runs on).
* `tools/test_settings_doc.py`: `SAGUARO_SOLO_IN_PLACE` in `ENGINE_CHECKED` (the Qwen group).

No `serve/` change: the engine inherits the server's environment (`serve/qfn_engine.py:4284`, `env = dict(os.environ)`)
and the driver already routes a lone conversation's turn to the slot that holds it (`SAGUARO_SLOT_KEEP`,
`serve/qfn_engine.py:2186-2192`) - the flag only changes what the engine's windows look like once there.

## 2. Why the pieces fit (the checks behind the design)

* `Verifier::commit_slot_prefixes` (:4642) takes each slot's contiguous group prefix of ANY length 1..group length -
  the chain's keep of 1..8 commits through the same call the two-row keep uses; a slot's greedy tokens are its solo
  greedy tokens (verify.hpp:225-233), so the accepted-prefix commit keeps the output identical to no speculation.
* `MtpDrafter::draft(T, tokens, p, a, drafts, err, probs, min_p, n_drafts)` (mtp.cpp:1907): the `min_p > 0` path
  gates each step by `pj >= min_p`, stops at the first gate-out, and reports the kept count through `n_drafts`
  (mtp.cpp:2019-2071); `max_steps` is capped by `max_t_ - 1`, `max_drafts_` and the drafter's free cells
  (graceful near a cell limit). `max_t_ <= kVerifyMaxT` is enforced at load (mtp.cpp:320), so the zero-fill of
  `drafts[n..max_t_-1)` cannot pass the slot's 8-entry `BSlot::draft`.
* The residual buffer `slot_mtp_rows[b]` holds `--spec` rows (generate.cpp:11301-11304, `max(spec, kVerifyMaxT)`
  with the fast lane), and `nr <= solo_s_mtp <= spec` - the wider copy always fits; `bind` takes the same buffer.
* The window graphs are LRU-bounded at 24 layouts (`batch_graph_layouts`, generate.cpp:2949-2954, set at
  :11162/:11249): a lone slot's chain adds the S values 1..8 to the shapes already cycled (1/2 rows per slot); 24
  covers them, and `SAGUARO_BATCH_GRAPH_LAYOUTS` can raise it.
* A second conversation arriving flips `nlive` to 2 and every slot is back to the ordinary shape within one window;
  a slot leaving flips it back - no state carries over but `n_draft`, which the post-window draft refreshes every
  round anyway (a failed round reports 0: the next window is one row, as today's refused-draft path).
* The flag off is today's code path in every branch (the loop's capacity `break` at the same threshold, `w = 1`,
  the old keep expression, `draft(2, ..., 0.0f, nullptr)`, `win_need = 3`, the INFO word empty).

## 3. Tests run (all CPU-only; `CUDA_VISIBLE_DEVICES=` where the plan names it)

* `solo_in_place_test`: 24 checks OK - run two ways: direct (`g++ -std=c++20 -I engines/qfn/include`, the
  `batch_gate_test` pattern) and through CTest in a CPU-only configure (`cmake -S engines/qfn -B scratch/qfn-tests
  -DCMAKE_BUILD_TYPE=Release -DSAGUARO_BUILD_TESTS=ON`; `SAGUARO_ENABLE_CUDA` defaults OFF - test #9 passed), which also
  verifies the CMakeLists entry registers.
* `batch_gate_test`: CTest #8 passed (the neighbouring rule test, regression).
* `tools/test_settings_doc.py`: 5 tests OK (`/opt/llm/saguaro/.venv/bin/python`, from the repo root,
  `CUDA_VISIBLE_DEVICES=`).
* `serve/test_slot_solo.py`: 4 tests OK (`-m unittest`, `CUDA_VISIBLE_DEVICES=`, `PYTHONPATH=.`) - the driver's
  slot-keep/solo routing is unaffected (serve/ untouched; the module is the feature area's suite).
* The engine build, into a NEW dir under `nice -n 19` as the plan asks: `tools/qfn/build.sh scratch/qfn-build`
  (baseline, 9:33, `[ok] engine compiled: scratch/qfn-build/qfn/saguaro-qfn`), then the incremental rebuild after
  the edits (`ninja saguaro-qfn` in `scratch/qfn-build/qfn`): `generate.cpp` compiles and `saguaro-qfn` links, the
  only warning the pre-existing unused `w` at generate.cpp:17605 (present in the baseline log; the same class as
  the layer.cpp/verify.cpp ones) - no new warning from the change.
* Not run, blocked here: the Windows compile check (`tools/win_syntax_check.py`) needs clang 18+ and an xwin splat;
  this sandbox has neither in the permitted area (the xwin download sits at /data/llm/scratch-xwin, outside the
  worktree). The change is portable C++ (one `#include <cstdint>`-class header already in use, no platform code),
  so the risk is minimal; the manager's command is the tool's docstring line: a configure with
  `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`, then `python tools/win_syntax_check.py --compdb scratch/qfn-build/qfn
  --xwin <splat dir> --clang <clang 18+>` (the database is already exported in `scratch/qfn-build/qfn`).

## 4. The manager's card list (the GPU A/B; the plan's bar)

The bar (PLAN line 20-21): a lone slot within ~5 % of today's solo path at 100K and 300K on the 9070 XT and the
4xT4 split; no stall when a second conversation arrives; 2-chat totals unchanged; greedy tokens identical to today's
solo path. The gap is already on record (PLAN lines 3-6: 60.7 tok/s alone in the slot vs 96.9-115.7 solo, 70-80 %
accepted, --spec 3 --spec-min-p 0.7).

1. mortar (9070 XT, HIP), the production shape (`--batch` with the slot held, `SAGUARO_SLOT_KEEP=1`,
   `--spec 3 --spec-min-p 0.7`), a 100K conversation decoding ALONE in its slot: `SAGUARO_SOLO_IN_PLACE` off vs on -
   tok/s (the run lines: windows, avg rows, ms/window), the BDONE draft stats (`draft_acc`/`draft_off`: on, the
   acceptance should approach the solo path's 70-80 % with ~1 + n_draft rows a window), and the INFO word
   (`solo_in_place=1`).
2. The same at 300K (the context rule and the elastic backing get their run here).
3. The copy cost on record (PLAN line 19): the BSTOP/`copy_from_slot` path at 100K/300K (`SAGUARO_SLOT_KEEP=0`, the
   conversation goes solo through the main context) - the seconds the in-place path saves, measured beside the win.
4. No stall: a second conversation arriving mid-decode - the lone slot drops to the ordinary windows in place (its
   BT lines continue, no copy, no BRA/BSTOP storm), and the 2-chat totals are unchanged against the flag-off run.
5. Greedy identity: the same prompt and seed, flag off vs on (and vs the solo path): identical tokens.
6. The 4xT4 split: the flag turns itself off with its message (the pipelined groups run their own drafts) - the
   split's behaviour must be unchanged with the flag set; and `SAGUARO_PIPED_MTP` off vs on there is untouched by
   the change (the flag never reaches `batch_step`'s chain under piped groups).
7. Default-off regression: the production suite with `SAGUARO_SOLO_IN_PLACE` unset behaves exactly as today (the
   flag-off path is today's code; a spot check of one batch run suffices).
8. `SAGUARO_BUILD_TESTS=ON` build + the full CPU suite on the card box (the new test is registered:
   `ctest -R solo_in_place_test`).
9. Windows: `tools/win_syntax_check.py` (above) and the Windows build of `saguaro-qfn`.

## 5. Open questions / risks for the card run

* The slot drafter's cell budget: a solo-wide chain (up to `solo_s_mtp - 1` = 7 proposals at --spec 8) spends the
  drafter's K/V cells per round; `stage_round` caps `max_steps` by the cells free (graceful: a shorter chain near
  the limit, never an overrun), but whether the slot drafter's cells are sized for the wide chain at 300K-1M is a
  card question - the target's cells are backed by `win_need` and the drafter borrows the session's context length,
  so it should follow; the run lines (avg rows) will show a chain clipping short if not.
* Graph-cache churn: the chain adds S values 1..8 for a lone slot to the LRU (24) - if captures show up in the run
  lines, `SAGUARO_BATCH_GRAPH_LAYOUTS` is the knob.
* `SAGUARO_ELASTIC_IDLE`: a lone slot decoding at solo speed is active (busy), so the idle park should not fire -
  worth one look in the BIDLE lines during the 2-chat test.
* The flag implies `--batch-mtp`: a setup running `--batch` WITHOUT `--batch-mtp` that turns the flag on also loads
  the slot drafters (their VRAM) - by design (DESIGN 2.1), and the INFO word says `solo_in_place=1` so the run is
  identifiable.
* `--batch 1` with the flag: the implication needs `--batch >= 2` (a lone slot among slots is the case); with
  `--batch 1` the flag says it is off. Out of the plan's scope, said so the manager is not surprised.

## 6. Housekeeping

The REPORT is force-added past the shared info/exclude that names it - the house way (the precedent: the
win2-ci / win2-crosscheck / kv-vram-elastic / harness-flock reports); the PLAN file is left uncommitted as the plan
itself asks; `scratch/` (the two build dirs, the logs, the direct-compiled test) is not committed; no attribution
lines. Commits: 2b220bf5e (DESIGN), 8bcf56ac8 (the implementation, named paths), this one (the report).