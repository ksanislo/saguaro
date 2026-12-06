# REVIEW-RESULT - bl36: Qwen4 DMTP on a layer split (re-review after the fixes)

**Verdict: MERGE** - all three findings of the FIX-FIRST round (this file at `43f04e0c1`) are fixed correctly and
re-verified here: the HIGH gate now reads the capture's write target (`tap_cap_base_`), so a split's source stages
capture and gather their taps; the MEDIUM gatherer self-copy / source copy are ungated (`tap_whole_` removed, no other
reader); the docs match shipped behaviour. Feature-OFF and one-card paths are byte-identical by reading; no new locks,
threads, hot-path prints or generated-file changes; no secrets; **no new findings**. The one thing a review host cannot
settle is the GPU confirmation, and the previous HIGH finding was exactly a silent, GPU-only failure no CPU test
reaches - so the manager's card step (the plan's `dmtp_check.py`: gathered taps equal the one-card taps per row,
clock-locked) is the decisive check and is listed first below. This host does have the toolkit (nvcc 13.1), so unlike
the FIX-FIRST round the build was verified here directly, not just taken on claim.

Scope: `git diff 74c2dbc..HEAD` re-read against PLAN-bl36 / REPORT-bl36 / FIX-REPORT, with the three fix commits
(`ca7880010` HIGH, `6fedcfa6b` MEDIUM, `d99661412` LOW) checked line by line and the wiring they rely on re-traced
through `prefill.cpp` / `verify.cpp` / `generate.cpp` / `saguaro.py`. The dm1 base (`13859ec11`) and the four bl36
step commits were reviewed in the FIX-FIRST round and are not re-litigated; this round confirms the fixes and that the
one-card / feature-OFF behaviour is unchanged. No GPU was run and nothing that uses a card was run - build only.

## The three fixes, verified

### HIGH (`ca7880010`) - the split's prompt-path taps were dead; the gate now reads the write target - FIXED

The per-chunk tapped-row gate (prefill.cpp:3618) now reads `tap_cap_base_ != nullptr` - the capture's write target -
instead of the full staging `tap_dev_`. `tap_cap_base_` is set before the chunk loop to `full ? tap_dev_ : tap_local_`
(prefill.cpp:3518), where `full = whole || gatherer` (prefill.cpp:3484):

- **one card / gatherer**: `full` holds, `tap_cap_base_ == tap_dev_` (both non-null with taps) - the gate is the same
  expression the FIX-FIRST round found correct, so behaviour is byte-identical there;
- **split source stage owning taps**: `tap_cap_base_ == tap_local_` (its own slice, allocated prefill.cpp:3493-3500 /
  `alloc_tap_staging` 1217-1224), non-null - the DMTP mix capture (prefill.cpp:4237-4240), the DFlash2 row
  (prefill.cpp:5997-5999) and the final mixer (prefill.cpp:6000-6025, writing `tap_cap_base_` at :6022) now fire, and
  the gather copy into the drafter's staging (prefill.cpp:6121-6128, reading `tap_cap_base_` at `tap_cap_stride_` into
  the global slot `tap_owned[i].slot`) now fires. This is the mechanism the FIX-FIRST round found inert; the gate was
  the only thing keeping it dark, and the copy machinery itself was already correct;
- **a stage owning no tap / feature OFF**: `tap_cap_base_` stays null (member default prefill.hpp:527; the block at
  prefill.cpp:3477 is skipped when `tap_layers_` is empty, and `clear_taps` resets it, prefill.cpp:1246) - `tap_rows`
  stays 0 and nothing is captured or copied, as before.

I re-traced the whole source-stage path and found no second `tap_dev_`-gated site the fix missed: every capture and
the gather copy read `tap_cap_base_` (prefill.cpp:4239, 5998, 6022, 6125), and the only remaining `tap_dev_` reader in
the chunk path is `on_taps(tap_dev_, ...)` (prefill.cpp:6266), which is set only on the gatherer / one card
(generate.cpp:10923, 23771) and there reads the full staging the sources copied into (`set_taps_gather` names the
gatherer's `tap_dev()`, generate.cpp:10936, 23765). The `tap_rows > tap_cap_` check (prefill.cpp:3620) now also
applies to a source stage and cannot newly fire: `tap_cap_` / `tap_first_` are equal across stages (set per request,
generate.cpp:23756-23769) and a chunk runs whole on the next stage or is cut smaller downstream, so a source's
`tap_rows` never exceeds the one-card path's for the same prompt. The hand-off ordering the copy relies on is the one
the FIX-FIRST round verified (the copy rides `m.cs` before the hand-off's events, prefill.cpp:6121-6128 vs :6140-6147;
the next stage waits GPU-side, prefill.cpp:3641) - unchanged by the fix.

### MEDIUM, latent (`6fedcfa6b`) - a whole-staging gatherer never filled the gather staging - FIXED

The gatherer's self-copy into the gather staging (verify.cpp:2564-2570) and the source copy (verify.cpp:2436-2444)
no longer carry `!tap_whole_`; the `tap_whole_` member and its assignment (verify.cpp:916) are removed. A grep across
`engines/qfn`, `src`, `include`, `tests`, `tools`, `serve` finds no remaining reader (the one hit is a comment at
verify.cpp:2560), so the removal is clean. The two properties the FIX-FIRST round's suggested hardening needed both
hold on reading:

- a whole stage's staging is the gather layout already - `nt = whole ? tap_layers_.size() : owned.size()`
  (verify.cpp:909), so `tap_stride_ == tap_gather_stride_ == n_taps * N` (verify.cpp:916-917) and `tap_owned_[i] == i`
  (`tap_rows_for_stage` returns `TapRow{i, prod}` in order, tap_split.hpp:30-34) - the stride copy at verify.cpp:2566
  is straight and local (the gather staging `dm_tap_gather` lives on the gatherer's card, generate.cpp:10902-10903, and
  `tap_p2p_` is true for it: the probe is skipped for a whole stage, verify.cpp:922, and the gatherer's own stage takes
  `tap_p2p_ = true`, verify.cpp:923-924);
- the case stays unreachable through the wired serve path, as the FIX-FIRST round found: a whole gatherer implies no
  earlier stage owns a tap, so stage 0's verifier keeps none and generate.cpp:11081-11084 (`!ver.tapping()`,
  verify.hpp:402) refuses DMTP then - the fix is defensive hardening for a future DFlash2-on-split wiring, not a change
  to any reachable configuration. The source copy losing the guard is consistent with prefill's ungated gather copy
  (prefill.cpp:6121) and a whole source's copy is equally straight; peer access to the drafter's card is enabled for
  every source at setup (generate.cpp:10889-10897).

One card is untouched: `tap_gather_self_` is set only for a split's last stage (generate.cpp:10912) and `tap_gather_`
is null without `set_taps_gather`, so both copy sites stay shut there (verify.cpp:2436, 2564).

### LOW (`d99661412`) - the docs described the pre-bl36 behaviour - FIXED

docs/SETTINGS.md:2541 and docs/MODELS.md:384 now say a layer split runs DMTP - every stage captures the taps its
layers produce, gathered peer to peer into the drafter's card (the last stage's), falling back to the MTP's own window
where a stage cannot reach that card - and keep the `--batch` / `--pipeline-windows` refusal and MODELS' Mac caveat.
The wording matches the engine's own refusal (generate.cpp:10888-10897), the setup's `ok()` line (saguaro.py:11090)
and the extended test docstring (tools/test_setup_qwen4.py:831-834). No behaviour change.

## Checks that passed (re-confirmed this round)

- **Feature OFF / one-card unchanged (read-verified):** with no taps `tap_cap_base_` is null exactly where `tap_dev_`
  was, so `tap_rows == 0` and every tap block is skipped; one card with taps takes `whole -> full` and
  `tap_cap_base_ == tap_dev_`, reproducing the FIX-FIRST round's byte-identical arithmetic. The MEDIUM fix's two copy
  sites are gated off on one card (`tap_gather_` null). The only intended behaviour change on the branch remains the
  lifted `--draft dmtp` multi-GPU refusal (generate.cpp:3882, 6518 region) - which is the feature.
- **Locks / threads / stdout:** the three fix commits add no mutex, no thread and no hot-path print; the new work is
  stream-ordered GPU copies and setup-time stderr lines (single-threaded setup). No nested lock acquisition.
- **Generated file:** `serve/qfn_engine.py` is untouched by the whole diff range (`git diff 74c2dbc..HEAD -- serve/`
  shows only `serve/models.py`, and only from the dm1 merges); in this tree it is hand-written source - there is no
  `engines/qfn/serve/server.py` and no `tools/saguaro/extract_qfn_engine.py` - so the source+generator rule has no
  bite. `serve/models.py` is split-agnostic for dmtp as the report claims (`qwen4_dmtp` / `_apply` read the config's
  `--draft dmtp` flag with no card gate), and no bl36 step or fix commit touches `serve/`.
- **Tests exercise the change, as far as CPU allows:** `tap_split_test` (engines/qfn/src/prefill/tap_split_test.cpp)
  pins the per-stage mapping the three call sites use - one card owns every tap, the 4-T4 split `11,22,33` puts each
  DMTP tap on exactly one stage with the final mixer on the last, a two-way split, out-of-range layers, the local-slot
  order. `test_write_config_dmtp` (tools/test_setup_qwen4.py:829-848) now asserts the 4-T4 split writes `--spec 8
  --draft dmtp --draft-model <m>/DMTP` beside `--mtp` with `layer_split == "11,22,33"` and the installer recording the
  folder. Neither reaches the CUDA capture/gather wiring - which is where the HIGH finding lived - so the plan's card
  step is the real test and must follow (listed first below).
- **Paths / secrets:** no secrets in the diff; the bl36 step and fix commits add no absolute paths. The dm1 research
  tools' outside-repo defaults (engines/qfn/tools/qwen4_dmtp/dmtp_ref.py:33 env-overridable, dump_dmtp_taps.cpp:22
  comment) are unchanged opt-in tooling, noted in the FIX-FIRST round and left.
- **Report / fix-report citations:** the anchors check out against this tree - prefill.cpp:3518/3618/4237/5997/6022/
  6121/6266, verify.cpp:909-917/2436/2564, generate.cpp:10886/10903/10909-10913/11081-11087/23760-23771,
  saguaro.py:11090, the two docs lines. The FIX-REPORT's claims (the gate, the ungated copies, the `tap_whole_`
  removal, the docs) all match what is committed.

## Tests run (CPU only, one at a time; nothing that touches a card)

- `tap_split_test` - built standalone (`g++ -std=c++20 -Wall -Wextra -I engines/qfn/include`, no warnings, binary under
  scratch/) -> **OK**; and through the CMake wiring: `ctest -R ^tap_split_test$` in scratch/build-bl36/qfn ->
  **Test #216 Passed** (target engines/qfn/CMakeLists.txt:2515-2517).
- `tools.test_setup_qwen4` (venv python, `python -m unittest tools.test_setup_qwen4`) -> **103 tests OK**, including
  the extended `test_write_config_dmtp`.

## Build (compile + link only, on this host - no GPU run)

This host has the toolkit (nvcc 13.1 at /usr/local/cuda/bin/nvcc; the FIX-FIRST round's host did not), so the build was
verified here rather than taken on claim. Against the existing ninja build (scratch/build-bl36/qfn, CUDA sm_75,
`-DSAGUARO_HAVE_DFLASH2=1`), at `nice -n 19`: the three TUs the fixes and the `verify.hpp` change touch -
`prefill.cpp.o`, `verify.cpp.o`, `generate.cpp.o` - **compile clean**, and the full `saguaro-qfn` target **relinks
(exit 0, 106 MB)**. The only two warnings are the pre-existing ones the FIX-FIRST round and FIX-REPORT both identify
as predating bl36 and sitting outside every fix hunk: `verify.cpp:3717` (unused `f`, `raise_flag`'s `_WIN32`-only
branch) and `generate.cpp:17162` (unused `w`, the batch timing line). No new warnings from the fixes.

## GPU tests left to the manager (none run here - the cards serve other work)

1. **The plan's card step, first - it is the check that would have caught the HIGH finding:** `tools/qwen4_dmtp/
   dmtp_check.py` on the mangonel 4-T4 split, clock-locked - the gathered taps equal the one-card taps per row. Run it
   before anything else and before the split's DMTP is relied on; the fix is verified by reading and by compile here,
   but the silent-failure mode the FIX-FIRST round found is only observable on a card.
2. P2P on the rig before the split runs DMTP: `nvidia-smi topo -p2p r` / `cudaDeviceCanAccessPeer` between the T4s.
   With peer access off the engine refuses DMTP on the split at start (generate.cpp:10889-10897) and the host-staged
   fallback (REPORT-bl36's one open deviation, still not implemented) is needed before the feature activates there.
3. Acceptance + solo decode vs MTP on the split (dm1's `ab.sh`), clock-locked - the feature's point.
4. The full `saguaro-qfn` sm_75 DFlash2 rebuild via `tools/qfn/build.sh` on a box with the toolkit and the
   no-new-warnings check, as a clean-tree confirmation of the incremental rebuild above.
5. (MEDIUM hardening, optional) a two-stage split with the first cut at 2 (`--layer-split 2`) to confirm the
   gatherer-whole edge stays refused at setup (generate.cpp:11081-11084) - the refusal fires before any window runs, so
   the now-unguarded self-copy at verify.cpp:2564 is not reached in that configuration.

## Carried forward (no action required - as the FIX-FIRST round left them)

- The host-staged fallback for a no-P2P split is not implemented (REPORT-bl36's open deviation); the engine degrades
  safely by refusing DMTP on such a split. Only needed if the manager's P2P check (item 2) finds the T4s lack peer
  access.
- generate.cpp:11081-11084's conservatism (DMTP refused when stage 0 keeps no taps - the first cut at 2) and the
  never-freed `dm_tap_gather` in that case: safe startup-only degradation.
- The per-chunk `cudaDeviceCanAccessPeer` probe in prefill (prefill.cpp:3505-3514) is minor overhead, correct as
  written; hoistable to setup at leisure.
- No CHANGELOG entry for DMTP-on-split - consistent with the dm1 base (none there either); owed at release per house
  practice.

REVIEW-RESULT.md force-added past the shared info/exclude that names this file, the house way for the task's review;
no code edited, no other file touched or committed, no attribution lines.