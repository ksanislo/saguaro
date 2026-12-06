# REVIEW-RESULT - bl36: Qwen4 DMTP on a layer split (taps gathered to the drafter's card)

**Verdict: FIX-FIRST** - one high finding: the prompt path's per-stage tap capture and gather never fire on a split's
source stages (prefill.cpp:3615), so DMTP on a layer split drafts from an uninitialized gather staging and silently
delivers ~0 acceptance. The branch's headline feature does not work as implemented; the verify path (step 2) and the
setup (step 4) are sound, and feature-OFF / one-card behaviour is unchanged. Fix the gate, re-run the CPU tests, then
the manager's card batch is worth its time - it would have caught this at its first check (taps equal per row).

Scope: `git diff 74c2dbc..HEAD` read against PLAN-bl36 / REPORT-bl36. The bulk of the diff is the merged dm1 base
(`13859ec11`, the plan's base: `dmtp.hpp/cpp/cu`, the mtp head accessors, `tools/qwen4_dmtp`, docs, models.json,
`serve/models.py`) - reviewed lightly, no blocker found there. The bl36 work itself is `d3d7ce4e8`, `448738a65`,
`a31a961da`, `7c9535266` (+ the report `081155ee1`). No GPU was run here; nothing that uses a card was run.

## Findings

### HIGH - the split's prompt-path taps are dead: source stages never capture and never copy (prefill.cpp:3615)

The per-chunk tapped-row count is gated on the FULL staging pointer:

    prefill.cpp:3615  const int64_t tap_t0 = tap_dev_ != nullptr ? std::min<int64_t>(T, std::max<int64_t>(0, tap_first_ - p0)) : T;
    prefill.cpp:3616  const int64_t tap_rows = T - tap_t0;

This line predates bl36 (untouched by it; in the dm1 base the only stage that ever allocated `tap_dev_` was the
one holding every layer, so `tap_dev_ != nullptr` and "this stage taps" coincided). bl36 changed the allocation
scheme: a split's source stage - owning some taps but neither the whole model nor the gatherer - allocates its own
slice `tap_local_` and leaves `tap_dev_` null (run_impl: prefill.cpp:3493-3500; the pre-allocation
`alloc_tap_staging` does the same, prefill.cpp:1215-1224; wired per source at generate.cpp:10933-10941 and
per request at generate.cpp:23766-23770). So on every source stage:

- `tap_dev_ == nullptr` → `tap_t0 = T` → `tap_rows = 0` (prefill.cpp:3615-3616), and
- every capture is gated on `tap_rows > 0` - the DMTP mix capture (prefill.cpp:4234), the DFlash2 capture
  (prefill.cpp:5994) and the final mixer (prefill.cpp:5997) - so the source captures nothing into `tap_local_`, and
- the gather copy (prefill.cpp:6118, also gated on `tap_rows > 0`) never fires.

The gatherer (last stage, `on_taps`'s stage) allocates `tap_dev_` (prefill.cpp:3485-3492: `full = whole || gatherer`)
so it captures only its OWN taps - for the 4-T4 split's DMTP taps {1,11,21,31,final}, that is the final mixer alone
(slot 4 of 5; tap_split_test pins exactly this ownership) - and fires `on_taps` (prefill.cpp:6261-6263) with
`dm.context(taps, rows, pos0, ...)` (generate.cpp:10923-10925). The slots the source stages own are never written:
`cudaMalloc`'d, uninitialized VRAM. The drafter's context K/V ring is then built from garbage for 4 of the 5 taps;
its proposals are garbage, the verifier rejects them, and the split runs at ~MTP-alone acceptance - silently, with no
error and no log line. Tokens stay exact (drafts only propose), so nothing downstream objects.

Net effect: plan step 1's mechanism ("each stage allocates tap rows only for the tapped layers it owns ... copies
them into the drafter card's tap_dev_ slice; on_taps fires on the drafter's card once all stages of that chunk are
in") is inert. The report's claim "Before a chunk is handed on, a source stage copies its slice into the gatherer's
staging peer to peer" (REPORT-bl36, step 1) is false as implemented. The verify path (step 2) does NOT have this
gate - `record_window`'s captures and the in-graph gather copies (verify.cpp:1515-1519, 2435-2443) key on `tap_on_`
and the window's own `T`, not on `tap_dev_` - so the per-window gather works; but the prompt context ring comes from
`on_taps`, so end-to-end the feature still fails.

Why the tests did not catch it: the plan's CPU test covers the pure mapping (`tap_split.hpp`, correct) and the setup
test covers the config; neither exercises the CUDA capture path, and no GPU run was done (the report says so). This
is precisely what the plan's card step ("taps split vs one-card equal per row", `tools/qwen4_dmtp/dmtp_check.py`)
would catch - on the first row of the first prompt.

Fix direction (the coder's call, stated for completeness): gate prefill.cpp:3615 on "this stage captures taps this
chunk" rather than on the full staging - `tap_cap_base_ != nullptr` works: it is set at prefill.cpp:3518
(`full ? tap_dev_ : tap_local_`, null for a stage owning no tap and for no-tap runs), is computed before the chunk
loop (prefill.cpp:3576), and keeps the one-card and feature-OFF behaviour identical (`tap_cap_base_ == tap_dev_`
there, null with no taps). The rest of the source-stage machinery (`tap_cap_stride_`, the local-slot captures, the
gather copy at prefill.cpp:6118-6126 reading `tap_cap_base_ + i * N` at `tap_cap_stride_` into the gather staging's
global slot) is correct as written for that case - `dm_tap_rows`' contract (kernels/dmtp.hpp:62-63) matches the
`[rows][n_taps][n_embd]` layout `DmtpDrafter::record_context` reads (dmtp.cpp:608-610, `tap_n = taps_.size() * N_`).

### MEDIUM (latent) - a whole-staging gatherer never fills the gather staging (verify.cpp:2560)

The gatherer's own copy into `dm_tap_gather` is gated on `!tap_whole_` (verify.cpp:2560), but the gather staging the
drafter reads (generate.cpp:11087 `dm_taps_dev`, dm.draft at generate.cpp:25373) is a SEPARATE buffer from the
gatherer's own `tap_dev_` (allocated generate.cpp:10900-10907). A gatherer that owns every tap (`whole`, so its
`tap_dev_` is already `[T][n_taps][n_embd]`) would skip the copy, and with a source owning no tap there is no other
copy - `dm.draft` would read an uninitialized buffer. The prefill path is immune (its `on_taps` reads the gatherer's
`tap_dev_` directly).

Currently UNREACHABLE through the wired serve path, and the review verified why: "gatherer owns every tap" implies
no earlier stage owns any tap (the stages' layer ranges are contiguous and ordered - generate.cpp:10370,
10387), stage 0's verifier in particular; and generate.cpp:11081-11084 turns DMTP off when `!ver.tapping()` (stage
0 owns no tap). For DMTP's taps the only split with a whole gatherer is the first cut at 2 (producing layers
{2,12,22,32,39}), which that guard refuses. It stays a finding because the guard is incidental: relaxing
generate.cpp:11081 (e.g. to check the gatherer, or for a DFlash2-on-split wiring, where DMTP's final-tap argument
does not hold and a whole SOURCE stage is possible) turns this live. Note the two copy sites are inconsistent about
it: the verify source copy (verify.cpp:2435) also carries `!tap_whole_`, while the prefill gather copy
(prefill.cpp:6118) has no such guard and copies a whole source correctly. Suggested hardening: drop `!tap_whole_`
from the gatherer's self-copy (a whole gatherer's staging has the gather layout already, so the stride copy is
straight), or point `dm_taps_dev` at the gatherer's own `tap_dev()` when it is whole.

### LOW - the docs still describe the pre-bl36 behaviour (docs/SETTINGS.md:2541, docs/MODELS.md:384)

bl36's commits touch no file under docs/ (`git log 13859ec11..HEAD -- docs/` is empty), and both user-facing pages
still say the split refuses DMTP:

- docs/SETTINGS.md:2541: "One card, one conversation at a time: with `--batch` ..., a split or `--pipeline-windows`
  the MTP drafts alone with its own window (`--spec 8 is taken as 3`)."
- docs/MODELS.md:384: "One card and one conversation at a time for now (with `parallel` above 1, a split or a Mac
  the MTP drafts)."

After this branch a split runs DMTP (falling back to the MTP where the cards lack peer access - the setup's own
ok() line, saguaro.py:11090-11091, and the extended test docstring, tools/test_setup_qwen4.py:831-834, say so). The
plan does not name a docs step, so this is a polish item, but the two lines now contradict shipped behaviour and the
P2P fallback caveat belongs with them.

### Observations (no action required)

- generate.cpp:11081-11084 refuses DMTP when stage 0's verifier keeps no taps. For DMTP that is exactly the first
  cut at 2 (stage 0 [0,2) owns no producing layer); safe degradation (the MTP drafts), slightly conservative - a
  split could gather from stages 1..n-1. In that same case the already-allocated `dm_tap_gather`
  (generate.cpp:10903) is never freed for the process lifetime - a harmless leftover at startup only.
- The peer-access check runs per chunk in prefill (cudaDeviceCanAccessPeer + EnablePeerAccess, prefill.cpp:3505-3514;
  the enable is idempotent, `cudaErrorPeerAccessAlreadyEnabled` handled) and once per stage in verify's init
  (verify.cpp:923-938) and at setup (generate.cpp:10789-10797). Correct; the per-chunk probe is minor overhead that
  could be hoisted to the setup block.
- dm1-based research tools in the diff range carry outside-repo default paths - engines/qfn/tools/qwen4_dmtp/dmtp_ref.py:33
  (`DMTP_NPY_DIR` default `/data/llm/saguaro-dm1-dmtp-data/npy`, env-overridable) and a build comment at
  engines/qfn/tools/qwen4_dmtp/dump_dmtp_taps.cpp:22 (`/data/llm/saguaro-dm1-dmtp-llama`). Opt-in research tooling,
  not shipped code; noted for completeness. No secrets anywhere in the diff.
- The report is committed (`081155ee1`, force-added) although the plan says "never commit REPORT/PLAN files" - this
  matches the house convention visible in the history (the bl20/bl33/bl35/bl42 report and review commits force-add
  past the shared info/exclude; PLAN-bl36 itself stays uncommitted, info/exclude:536). The commit messages carry no
  attribution lines (checked all five bl36 commits). No CHANGELOG entry for DMTP-on-split - consistent with the dm1
  base (which added none either); the entry is owed at release per the house practice.
- The report's two "read-first" files live outside the worktree; the report discloses it worked from the plan's own
  description. Agreed - nothing to do.
- `split_same` (every stage on one GPU) is `multi_gpu == false` by construction (generate.cpp:3703), so it takes the
  one-card path - the report's claim checks out. `mtp_first` needs `--pipeline-windows >= 2` (generate.cpp:5176) and
  DMTP refuses `--pipeline-windows` (generate.cpp:3882), so the two cannot coincide - also checks out. The one-shot
  generate path cannot reach a split at all (`--layer-split` requires `--serve`, generate.cpp:3672, refused at
  generate.cpp:3695-3700), so its DFlash2/DMTP tap wiring (generate.cpp:26392-26401) stays one-card.

## Checks that passed

- **Feature OFF / one-card unchanged (read-verified; no binary diff possible here - no nvcc on this host):** with no
  taps requested every new block is skipped (`tap_layers_` empty at prefill.cpp:3477; `tap_on_` false at
  verify.cpp:901/947; `use_dm` false skips generate.cpp:10886+ and 23753+). One card with taps takes
  `whole → full`: identical allocation sizes, `tap_cap_stride_ == tap_layers_.size() * N` reproducing the old `ntap * N`
  (prefill.cpp:3519 vs the base's capture arithmetic), global-slot captures, the gather copy skipped (`next_ ==
  nullptr`), and verify's `tap_stride_ == nt * N` with `tap_whole_` blocking both copy sites - byte-identical
  behaviour, only the intended change remains: `--draft dmtp` on multi-GPU no longer turns itself off
  (generate.cpp:3882, 6518). The `!tap_slot.empty()` guard added at prefill.cpp:5994 is defensive (the old empty-vector
  read was unreachable behind `tap_rows > 0`).
- **Locks / threads / stdout:** the bl36 diff adds no mutex, no thread and no hot-path print. The new work is
  stream-ordered GPU copies and setup-time stderr lines (single-threaded setup). The hand-off worker usage is
  pre-existing. No nested lock acquisition anywhere in the change.
- **Ordering (design sound, moot for prefill given the HIGH finding):** the prefill copy rides the source's compute
  stream `m.cs` before the hand-off's event records (prefill.cpp:6118-6126 before :6137/:6144), the next stage waits
  on those events GPU-side (prefill.cpp:3628-3642) or the source host-syncs the stream (prefill.cpp:6156-6167), so
  the gatherer's chunk start implies every earlier copy landed - the plan's "event wait, no full sync". The verify
  copies are enqueued on the window stream `cs` before `handoff_publish` (verify.cpp:2435-2447, the flag kernel
  verify_kernels.cu:1355-1365 runs after them on the same stream) and the next stage waits via `wait_handoff`
  (verify.cpp:1337); the gatherer's commit synchronises its stream (verify.cpp:3898-3900; async commit is off for
  multi-GPU by generate.cpp:5001 `set_commit_async(!multi_gpu)`), ordering the whole graph - self-copy included -
  before `dm.draft` reads the staging. The gather staging's row capacity matches the verifier's (`ver_t`,
  generate.cpp:10884-10885 vs 11071-11072), and the `[rows][n_taps][n_embd]` layout is what
  `DmtpDrafter::record_context`/`draft` read (dmtp.hpp:54-62, dmtp.cpp:608-610).
- **Generated file:** `serve/qfn_engine.py` is untouched by the diff. In this tree it is hand-written source, not a
  generated artefact (3b064de7d "serve/qfn_engine.py is the source; delete Strata's dead server" removed
  engines/qfn/serve/ and there is no tools/saguaro/extract_qfn_engine.py), so the source+generator rule has no bite.
  `serve/models.py` (dm1) is split-agnostic for dmtp as the report claims (no card gate in `_apply`).
- **Tests exercise the change, as far as CPU allows:** `tap_split_test` pins the mapping the three call sites use
  (one card owns every tap; the 4-T4 split 11,22,33 puts each DMTP tap on exactly one stage with the final mixer on
  the last; two-way split; out-of-range layers; local-slot order). `test_write_config_dmtp` now asserts the 4-T4
  split writes `--spec 8 --draft dmtp --draft-model <m>/DMTP` beside `--mtp` with the installer recording the folder,
  and that `layer_split == "11,22,33"`. Neither can reach the CUDA gather wiring - which is where the HIGH finding
  lives; the plan's card step is the real test and must follow the fix.
- **Report citations:** the anchors check out against this tree - base guards at prefill.cpp:3431 and verify.cpp:871
  and the base setup gate at saguaro.py:11086-11088 (verified at `13859ec11`); new-tree anchors at generate.cpp:3882
  (the lifted refusal), 6515-6524 (the load-time `why` + `dm_dev` on the last card), 10886-10907 (the dm_split gate,
  the P2P refusal and the gather allocation), 11087 (`dm_taps_dev`), verify.cpp:2435/2560 (the two copy sites),
  prefill.cpp:6112-6126 (the gather copy). Two drift by a few lines (the report's ":10886" names the dm_split gate
  rather than the allocation at 10903; ":6112" is the copy block's comment, the copy at 6122) - anchors valid.
- **Paths / secrets:** no secrets in the diff; outside-repo paths only in the dm1 research tools and the report's own
  text (observations above). The bl36 code commits add no absolute paths.

## Tests run (CPU only, one at a time; nothing that touches a card)

- `tap_split_test` - built standalone (`g++ -std=c++20 -Wall -Wextra`, no warnings, binary under scratch/) and
  through the CMake wiring: `ctest -R ^tap_split_test$` in scratch/build-bl36/qfn → **Test #216 Passed** (the
  report's claim, reproduced; the target is engines/qfn/CMakeLists.txt:2513-2517).
- `tools.test_setup_qwen4` (venv python, `python -m unittest tools.test_setup_qwen4`) → **103 tests OK**, including
  the extended `test_write_config_dmtp`.

## Build

Not re-run here: this host has no nvcc (g++ only), so the touched CUDA TUs cannot be compiled in this worktree. The
report's full `saguaro-qfn` sm_75 DFlash2 build (exit 0, no new warnings from the touched files) is the coder's claim
on mangonel; the manager should re-confirm it on a box with the toolkit (listed below). The pure CPU side compiles
clean (tap_split_test, above).

## GPU tests left to the manager (none run here - the cards serve other work)

1. **After the HIGH fix**, the plan's card step first: `tools/qwen4_dmtp/dmtp_check.py` on the mangonel 4-T4 split,
   clock-locked - the gathered taps equal the one-card taps per row. This is the check that would have caught the
   finding above; run it before anything else.
2. P2P on the rig before the split runs DMTP: `nvidia-smi topo -p2p r` / `cudaDeviceCanAccessPeer` between the T4s
   (the report's question 1). With peer access off the engine refuses DMTP on the split at start (generate.cpp:
   10888-10897) and the host-staged fallback (the report's one open deviation) is needed before the feature
   activates there.
3. Acceptance + solo decode vs MTP on the split (dm1's `ab.sh`), clock-locked - the feature's point.
4. Full `saguaro-qfn` sm_75 DFlash2 rebuild (`tools/qfn/build.sh`, `nice -n 19`) on a box with nvcc, and the
   no-new-warnings check on verify.cpp / prefill.cpp / generate.cpp.
5. (MEDIUM finding, optional) a two-stage split with the first cut at 2 (`--layer-split 2`) to confirm the
   gatherer-whole edge stays refused (generate.cpp:11081) before and after any hardening of verify.cpp:2560.

REVIEW-RESULT.md force-added past the shared info/exclude that names this file, the house way for the task's review;
no other file touched, no code edited, no attribution lines.