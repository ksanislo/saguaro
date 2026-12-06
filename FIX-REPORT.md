# FIX-REPORT - bl36 review fixes (REVIEW-RESULT.md, verdict FIX-FIRST)

Scope: the review's three findings - one HIGH, one MEDIUM (latent), one LOW - fixed one commit each, then the plan's
CPU tests re-run and the touched TUs rebuilt. The review's Observations are marked "no action required" and are left
as the review left them (listed below with why). No GPU was run here and nothing that uses a card was run: the cards
serve other work; the build step is compile-only. GPU tests are listed for the manager at the end.

Commits (oldest first): `ca7880010` HIGH (prefill.cpp), `6fedcfa6b` MEDIUM (verify.cpp / verify.hpp),
`d99661412` LOW (docs/SETTINGS.md, docs/MODELS.md). No attribution lines; FIX-REPORT.md force-added past the shared
info/exclude that names it, the house way for REPORT/REVIEW files.

## HIGH - the split's prompt-path taps were dead: source stages never captured and never copied (prefill.cpp:3615) - FIXED

What changed: the per-chunk tapped-row gate now reads the capture's write target instead of the full staging -
`tap_dev_ != nullptr` became `tap_cap_base_ != nullptr` (prefill.cpp:3618), the review's stated fix direction.
`tap_cap_base_` is set before the chunk loop (prefill.cpp:3518, `full ? tap_dev_ : tap_local_`), so: one card and
the gatherer keep `tap_cap_base_ == tap_dev_` (byte-identical behaviour); a split source stage now gets
`tap_cap_base_ == tap_local_` (non-null when it owns taps) and its captures fire; a stage owning no tap and
feature-OFF runs stay null (still capture nothing, `tap_rows == 0`).

What this re-activates on every source stage that owns taps: the DMTP mix capture (prefill.cpp:4237), the DFlash2
row capture (:5997) and the final mixer (:6000) - all gated on `tap_rows > 0` - and the gather copy into the
drafter's card's staging (prefill.cpp:6121, also gated on `tap_rows > 0`), which reads the stage's slice at
`tap_cap_stride_` into the gather staging's global slot. That copy machinery, `tap_cap_stride_` and the local-slot
assignments were already correct for this case (the review verified the layout contract against
`DmtpDrafter::record_context`, dmtp.cpp:608-610); only the gate kept them dark. Before the fix the gatherer
fired `on_taps` -> `dm.context` with the source-owned slots' uninitialized VRAM: the drafter's context ring was
garbage for 4 of the 5 taps on the 4-T4 split and the split ran at ~MTP-alone acceptance, silently.

Why one-card and feature-OFF cannot drift: with no taps `tap_cap_base_` is null exactly where `tap_dev_` was; with
taps on one card `full` holds and the two are the same pointer. The `tap_rows > tap_cap_` check (prefill.cpp:3620)
now also applies to source stages, and cannot newly fire: `tap_cap_` and `tap_first_` are equal across stages
(set once per request, generate.cpp:23756-23770), a handed-off chunk runs whole on the next stage
(`next_->run_impl(tokens + c0, T, p0, ...)`, prefill.cpp:6204, C = m.T >= T) or is cut smaller downstream, so a
source's `tap_rows` for a chunk never exceeds the one-card path's `tap_rows` for the same prompt - the check gives
wherever the one-card path gives it. `on_taps` fires only where it is set (the gatherer / one card, prefill.cpp:
6264), never on a source.

Commit `ca7880010`.

## MEDIUM (latent) - a whole-staging gatherer never filled the gather staging (verify.cpp:2560) - FIXED

What changed: dropped `!tap_whole_` from the gatherer's self-copy gate (now verify.cpp:2564) - the review's first
suggested hardening. A whole gatherer's `tap_dev_` is the gather layout already (`[T][n_taps][n_embd]`,
`tap_owned_[i] == i`, `tap_stride_ == tap_gather_stride_`, verify.cpp:909-917), so the stride copy is straight;
it is local (`dm_tap_gather` is allocated on the gatherer's card, generate.cpp:10902-10903, and the gatherer's
verifier runs there) and `tap_p2p_` defaults true with the probe skipped for whole stages (verify.cpp:922-937), so
the copy runs exactly where it used to be skipped. The review's alternative (point `dm_taps_dev` at the gatherer's
own `tap_dev()` when whole) was not taken: it needs a whole-ness accessor on the gatherer's verifier and a second
binding path through `dm.prepare`; the copy keeps the single staging buffer `dm.draft` already reads
(generate.cpp:11087).

Also dropped from the source copy (verify.cpp:2436) for consistency - the review notes the two verify sites were
inconsistent with prefill's gather copy (prefill.cpp:6121), which has no such guard and copies a whole source
correctly. A whole source's copy is equally straight, and peer access to the drafter's card is enabled for every
source at setup (the `dm_split` gate calls `p2p_ok`, generate.cpp:10889-10897, which enables, generate.cpp:
10794). Unreachable for DMTP today (the final mixer's tap is the last stage's, so no source can own every tap);
it matters only for a future DFlash2-on-split wiring, which is what the review's guard-is-incidental concern was.

`tap_whole_` had no other reader (grep-verified across engines/qfn, src, include, tests, tools), so the member and
its assignment were removed rather than left write-only with a stale comment; the comments at both copy sites and
the `tap_gather_self_` doc now say what runs. One-card and research-dump behaviour is unchanged: `tap_gather_self_`
is false there (set only for the split's last stage, generate.cpp:10912) and the source block sits inside
`le_ < g.n_layers` (the gatherer never enters); with `tap_gather_` null (no `set_taps_gather`) both gates stay shut.

Commit `6fedcfa6b`.

## LOW - the docs still described the pre-bl36 behaviour (docs/SETTINGS.md:2541, docs/MODELS.md:384) - FIXED

What changed: both user-facing lines now say a layer split runs DMTP - every stage captures the taps its layers
produce and they are gathered (peer to peer) into the drafter's card, the last stage's, which holds the head as
the MTP does - with the fallback to the MTP's own window at start where a stage cannot reach that card peer to
peer. The `--batch` / `--pipeline-windows` refusal (the MTP drafts alone, `--spec 8` taken as 3) and MODELS' Mac
caveat stay. Wording mirrors the engine's own comment (generate.cpp:3878-3881), the setup's start refusal
(generate.cpp:10888-10897) and the extended test docstring (tools/test_setup_qwen4.py:831-834). The plan names no
docs step; the review flagged the two lines as contradicting shipped behaviour.

Commit `d99661412`.

## Observations - not touched (the review: "no action required")

- generate.cpp:11081-11084's conservatism (DMTP refused when stage 0 keeps no taps - the first cut at 2) and the
  never-freed `dm_tap_gather` in that case: safe degradation at startup only, left as the review left it.
- The per-chunk `cudaDeviceCanAccessPeer` probe in prefill (hoistable to setup): minor overhead, the review marks
  it correct; left.
- The dm1 research tools' outside-repo default paths (engines/qfn/tools/qwen4_dmtp/dmtp_ref.py:33 env-overridable,
  dump_dmtp_taps.cpp:22 comment): opt-in research tooling, not shipped code; left.
- No CHANGELOG entry for DMTP-on-split: consistent with the dm1 base (none there either); owed at release per house
  practice; left.

## Tests re-run (CPU only, one at a time; nothing that touches a card)

- `tap_split_test` - the plan's pure per-stage slot mapping test: rebuilt via the CMake wiring (no work to do -
  untouched by the fixes) and run through ctest: `ctest -R ^tap_split_test$` in scratch/build-bl36/qfn ->
  **Test #216 Passed** (same result the review reproduced).
- `tools.test_setup_qwen4` (venv python, `python -m unittest tools.test_setup_qwen4`) -> **103 tests OK**,
  including the extended `test_write_config_dmtp`.

Neither test reaches the CUDA capture/gather wiring - which is where the HIGH finding lived - so the plan's card
step (below, item 1) is the real test of the fix and must follow it.

## Build (compile-only; no GPU run, no card touched)

This host has the toolkit (nvcc 13.1 at /usr/local/cuda/bin/nvcc - the review's host did not), so the touched TUs
were recompiled here against the existing ninja build (scratch/build-bl36/qfn, CUDA arch 75,
`-DSAGUARO_HAVE_DFLASH2=1`), `nice -n 19`: `prefill.cpp.o` and `verify.cpp.o` compile clean, and the full
`saguaro-qfn` target relinks (exit 0). The two warnings in that build - verify.cpp:3717 (unused `f`, used only in
the `_WIN32` branch) and generate.cpp:17162 (unused `w`) - both predate bl36 and trace to the engines/qfn import
`4f780fe71`; no new warnings from the fixes. The plan's full sm_75 DFlash2 rebuild via `tools/qfn/build.sh` on
mangonel stays with the manager (item 4 below).

## GPU tests left to the manager (none run here - the cards serve other work)

1. **After this fix**, the plan's card step first: `tools/qwen4_dmtp/dmtp_check.py` on the mangonel 4-T4 split,
   clock-locked - the gathered taps equal the one-card taps per row. This is the check that would have caught the
   HIGH finding; run it before anything else.
2. P2P on the rig before the split runs DMTP: `nvidia-smi topo -p2p r` / `cudaDeviceCanAccessPeer` between the
   T4s. With peer access off the engine refuses DMTP on the split at start (generate.cpp:10888-10897) and the
   host-staged fallback (REPORT-bl36's one open deviation) is needed before the feature activates there.
3. Acceptance + solo decode vs MTP on the split (dm1's `ab.sh`), clock-locked - the feature's point.
4. Full `saguaro-qfn` sm_75 DFlash2 rebuild (`tools/qfn/build.sh`, `nice -n 19`) on a box with the toolkit, and
   the no-new-warnings check on verify.cpp / prefill.cpp / generate.cpp (the incremental rebuild above covers the
   compile of the touched files; a clean tree build covers the rest).
5. (MEDIUM hardening, optional) a two-stage split with the first cut at 2 (`--layer-split 2`) to confirm the
   gatherer-whole edge stays refused at setup (generate.cpp:11081-11084) - the refusal fires before any window
   runs, so the now-unguarded self-copy at verify.cpp:2564 is not reached in that configuration.