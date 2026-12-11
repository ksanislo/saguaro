# REPORT-solo-mode-flag-2 - the one-mode branch is SLOWER on the cards; close the gap

Base `8b4cce212a` (solo-mode-flag P4). The 12-10 card A/B (4 x T4, `SAGUARO_PIPED_MTP=1 DRAFTS=2 MAX=8`, long
greedy answers, first load of each): alone 80.6/84.1/88.3 -> 74.6/78.5/82.8 tok/s (same tokens), 2 chats
148 -> 144, 4 chats 195 -> 178, 8 chats 192 -> 160, alone at 111K 67.7 -> 61.6. The addendum (17:25,
`SAGUARO_PIPED_MTP_MAX=4`): 4 chats = 119 tok/s total (nlive == MAX, zero drafts inside the piped-MTP path),
8 chats above MAX = 279 (the plain pipelined path), 8 chats at MAX=8 = 160 (zero drafts inside the path) - the
piped-MTP path with no drafts is the worst shape there is.

Three commits, one per part of the plan (P2's rule first because P1's gate hangs off it, then P1, then P3's
nits and docs; the plan's part numbers are kept in the messages). No GPU runs (the plan's); no serve-side change
(the plan's three causes are engine and docs).

## Cause 2 (committed first, `64045ef07f`) - the width rule is wrong on cards

The card runs measured `chain_width`'s scale-down wrong: 4 chats got fewer drafts and 8 got none, and both lost
(8 chats: every slot exactly 20.0 tok/s vs 23-25.8). The new rule (`engines/qfn/include/strata/program/
solo_in_place.hpp:28`, one pure rule for the serial and pipelined windows alike):

| active conversations | draft width a window carries | |
|---|---|---|
| 1 | the solo chain (`solo_s_mtp-1` drafts) | the solo loop's own chain |
| 2..`SAGUARO_PIPED_MTP_MAX` inclusive | `piped_drafts` | rc1's shape: `SAGUARO_PIPED_MTP_DRAFTS` on the pipelined groups, one a   slot (`--batch-mtp`'s two rows) on the serial windows |
| above `SAGUARO_PIPED_MTP_MAX` | none | the pipelined groups leave the draft path (`batch_groups::piped_mtp_on` is false there: plain group windows), which the addendum measures as the better shape (8 chats above MAX: 279 vs 160) |
| the knob 0 or less | none | as before ("never") |

`chain_width(nlive, solo_width, piped_drafts, max_active)` - the band's width is passed in, so the one rule serves
both paths. The three call sites (`engines/qfn/src/program/generate.cpp`):

- the serial windows (`:17199`): `chain_width(nlive, solo_s_mtp - 1, 1, piped_mtp_max)` - the band is one draft a
  slot, rc1's serial shape. (The serial windows run only where the pipelined groups do not: `piped_mtp` implies a
  layer split, `n_pipe = stages + 1 >= 2`, so the pump path - `:17494` `piped`, `:22720` `piped ? pump(true) :
  batch_step()`.)
- the pipelined cells watermark `g_need` (`:18353-18362`) and the group window's layout `lay_drafts` (`:18409-18413`):
  `chain_width(active_total(), solo_s_mtp - 1, pm_drafts, piped_mtp_max)` - the band is `SAGUARO_PIPED_MTP_DRAFTS`.

With the flag off (`SAGUARO_SOLO_IN_PLACE=0`) both sites keep today's shapes: `w = 1` (the serial windows,
`:17216`) and `pm_drafts` (the pipelined groups, `:18413`) - rc1.

The test (`engines/qfn/tests/program/solo_in_place_test.cpp`) is rewritten for the rule: 55 checks OK under
c++17 and c++20 (the old 57 checked the linear scale-down and its monotonicity, which the rule no longer has -
the band's width can exceed the solo width when `--mtp-max-t` is under `--spec`, so the width may climb from one
active to two; the checks now pin the endpoints and the band's value instead).

**Interpretation (flagged for Ken):** the plan's rule reads "2..SAGUARO_PIPED_MTP_MAX inclusive =
SAGUARO_PIPED_MTP_DRAFTS, as rc1; above = none. With PIPED_MTP off: 2+ active = rc1's shape." Implemented as the
uniform enumeration: the band applies to both paths (serial: one a slot - rc1's serial shape, since
`SAGUARO_PIPED_MTP_DRAFTS` is a piped knob), and "above = none" applies to both. Read the other way - serial 2+
active ALWAYS rc1's two rows, never none - the serial site would pass a bound that never cuts (e.g.
`INT_MAX`); it is a one-line change. The two readings differ only where the active count exceeds
`SAGUARO_PIPED_MTP_MAX` (the card runs and the default knob with <= MAX conversations are unaffected: at MAX=8
and 8 chats both give the band).

## Cause 1 (P1, `48ee8dbc62`) - the lone slot's chain: gated, and its 2.0 ms of drafting after the picks

**(a) The slot path ignored `--spec-min-p`.** rc1's piped path drafts through `MtpDrafter::draft_launch` +
`draft_poll` (`engines/qfn/src/core/mtp.cpp:1869`, `:1892`): `draft_launch` takes no threshold at all -
`stage_round` (`:1817`) computes `max_steps = min(max_t_ - 1, max_drafts_, cells left)` and `launch_round_steps`
(`:1804`) launches the round AND every step graph at once - and `draft_poll` reports all of them back
(`*n_drafts = async_steps_`). The serial windows and the admission's first draft were gated all along
(`generate.cpp:17418-17421` passes `solo_in_place ? (float) o.spec_min_p : 0.0f`; `:27922-27925` `draft_first`
with the same), and the solo loop's is (`:29383`). Only the piped path was not - so a lone slot's group window
always carried 2 drafts (3.00 rows on the card) whatever the probabilities said.

**The solo loop's way, quoted.** The solo loop drafts through `draft_next` (`generate.cpp:29327`), whose MTP leg
is one call (`:29383`):

```cpp
return mtp.draft(T_, outv.data(), p, a_, drafts.data(), err, dprob.data(), (float) o.spec_min_p);
```

`MtpDrafter::draft` with a threshold (`mtp.cpp:1907`) is NOT the launch-everything path. With `min_p > 0`
(`:1988-2049`) it:

1. launches the round ALONE - `host_launch(..., launch_round_steps(T, cp, 1, err), ...)` (`:1995-1996`);
2. spin-waits the FIRST step's token and probability on pinned host memory - `wait_step(0)` (`:2004-2014`) reads
   `h_out_[0]` / `h_prob_[0]` as the GPU writes them, no stream sync, no polling granularity;
3. launches each next step ONLY while its predecessor's probability clears the threshold (`:2020`):

```cpp
for (int j = 1; j < max_steps && (chain_rule_ ? chain_rule_(j - 1, pj) : pj >= min_p); ++j) {
```

   a draft below `--spec-min-p` costs no GPU work and ends the chain;
4. one `cudaStreamSynchronize` at the end, for what WAS launched (`:2047`).

And the loop then sizes the NEXT window from the same probabilities (`generate.cpp:29396`):

```cpp
while (T < S_mtp && dprob[(size_t) T - 1] >= (float) o.spec_min_p) ++T;
```

so the window is as narrow as the proposals that survived - that is how the solo loop runs 22.3-22.9 ms per
window ALL IN with 1.44-1.64 drafts: it never pays for a draft it would not verify.

**(b) Why the piped drafts cost 2.0 ms after the picks.** In `pm_verdict` the picks are computed (`G.pm_t1`), the
slot's final residual rows are copied on the last stage's stream and an event recorded (`pm_rows_ev`), the
drafter's stream waits for it, and `draft_launch` stages the round on the host (capture checks, per-row RoPE
staging, `stage_source_R`'s D2D) and launches round + every step at once; `pm_collect` (`:18011`) then detects
landing with `cudaStreamQuery` on pump iterations, and the group's next window waits for ALL of it
(`!pg[gi].drafting` at the pick, `:18340`). So the window period is window + copy + full chain + poll
granularity - every round, at every width, threshold or no threshold. The solo loop avoids that cost by not
paying it: fewer steps launched (the gate), the host resumed the moment the pinned outputs land (the spin-wait),
and the next window narrowed to match.

**The port.** A conversation alone in its slot now drafts through the very call the solo loop makes. In
`pm_verdict`'s draft section (`generate.cpp:17985`), before the `draft_launch` fallback:

```cpp
if (solo_in_place && active_total() == 1) {
    if (cudaStreamWaitEvent(d.stream(), pm_rows_ev, 0) != cudaSuccess ||
        !d.draft(L.n[t], outb + L.first[t], L.pos[L.first[t]], keep[b] - 1,
                 bs[(size_t) b].draft.data(), err, nullptr, (float) o.spec_min_p,
                 &bs[(size_t) b].n_draft)) { ... }
    bs[(size_t) b].draft_ready = true;
    ...
}
```

The same gated `MtpDrafter::draft` (`draft_next`'s MTP leg), the same arguments the serial windows pass
(`:17418-17421`). The kept `n_draft` is the gated count, and the next window is laid out from it
(`nd[t] = sl.draft_ready ? sl.n_draft : 0` at the pick, capped by `lay_drafts` = the solo width) - so the window
narrows to the survivors exactly as the solo loop's does from `dprob`. The residual copy and the event wait stay
(the draft reads `slot_mtp_rows[b]`). The call is synchronous - the solo loop's own shape: with one conversation
decoding there is no other group's window to stall (every other group is idle by definition), and a prompt read
in flight waits at most one draft a window, as the solo loop's own rounds wait for theirs. The band
(2..`SAGUARO_PIPED_MTP_MAX`) keeps rc1's `draft_launch`/`draft_poll`: "as rc1" - that path never gated, and the
plan asks to gate the LONE slot's chain. The tokens cannot move: verification is exact, the gate only drops
drafts the target would not pick (the same claim the serial path's gate has carried since P2).

**The timing the card run reads.** The lone slot's own figures join the pipelined batch summary
(`generate.cpp:18528-18539`, same all-idle cadence as the existing MTP line, which is untouched):

```
saguaro batch (pipelined): lone slot: <windows> windows, <x> ms launch to picks, gated drafts <y> ms after
(<rounds> rounds), <z> ms idle between windows (<gaps> gaps)
```

- *window* = `G.pm_t0` (the group's stage-0 launch) -> `G.pm_t1` (the verdict), the card's "launch to picks";
- *draft* = `G.pm_t1` -> the gated `draft()` returning (verdict -> drafts landed, as `pm_draft_ms` measures it
  for the band);
- *idle* = drafts landed -> the group's next window launched (the gap the pump and the backing waits leave;
  tracked per group, `G.pm_t2` / `G.pm_lone`, consumed at the pick `:18422-18429`).

With those, the card run can tell the slot's shape apart from the solo loop's per window instead of inferring it
from tok/s. Target check for the manager: a lone slot's `window + draft + idle` against rc1's solo loop's
22.3-22.9 ms ALL IN - the gate removes the ungated steps' GPU work and the 3-row window's extra rows; what
removes any residual gap is visible in the three numbers (if *idle* dominates, the pump's cadence is the next
place to look, not the drafter).

## Cause 3 (P3, `0e11b3bcdf`) - the review's three nits

1. **`slots_low_water`'s off path "+1 cell" (`generate.cpp:16252`).** Not reproducible as stated: every off-path
   figure equals the window it backs. The off path is `piped_mtp ? pm_drafts : batch_mtp ? 1 : 0` on top of
   `p + 2`: the piped groups' `g_need` is `sl.p + 2 + pm_drafts` (`:18353-18362`, the flag-off branch); the
   serial windows with the flag off back `win_need = 3` = `p + 2 + 1` (`:17176`, the `batch_mtp ? 3 : 2`
   branch); no MTP backs 2 = `p + 2 + 0`. Each matches. (P2's diff against rc1 did add the `batch_mtp ? 1`
   there - rc1's `p + 2 + (piped_mtp ? pm_drafts : 0)` under-backed the serial two-row window by one cell, so
   that "+1" is the fix, not a defect.) What the NEW rule did break is the ON path: the band's
   `SAGUARO_PIPED_MTP_DRAFTS` a window on the pipelined groups can exceed the solo width (`pm_drafts` is capped
   by `--spec - 1`, `solo_s_mtp - 1` by `min(--mtp-max-t, --spec) - 1` - under `--mtp-max-t` the band is wider),
   and the watermark kept room for the solo width only. It now keeps the wider of the two when the flag is on and
   the groups are piped (`:16264-16272`). If the review meant something else by the off path's +1, the figures
   above are what the code backs; happy to move the number once named.
2. **The misleading "SAGUARO_SOLO_IN_PLACE is off" warning (`generate.cpp:6469-6476`).** It fired with no batch
   slots at all - no slot drafters were ever meant, the flag has nothing to act on, and the line read as a fault.
   It now says itself only with `o.batch >= 2` (slots exist; the `--batch-mtp` gate above has already said why
   the drafters are off); the flag still turns off either way.
3. **`docs/FEATURES.md:227-232`** still described the retired routing (`SAGUARO_SLOT_SOLO`: "a lone request runs
   in the main context"; `SAGUARO_PARALLEL_SOLO`: "goes back to the solo path"). Rewritten to the end state:
   every request goes to a slot from its first token (`f6e06677cf`), a lone slot decodes at solo speed in place
   (`SAGUARO_SOLO_IN_PLACE`), `SLOT_KEEP` / `SLOT_SOLO` are the engine-side admission and park optimisations they
   are now, and `SAGUARO_PARALLEL_SOLO` is retired with the split. (The P4 report's open question 2 named this.)

`docs/SETTINGS.md`'s `SAGUARO_SOLO_IN_PLACE` row and `CHANGELOG.md`'s 1.3.6 bullet are on the new rule (the band,
the gated lone-slot chain, the card numbers), and the CHANGELOG carries the P1 bullet. `tools/test_settings_doc`
and `tools/test_repeatable_switches` pass on the edited docs.

## The mortar question (single GPU, parallel 2, no PIPED_MTP)

"parallel 2" is the server's parallel-requests setting, which writes `--batch 2` (`serve/qfn_engine.py`:
"'parallel' writes --batch"). On one card there is no layer split: `stages` is empty, so `piped_mtp` is false
(`generate.cpp:6675` needs `!stages.empty()`), and `n_pipe = stages + 1 = 1`, so the pipelined pump is off too
(`:17494`) - the slots run the SERIAL `batch_step` windows. A lone slot there takes `chain_w =
chain_width(1, solo_s_mtp - 1, 1, piped_mtp_max)` = the full solo width (`:17199`), its drafts are gated by
`--spec-min-p` at the window (`:17418-17421`) and at the admission's first draft (`:27922-27925`), and the
window is as wide as the kept `n_draft` (`chain_drafts`, `:17211-17214`) - YES, the full solo chain, the same
shape the piped path now gives a lone slot. This plan does not change the serial lone-slot shape (P2 gave it;
the gate and the timing are piped-path work); what changes for mortar is the band: 2 active conversations at the
default `SAGUARO_PIPED_MTP_MAX=2` now get rc1's two rows a slot instead of the old rule's one-row windows
(`chain_width(2, solo, 1, 2)` = 1), and 3+ active get none (the uniform "above = none"; see the interpretation
flag under cause 2). The 40-50 % mortar case (P2: 60.7 vs 97-116 tok/s lone) stays fixed by the serial chain;
the manager's mortar run is the check.

## Files, commits, tests

- **P2 `64045ef07f`**: `engines/qfn/include/strata/program/solo_in_place.hpp` (the rule),
  `engines/qfn/src/program/generate.cpp` (the three call sites, the flag-setup and site comments),
  `engines/qfn/tests/program/solo_in_place_test.cpp` (55 checks).
- **P1 `48ee8dbc62`**: `engines/qfn/src/program/generate.cpp` (the gated lone-slot draft in `pm_verdict`, the
  lone-slot timing counters, the per-group landing mark, the idle figure at the pick, the summary line).
- **P3 `0e11b3bcdf`**: `engines/qfn/src/program/generate.cpp` (the watermark, the warning), `docs/FEATURES.md`,
  `docs/SETTINGS.md`, `CHANGELOG.md`.

No GPU runs (the plan's). Built and tested on this tree (one module at a time):

- CUDA sm_75 engine into the NEW dir: `python tools/build.py scratch/build-sm75-b` -> `[ok] engine compiled`
  (`scratch/build-sm75-b/qfn/saguaro-qfn`); the committed tree is what that build compiled (the last build ran
  after the final code edit; only docs changed after it). The one compiler warning in `generate.cpp` (unused `w`
  at `:18515`) is pre-existing at the base, untouched.
- `solo_in_place_test`: 55 checks OK, built and run under c++17 and c++20.
- The 18 CPU modules of the P4 run, all OK: `serve.test_slot_solo` (3), `serve.test_conversations` (36),
  `serve.test_batch_admit_fallback` (10), `serve.test_qfn_control_cancel` (2), `serve.test_turn_metrics` (14),
  `serve.test_park_budget` (18), `serve.test_qfn_admit_order` (4), `serve.test_qfn_batch_stats` (9),
  `serve.test_qfn_slot_alloc` (9), `serve.test_qfn_perreq_stats` (8), `serve.test_qfn_read_beats` (2),
  `serve.test_read_heartbeat` (19), `serve.test_qwen4_yield` (2), `serve.test_read_rate_replay` (4),
  `serve.test_priority` (101), `serve.test_read_rate_true` (18), `tools.test_repeatable_switches` (5),
  `tools.test_settings_doc` (5). The Python runs use `/opt/llm/saguaro/.venv/bin/python`.
- `tools/check_hip_compat.py`: rc 0 ("every CUDA name and header the HIP build compiles has a mapping, no inline
  PTX, and no void* arithmetic"; the tool's own pre-existing SyntaxWarning aside).

## Open questions / for the manager's card run

1. **The two interpretations to confirm** (both one-line changes if wrong): the uniform "above = none" on the
   serial path (cause 2), and the gated draft being the lone slot's synchronous `draft()` - the solo loop's own
   call - rather than a new async gated API (cause 1). The synchronous call blocks the pump for the draft's
   duration; with one conversation decoding nothing else decodes, and a read in flight waits at most one draft a
   window. If the card run shows reads suffering, an async gated poll (launch the round, gate each step from
   `pm_collect`) is the follow-up.
2. **What to read on the cards**: the lone-slot summary line (window / draft / idle) against rc1's solo loop's
   22.3-22.9 ms ALL IN and 1.44-1.64 drafts; the band's shapes at 4 and 8 chats (the addendum's 119 / 279 / 160
   should become the band's `SAGUARO_PIPED_MTP_DRAFTS` inside the path and the plain groups above MAX); and
   mortar's lone slot (the serial chain, unchanged in shape, now with rc1's two rows at 2 active).
3. **`serve/qfn_engine.py` stays hand-maintained** (the generator was deleted at `3b064de7d9`; the P3 report
   disclosed it) - no server change was needed here, so nothing to regenerate.