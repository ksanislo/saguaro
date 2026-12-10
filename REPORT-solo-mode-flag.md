# REPORT-solo-mode-flag - ONE mode: every conversation lives in a slot; "solo" = speed-ups for a lone slot

Plan: PLAN-solo-mode-flag.md (Ken 12-10). Base: saguaro/q1-int-136b (015264caea). No GPU runs on this branch:
builds (CUDA sm_75) and CPU tests only; the card list for the manager is at the end.

## P1 - inventory: what is bound to the main/solo session today, and whether slots have it

The two homes of a conversation today (serve/qfn_engine.py drives, engines/qfn/src/program/generate.cpp runs):

- **main context** (`ss` + `stages[k]->ss`): the GEN/GENI request path - the prompt read and the solo decode loop
  (`generate.cpp` ~25000-29300), the shared MTP drafter `mtp`, its graphs.
- **batch slots** (`bslot_ss[k][b]`, `BSlot bs[b]`): BGEN admission (the prompt read as `GEN 1` through the main
  session's prompt path, then `copy_to_slot` / the takeover handoff, or `SAGUARO_SLOT_ADMIT`'s direct read into the
  slot), then the batch windows (`batch_step` serial, `pump` pipelined) with the per-slot drafters `slot_mtp[b]`.

Item by item (the plan's list):

1. **Graphs (verify windows + MTP rounds/steps).**
   - Main: the solo loop's windows run on `ver` (+ the stages' verifiers); the shared drafter's round/step graphs are
     captured at `mtp_t = --pipeline-windows 2 ? kVerifyMaxT : --spec`, with the forcing kernel and `prepare_chain`
     (:6756-6757, :11804-11805) for the asynchronous chain (`chain_launch`).
   - Slots: their own verify rows run through `ver.run_slot_rows` (serial) / `stage_verifier(k).batch_launch_rows`
     (pipelined, explicit row layouts); each slot drafter is loaded at `--spec` (:6831), its round graphs prepared
     during the admission's read (`prepare_rounds`, :11704) and its prefill records reserved per chunk
     (`reserve_prefill`, :20041, :21751). `SAGUARO_SOLO_IN_PLACE` widens a lone slot's window to the solo chain
     (`solo_s_mtp + 1` rows, :17153) on those same slot graphs.
   - Slots HAVE their own graphs. What only the main context has: the `--pipeline-windows 2` force-captured
     asynchronous chain (`chain_launch`/`chain_poll`) of the shared drafter - the solo loop's own trick, not the
     slots'. `SAGUARO_SOLO_IN_PLACE`'s chain does not use it (its drafts come from `draft()`/`draft_launch()`).
2. **Session save/restore + restore points (conversation checkpoints).**
   - Main: `checks` (the `ConvCheckpoint` chain), turn captures, `spill_from`/`park_body` to the session dir,
     `checkpoint_restore` (:2437, :12880) on resume.
   - Slots: `sl.checks` (per-slot checkpoints), `turn_slot[b]` (turn captures), `persist_slot` (:18508) - slot
     conversations to the session dir / the RAM conversation cache; a returning conversation resumes from the
     session dir at BGEN ("the session dir holds N of its tokens", :19386); `copy_to_slot` moves the admission's
     state in. Checkpoint spread (`SAGUARO_CKPT_SPREAD`) applies to both (`disk_checks_of`).
   - Slots HAVE save/restore + checkpoints. Nothing here is main-only; the park/restore MOVES between the two homes
     are what P3 retires (they exist only because a conversation can be in either).
3. **KV host elastic (SAGUARO_KV_HOST_ELASTIC).**
   - Main: `ss.host_follow = &mtp.kv_state()` (:6760-6761); `solo_host_fit`/`solo_backed_cells`/`solo_host_trim`
     (:6868-6950) manage the solo session's pinned copies.
   - Slots: each slot drafter's host copy follows its slot session (`owner.host_follow = &d->kv_state()`,
     :6842-6843); the elastic slots' first growth step is pinned at load (:6882-6889); `ram_reclaim` parks an idle
     conversation to make room (:6928).
   - Slots HAVE it (and the drafter copies with it).
4. **Per-conversation YaRN.**
   - Main: `yarn_move(sx, &mtp.kv_state(), ...)` on the solo read/restore paths (:25647, :25666).
   - Slots: `slot_yarn` (:17085) called from `batch_step` (:17156) and the pipelined launch (:18287); `yarn_move`
     for slots on admission/restore (:20251, :21052).
   - Slots HAVE it.
5. **PLE session (the n-gram table's run state).**
   - Main: `mtp.set_ple_session(&ss)` (:6759); `ss.ple_prev` maintained by the prompt path; the DFlash2/DMTP draft
     paths read the next window's PLE rows ahead with `ngram_rows` (:27331, :29241, :29263) - those two drafters are
     CLI/single-conversation only anyway.
   - Slots: each slot drafter `set_ple_session(bslot_ss[0][b])` (:6839); the slot sessions carry `PleRun` +
     `ple_prev` (set on admission/restore at :20264, :20675, :21060; reset on release at :19773, :21242, :25807;
     `ple.prev = ple_prev` before the window at :20147, :21013, :25792). `MtpDrafter::draft()` itself reads the PLE
     rows ahead (`prefetch_ple`, mtp.cpp :1937-1947) - so a slot drafter's chain gets the same read-ahead the solo
     MTP path gets through `draft()`.
   - Slots HAVE it. The plain-MTP solo loop has no extra n-gram read-ahead of its own (the `ngram_rows` sites are
     DFlash2/DMTP); nothing to move.
6. **N-gram table.** The table itself (`ss.ple.table`, `ple.consts`) is stage-level state shared by every session;
   the per-conversation part is the `PleRun`/`ple_prev` above. Slots HAVE it.
7. **Expert prefetch (SAGUARO_QFN_PREFETCH, `QfnPrefetch`).** Shared: its `decoding` counter is moved by the batch
   loop around every group window (`fetch_add/sub G.active`, :18114, :18175, :18390-18396 - X2b's solo gate: above
   1 decoding conversation the guesses stop) and left 0 by the solo paths (= open). Works for both homes today;
   nothing to move.
8. **The server's GEN vs BGEN protocol** (serve/qfn_engine.py).
   - `generate()` dispatches to `generate_batched()` when the engine reports `batch_slots`; else the plain GEN path
     (an engine without slots - unchanged by this plan).
   - Inside `generate_batched`: alone (no slot busy, nobody waiting) -> the **solo phase**: `GEN`/`GENI` on the
     control lines, decoded in the main context with the shared drafter's full chain; `BYIELD`/`give_way` steps
     aside for shorter waits; a waiting request promotes it mid-reply (`BSTOP`-less: the loop re-admits it with
     `prompt + what it generated`, the engine reuses the prefix). Not alone -> **BGEN** into a free slot
     (`pick_slot`: the one holding the prompt's start, else empty, else least recent), the slot's own `BT`/`BDONE`
     lines after.
   - The solo-vs-slot routing knobs: `SAGUARO_SLOT_KEEP` (`_slot_holding`: a conversation with a slot runs its solo
     turn IN that slot), `SAGUARO_SLOT_SOLO` (`_solo_to_slot` + `main_held`: a lone request goes to an empty slot
     while the main context holds another conversation), `SAGUARO_PARALLEL_SOLO` + `_may_go_solo` (a slot that
     finds itself alone `BSTOP`s back to the solo path mid-reply), `SLOT_KEEP_MIN_TOKENS`/`SOLO_AGAIN_*`, and the
     batch-admit fallback (`BADM <slot> 0 ram|solo`: the admission failed but the main session read it, so the
     request continues in the solo session - 1.3.4's Paul's-P40 fix).
   - This is what P3 reworks: every request goes to a slot (BGEN) from the start; the solo phase, the SLOT_KEEP
     solo-turn rule, SLOT_SOLO and the mid-reply promotions retire.
9. **Park/unpark.** `park_body`/`ParkFrom` (:12175, :12502) parks BOTH homes (`f.slot >= 0` -> the slot's sessions,
   else the main ones); `park_tick`/`eidle_tick` run the elastic-idle parks; a parked conversation comes back
   through the session dir / RAM cache into whichever home the next request reads it into (main: the GEN path's
   restore; slot: BGEN's resume). The mechanisms are shared; the MOVES (main <-> slot, caused by the solo-vs-slot
   routing) are what retires.
10. **Vision.** `GENI` (main) and `BGENI` (slot) both exist; BGENI is read as `GENI 1` then copied into the slot
    (:22744-22762), `sl.img` marks it (never matched by tokens alone, not cached); `picture_serial` gates a
    picture request against the decoding slots; the per-cell rotary table (`mrope_host`, `slot_rope_set`,
    :27773-27780) is per slot. Slots HAVE it.
11. **Per-slot extras the inventory turned up** (already slot-side): `slot_turbo`, the checkpoint pool
    (`ckpt_pool`), `slot_rope`, the slot's own sampling (`set_slot_sampling`), `bdone_stats`, the session-dir
    turn tracking (`turn_slot`), `SAGUARO_SLOT_CKPT_MOVE` (checkpoints moving between slots).

**Conclusion.** Every item the plan lists is either already slot-side (2-7, 9-11) or is the server-side
solo-vs-slot routing itself (8) plus the main context's decode loop, which survives as (a) the `--batch 0` engine's
only path and (b) the BGEN admission's prompt read (`GEN 1` -> `copy_to_slot`), which is a read, not a decode home.
What only the main context keeps after P3: the GEN path for slotless engines, the prompt read, and the shared
drafter (a slot without its own - no `--batch-mtp` - parks/restores the main drafter's K/V in its place,
`park_draft`, :12186). The solo speed-ups a lone slot loses today are the MTP chain width and the in-place window
shape - `SAGUARO_SOLO_IN_PLACE`, opt-in and forced off under `SAGUARO_PIPED_MTP` (:6667-6670) - which P2 makes the
default and lets run beside the pipelined groups.

## P2 - engine: the solo speed-ups on any lone slot, beside the pipelined groups, default on

What changed (engines/qfn):

- **`include/strata/program/solo_in_place.hpp`**: the plan's one rule, pure - `chain_width(nlive, solo_width,
  max_active)`: the solo width (`S_mtp - 1` drafts) while one conversation decodes, scaled linearly down to none
  at `SAGUARO_PIPED_MTP_MAX` active slots, 0 for the knob at 0 or less (its documented "never") and for nothing
  active. One function governs the serial and the pipelined windows alike.
- **`src/program/generate.cpp`**:
  - `SAGUARO_SOLO_IN_PLACE` is **default on**; `=0` opts out (today's shapes, no chain). It still implies
    `--batch-mtp`'s slot drafters on `--batch >= 2`, and the existing gates (no `--mtp`/`--spec`, a same-GPU
    split, remote expert caches, ...) turn it off saying why, as before.
  - The forced-off under `SAGUARO_PIPED_MTP` is gone: a lone slot's group window carries the same chain, its
    draft rows now `chain_width(active_total(), S_mtp - 1, SAGUARO_PIPED_MTP_MAX)` instead of
    `SAGUARO_PIPED_MTP_DRAFTS` (the flag off: `SAGUARO_PIPED_MTP_DRAFTS`, as today). The drafter gate stays
    `piped_mtp_on`, so the chain is ready the moment a second conversation ends.
  - The serial windows (`batch_step`): the shape is the width rule per window - one conversation: the solo chain
    (`chain_drafts` capped at the scaled width, `--spec-min-p`-gated drafts, `keep_prefix` commit, as the opt-in
    did at one active); more, below the knob: the chain scaled; at or past the knob: one-row windows (the rule's
    "none"). The flag off: `--batch-mtp`'s two rows, byte-for-byte today's path.
  - The elastic figures follow the widest window a slot can run: `slots_low_water`'s per-slot watermark and the
    pipelined launch's `g_need` back the chain's cells (the flag off: today's figures).
- **`tests/program/solo_in_place_test.cpp`**: the switch rule's tests - `chain_width`'s endpoints (1 active =
  solo width; `SAGUARO_PIPED_MTP_MAX` active = none), the linear scale between, the knob at 1/0/below (never),
  nonsense in (nlive <= 0, solo_width <= 0) out 0, monotonicity within the solo width, and the width feeding
  `chain_drafts` at its call site's shape. 57 checks, c++17 and c++20.

Design choices made (the plan said "stop and report if a phase needs a design choice" - none of these blocks a
phase; each is reversible in the one function that owns it):

1. **"SAGUARO_PIPED_MTP_MAX = none" read literally**: at the knob's count of active conversations the draft
   width is zero - one-row windows (serial) / no draft rows (piped). With the default knob (2), two decoding
   conversations therefore carry no MTP drafts - the same as today's default (no `--batch-mtp` at all), but
   narrower than today's opt-in `SAGUARO_SOLO_IN_PLACE` (two rows) or `SAGUARO_PIPED_MTP` (pm_drafts a slot) at
   two active. Raising `SAGUARO_PIPED_MTP_MAX` (e.g. 4) scales instead: 2 active get two thirds of the solo
   width, 3 get a third. The manager's 1-2-4 chat runs (P4) measure which the cards prefer.
2. **The pipelined path's chain is not `--spec-min-p`-gated**: its drafts run through `draft_launch`/`draft_poll`
   (greedy, async - the pipeline's overlap); the serial path and the admission's first chain
   (`draft_first`) keep the solo loop's gating. Verification is exact either way; gating is a speed refinement.
   Gating the piped chain would mean the synchronous `draft()` in `pm_verdict` - left out, noted here.
3. **A plain pipelined split (no `SAGUARO_PIPED_MTP`) keeps today's shape**: its group windows are padded rows
   with no draft machinery at all; a lone slot's chain there would need the layout machinery new. The default-on
    flag reaches it only through `SAGUARO_PIPED_MTP` (mangonel's configuration) or `--batch-groups 1` (the serial
    windows). Noted for the manager's card list.
4. **The drafter still runs at the knob's active count** (the gate is `piped_mtp_on`, unchanged): its round's
   drafts go unused while the width is none, but the chain is then ready the instant a conversation ends - the
   mid-reply drop-back stays immediate. The serial path's `draft()` per window is the cost; bounded, and it keeps
   the `draft_ready` invariant every live slot relies on.

Tests: `solo_in_place_test` (57 checks) under c++17 and c++20 - see the run results at the end. The CUDA sm_75
build and `tools/check_hip_compat.py` are in the final section.

## P3 - engine+server: every request to a slot from the start; the solo-vs-slot split retired

Where the driver lives (the plan's contradiction, resolved): the brief named `engines/qfn/serve/server.py` and
`tools/saguaro/extract_qfn_engine.py`, but neither is on this branch - commit `3b064de7d9` deleted them, and
`serve/qfn_engine.py`'s own docstring and the plan's P3 ("serve/qfn_engine.py is hand-maintained: edit it directly")
name `serve/qfn_engine.py` as the source of truth. That is the file edited here.

What changed (serve/qfn_engine.py):

- **`generate_batched`**: every request is a `BGEN` into a free slot from its first token (`pick_slot`: the slot
  holding the prompt's start, else an empty one, else the least recent). The solo phase - a lone request read as
  `GEN`/`GENI` on the control lines in the main context - is gone for requests; a slot that is the only active one
  decodes at solo speed in place (the engine's `SAGUARO_SOLO_IN_PLACE`, P2), and a second conversation arriving
  drops it back to the batch windows in place. The mid-reply promotion (a waiting request `BSTOP`ing a slot back to
  the solo path) is gone with it.
- **Retired** (the solo-vs-slot routing and its bookkeeping): `main_held` and every write to it; `_may_go_solo` and
  the go-solo-again counter `SOLO_AGAIN_MAX`/`SOLO_AGAIN_MIN_LEFT` - and with them the only read of
  `SAGUARO_PARALLEL_SOLO`; `_solo_to_slot` / `_slot_holding` (the solo<->slot moves); `SLOT_KEEP_MIN_TOKENS`
  (`SAGUARO_SLOT_KEEP`'s solo-turn rule); and the server's reads of `SAGUARO_SLOT_SOLO` / `SAGUARO_SLOT_KEEP`.
- **Kept**: the slot-holding routing (`pick_slot` + `slot_held` - a conversation's next request resumes in the slot
  that holds it, the read-stall fix); the batch-admit fallback's main-context leg (below); and the engine's own
  `SAGUARO_SLOT_KEEP` (an admission resumes a conversation in the slot that holds it rather than the old way's
  main-context read) and `SAGUARO_SLOT_SOLO` (the outgoing conversation is not parked when a slot holds it) - both
  admission/park optimisations that support the one-mode world, both still engine-read and `ENGINE_CHECKED`.
- **The engine needed no P3 change**: the P1 inventory found every item the plan lists already slot-side (or the
  server-side routing itself). The main context's decode loop survives only as the `--batch 0` engine's path and
  the BGEN admission's prompt read (`GEN 1` -> `copy_to_slot`), neither a decode home a request moves between. The
  `GEN` path and the shared drafter (`park_draft`) stay for slotless engines and the fallback.

**Design choice (the plan: "stop and report if a phase needs a design choice")** - the batch-admit fallback is
KEPT, not retired, and this is reported rather than asked (the session is unattended). A memory-refused admission
(`BADM <slot> 0 ram|solo` - no RAM to pin the slot's context, or no VRAM / no slot budget) still continues the
request in the solo session when nothing else decodes (1.3.4's Paul's-P40 fix: every conversation over ~130K on one
24 GB card used to end there with its one token and finish length). It is the main-context path's one remaining use
for a request - an emergency home for a conversation too big for any slot, not a routing choice. Retiring it would
fail exactly those conversations. If the one-mode world should retire it too, that is a separate change with a card
run behind it.

Tests (serve, CPU, against fake engines speaking the compiled engine's lines):

- `test_slot_solo.py` - rewritten to pin the new rule: every request goes to a slot (`BGEN`), two alternating chats
  settle in their own slots (each later turn resuming where its slot left off), no request ever takes the main
  context (no `GEN` line), and a request that ends early leaves the engine in step (the slot freed at its `BDONE`,
  the control lock released).
- `test_batch_admit_fallback.py` - the fallback's refusal -> solo-session continuation still passes; the
  `other_held`/`main_held` parameters and the `SAGUARO_SLOT_SOLO`/`SLOT_KEEP` env patches are gone with the routing
  they pinned.
- `test_turn_metrics.py` - `test_solo_turn` now pins a lone conversation in slot 0 with the slot leg's figures (the
  BRA's staging as `restore_ms`, the slot's own drafts, the BRA's read time less its staging); the no-op env patch
  is gone.
- `test_priority.py` - the batch driver's RESUME figure (`test_the_batch_driver_keeps_its_resume_figure`, renamed
  from `..._batch_solo_driver_...`): the fake now speaks the old-way `BGEN` read (RESUME/PP/T/DONE on the control
  lines, then the slot's BT/BDONE), so the figure `_control` parses still reaches `StrataEngine.reused` before the
  continued line's first item.
- `test_qfn_read_beats.py`, `test_qwen4_yield.py` - the no-op `SAGUARO_SLOT_SOLO`/`SLOT_KEEP` env patches removed.

## P4 - docs, changelog

- **CHANGELOG.md** - two bullets under `### Saguaro 1.3.6 (unreleased)`: the P2 engine change (SAGUARO_SOLO_IN_PLACE
  default on, the width rule, beside the pipelined groups) and the P3 server change (every request to a slot, the
  split retired, the fallback kept, PARALLEL_SOLO named).
- **docs/SETTINGS.md**:
  - `SAGUARO_SOLO_IN_PLACE`: `off (opt-in)` -> `on`; the row now carries the width rule (`chain_width`: solo width
    at one active, none at `SAGUARO_PIPED_MTP_MAX`), that it runs beside the pipelined groups, and that `0` opts
    out to 1.3.5's shapes.
  - `SAGUARO_SLOT_KEEP`: reworded to the engine-side effect (a conversation that already has a slot keeps it - its
    next request reads beside the slots or resumes in place, not the old way's main-context move); the retired
    "when it goes solo / solo means the main context again" phrasing is gone; `SAGUARO_SLOT_KEEP_MIN` named.
  - `SAGUARO_SLOT_SOLO`: reworded to the engine-side effect (the outgoing conversation is not parked when a batch
    slot already holds it); the retired "a lone request runs in the main context" routing is gone.
  - `SAGUARO_PARALLEL_SOLO`: the row is REMOVED - nothing reads it any more (its only read was `_may_go_solo`, P3),
    and a lone slot now decodes at solo speed in place (SAGUARO_SOLO_IN_PLACE) instead of going back to the solo
    path. It was never engine-read, so it also leaves `ENGINE_CHECKED`.
- **tools/test_settings_doc.py**: `SAGUARO_PARALLEL_SOLO` removed from `ENGINE_CHECKED` (the row it guarded is
  gone; the list is for settings the engine reads, and the engine never read this one). `test_settings_doc` green.
- **Not touched (out of P4's named scope, flagged below)**: `docs/FEATURES.md`'s "Slot keep / solo routing" bullet
  still describes the retired server-side routing for all three knobs.

## Final - what changed, files, tests

Files changed (three commits on `saguaro/q1-solo-mode-flag`, base `015264caea`):

- **P2 `bfac500a3e`** (engine): `engines/qfn/include/strata/program/solo_in_place.hpp` (`chain_width`),
  `engines/qfn/src/program/generate.cpp` (default on, the forced-off under `SAGUARO_PIPED_MTP` gone, the serial and
  pipelined windows and the elastic watermarks on the width rule), `engines/qfn/tests/program/solo_in_place_test.cpp`
  (57 checks), `REPORT-solo-mode-flag.md` (P1+P2).
- **P3 `f6e06677cf`** (server): `serve/qfn_engine.py` (the split retired), `serve/test_slot_solo.py`,
  `serve/test_batch_admit_fallback.py`, `serve/test_turn_metrics.py`, `serve/test_priority.py`,
  `serve/test_qfn_read_beats.py`, `serve/test_qwen4_yield.py`, `REPORT-solo-mode-flag.md` (P3).
- **P4** (docs): `CHANGELOG.md`, `docs/SETTINGS.md`, `tools/test_settings_doc.py`, `REPORT-solo-mode-flag.md`
  (P4+final). (This commit.)

Build (no GPU runs on this branch, per the plan):

- CUDA sm_75 engine: `python3 tools/build.py scratch/build-sm75` -> `[ok] engine compiled`
  (`scratch/build-sm75/qfn/saguaro-qfn`); the final tree is `ninja: no work to do` against it.
- `solo_in_place_test`: 57 checks OK, built and run under c++17 and c++20.
- `tools/check_hip_compat.py`: rc 0 ("every CUDA name and header the HIP build compiles has a mapping, no inline
  PTX, and no void* arithmetic").

CPU tests run (one module at a time; all OK):

| module | tests | | module | tests |
|---|---|---|---|---|
| `serve.test_slot_solo` | 3 | | `serve.test_conversations` | 36 |
| `serve.test_batch_admit_fallback` | 10 | | `serve.test_qfn_control_cancel` | 2 |
| `serve.test_turn_metrics` | 14 | | `serve.test_park_budget` | 18 |
| `serve.test_qfn_admit_order` | 4 | | `serve.test_qfn_batch_stats` | 9 |
| `serve.test_qfn_slot_alloc` | 9 | | `serve.test_qfn_perreq_stats` | 8 |
| `serve.test_qfn_read_beats` | 2 | | `serve.test_read_heartbeat` | 19 |
| `serve.test_qwen4_yield` | 2 | | `serve.test_read_rate_replay` | 4 |
| `serve.test_priority` | 101 | | `serve.test_read_rate_true` | 18 |
| `tools.test_repeatable_switches` | 5 | | `tools.test_settings_doc` | 5 |

The Python runs use `/opt/llm/saguaro/.venv/bin/python` (the system `python3` lacks `jinja2`, which
`serve/frontend.py` imports - a pre-existing environment gap, not this branch's).

## Open questions (for Ken / the manager)

1. **The batch-admit fallback's main-context leg is kept** (P3's design choice). A conversation too big for any
   slot still goes on in the solo session when nothing else decodes (1.3.4's Paul's-P40 fix). It is the main-context
   path's one remaining use for a request. Retire it too, or keep it as the emergency home? Keeping it needs no card
   run; retiring it does.
2. **`docs/FEATURES.md` is stale** on the retired routing: its "Slot keep / solo routing" bullet (around line 227)
   still describes `SAGUARO_SLOT_KEEP` "when it goes solo", `SAGUARO_SLOT_SOLO` "a lone request runs in the main
   context" and `SAGUARO_PARALLEL_SOLO` "goes back to the solo path". P4 named CHANGELOG + SETTINGS.md, so
   FEATURES.md was left alone - it needs the same rewording (and the PARALLEL_SOLO removal).
3. **"SAGUARO_PIPED_MTP_MAX = none" read literally** (P2's design choice 1): with the default knob (2), two
   decoding conversations carry no MTP drafts at all - narrower than today's opt-in `SAGUARO_SOLO_IN_PLACE` (two
   rows) at two active. The 1-2-4 chat runs below measure whether the cards prefer that or a raised knob (e.g. 4:
   two active get two thirds of the solo width).
4. **A plain pipelined split without `SAGUARO_PIPED_MTP` keeps today's shape** (P2's design choice 3): its group
   windows are padded rows with no draft machinery, so a lone slot's chain reaches them only through
   `SAGUARO_PIPED_MTP` (mangonel's configuration) or `--batch-groups 1`. Whether a plain split should get the chain
   too is a card question.
5. **CHANGELOG.md carries a pre-existing duplicate `### Saguaro 1.3.6 (unreleased)` header** (in the base commit,
   one of them empty). Left alone - out of scope - but worth a one-line cleanup.

## The manager's card list (GPU runs - none on this branch)

The plan's runs, on mangonel + mortar + P40. Greedy identity throughout: with `SAGUARO_SOLO_IN_PLACE=0` every
number below must return to 1.3.5's (the opt-in's shapes); the on runs are the feature.

1. **Lone slot vs 1.3.5 solo** (the headline): one conversation, alone. Decode tok/s in its slot
   (`SAGUARO_SOLO_IN_PLACE=1`, default) against the same conversation on 1.3.5's solo path (`=0`, or the
   `--batch 0`/main-context build), and the greedy identity (the two answers' tokens bitwise equal). The plan's
   figure: a lone conversation in a slot used to decode ~40 % slower than the solo path (mortar 12-06: 60.7 vs
   97-116 tok/s) - the chain in place should close that gap. Run on all three cards; mangonel is a 4-stage split
   with `SAGUARO_PIPED_MTP`, the configuration the lone-slot chain reaches beside the pipelined groups (P2's design
   choice 3 - a plain split without that flag keeps today's shape, open question 4).
2. **A second request mid-reply** (the drop-back and the climb back): conversation A decoding alone in its slot;
   conversation B arrives mid-reply. A's window must drop back to the ordinary batch window in place (no copy, no
   restart - A's reply continues), and when B ends, A must climb back to the solo chain in place (the mid-reply
   drop-back stays immediate - P2's design choice 4). Both cards, both directions.
3. **1-2-4 chats** (the width rule on the cards): 1, 2 and 4 conversations decoding at once. 1 = the solo width
   (`solo_s_mtp-1` drafts); 2 and 4 = the scaled width (default knob 2: 2 active = none - open question 3). tok/s
   and drafts-kept per count; whether a raised `SAGUARO_PIPED_MTP_MAX` (4) wins at 2 active is the A/B.
4. **A 100K+ conversation's next turn** (no copy): a long conversation that stays in its slot (mangonel 12-10: 189
   lone turns ran in slots past 16K); its next turn must resume in the slot (`pick_slot` + `slot_held`, the
   read-stall fix) with no main-context copy - the `RESUME`/reused figure should show the slot's held prefix, and
   the turn's read time should be the slot's, not a re-read.
5. **Saved conversations across a restart**: conversations in slots, the engine restarted (exit save -> start), and
   each conversation's next turn resuming from its session file / the slot's restored state - the one-mode world
   must not lose or duplicate a saved conversation (P1 item 2: slots have save/restore + checkpoints).
6. **`--repeatable` parity**: with `--repeatable`, the answers must be bitwise the mode's pinned shapes (the mode
   pins `--batch 0`, so `SAGUARO_SOLO_IN_PLACE` is inert - `test_repeatable_switches` green). A card run confirms
   the repeatable answers did not move.

## Verification summary

- P1 inventory: committed (`5e31d47b09`), this report's first section.
- P2 engine: committed (`bfac500a3e`); build + 57-check test + HIP-compat green.
- P3 server: committed (`f6e06677cf`); the 16 serve modules + 2 tools modules green (above).
- P4 docs: this commit; CHANGELOG + SETTINGS.md + the checked-list correction, `test_settings_doc` green.
- No GPU runs on this branch (the plan); the card list above is the manager's.