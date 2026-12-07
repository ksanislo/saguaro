# slot-alone-speed - survey and design (SAGUARO_SOLO_IN_PLACE)

PLAN-slot-alone-speed.md: a conversation alone in a batch slot decodes ~40 % slower than on the solo path
(mortar, 9070 XT, Qwen4 UD-Q4_K_XL HIP, `--spec 3 --spec-min-p 0.7`, 1M: 60.7 tok/s in its slot - "152 windows,
avg 1.35 rows, 23.43 ms/window" - vs 96.9-115.7 tok/s solo with 70-80 % of drafts accepted).  This is the survey
of the engine's session binding the plan asks for first, then the change set behind `SAGUARO_SOLO_IN_PLACE`
(default off).  QFN is the reference: this is QFN's own engine (engines/qfn, the batch protocol BGEN / BT / BDONE /
BSTOP, the slot sessions, the drafters).

## 1. Survey - how a conversation is bound to a session

### 1.1 The two decode paths (engines/qfn/src/program/generate.cpp)

**Solo (GEN).**  `GEN <max_new> <ids>` on the control lines reads the prompt into the engine's MAIN context session
(`ss`, plus one `SessionState` per stage of a layer split), reusing a prefix from the conversation cache or from an
idle slot (`slot_source`, generate.cpp:22375-22405, copied back by `copy_from_slot`, :16107), then runs the spec
loop (:27540 ff): each round picks a window of up to `S_mtp = min(mtp_max_t, spec)` rows - the MTP drafter's chain
(`mtp.draft(T, ..., spec_min_p)`, gated per draft), possibly grown by the suffix drafter / `--lookup-chain` under
`DraftPolicy` - verifies it (`ver.run` / `commit`), emits `T <id>`, and chains the next round's drafts from the last
accepted row.  The whole loop is bound to `ss` and to the one main drafter `mtp`.

**Batch (BGEN / BT).**  `BGEN <slot> ...` admits a request into slot `b`: its prompt is read into the slot's own
sessions (`bslot_ss[k][b]`, one per stage, registered with `Verifier::init_slots`) or copied there
(`copy_to_slot`, :16062), and with `--batch-mtp` the main drafter's K/V for the prompt is copied into the slot's own
drafter (`slot_mtp[b]`, :16088-16101) and `draft_first` seeds its first proposal (:26299-26305).  Decoding then runs
in `batch_step` (:16309): one window over the ACTIVE slots only - `ver.run_slot_rows` over `rows[] / tok[] / pos[]`,
one row per slot (token `sl.x` at `sl.p`), or two rows per slot with `--batch-mtp` (the token plus its one MTP
proposal, `slot_mtp[b]->draft(2, ...)` after each window, :16516-16527) - committed with `ver.commit_slots` /
`commit_slot_prefixes(keep)` (verify.cpp:4642: an accepted PREFIX per contiguous slot group; `keep` is per slot ID,
1..its group length), emitted as `BT <slot> <id>`, ended with `BDONE`.  Per slot: `BSlot` (:14748) - `x`, `p`,
`produced`, `max_new`, the conversation cache `ids` / `cached`, checkpoints `checks`, the draft buffer `draft[]` /
`draft_ready` / `n_draft`.

### 1.2 Why a lone slot is slow

Without `--batch-mtp` a slot's window is ONE row per slot: one token per window, no speculation at all.  The solo
loop verifies up to `spec` tokens per window and at mortar's 100K accepts 70-80 % of them (~3 tokens per ~30 ms
window).  The measured slot figures (60.7 tok/s, 1.35 rows/window at 23.43 ms) are the same per-row cost with a
fraction of the tokens per window: the gap is drafts, not the window machinery.  `--batch-mtp` lifts a slot to two
rows per window (one proposal) - still under the solo chain - because the serial slot drafters are capped at
`set_max_drafts(1)` (:6693, "the serial windows verify one proposal per slot").  Only `SAGUARO_PIPED_MTP`
(layer-split pipelined groups) gives a slot `pm_drafts` (default `--spec` - 1) proposals per window
(`piped_mtp_layout`, batch_groups.hpp:116), and it needs a split with groups.

### 1.3 The copy (what SAGUARO_SLOT_KEEP avoids, and what it costs)

"Going solo" from a slot (the `_may_go_solo` rule with `SAGUARO_SLOT_KEEP=0`, serve/qfn_engine.py:2124) is
`BSTOP` + a fresh `GEN` with the whole conversation: the engine picks the slot holding the prompt's prefix
(`slot_source`) and runs `copy_from_slot` (:16107) - per stage, `conversation_checkpoint_save/restore` plus a
`conversation_kv_save/restore` per QSA state (slot session -> main session), and with `--batch-mtp` the drafter K/V
copy back into `mtp` (:16141-16152); the main context meanwhile parks whatever conversation it held
(`park_current`), and a later promotion copies the whole conversation back into a slot (`copy_to_slot`).  At 100K-300K
tokens that is seconds of idle GPU each way - the read-stall trade that made `SAGUARO_SLOT_KEEP=1` the default
(engine side: `adm_solo_keep`, :18097-18104, a kept slot's turn reads beside the slots or resumes in place).

### 1.4 INFO slot_cache

The INFO line (:14166-14172) carries `slot_cache=<0|1>` (`o.prompt_cache > 0`) beside `batch_slots=`,
`batch_groups=`, `slot_admit=1 slot_keepread=1` and `slot_keep=1` (piped MTP): whether slots keep their
conversations (`sl.cached`) for the next turn's `slot_source` resume.  The driver reads `slot_cache` in
`_may_go_solo` (serve/qfn_engine.py:2134).

## 2. Design - solo as a decoding MODE, not a storage place

The copy exists only because the solo decode loop is bound to the main context session.  Make it a mode that runs
on whichever session holds the conversation:

- **`SAGUARO_SOLO_IN_PLACE=1`** (default off) implies `--batch-mtp`'s slot drafters (the same gates: `--serve`,
  `--batch >= 2`, `--mtp`, `--spec >= 2`, serial windows), each slot drafter chaining up to `S_mtp - 1` drafts
  instead of 1.
- **A slot that is alone verifies a solo-style chain window in place**: its token plus its own drafter's proposals
  (`MtpDrafter::draft(T, outb + first, pos[first], keep - 1, ..., spec_min_p, &n_draft)` - the solo loop's own
  call, min_p-gated, `n_draft` the proposals it kept), capped by what it could keep (`max_new - produced`), verify
  in the context (`p + k + 1 <= max_context`) and the window's free rows (`kVerifyMaxT`).  One window per round,
  committed by accepted prefix (`commit_slot_prefixes` already takes a per-slot group prefix of any length),
  emitted as the slot's `BT` lines, next round chained from the last accepted row.
- **A second conversation arriving drops it back to batch windows in place**: the window shape is decided per window
  from who is active; per-slot state (session, drafter, `draft_ready` / `n_draft`) is independent of the shape, so
  the switch is bookkeeping - no copy, no stall (the next window is simply the other shape).
- **Greedy tokens identical to the solo path**: a chain window's row arithmetic is the single-token window's
  (verify.hpp:225-233: "Row s's arithmetic is the single-token window's, so a slot's greedy tokens are its solo
  greedy tokens"), the accept rule is the standard spec-verify prefix rule (the same rule `--batch-mtp`'s two-row
  window already uses, generalised), and the drafts are the same `MtpDrafter::draft` chain with the same
  `--spec-min-p` on the same K/V the solo path would hold.  Residual gap, said here rather than hidden: the solo
  loop's suffix-drafter / `--lookup-chain` growth is NOT in the slot path (MTP-only drafting, as `--batch-mtp` and
  piped MTP already are) - on text that repeats itself the solo path can win a few more tokens per window.
- **Off = identical**: with the flag unset or 0 every code path below is the code as today (the new branches are
  gated on `solo_in_place && batch_mtp`); `SAGUARO_SLOT_KEEP`, `_may_go_solo` and `SOLO_AGAIN_*` stay as they are
  (the plan removes them once the in-place path is proven - not in this change).

### 2.1 Change set

| file | change |
|---|---|
| `engines/qfn/include/strata/program/solo_in_place.hpp` (new) | pure rules, no GPU / env (the batch_groups.hpp pattern): `chain_drafts()` - the proposals a lone slot's next window carries; `keep_prefix()` - the accepted-prefix rule of a chain window (generalises `--batch-mtp`'s two-row keep rule: row j+1 accepted while `out[j] == fed[j+1]`, the pick not an end-of-turn token, the slot not stopped, `produced + j + 2 <= max_new`, `p + j + 3 <= max_context`) |
| `engines/qfn/src/program/generate.cpp` | the env flag beside `SAGUARO_BATCH_MTP`'s; it implies `--batch-mtp` (said and turned off together when a gate refuses); slot drafters' `set_max_drafts(S_mtp - 1)` under the flag; `batch_step`: the row plan gives a lone slot `1 + chain_drafts` rows (ordinary shape otherwise, byte-identical), the keep via `keep_prefix`, the residual copy + `draft()` generalised to the window's row count with `spec_min_p` and `n_draft`; the BDONE draft figures count the drafts offered; the admission's `draft_first` passes `spec_min_p` under the flag; the INFO line carries `solo_in_place=1` |
| `engines/qfn/tests/program/solo_in_place_test.cpp` + `engines/qfn/CMakeLists.txt` (new) | the CPU test of the two rules (the batch_gate_test pattern: header-only, no GPU) |
| `docs/SETTINGS.md`, `tools/test_settings_doc.py` | the flag's row in the settings table + its name in ENGINE_CHECKED (the house pattern for engine switches) |

No serve/ change is needed for the flag to work: the engine process inherits the server's environment
(`env = dict(os.environ)`, serve/qfn_engine.py:4284), and the driver already routes a lone conversation's turn to
the slot that holds it (`SAGUARO_SLOT_KEEP`, serve/qfn_engine.py:2186-2192) - which is exactly the in-place path.

### 2.2 Effort

Done here: the header + its test (~200 lines), generate.cpp (~150-200 lines in the four sites above), the docs row.
The manager's card work (no GPU here): the A/B below, and - if the bar is met - the follow-up the plan names:
retire `SAGUARO_SLOT_KEEP` / `_may_go_solo` / `SOLO_AGAIN_*` once the in-place path is proven.

### 2.3 Measurements on record (the manager's card batch)

1. **The lone-slot vs solo gap today** (mortar, 9070 XT, and the 4xT4 split): one conversation alone in a slot at
   100K and 300K vs the same on the solo path, `--spec 3 --spec-min-p 0.7`: tok/s, the batch stat line's
   windows / rows / ms per window, and the solo loop's drafts accepted / offered.
2. **The copy cost** (what `SAGUARO_SLOT_KEEP=0` pays): `SAGUARO_SLOT_KEEP=0` + the go-solo rule at 100K / 300K -
   the BSTOP -> `copy_from_slot` -> resume wall time (the engine's batch trace lines around the copy) and the idle
   GPU seconds it costs.
3. **The A/B**: `SAGUARO_SOLO_IN_PLACE=1` vs off, lone slot at 100K / 300K on both rigs: bar - within ~5 % of the
   solo path's tok/s; no stall when a second conversation arrives (two-chat totals unchanged vs off); greedy tokens
   identical to today's solo path (the repeatable / greedy parity checks the repo already has).

### 2.4 Risks

- **VRAM**: the slot drafters are `--batch-mtp`'s (private K/V + residual buffer per slot, said at start) - the flag
  pays what `--batch-mtp` pays; the gates refuse it where they would not fit.
- **Wasted draft steps while multi-slot**: with the flag on, a slot drafter chains up to `spec - 1` proposals per
  window but a multi-slot window consumes one - a few extra drafter kernel launches per window per slot (the extra
  K/V cells are overwritten before any read, as `--batch-mtp`'s rejected drafts already are).  A follow-up could
  gate the chain length on who will be active next window.
- **Window shapes multiply**: a lone slot's window is `1..spec` rows; the verifier's batch graph cache is LRU-bounded
  (`set_batch_graph_limit`) as it already is for `--batch-mtp`'s rotated two-row layouts - a handful of extra
  layouts, said at start.
- **Linux behaviour**: with the flag off (the default) nothing changes; the build check and the touched suites run
  CPU-only here, the card A/B is the manager's.