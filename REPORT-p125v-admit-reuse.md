# P125v - a follow-up admitted beside the decoding slots reuses its conversation (Saguaro 1.2.5)

Commits: `b472aee4a` (step 1, the trace), `d300182f6` (step 2, the fix), `91f4ee06e` (step 3, the log line,
the unit test, the sm_75 build), then the review fixes of `REVIEW-RESULT.md` (`93a14b575` the uncommitted
hunk, `aeba97a5b` nit 6, `065c2b6be` nit 8, `3940d055d` nit 10 - see **Review fixes** at the end). Worktree
`saguaro-q1-p125v-admit-reuse`, base `463c09b26`.

## What changed

An admission read **beside** the decoding slots (`SAGUARO_SLOT_ADMIT=1`) now continues from the deepest state
another **idle** slot holds, instead of reading the prompt whole.

```
before:  saguaro batch: slot 4 admitted beside the decoding slots: 210 prompt tokens (0 reused) read in 138 ms after 2 ms queued; ...
after:   saguaro batch: slot 4 admitted beside the decoding slots: 210 prompt tokens (191 reused) read in 3 ms after 1 ms queued, reused from idle slot 0; ...
         saguaro batch: slot 4 takes 191 tokens of this conversation from idle slot 0 (all it holds) in 6.9 ms
```

Why it was a miss and not a policy (step 1, `REPORT-p125v-step1-trace.md`): the server names the slot and the
engine cannot move the admission (`serve/server.py:2425/:2481` - the request waits for that slot's
`BRA`/`BT`/`BDONE`; `pick_slot`'s `--batch-groups` branch at `:2882-2896` never compares held prefixes, and the
branch that does wants `SLOT_PREFIX_MIN=512` / `SLOT_KEEP_MIN_TOKENS=16384`), and `adm_decide`
(`generate.cpp:16953`) *does* compute how much every other cache holds but diverts to the drain-and-copy old
way only past `SAGUARO_SLOT_ADMIT_GAIN` (16384, `include/strata/program/batch_read.hpp:107-111`). So the
decision to read beside the slots was right, and `adm_prepare` - whose search looked at `bs[j.r.slot]` only -
had no way to reach the 191 tokens sitting in slot 0.

The fix moves the conversation to the slot, the way the solo path moves it to the main session:

* **Which slot** - `include/strata/program/admit_reuse.hpp` (new, header-only, CPU): the request path's
  `slot_source` rule as arithmetic. At most `n-1` tokens (the prompt's last token is the slot's first row); a
  checkpoint of a slot counts when it is complete and picture-free and is deeper than the slot's whole
  conversation; a prompt that stays plain still passes over a shallower YaRN checkpoint
  (`SAGUARO_YARN_PLAIN_REUSE`); the deepest wins, a tie the lower index (nit 6's fix dropped `pick`'s
  requested-slot tie-break: the caller never offers the requested slot, what it holds is its read's own resume).
  The guards (`usable`) are the caller's, exactly the request path's: idle (not decoding - its windows write
  its cells; not being read - a read writes it; not holding a read that gave way there), kept, untainted
  (#879), no pictures, read with this control vector, and a text prompt.
* **The copy** - `copy_slot_into` (`generate.cpp:15058`): `copy_from_slot`'s slot-to-slot reading. Per stage
  `conversation_checkpoint_copy` of the source's running state (it carries `rope_level`, as save+restore do)
  or `conversation_checkpoint_restore` of the checkpoint the prompt stops at, then `conversation_kv_copy` of
  every QSA state to `upto`, then the slot drafter's K/V. The target is fitted for `n+1` cells first, and
  every one of those calls refuses a destination not backed for `upto`, a foreign layout, or a differently
  carved session - a copy that cannot be done *and says so before writing* fails and the prompt reads from
  where the slot stands, as before (one stderr line with the reason, no `BRE`). One honest limit (review
  finding 2, open): once a call has started writing, a CUDA-level failure leaves the target mixed while the
  read still starts from the slot's old resume - falling `j.resume` to 0 there is the suggested follow-up,
  not taken in these fix commits; the old way's `copy_from_slot`/`copy_to_slot` callers abort instead.
* **The fit must not eat the source** - the source is chosen *before* the room is made
  (`generate.cpp:17444`) and handed to `slot_admit_fit` as its new `keep`: the loop that gives an idle slot's
  memory to the new slot used to clear the very conversation the read is about to copy, and the mangonel log
  is all "below its floor of 544 MiB ... given back". It is asked again after the fit, because the RAM
  give-way inside `qsa_host_grow` is not the caller's to guard.
* **The fast lane** (`SAGUARO_FAST_LANE`) hands such an admission to the queued way (`:18047`) instead of
  reading those tokens again through the group's windows.
* **After the copy**: `j.resume` = what came over, `j.ck = null` (its running state arrived with the copy),
  `j.src_copy` makes the slot's session file start over at its next save (the same call the old way's copy-in
  makes at `:23841`), and the source keeps its ids, its checkpoints and its memory - its own next turn still
  resumes in place.
* **The log** (step 3): `BSlot.adm_src` -> the ", reused from idle slot 3" clause on the admitted line, placed
  after the ms figures because `tools/saguaro/check_monitor.py:45` pins `": N prompt tokens (R reused) read in
  M ms"` (both line shapes checked against that regex).

## Files

| file | change |
|---|---|
| `engines/qfn/include/strata/program/admit_reuse.hpp` | new (100 lines after nit 6): the pure source choice (`Slot`, `Checkpoint`, `Source`, `is_prefix`, `pick`) |
| `engines/qfn/src/program/generate.cpp` | `adm_deepest_slot` (:17369), the choice before the fit + `slot_admit_fit`'s `keep` (:17448/:14848/:14865), `copy_slot_into` (:15058), the copy in `adm_prepare` (:17489-17521), the fast-lane bail-out (:18047), `AdmJob::src_note/src_copy`, `BSlot::adm_src` (:13821), the admitted line (:13868-13875), `adm_src` in both finish paths (:17942/:18663), `turn_slot` reset on a copy-in |
| `engines/qfn/src/program/admit_reuse_test.cpp` | new (141 lines, 13 checks after nit 6) |
| `engines/qfn/CMakeLists.txt` | `admit_reuse_test` target + `add_test`, next to `slot_idle_test` |
| `REPORT-p125v-step1-trace.md`, this file | the trace and this report |

`engines/qfn/serve/server.py` and `serve/qfn_engine.py` are **unchanged**: the fix is entirely engine-side, so
`tools/saguaro/extract_qfn_engine.py` had nothing to extract. No CHANGELOG entry (1.2.5 has no section yet;
the sibling P125q/P125s reports left the same item open).

## Tests run (one at a time, as the plan names them)

* `ctest -R "^admit_reuse_test$" --output-on-failure` in `scratch/build-p125v` - **Passed** (0.01 s;
  the binary prints `admit_reuse_test: 13 checks` - 15 at step 3, the two `self`-only cases went with nit 6).
  Cases: the reported case (191 of a 210-token follow-up in slot 0, BGEN to empty slot 4), nothing held, a
  slot whose tokens are not the prompt's start, a tie between two slots of the same depth going to the lower
  index, a checkpoint deeper than a slot's whole conversation (with its index) and one shallower, `usable`
  false, a picture prompt, a source of `n` tokens refused, a picture checkpoint and one missing a stage's
  part, and the three `SAGUARO_YARN_PLAIN_REUSE` cases (its env pinned before the first `yarn_plain_skips`).
  Re-run once per code-changing review fix, one at a time; last run on the rebuilt tree at `3940d055d`.
* `g++ -fsyntax-only` on `generate.cpp` with the build's **own** flags (the command from
  `ninja -t commands`) - 0 errors; one warning, the pre-existing unused `w` (at `:16388` at these tips -
  step 3 recorded `:16385`, the review's nit 5 noted the line had drifted; the same single warning the
  P125s report records at its :16236). The same check was run on **step 2's committed content**
  (`git show :...generate.cpp`) to keep that commit buildable on its own.
* Full build, the plan's new dir `scratch/build-p125v`, `tools/qfn/build.sh`'s options (Release,
  `-DCMAKE_CUDA_ARCHITECTURES=75`, `/usr/local/cuda-13.1/bin/nvcc`, `STRATA_ISA_FLOOR=avx`,
  `QFN_GGML_DIR=../strata-main/third_party/llama.cpp`, MMQ tab as the script sets it):
  `strata strata_kq strata_kq_tab admit_reuse_test` -> `scratch/build-p125v/saguaro-qfn`,
  `libstrata_kq.so`, `libstrata_kq_tab.so` linked. Restated for the review fixes (finding 1): after the
  fix commits the whole tree was rebuilt there (`cmake --build scratch/build-p125v`, 473 targets, the one
  unused-`w` warning at :16388) and the re-run says **"ninja: no work to do"** - the binary is this tree.
  Logs: `scratch/build-p125v.cmake.log`, `.build.log`, `.build2.log`, `.build3.log`, `.build4.log` (the
  rebuild from the then-uncommitted stray edit the review caught), `.build5.log` (the review-fix rebuild).
* `tools/saguaro/check_monitor.py`'s `ADMITTED_RE` against both admitted-line shapes - both match.
* No GPU touched, no server started, the full suite not run (per the plan). No Python test module was run:
  the plan names none for this change, and none of the serve-side slot tests (`serve/test_slot_solo.py`,
  `test_admit_order.py`) exercise the engine's reuse search - they pin the control-line order, which did not
  change. `tools/test_check_monitor.py` was not run for the same reason; its fixture line is the no-reuse
  shape, which the regex check above covers.

## Open questions

1. **The card test (the manager's, from the plan):** two conversations on `--batch`
   `SAGUARO_SLOT_ADMIT=1` (+ `_MULTI`, and `SAGUARO_FAST_LANE` if it is on there), the follow-up of one sent
   while the other decodes. Grep for `takes <N> tokens of this conversation from idle slot` and
   `, reused from idle slot` and check the follow-up reuses all of its previous turn; also watch that the
   source slot's own next turn still resumes (`reused from` absent, or `(N reused)` with its own count).
2. **The copy runs beside the decoding windows and calls `device_sync()` per stage.** Bounded by
   `SAGUARO_SLOT_ADMIT_GAIN` (only prefixes below 16384 tokens of difference get here at all - the rest go the
   old, drained way), but a deep prefix (a 100K-token slot) is a multi-GB copy with a sync per stage. Measure
   the window stall (`the other slots decoded N rows during the read` on the admitted line is the natural
   place) and, if it matters, cap the copy or move it onto the private copy stream with `queued`.
3. **A copied conversation is now cached in two slots** until one is trimmed. Correct either way (matching is
   by tokens), but it doubles the RAM/VRAM that prefix holds and can bounce a conversation between the two
   slots turn by turn. `SAGUARO_ELASTIC_IDLE` and the pad-row rule will settle it; worth a look if the card
   test shows a slot thrash.
4. **`--session-dir`: a copied-in slot rewrites its whole file at its next save** (`turn_slot` reset, as the
   old way's copy-in does). At 230 MB per conversation that is a real write per copied admission; the
   alternative (adopting the source slot's file) needs the session dir to know one conversation lives in two
   slots, which it does not today.
5. **The rest of step 2's ladder is still unreachable beside the slots**: a *parked* conversation and a
   *session-dir file* deeper than any slot stay unread - the copy only covers slot-to-slot. It is not just an
   omission of plumbing: `conversation_snapshot_restore` / `sdir->fetch` restore into the **main** session and
   its RAM admission (#2409's `kRestoreFirstUseMib` step), while a slot's session is a differently backed
   carve; the parked `SavedConversation` is per-stage `stage_images` whose validation is against a stage's
   `ss`. Restoring into `bslot_ss[k][b]` + `slot_mtp[b]` is expressible, but untested here, and a wrong
   restore is wrong output rather than a lost optimization. The cheap part of that rung *is* covered: a slot
    that was parked by the elastic-idle rule re-enters as a slot source the moment it holds the conversation
    again, and `adm_decide` still sends anything >= `SAGUARO_SLOT_ADMIT_GAIN` deeper the old way, which fetches
    disk and parked copies as before. **Accepted as a conscious deviation** from the plan's ladder (the review
    asked for the acceptance to be recorded, finding 4); the rest of the ladder stays a separate change.
6. `SAGUARO_SLOT_ADMIT`'s `own`/`other` trace (`SAGUARO_TRACE: BGEN %d: ... another cache %lld`) now
   understates what the read gets - it reports the caches it compared, not the copy the read then made. The
   two new lines are the record of what actually happened. Said so in the code now (nit 10's comment at the
   trace line in `generate.cpp`); repeat it in the user docs if the trace is ever used for comparisons.

## Review fixes (11-28, against `REVIEW-RESULT.md`)

| finding | fix |
|---|---|
| 1 (blocker) | `93a14b575` committed the worktree's reword hunk, the tree was rebuilt (`build5.log`) and the no-op re-run confirms the binary is the committed tree; the report lines above are restated |
| 2 (medium) | open, not fixed here - the mixed-target fallback is a behaviour change in the failure path (its restatement is in the copy bullet above) |
| 3 (medium) | open, not fixed here - a second fit pass with `keep = -1` before refusing is a VRAM-policy change for the manager to weigh with the card test |
| 4 (medium) | deviation recorded as accepted (open question 5) |
| 5 (nit) | line citations re-derived at this tip (:18047, :16388, the file-table numbers), `.build4.log`/`.build5.log` listed |
| 6 (nit) | `aeba97a5b` removed `Source::self` and `pick`'s `requested` (dead: the caller excludes the requested slot) |
| 7 (nit) | fixed with finding 1 - the committed form of the branch names the reason instead of printing `failed ()` with an empty one |
| 8 (nit) | `065c2b6be` reworded `yarn_plain_skips`' doc to the checkpoint convention every caller uses |
| 9 (nit) | unchanged - the plan's step 3 scopes the unit test to the pure choice; `copy_slot_into`, the `keep` and the log clause ride the manager's card test |
| 10 (nit) | `3940d055d` added the note at the trace line itself |
