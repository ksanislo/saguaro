# P125v - a follow-up admitted beside the decoding slots reuses its conversation (Saguaro 1.2.5)

Commits: `b472aee4a` (step 1, the trace), `d300182f6` (step 2, the fix), `91f4ee06e` (step 3, the log line,
the unit test, the sm_75 build). Worktree `saguaro-q1-p125v-admit-reuse`, base `463c09b26`.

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
  (`SAGUARO_YARN_PLAIN_REUSE`); the deepest wins, a tie goes to the requested slot, then the lower index.
  The guards (`usable`) are the caller's, exactly the request path's: idle (not decoding - its windows write
  its cells; not being read - a read writes it; not holding a read that gave way there), kept, untainted
  (#879), no pictures, read with this control vector, and a text prompt.
* **The copy** - `copy_slot_into` (`generate.cpp:15058`): `copy_from_slot`'s slot-to-slot reading. Per stage
  `conversation_checkpoint_copy` of the source's running state (it carries `rope_level`, as save+restore do)
  or `conversation_checkpoint_restore` of the checkpoint the prompt stops at, then `conversation_kv_copy` of
  every QSA state to `upto`, then the slot drafter's K/V. The target is fitted for `n+1` cells first, and
  every one of those calls refuses a destination not backed for `upto`, a foreign layout, or a differently
  carved session - a copy that cannot be done fails and the prompt reads from where the slot stands, as
  before (one stderr line with the reason, no `BRE`).
* **The fit must not eat the source** - the source is chosen *before* the room is made
  (`generate.cpp:17444`) and handed to `slot_admit_fit` as its new `keep`: the loop that gives an idle slot's
  memory to the new slot used to clear the very conversation the read is about to copy, and the mangonel log
  is all "below its floor of 544 MiB ... given back". It is asked again after the fit, because the RAM
  give-way inside `qsa_host_grow` is not the caller's to guard.
* **The fast lane** (`SAGUARO_FAST_LANE`) hands such an admission to the queued way (`:18036`) instead of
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
| `engines/qfn/include/strata/program/admit_reuse.hpp` | new (105 lines): the pure source choice (`Slot`, `Checkpoint`, `Source`, `is_prefix`, `pick`) |
| `engines/qfn/src/program/generate.cpp` | `adm_deepest_slot` (:17365), the choice before the fit + `slot_admit_fit`'s `keep` (:17444/:14848/:14865), `copy_slot_into` (:15058), the copy in `adm_prepare` (:17480-17513), the fast-lane bail-out (:18036), `AdmJob::src_note/src_copy`, `BSlot::adm_src` (:13821), the admitted line (:13866-13873), `adm_src` in both finish paths (:17934/:18655), `turn_slot` reset on a copy-in |
| `engines/qfn/src/program/admit_reuse_test.cpp` | new (148 lines, 15 checks) |
| `engines/qfn/CMakeLists.txt` | `admit_reuse_test` target + `add_test`, next to `slot_idle_test` |
| `REPORT-p125v-step1-trace.md`, this file | the trace and this report |

`engines/qfn/serve/server.py` and `serve/qfn_engine.py` are **unchanged**: the fix is entirely engine-side, so
`tools/saguaro/extract_qfn_engine.py` had nothing to extract. No CHANGELOG entry (1.2.5 has no section yet;
the sibling P125q/P125s reports left the same item open).

## Tests run (one at a time, as the plan names them)

* `ctest -R "^admit_reuse_test$" --output-on-failure` in `scratch/build-p125v` - **Passed** (0.03 s;
  the binary prints `admit_reuse_test: 15 checks`). Cases: the reported case (191 of a 210-token follow-up in
  slot 0, BGEN to empty slot 4), nothing held, a slot whose tokens are not the prompt's start, the requested
  slot's own state marked `self`, a tie to the requested slot then to the lower index, a checkpoint deeper
  than a slot's whole conversation (with its index) and one shallower, `usable` false, a picture prompt, a
  source of `n` tokens refused, a picture checkpoint and one missing a stage's part, and the three
  `SAGUARO_YARN_PLAIN_REUSE` cases (its env pinned before the first `yarn_plain_skips`).
* `g++ -fsyntax-only` on `generate.cpp` with the build's **own** flags (the command from
  `ninja -t commands`) - 0 errors; one warning, the pre-existing unused `w` (`:16385`, the same single
  warning the P125s report records at its :16236). The same check was run on **step 2's committed content**
  (`git show :...generate.cpp`) to keep that commit buildable on its own.
* Full build, the plan's new dir `scratch/build-p125v`, `tools/qfn/build.sh`'s options (Release,
  `-DCMAKE_CUDA_ARCHITECTURES=75`, `/usr/local/cuda-13.1/bin/nvcc`, `STRATA_ISA_FLOOR=avx`,
  `QFN_GGML_DIR=../strata-main/third_party/llama.cpp`, MMQ tab as the script sets it):
  `strata strata_kq strata_kq_tab admit_reuse_test` -> `scratch/build-p125v/saguaro-qfn`,
  `libstrata_kq.so`, `libstrata_kq_tab.so` linked; the re-run says **"ninja: no work to do"**, so the binary
  is this tree. Logs: `scratch/build-p125v.cmake.log`, `.build.log`, `.build2.log`, `.build3.log`.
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
   disk and parked copies as before.
6. `SAGUARO_SLOT_ADMIT`'s `own`/`other` trace (`SAGUARO_TRACE: BGEN %d: ... another cache %lld`) now
   understates what the read gets - it reports the caches it compared, not the copy the read then made. The
   two new lines are the record of what actually happened; say so in the docs if the trace is used for
   comparisons.
