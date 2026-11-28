# Review (local agent, round 2) - P125v admit-beside reuse - `463c09b2..b40d20492`

MERGE-WITH-NITS

Second pass over the same range after round 1 (commit `82b5a784c`) and its fix commits
(`93a14b575`, `aeba97a5b`, `065c2b6be`, `3940d055d`, `9628d36cd`, `b40d20492`). The tree is clean at
`b40d20492`; the blocker is gone and every fix it asked for is in and says what it does. One new
medium (a copy that runs before the drain this same function does two dozen lines later), and the
two mediums round 1 left open stay open with reasons that hold. Nothing blocks a merge; finding 1
should ride the manager's card test or the small drain that closes it.

## What this pass ran and read

* `git status` clean; `cmake --build scratch/build-p125v --target admit_reuse_test` -> "ninja: no
  work to do" (the binary is this tree), then the plan's module alone:
  `ctest --test-dir scratch/build-p125v -R "^admit_reuse_test$" --output-on-failure` -> Passed
  (0.01 s). One module, run by itself, per the plan.
* The whole `463c09b2..HEAD` diff (9 files, 861 insertions) read against PLAN-p125v-admit-reuse.md
  and REPORT-p125v-admit-reuse.md, and the changed regions of `engines/qfn/src/program/generate.cpp`
  read in context.

## Checklist from the brief - what holds

* Feature OFF unchanged: every new call site sits behind the slot-admit gate -
  `adm_prepare`/`adm_read`/`fl_take` only run from `adm_direct` (`engines/qfn/src/program/generate.cpp:19727-19731`,
  `slot_admit` at :13203-13234). `slot_admit_fit`'s `keep` defaults to -1 and slot indices are >= 0,
  so the two old callers (:14958, the elastic fit's own :17460) take the untouched path; the new
  `j == keep` test at :14863 can never fire without the feature. The admitted line prints `""` for
  an empty `adm_src` (:13870-13872) - the same bytes as before. `plain = yarn_adm` (:17474) is the
  same expression hoisted (:17429). `turn_slot`'s new `|| j.src_copy` rides only the copy path.
  `conversation_cache.hpp` is comment-only. BRA/BT/BDONE formats untouched; nothing in
  `engines/qfn/serve/server.py` or `serve/qfn_engine.py` is in the diff, so the extractor owed
  nothing - verified against the stat list, and the report says the same (:74-76).
* Locks: the copy chain (`conversation_checkpoint_copy`, `conversation_kv_copy`,
  `conversation_*_restore`, `device_sync`) takes no lock - the only mutex in
  `engines/qfn/src/core/conversation_snapshot.cpp:224` is function-local to `host_copy_threaded` -
  and `adm_prepare` holds none at :17489-17521. No nesting is possible, let alone a re-acquire.
* Threads and stdout: the three new lines are single whole-line `stderr` fprintfs
  (:17501-17503, :17509-17512, :17516-17518); `BRA` stays `printf`+`fflush` (:17945-17948). The
  ternary temporary in `(", reused from " + sl.adm_src).c_str()` (:13871) lives to the end of the
  fprintf - the house pattern. `adm_src` cannot go stale: all three `adm_log=true` sites
  (:17935, :18122, :18656) follow a `sl = BSlot{}` (:17919, :18106, :18640) and two set `adm_src`
  right there (:17942, :18663); the lane prints no clause by design and never copies
  (the :18047 bail routes copy-worth reads to the queued way first).
* Guards at parity with the solo rule, and stricter where the beside path needs it: solo
  `slot_source` (:20479-20500) vs `adm_deepest_slot` (:17369-17392) - text-only, kept, untainted,
  this control vector, never decoding/reading/partial, plus `!adm_queued`/`!adm_paused`. The yarn
  convention (deepest of the *checkpoints*, whole state taken outside the rule) matches every
  caller (:17475-17479, :20494, `admit_reuse.hpp:81-89`) - nit 8's doc at
  `engines/qfn/include/strata/core/conversation_cache.hpp:224-226` now says exactly that. Never a
  decoding slot, so `SAGUARO_SLOT_CKPT_MOVE` is untouched; a slot whose group started a window has
  `cached=false` at staging (:16322) and cannot be picked, so the source is never being written.
* Tests exercise the change as far as the plan scopes them (pure choice, park_policy_test shape):
  the reported 191-of-210 case, nothing held, a rewritten prefix, the tie to the lower index, the
  deeper/shallower checkpoint, `usable`, pictures, the n-token bound, incomplete stage parts, the
  three `SAGUARO_YARN_PLAIN_REUSE` cases.
* No secrets, no out-of-repo paths in the added lines; no forbidden trailers in any of the 11
  commits; scratch logs exist as the report lists them.
* Report line citations re-derived at this tip, all good: :13821, :13868, :14848/:14865, :15058,
  :16388, :17369, :17448, :17489-17521, :18047, :17942/:18663.

## Round 1's list, item by item

* 1 (blocker): fixed as demanded - `93a14b575` committed the hunk, this pass re-confirmed clean
  tree + "no work to do" + Passed, and the reworded branch (:17495-17499) names the reason.
* 5, 6, 7, 8, 10: verified in the code, not just the report (`Source::self`/`requested` are gone
  from `admit_reuse.hpp` and the test, 13 checks; the trace note is at the trace line itself,
  :17055-17058).
* 2, 3 (mediums) stay open with the stated reasons - restated below so the verdict list is
  self-contained. 4 (ladder deviation) is recorded as accepted (report open question 5). 9 stands
  as scoped by plan step 3.

## Findings

1. MEDIUM (new): the copy writes the target slot's session before the drain that protects it from
   its own group's in-flight window. `copy_slot_into` (:15058-15095, called at :17503) writes the
   target's K/V pools *and running state* (rope_level/gdn/ple/idx,
   `conversation_state.cpp:274-289`) from inside `adm_prepare` (:17489-17521) - while `sl.reading`
   is still false. The existing code knows a slot below a decoding group must not be touched until
   its group's in-flight window is done: it sets `reading` and drains at :17557-17563 ("a window of
   that group in flight may have it as a pad row"), and `persist_slot` states the same invariant
   (:16421-16425: never while pipelined groups are in flight; `light` only when nothing in flight
   writes the slot). That invariant holds for the source (staging clears `cached` at :16322, and
   pick requires `cached`), but nothing gates the target: with a layer split a window sits *between
   stages* across pump passes (:16073-16085, :16224-16232), and the :17562 `pipe_drain` itself
   pumps those pending stages - so the group's pad-row kernels for slot b run **after** the copy
   and re-write its state (:16315-16323, "its pad row writes its state"). The read then continues
   from the copied resume with `j.ck` deliberately nulled (:17505) and `resume > 0`, so neither the
   zeroing (:17724-17727) nor a checkpoint restore repairs it - silent wrong output on the reused
   prefix. Before the change this was safe precisely because every write to b's state happened on
   the reader thread *after* that drain. Conditions: `GS > 1`, pad rows live (the default -
   `SAGUARO_PIPED_MTP` off, :5913-5916, :16010), more than one stage (single-stage boxes queue a
   whole window at launch, and the copy's own `device_sync` per stage flushes it before writing -
   which is why the single-card mangonel log looks fine). Cheap closes: check the same predicate
   before the copy (`GS > 1 && pg[grp_of[b]].inflight` and the group would pad b) and `pipe_drain()`
   first as :17438 does for the save, or skip the copy in that case (one stderr line, the prompt
   reads as before). The card test should include a split-box follow-up sent to an idle slot in the
   *same group* under a decoding one.
2. MEDIUM (open, round 1 #2): a CUDA-level failure in the middle of `copy_slot_into` leaves the
   target mixed while the read goes on from its old resume. The refusals that *are* pre-write
   (`upto < 1` :15061, stage parts :15062, both ends' `checkpoint_targets`
   `conversation_state.cpp:268`, layout/validity `conversation_snapshot.cpp:428-435`) fail clean,
   but `rope_level` is written before the first copy (`conversation_state.cpp:274`), each part
   writes before the next can fail (`conversation_state.cpp:275-286`,
   `conversation_snapshot.cpp:443-451`), and the MTP stage (:15081-15093) can fail after every
   session stage has already landed; the caller then prints the failure and keeps `j.resume`/`j.ck`
   (:17515-17518), so the slot reads on over cells that are part source, part its own. The old
   `copy_from_slot`/`copy_to_slot` callers abort instead. The report states this honestly
   (:44-48) and names the fix - fall `j.resume` to 0 (and say so on the line) once any write has
   started - which is cheap and provably safe; suggest taking it before the feature is defaulted
   on rather than waiting for the card test to hit a dying GPU.
3. MEDIUM (open, round 1 #3): `keep` protects the source through `slot_admit_fit` (:14863-14864),
   so under VRAM pressure an admission that the old fit could serve by evicting the source now
   refuses with a BRE (:17460-17462) where a second fit pass with `keep=-1` would have fit. The
   report defers it to the manager's VRAM-policy call alongside the card test (:151) - accepted,
   but it belongs in the card test's checklist (fill the card, then send the follow-up).
4. NIT: the fast-lane bail-out calls `adm_deepest_slot` on every `BGEN` line the lane considers
   (:18047), comparing full held prefixes against the prompt before the cheap length check at
   :18048. Same order of work as the solo search and only on the lane's decision path, but moving
   the bail after `eligible_len`/`slot_fit` (or bailing when `resume >= n - 1`) would put the
   per-slot prefix compare behind everything cheaper. Behaviour as-is is correct.
5. NIT: round 1's drift nit is closed but fragile - the report cites ~15 line numbers inside a
   file the card-test fixes will move again; the next restatement might do better citing the
   named callables (`adm_deepest_slot`, `copy_slot_into`, the admitted line) with one anchor line
   each.

## Notes for the card test (extends the report's open question 1)

Grep for `takes <N> tokens of this conversation from idle slot` / `, reused from idle slot`, check
the source slot still resumes in place, and - per finding 1 - add one case on a layer-split box
with `--batch-groups` where the follow-up's slot sits in the same group *below* a decoding slot on
a non-`SAGUARO_PIPED_MTP` config; if finding 1 is not fixed first, watch that run's reused prefix
for garbage output, not just for the lines.
