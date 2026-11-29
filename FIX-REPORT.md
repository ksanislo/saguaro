# FIX-REPORT - G9 merge review (manager) - FIX-FIRST 1: the keep is ONE mechanism now, P125l's, and READY says exactly what works

The review (REVIEW-RESULT.md, this branch vs dev `saguaro/qfn-first`): dev gained P125l + G2 in
`src/ik2/ik2_main.cu` since this branch started - a STOPped read keeps what it read when the conversation is
kept (`keep_n > 0`, and with a drafter only under `SAGUARO_IK2_DRAFT_SNAP`), at `read_pos` (an `int`, 0 =
nothing read, set at the two `g_cancel` checks), READY saying ` keepread` where that keep is real - while this
branch added PAUSE keeping (`read_pos` a `size_t` starting at L, a snapshot when `g_pause && read_pos > L`) and
READY `stop pause`. `git merge saguaro/qfn-first` conflicts in three places: READY's line, `read_pos`'s
declaration, and the stopped-read's keep. FIX-FIRST 1: merge dev in, reconcile into ONE keep mechanism, keep
both branches' tests passing, build saguaro-ik2 for CUDA sm_75 in a NEW dir under `scratch/` + a HIP syntax
check, no servers, no GPUs. Commit; FIX-REPORT.md.

One finding; it is fixed in the merge commit `49c26989b` (the review received: `c5583289b`). The review names
no nits. No GPU touched (none on this box), no server started, `serve/qfn_engine.py` untouched - nothing in
this round changes `engines/qfn/serve/server.py`, so the extractor had nothing to regenerate.

## FIX-FIRST 1 - merged dev and reconciled; every element the finding names

**The merge.** `git merge saguaro/qfn-first` (`49c26989b`, 494 commits): dev's serve-loop changes (P125l's
keep, G2's server word, G1's fatal trace, P124v/P125m/P125w/P125x/P125y and the rest) came in clean everywhere
but the three predicted places in `src/ik2/ik2_main.cu`; those are the reconciliation below. Dev deleted the
committed `REPORT-p125e-ik2-elastic-1.md` (reports ride untracked on dev now); that deletion rides the merge.
`REVIEW-RESULT.md` stays: this branch records its reviews the way its siblings do.

**One keep, both words, the same conditions.** The cancelled branch of the solo serve loop (now
`src/ik2/ik2_main.cu:11455-11531`) is P125l's block, verbatim in its logic, and it stands for STOP *and* PAUSE
alike: the read keeps at `read_pos` under exactly `keep_n > 0 && read_pos > 0 && (!drafter || draft_snap)`
(`:11474`) - keeping on (not `SAGUARO_IK2_KEEP=0`, KV-streaming, KV-Q4), the drafter gate through
`draft_snap_on()` (`:7573`, the one definition G2's word and this keep share). G9's PAUSE lost its separate
gates - the ungated `paused && read_pos > L` keep and the `paused` before-the-first-pass `reset()` are gone:
where the keep is off, or nothing was read, **a PAUSE takes the old rewind exactly as a STOP does**
(`:11496-11519`, P125l's rollback-to-the-latest-snapshot-else-reset); `paused` (`g_pause`, read before DONE)
only tells the engine log which word was said (`:11492`, `:11499`). P125l's `read_kept` machinery (the
different-conversation leg parks the kept read instead of rolling over its rows) now guards the cut made under
either word, which is the safe direction: a paused read parked whole beats a paused read overwritten. The a4
give-back comment at the cancelled DONE now names both words (`:11523-11527`).

**One snapshot rule.** P125l's: hist/sig up to `read_pos`, `last` cleared, and ONE snapshot at `read_pos` -
reusing the segment's own snapshot where one already stands there (the `have` test, `:11483-11484`), taking the
`park_active`-shaped save otherwise. G9's block always minted a new snapshot; that second rule is gone.

**One `read_pos` type and meaning - P125l's `int`, and why** (`:11371-11380`): `int read_pos = 0`, caught at
the two `g_cancel` checks (`:11403`, `:11424`), 0 = nothing of this prompt was read. `int` because
`snaps[].pos` is an `int` and the keep's snapshot rule compares against it; caught at the checks because
there the loop's `p0` *is* the end of the last pass run, so one place says what "read so far" means. G9's
`size_t read_pos = L` written after every pass held the same number at the decision point - it just had three
writers instead of two, and an L-relative meaning that could not say "nothing read" when the request reused a
prefix (`L > 0`): `read_pos > 0` is the honest test, and it keeps P125l's reviewed behaviour at the first-pass
cut (a keep at `L` where the conversation already stood, or the rewind when nothing matched).

**READY says exactly what works** (`:10588-10603`): solo `READY <ctx> stop pause [ keepread]` - `pause`
because the PAUSE wire is real on this line (answer live at the token reached, always; the read behind the
keep's conditions), `keepread` printed only under P125l's conditions, `keep_n > 0 && (!drafter ||
draft_snap_on())` - the same gate the keep applies, so the word cannot promise more than the code does.
--parallel `READY <ctx> stop pause multi=<n>` and **no** `keepread`, as dev's line said: what each path keeps
is said in the READY comment and the act loop's (`:10966-10979`) - a multi PAUSE keeps a READER's rows at its
last finished pass plus a slot-tagged snapshot (`:10981-10995`) and a WRITER's conversation live at the token
reached, while a plain STOP still `slot_reset`s a stopped reader, prompt and all (`:10997`); the server cuts a
multi read on `can_pause` + `multi` (`Service._sliced`), never on `keepread`, so the multi keep rides the
`pause` word alone. serve/server.py (dev's G2 text, unmodified by this round) reads it correctly: solo with
`keepread` -> `keeps_stopped_read` by the word; solo without it (keep off) -> dev's existing ik2 fallback line,
unchanged behaviour; multi -> `can_pause` carries it, G9's tested driver case.

**Both branches' tests pass, one at a time.** `ik2_plan_test`: **ok** (the merge left `ik2_plan.hpp` /
`ik2_plan_test.cpp` untouched; ninja confirmed the binary current). `ik2_cpu_test`: **ok** (built fresh; pure
host, no GPU). `serve.test_priority`: **86 ok** - dev's `test_the_three_engines_print_the_word_the_driver_reads`
pinned the pre-merge READY strings and was the merge's only real test conflict by behaviour: its two ik2 lines
now pin `stop pause multi=` and `stop pause%s` (the mm3 / hy4 lines and the gate line unchanged); G9's
`test_the_pause_word_gives_the_cut_and_the_keep` and dev's keepread cases stand untouched. `serve.test_server`:
**197 ok**.

**The build and the HIP check.** saguaro-ik2 for CUDA sm_75 (CUDA 13.1) in the NEW dir
`scratch/build-g9-merge`: 49/49, only the two pre-existing `#177-D` warnings out of `ik2_main.cu`
(`Shards::num`, `g_apu`) - clean. The HIP side has no ROCm on this box (the P125 rounds' standing note), so the
stub syntax check was redone against the reconciled code: `scratch/g9-hip-check/pause_wire_hip.cpp` block 4
rewritten to the merged branch (the `keep_n`/`read_pos`/`draft_snap` gate, the `have` snapshot rule, the shared
rewind) and `g++ -std=c++20 -Wall -DMAYA_USE_HIP -fsyntax-only` passes. The new code is host-only - no `cuda*`
/ `hip*` call is added or changed - so a real ROCm compile of the engine still waits for the card box.

**No servers, no GPUs**: nothing in this round starts a server or touches a card.

## What a card test must now check (unchanged bars, plus the reconciliation)

* solo READY with keeping on says `stop pause keepread`; with `SAGUARO_IK2_KEEP=0` or a drafter without
  `SAGUARO_IK2_DRAFT_SNAP` it says `stop pause` and a cut read REWINDS (no kept rows, either word);
* a PAUSEd read mid-prompt reports `cached = read_pos` on the resuming request's PP/DONE and answers
  identically to the unpause run - and so does a plain **STOP** at the same boundary now (P125l's keep, shared;
  G9's "plain STOP rewinds as ever" from its report is superseded by this merge);
* a paused read that a DIFFERENT conversation arrives for is parked whole (the `read_kept` leg), not overwritten;
* multi `stop pause multi=`: PAUSE keeps the read (the resume's reused figure = its paused position), a plain
  STOP still drops the whole read; answers keep on both words;
* with no pause and no stop, everything is byte for byte as before this branch.
