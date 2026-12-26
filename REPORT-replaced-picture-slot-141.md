# REPORT-replaced-picture-slot-141

## Cause
A slot's conversation was saved before being overwritten only when the incoming request did not
*continue it by tokens*: `engines/qfn/src/program/generate.cpp:20879` (admission, "another conversation
takes the slot") gated on `!slot_ids_continue(next, sl.ids)`, and `persist_slot`
(`generate.cpp:19259`) re-checked the same via `slot_persist_wanted`
(`engines/qfn/include/saguaro_qfn/program/slot_persist.hpp`), also tokens only. The slot's picture
identity is kept: `BSlot::img` plus `BSlot::imgs` (its `ImgKey` = `{start, hash}` list,
`generate.cpp:14952-14955`), and every reuse path already compares it with
`admit_pics::state_matches` / `slot_candidate` (`generate.cpp:20796-20799`, #36/#2228). But the save
decision did not: two chats with the same placeholder tokens and a different picture looked the same,
so the old one was overwritten with no save.

## Fix
- `slot_persist.hpp`: `slot_persist_wanted` now takes the held and incoming pictures' keys and
  treats a request (or one of `others`) as continuing the held conversation only when the tokens
  continue **and** `admit_pics::state_matches(held_imgs, cand_imgs, held.size())` - the pictures'
  keys below the held length are the same keys at the same places. No new hash of whole files; the
  existing helper does the compare. A picture starting past the shared prefix is not below it, so a
  text continuation that adds a picture later still counts as continuing. Text-only chats hold no
  keys on either side: `state_matches({}, {}, L)` is true, exactly as before.
- `generate.cpp`: `persist_slot` gained a trailing `next_imgs` parameter (default none); the
  admission passes `&j.imgs`, and the 20879 gate now reads
  `!(slot_ids_continue(next, sl.ids) && own_pics(sl.imgs, sl.ids.size()))` (`own_pics` is the
  existing `state_matches` wrapper at 20797). `others` in `persist_slot` now carry each slot's imgs
  too, so a picture-holding slot's tokens can no longer suppress its save by another slot sharing
  them. The `from_this` checkpoint path (20876-20878) is unchanged: a checkpoint's own pictures are
  already checked by `own_pics` at 20875.

## Test
`engines/qfn/src/program/slot_persist_test.cpp` (CPU, no device): same tokens + same picture = no
save; same tokens + other picture (next, or `others`) = save; text chat replacing a picture
conversation = save; picture below the held end on a text-held slot = save; picture past the shared
prefix = no save; all pre-existing token-only cases kept, passing empty keys on both sides.

Verified failing without the fix: with the picture compares temporarily reduced to the old
token-only form, 5 of the new checks fail (lines 53, 54, 55, 57, 62); restored, all pass.

## Suites run
- `slot_persist_test` (g++, -I engines/qfn/include): ok.
- `admit_pics_test` (regression, untouched code path): 28 checks, ok.
- HIP syntax check: `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`: clean -
  `engines/qfn 270 of 270, ggml 56 of 56, models/ 44 of 44, runtime/ 20 of 20, scratch 6 of 6,
  src/ 193 of 193, tests/ 75 of 75, tools/ 2 of 2, app 2 of 2` for gfx1201. (The first sweep run
  caught the call site missing `next_imgs`; fixed in the follow-up commit, then clean.)
- No GPU run: none needed - a pure host-side decision change; no new buffer, no kernel, no switch
  (it corrects an existing decision, not a new feature), so nothing to measure and no KL check.

## GPU tests left to the manager
- None new. The card run a manager may want, if any: two chats with the same-size pictures but
  different files, `--session-dir` on, chat A's follow-up sent to a slot holding A - A's file must
  survive (the old one is not overwritten), then A resumes from its file. No bit-identity expectation
  beyond that; text-only slot behaviour is bit-identical to before by construction (empty keys).

## Decisions / open questions
- The plan's lines 20882/20885 shifted to 20879/20885 on this branch; found by what it does, as
  told.
- `include/saguaro/program/slot_persist.hpp` (the Maya/ik2 port, templated token type) was left
  token-only: the plan names `engines/qfn`, and ik2's `--parallel` has no pictures to compare. Noted
  in case a later job ports it.
- `slot_persist_wanted`'s signature changed (7 args); its only users are `persist_slot` and the
  qfn test, both updated. `read_beat.hpp` uses only `slot_ids_continue`, untouched.

## Commits
- 0b84c021ec QFN: a replaced picture slot saves its conversation when the picture key differs
- 41ed08e54a QFN: slot_persist_test covers a replaced picture with the same tokens
- 70bfc07f8f QFN: pass the incoming request's picture keys to persist_slot
