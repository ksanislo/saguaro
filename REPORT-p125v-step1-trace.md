# P125v step 1 - the admit-beside request, from arrival to the "admitted" line

Traced at this tip (463c09b26). The plan's line numbers come from its own base: they have drifted
about 55 lines lower in `engines/qfn/src/program/generate.cpp` (`adm_reused` ~17738/17918/18453 are
17801/17981/18516 here, the admitted line ~13813 is 13866).

## 1. Arrival: the server picks the slot, the engine cannot move it

`engines/qfn/serve/server.py:2292` `generate_batched`. Not alone (another slot decodes), so it goes to the
admission branch: `pick_slot(prompt)` at `:2425`, `BGEN <slot> <n>` sent at `:2481/:2490`, and the
"queued" answer (`BQ <slot> 1`) puts the request on the slot's own lines (`:2542-2560`). The server waits
for `BRA`/`BT`/`BDONE` **of the slot it named**, so the engine may refuse a BGEN (`:2523-2541`, #1994) but
can never answer on a different slot: `slot_busy`/`slot_held`/`slot_live` are all indexed by it.

Why `pick_slot` (`:2869`) handed the follow-up to a fresh slot instead of the one holding its start:

* `--batch-groups > 1` and the engine's INFO `slot_keep != 1` (`:1352-1356`) takes the branch at
  `:2882-2896`, which never compares held prefixes at all - with `SAGUARO_SLOT_ADMIT` it picks the first
  free slot *above* the busy ones of its group.
* even on the other branch the held prefix must reach `SLOT_PREFIX_MIN = 512` tokens (`:2800`, `:2897-2901`),
  and `_slot_holding` (`:2851`) needs `SLOT_KEEP_MIN_TOKENS = 16384` (`:2801`). 191 tokens of turn 1 is
  under both, so "the one used longest ago / the group with the fewest busy slots" wins: slot 4.

The server-side view of "slot 0 holds 191 tokens" does exist (`slot_held`, written at `:2641`/`:2719`) - it
is only unused on that branch.

## 2. The engine decides "beside the slots" - and it *does* see slot 0

`generate.cpp:19421/19462/19466` `adm_direct = adm_take(line)` (`:17020`) -> `adm_decide` (`:16953`).
`adm_decide` searches every source the solo path searches, and it found slot 0:

* every other slot's whole conversation and checkpoints: `:16970-16978` (`own` for the requested slot,
  `other` for the rest);
* the live main session `:16979`, the main chain's checkpoints `:16980-16981`;
* the parked conversation cache `:16982` (`conversations.best`);
* the session dir `:16986-16993` (`sdir->best_tokens`).

But it uses that only for a two-way choice - read beside the slots, or the old way (drain the groups, read
on the main path, copy the slot in at `BADM`, `:23812-23959`). The rule is
`strata::program::slot_admit_direct` (`include/strata/program/batch_read.hpp:107-111`):

```
    return gain <= 0 || other_prefix - slot_prefix < gain;
```

with `gain = SAGUARO_SLOT_ADMIT_GAIN`, default **16384** (`generate.cpp:16823-16826`). Here
`other = 191`, `own = 0`: 191 - 0 < 16384, so `direct = 1` - the read stays beside the decoding slots,
because stopping them for 191 tokens is not worth a drain. The decision is right; what is missing is the
reuse inside the read. (Only `SAGUARO_TRACE` prints `own`/`other`: `:17003-17006`.)

## 3. The admit-beside read: one source, its own slot

`adm_run` (`:18786`) / `adm_multi_run` (`:17991`) both call `adm_prepare` (`:17300`), which does
`BSlot& sl = bs[j.r.slot]` (`:17301-17302`) and then, at `:17370-17382`, the whole reuse search:

| source | consulted here | where the solo path consults it |
|---|---|---|
| the target slot's own `ids` | yes (`:17371`) | `:20335/:20341` (`idle_source`) |
| the target slot's own `checks` | yes (`:17376-17381`) | `:20346-20352` (`slot_ck`) |
| **another idle slot's `ids`/`checks`** | **no** | `:20332-20353` `slot_source`, restored at `:20632-20684` (`copy_from_slot`, `resume = slot_tokens` `:20679`) |
| a checkpoint another slot lends (`SAGUARO_SLOT_CKPT_MOVE`) | no | `:20306-20319` (`lent_slot`) |
| the live main session + its chain | no | `:20288-20299` |
| the parked cache | no | `:20398`, `:20409-20425` |
| the session dir | no (only the *outgoing* save at `:17334-17343`) | `:20391-20397` (`sdir->fetch`) |

The other two admit-beside writers do the same, from the same single slot: the fast lane `fl_take`
computes its own `resume` at `:17892-17902` (`sl.cached`/`sl.checks` only), and the multi loop's finish
takes `j.resume` (`:18516`) that `adm_prepare` set. `j.resume` becomes `sl.adm_reused`
(`:17801`, `:17981`, `:18516`) and `adm_first` prints it at `:13862-13873`:
`slot %d admitted beside the decoding slots: %lld prompt tokens (%lld reused)`. With `bs[4]` empty,
`j.resume = 0` -> the reported "210 prompt tokens (0 reused)", while the same follow-up on a one-conversation
box reuses 197 of 216 (`slot_source` -> `copy_from_slot`).

So the miss is exactly: the admit-beside path consults **only the slot it was sent to**. It skips the
`slot_source` search, the parked cache, the session dir and the live main state - and the one component that
knew better (`adm_decide`) has no channel to act on it.

## 4. Was slot 0 still cached at that moment?

Nothing between a slot's `BDONE` (which keeps it: `sl.cached = o.prompt_cache > 0 && !sl.img && !sl.tainted`,
`:14946`) and the next BGEN clears an idle slot as a matter of course. Four paths do, and the log excerpt
(40 lines, ending at 10:28:54, before the admission) cannot show the admission, so it cannot be settled from
it - but three of the four print a line, which is what a card test can grep for:

1. `:14852-14872`, inside `slot_admit_fit` (`:14844`): to back the new slot, an idle slot hands its memory
   over and **drops the conversation it kept** - `sj.cached = false`, printed
   `elastic slots: slot %d gives its memory to slot %d and drops the %zu tokens it kept`. `adm_prepare`
   calls the fit at `:17351-17368` **before** it searches for reuse at `:17370`, so an admission into slot 4
   on a card below its VRAM floor - the log's lines 11-17 are all "below its floor of 544 MiB ... given
   back" - can destroy the very slot it should have read from before it ever looks. `adm_decide`'s `other`
   was computed before that fit, so it can see a source the read then cannot.
2. `:16264-16267`: starting a pipelined group's window clears `cached` of every idle slot in that group
   ("its pad row writes its state"), with no line unless the conversation still had to be saved. Only bites
   when a busy slot shares slot 0's group (`--batch-groups` 3 puts slots 0-2 in one group; 2 does not).
3. `:19234-19266`: `SAGUARO_ELASTIC_IDLE` parks an idle slot (`BIDLE <b>`; the server then clears
   `slot_held[b]`, `serve/server.py:1444`).
4. `:20263-20267`: the #879 non-finite flush drops every idle slot's cache (`nan_flush`, which `:17370`
   also tests).

Plan of record for step 2: choose the source *before* the fit and keep the fit from dropping it, then copy.
