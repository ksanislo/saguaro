# REPORT-glm-draft-batch-144 - GLM on the model host: one draft call for a step's chats

Base `saguaro/q1-int-144`, branch `saguaro/q1-glm-draft-batch-144`. Five commits, one per step of
PLAN-glm-draft-batch-144.md plus the fix the HIP check drove: `f633ff95bb` (item 1, the rule half),
`2eab54cd42` (items 1, 2 and 3, the engine half), `3b3fa9b87f` (item 4, the window rollback),
`0bb3d80c7c` (the fprintf `%s` fix the HIP check caught), and this one (the state in
docs/design/GLM-ON-HOST.md and this report). CPU build and tests, CUDA + HIP compile of the changed
files, per the plan: **no card, no engine run, no model start**. The old program's `mtpw_draft_queue` /
`mtpw_draft_rows` (src/core/glm_mtp_rows.cu:1005, :962) are never called or wrapped - they keep working
unchanged and stay the default - and `host_draft_run`'s serial chain is byte-identical until
`SAGUARO_GLM_HOST_DRAFT_BATCH` is measured on a card.

## Done (in the tree, built, CPU-tested)

### Item 1 - one engine call drafts all rows of the step, W launches (`f633ff95bb`, `2eab54cd42`)

- `src/core/glm_draft_batch.hpp` (new, pure host C++ - no CUDA, no HIP, no engine header; the
  `glm_mem_route.hpp` pattern): from a step's requests alone, which conversations draft, how many
  drafts each and which group and slot of the NextN block's draft buffers each takes, and why each one
  left out sits out. `plan_draft_batch` cuts the rows that draft into groups of `slots`, never over the
  requests (a sitting row takes no group); `draft_want` makes the same clamp the serial body makes
  (`std::min(std::clamp(max_drafts, 0, drafts), stride)`); `group_depth` / `group_steps` /
  `drafts_step` give the engine the group's shape. Two conversations never share a slot (`rows_dsa`
  reads a row's `seq` to find its runs of consecutive positions, src/core/glm_rows.cu:585).
- `src/core/glm_host.cu`'s `host_draft_batch_run` (:1194) runs the groups: a group's chain steps as
  batched rows through the NextN block - `mtp_in`, `eh_proj`, `rms_q8`, `rows_dsa`, `rows_moe`, the head
  once for all, one `argmax` a row - with one wait a step (`glmfast::wait_event`, :1384) instead of one a
  conversation a step. `host_draft_run` dispatches here after it has zeroed every request's drafts
  (:1431). The shape is the old program's `mtpw_draft_queue` / `mtpw_draft_rows`, ported onto the host's
  regions - not called, not wrapped.
- A row the plan left out takes no group; a row whose regions will not open sits out of its group without
  holding the others (one note on stderr, :1257); a group that cannot run at all fails the call with every
  request's drafts at zero (:1399-1402) - the host's loop decodes without them, which ends no answer
  (models/glm's `GlmDrafter::propose`).

### Item 2 - a call that cannot run at all: no drafts that step, never a failed request (`2eab54cd42`)

- The batch path's failure rule above: `ok == false` zeroes every `out.n[i]` and returns false with the
  reason; the caller (GlmDrafter::propose) turns a false into `Status::fail`, and the host loop decodes
  the step without drafts. A conversation that cannot draft never fails the others' request.

### Item 3 - the images' rows (glm-pictures-144's known gap 2) (`2eab54cd42`)

- `mtpw_cache_rows` gains `no_img` (include/saguaro/core/glm_model.hpp:1361, src/core/glm_mtp_rows.cu:859):
  with it set the window-cache fill reads the token's own embedding instead of the engine's image rows.
  The host's batch fill passes `glmhost::kHostDraftFillSkipsImageRows` (glm_draft_batch.hpp:42,
  glm_host.cu:1312) - the engine's image rows are seated per sequence (`seq_`, `image_row` /
  `image_row_in`) and the host has no sequences, so an interleaved text chat's empty seat cleared an image
  chat's rows before its window-cache fill read them. The old program's `mtpw_draft_queue` keeps the
  default (reads the image rows) and is unchanged, per the plan.
- The serial host chain still reads the image rows (the default, unchanged) - see Known gaps 1.

### Item 4 - a width-1 step after a partly refused window rolls every recurrent state back (`3b3fa9b87f`)

- The position mark (glm_host.cu's `HostMark`, :27) gains a third field, `win`: the first position of a
  window that ran over a conversation's recurrent states and was never committed (`-1`: none). It lives
  in the fixed part's last bytes (the 64-byte `kHostMarkBytes` region; the struct is 24 bytes, `stands_at`
  untouched).
- `host_window` writes `{magic, pos, pos}` per row and part after its tail sync (:1049-1063, gated);
  `host_win_commit`'s and `host_unbind`'s marks clear it (:1151, :336); `host_begin`'s `P.now` leaves `-1`
  (:482).
- `host_win_rollback` (:260) is the copy back: the recurrent states through the window's record (`rec_bak`,
  `host_win_issue`'s restore point), one async D2D a layer - `host_win_commit`'s copy-back without the
  replay. The rule is `glm_draft_batch.hpp`'s `win_step(batch_on, mark_win)` (:149): rollback iff the switch
  is on and `mark_win >= 0`.
- The three gated sites, every path that binds or opens a conversation: `host_bind_part` rolls back after
  `stands_at` and clears the mark's window (:288); `host_begin` reads the mark synchronously when on - an
  async read could not decide in time before the layers are queued below - and a failed read poisons the
  mark (magic 0) so `host_settle`'s `stands_at` refuses the step as a garbage async read would (:471-503);
  `host_win_issue` undoes a window at this very anchor before the bind lambda copies the states as they
  stand into `rec_bak` (:882-897).
- The shape is IK2's `hosted_rollback` (src/ik2/ik2_main.cu) and `ik2::host::window_open`
  (src/ik2/ik2_host.hpp:130), docs/design/IK2-ON-HOST.md unit 2. **Defence in depth**: no live path today
  leaves a window uncommitted while the conversation keeps being served (the host loop's window..commit is
  atomic within its turn, `W.busy` refuses a re-run, a failed step or window leaves `{magic, -1}`) - the
  rollback closes the corner cases IK2 already rolls back, and `host_begin`'s synchronous mark read is a
  cost to measure once the switch is on.

### The switch and the env rules (`2eab54cd42`)

- `SAGUARO_GLM_HOST_DRAFT_BATCH`, off by default (ref/RULES.md). Read through
  `maya::platform::env_switch_value(std::getenv("SAGUARO_GLM_HOST_DRAFT_BATCH"))` (glm_host.cu:39) so the
  lint sees the read - `tools/check_env_ban.py` and `tools/gen_env_switch_table.py` detect only
  `saguaro_env("X")` and `getenv("SAGUARO_X")`, and `maya::platform::env_switch` is neither.
- `config/env_reads_allow.txt` gains `src/core/glm_host.cu<TAB>SAGUARO_GLM_HOST_DRAFT_BATCH` (:1206,
  sorted, real TAB); `serve/env_switches.py` regenerated (1908 switches). Not read by `serve/` or
  `saguaro.py`, so no `docs/SETTINGS.md` row.
- `host_draft_alloc` books the two pinned draft buffers (`hd_cemb`, `hd_demb_h`) at `hd_slots_` rows with
  the switch on and one row with it off (:765-779), and the load line says which (:781-791).

## Verification

- **CPU** (`scratch/build`, `-DMAYA_BUILD_TESTS=ON`): `glm_draft_batch_test` **75 checks, 0 failed** (68 in
  commit 1, +1 for the fill rule in commit 2, +6 for `win_step` in commit 4). The five other GLM modules
  green one at a time: `glm_draft_test` 38/0, `glm_host_pack_test` 89/0, `glm_kvwindow_test` 39/0,
  `glm_spec_test` ok, `glm_mem_route_test` ok. `serve/test_legacy_env_warn.py` 18 tests OK
  (`/opt/llm/saguaro/.venv/bin/python` - the system `python3` has no `jinja2`);
  `tools/test_settings_doc.py` 5 tests OK.
- **Fail-before** (the plan's "one that fails without the change"): commit 1 proved it three ways in
  `scratch/fb` (the slot always 0: 9 FAIL; the text rule dropped: 1 FAIL; the groups cut over every
  request: 2 FAIL - each exit 1, the header restored 0). Commit 4 re-proved it for `win_step`: breaking
  `win_step` to always say `none` gives 2 FAIL, exit 1; the header restored from `scratch`'s copy gives 0.
- **Lints**: `tools/check_env_ban.py` "3205 reads, all in the allowlist (2348 pairs)", rc 0, no stale;
  `tools/gen_env_switch_table.py --check` rc 0.
- **CUDA**: nvcc 13.1 sm_75 (`-c` over the CUDA build's own `compile_commands.json`, never
  `-fsyntax-only` - which fails with an nvlink error): `glm_host.cu` and `glm_mtp_rows.cu` clean (commit
  2), `glm_host.cu` clean again after the fix (`0bb3d80c7c`).
- **HIP**: `tools/hip_syntax_check.py`'s own configure (ROCm 7.1 syntax toolchain
  `/data/llm/toolchains/rocm-7.1-syntax`, the pinned ggml `/data/llm/toolchains/llama.cpp-3cf03257`,
  gfx1201), then `-fsyntax-only` over **only the two changed files** - never the 668-file sweep
  (`scratch/hip_check.py` drives the tool's `prepare` / `run_configure` / `entry_command`).
  `glm_mtp_rows.cu` clean. `glm_host.cu` **failed once** - `-Wnon-pod-varargs` on the load line's groups'
  note (below) - and is clean after `0bb3d80c7c`. The headers (`glm_draft_batch.hpp`, `glm_model.hpp`) are
  covered through the two `.cu` includes.

## The fix the HIP check drove (`0bb3d80c7c`) - honest

Commit 2's `host_draft_alloc` load line passed a `std::string` to `fprintf`'s `%s`
(`batched ? ("..." + std::to_string(...) + "...") : ""` - the ternary's type is `std::string`, so the empty
branch converts too). That is undefined behaviour (a non-POD object in a variadic argument): clang's HIP
build refuses it (`-Wnon-pod-varargs`, an error), nvcc's host pass takes it silently, and the bytes of the
object are no `char*` - it could print garbage or crash on the load line whenever `host_drafts() > 0`,
**on and off the switch alike**. No card had run it (the plan's constraint), so it was never exercised.
`0bb3d80c7c` builds the note into a `std::string` and passes `c_str()` (glm_host.cu:781-792); the note says
the same words. No behaviour change beyond the fix. This is why the HIP pass matters even with no card: it
caught a real bug the CUDA pass did not.

## Exact card test commands (the manager's - one T4 first, then scale)

Placeholders: `<pack-dir>` the GLM pack folder (`--family glm` is required for a folder pack,
docs/design/GLM-ON-HOST.md's "What the host lacks" item 5), `<mtp-pack>` the MTP / NextN drafter pack
`--mtp` names.

1. Build the host with the family (CUDA; touched targets only, `-j6` max per RULES 1.4.1):

   ```sh
   cmake -S . -B scratch/build-card -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DSAGUARO_HOST_GLM=ON \
         -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
   cmake --build scratch/build-card --target saguaro-model -j6
   ```

2. The serial chain (the default) and the batched one, same chats, same seeds (one T4, then 1..16 cards):

   ```sh
   CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> \
       --mtp <mtp-pack> --draft 3 --serve
   SAGUARO_GLM_HOST_DRAFT_BATCH=1 CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model \
       --family glm --pack <pack-dir> --mtp <mtp-pack> --draft 3 --serve
   ```

   Expect: identical output with and without the switch (the batches only propose, the window verifies - the
   accepted tokens are the trunk's greedy ones either way); the load line's groups' note naming the switch
   when it is on ("one call drafts a step's conversations together, in groups of N rows
   (SAGUARO_GLM_HOST_DRAFT_BATCH)").

3. Several cards, several chats - the batching's reason to exist (`--parallel 4`, 4+ chats at once):

   ```sh
   CUDA_VISIBLE_DEVICES=0,1,2,3 ./scratch/build-card/saguaro-model --family glm --pack <pack-dir> \
       --mtp <mtp-pack> --draft 3 --parallel 4 --serve
   SAGUARO_GLM_HOST_DRAFT_BATCH=1 CUDA_VISIBLE_DEVICES=0,1,2,3 ./scratch/build-card/saguaro-model \
       --family glm --pack <pack-dir> --mtp <mtp-pack> --draft 3 --parallel 4 --serve
   ```

   Expect: identical output; a shorter draft phase per step (groups x W launches instead of R x W - the
   measurement that decides whether the switch flips on; it stays off until then).

4. Unit 4's four invariants again with the switch on (docs/design/GLM-ON-HOST.md card test 4): greedy
   drafts on == off, one seed one text, two chats drafting at once, a chat parked mid-answer resumed.

5. The pictures' known gap 2's shape with the switch on: an image chat and an interleaved text chat
   drafting together - the text chat's empty seat must not clear the image chat's rows before its
   window-cache fill reads them (the host's fill reads the token's own embedding; the old program's queue
   keeps the image rows).

## Known gaps

1. **The serial host chain still reads the image rows** (the default, unchanged): only the batch path
   passes `no_img`. The old program's `mtpw_draft_queue` keeps the default too (the plan: "keeps working
   unchanged and stays the default"). So glm-pictures-144's known gap 2 is fixed on the host's batch path
   only; the serial host path and the old program still read the image rows.
2. **The serial chain reads the draft buffers off `this` (the head) rather than the part holding the NextN
   block** (`L`): `host_draft_run`'s serial body uses bare `hd_dh` / `hd_demb` / `hd_demb_h` / `hd_catq` /
   `hd_mh` / `hd_cemb` / `hd_slots_` (glm_host.cu:1495-1538), but `host_draft_alloc` allocates them only on
   the part with `mtp_il_ >= 0` - so on a split engine with drafts the head's are null. Inherited from
   glm-draft-144, not changed here (out of scope; single-card `this == L` and it works). The new batch path
   reads them off `L` correctly.
3. **The `text[p0 + keep - 1]` read is unbounded when `keep == 1`**: both the serial body and the batch
   path's `d_tok` read `rq.text[p0 + keep - 1]`, and the planner's text rule fires only when `rec_keep > 1`
   (the cache entries read the tokens after the anchor; one kept row fills none). Latent and inherited, and
   consistent between the planner and the serial chain; unreachable under the live loop's accounting (a
   valid record's window ran over text at `p0 ..`, so `text_len >= p0 + 1 > p0`). Noted for the card.
4. **Item 4's corners**: (a) `host_win_issue` rolls back a window under way only at the exact anchor
   (`mk.win == r.pos`, :893); one at another position leaves the states as they are and the mark says so
   (`host_window`'s, or `host_settle`'s `{magic, -1}`) - unreachable from the live loop. (b) `host_begin`'s
   synchronous mark read (when on) is a per-row cost - "off until measured" includes it. (c) The rollback is
   defence in depth (above): no live path leaves a window uncommitted while the conversation is served.
5. **No card has run any of this** (the plan's constraint), and the switch stays **off** until a card
   measures it - by design ("OFF until measured"). The serial chain and the old program are the default and
   byte-identical.
6. **The `fprintf` `%s` UB** (above): present in commit 2's code, caught by the HIP check before any card
   run, fixed in `0bb3d80c7c`. Stated so the record shows the UB existed and was never exercised on a card.

## Memory booked

- `host_draft_alloc` (only when `mtp_il_ >= 0 && host_drafts_ > 0`): `hd_demb` / `hd_mh` / `hd_dh`
  (`hd_slots_` rows x `n_embd` floats, device), `hd_catq` (`hd_slots_` rows x `q2` bytes, device) - all
  unchanged by the switch. The two **pinned** buffers grow with the switch: `hd_cemb` from `1 x width x
  n_embd` to `hd_slots_ x width x n_embd` floats, `hd_demb_h` from `1 x n_embd` to `hd_slots_ x n_embd`
  floats - i.e. `(hd_slots_ - 1) x (width + 1) x n_embd x 4` bytes of extra pinned host memory, booked only
  when the switch is on (`hd_slots_ = max(1, host_rows_)`, `width = 1 + host_drafts()`, `n_embd` from the
  pack). The load line says which shape is booked (:781-791).
- `HostMark` grew from 16 to 24 bytes, inside the fixed part's existing 64-byte `kHostMarkBytes` region - no
  layout change to the fixed part, no new allocation.

## Not done (honest)

- No card ran anything (the plan's: "NO card, no model start"); the switch is off and unmeasured.
- The serial chain is unchanged (byte-identical) - by design, the default until the batch path is measured.
- The old program's `mtpw_draft_queue` / `mtpw_draft_rows` are unchanged - by design ("never called or
  wrapped").
- No end-to-end picture serving under the batch path (Known gap 1 and 5): the gap-2 fix is CPU-pinned
  (`kHostDraftFillSkipsImageRows`) and needs the card command 5 above to prove under an interleaved image
  chat.
- Known gaps 2 and 3 are inherited from glm-draft-144 and left as they are (out of this plan's scope); they
  are named so the manager sees them.

The report is added with `-f` per the branch's precedent (the plan names it a deliverable; the repo's local
exclude carries a single-file entry for it).