# REPORT - evict-skip-other (1.3.5)

QFN's evict-skip-saved at every other engine's seam. Base: saguaro/dev @ ec20e9978, branch
saguaro/q1-evict-skip-other. Plan: ./PLAN-evict-skip-other.md (two lines). No GPU was run on this
box (no CUDA/HIP test binaries, no engine, no nvidia-smi); the card proof is the manager's
(scratch/evict-skip-other/run.sh, step 4).

## The problem (from the plan)

"port QFN's evict-skip-saved ('already saved at the same length' - identity + length) to every
other engine with idle eviction / park-to-disk; never a synchronous whole-file write on the
serving loop for an unchanged conversation". QFN's own fix lives on saguaro/q1-int-135d
(SessionDir::already_saved + turn_in_flight, checked in persist_slot before any capture or
write) - out of scope here; this task audits the other engines' save paths and ports the check
where the folder is not already consulted.

## The audit (every engine with a conversation save path)

Full notes with file:line in scratch/evict-skip-other/audit.md (untracked scratch evidence):

| engine | save path | check today | action |
|---|---|---|---|
| QFN | persist_slot | already_saved + turn_in_flight (q1-int-135d) | out of scope |
| GLM | slot_put (src/program/generate.cpp:1759) | snap_in_slot (:1761) | exact-match check added (step 3) |
| DS4 | slot_put -> Model::slot_save (ds4_main.cpp:1325, ds4_model.cu:12159) | slot_held refusal "it is already set aside" (ds4_model.cu:12160, flag :1876) | none - verified |
| MM3 | SlotStore::save (mm3_main.cpp:750; every caller - eviction :1047, QUIT :987, --parallel :1833/:2040 - goes through it) | prefix check vs slots + parks (:752-758), writing parks counted | none - verified |
| Hy4 | SlotStore::save (hy4_main.cpp:1010; displace :1357, QUIT :1289) | would_save prefix check (:1004); load() keeps the entry so it stays effective | none - verified |
| IK2 | park_active (ik2_main.cu:14929) / slot_to_conv (:15481 -> save_now) / trim_parked / save_all (ik2_convs.hpp) | dirty flag only (partial): a fresh Conv (dirty=true) bypasses it | already_saved + wiring (step 1) |
| Ling | push_snap (ling_main.cu:1273) | RAM-cache dedup only (:1277-1279); the folder is not checked on the main path (the exit save does check, :1245) | folder check added (step 2) |

The Metal builds (src/metal, src/ik2/metal) have no conversation slot/park save on this base -
nothing to do there.

## What changed

### Step 1 - IK2 (d361b4613)

- `src/ik2/ik2_convs.hpp`: new `Table::already_saved(hist, sig, Conv* head = nullptr)` - folder
  off: false; a BgWriter job of exactly that key queued/writing: true (let it land - QFN's
  turn_in_flight); else the file's head is read (`read_conv(..., head=true)`) and hist + sig
  compared. The file NAME is the tokens' FNV-1a hash only (conv-<hash>.ik2c) - the picture hashes
  are NOT in the name - so the head read confirms identity + pictures + format and the skip never
  stands on a name collision's file.
- Wired into the three table seams: `trim_parked` (after the `!cv.dirty` branch: sets
  cv.file/dirty=false, `went_to_folder(cv, false)`, says "a conversation of N tokens is already
  saved at its length: no write"), `save_all` (marks cv.file/dirty=false then continues - the
  conversation is not tallied as dropped), `save_now` (before `room_for` - which would drop other
  conversations' files to make room for a file that already exists; head.file = conv_path).
- `src/ik2/ik2_main.cu`: `park_active` and `slot_to_conv` check `tbl.already_saved(...)` BEFORE
  the capture (the D2H copy and the whole-file write both run for nothing without it). The skip
  path re-adds the file's head to the table (a whole unpark ERASES the entry - the file stays),
  resets the snaps ring (`snaps.assign(n_snaps, Snap{}); snap_next = 0;`) and clears `act_file`,
  so a request continuing the conversation reads it back as any saved one's.
- `tests/ik2_convs_test.cpp`: block 10 (the decision table: no folder / different hist / different
  sig / writing job / file stands) and block 11 (the observable skip - a payload marker the engine
  would never write proves the file bytes are untouched; a grown conversation IS written).

### Step 2 - Ling (70da54e4f)

- `src/ling/ling_restore.hpp`: new `restore_point_path(dir, key)` - one definition of the .lingrp
  name (save_restore_file's own computation, refactored onto it).
- `src/ling/ling_main.cu`: `push_snap` - after the capture (the RAM entry is still wanted: the
  read path joins RAM points only, so an evicted point pushed again is worth keeping in the cache
  even though its file stands), before the write: the point's file exists (its name hashes model
  key + tokens + pictures - identity mixed in) or a write of that key is queued/running in the
  BgWriter -> skip the write, say "ling restore: a point of N tokens is already saved at its
  length: no write", keep the RAM-cache add. This is the plan's "never a synchronous whole-file
  write on the serving loop" site: SAGUARO_LING_RESTORE_BG=0 writes synchronously on the serve
  thread, and the exit save's own folder check (:1245 "on disk already") now has its main-path
  twin. The exit path (`exit_save_snaps`) uses the helper too.
- `tests/ling_unit_test.cpp`: `test_restore_point_saved_decision` (registered in main(); the
  helper's name computation + the decision it feeds).

### Step 3 - GLM (6de600156)

- `src/program/generate.cpp`: `slot_put` - an exact-match check before the supersede loop: a slot
  whose img and tokens equal the model's state (snap_img_hash / snap_tokens) is kept - its clock
  refreshed, `snap_in_slot = true`, `model.kv_pinned_release()` when the caller detaches - and
  noted "a N-token conversation%s is already saved at its length: no write"; no supersede, no
  write. The state is a function of the tokens, so the slot IS it.
- Why snap_in_slot alone does not cover it: `slot_take` takes only strictly SHORTER slots
  (:1898 `t.size() < prompt.size()`), so a prompt exactly equal to a slot is read from token 0
  with the flag false - and if nothing is generated before the next conversation arrives, the
  supersede loop drops the identical slot (:1764-1768) and rewrites the same bytes (synchronously
  on the serve thread when SAGUARO_GLM_SLOT_FAST is off). QFN's already_saved at this engine's
  seam: identity + length.
- No unit-test seam exists: slot_put is a lambda inside run_request (the slot table is not
  reachable from a test); `glm_slot_writer_test` covers only the background queue. The card
  script's ROUNDTRIP scenario (step 4) is the proof.

### Step 4 - the card script (50a310ad2)

`scratch/evict-skip-other/run.sh` (force-added past the gitignore, mode 755 - the house way
kvp-ds4/kvp-mm3 set): `run.sh glm|ik2|ling EXE [ENGINE_ARGS...]`, the engine's own stdin/stdout
protocol (no server, no ports), scenario folders fresh under out/, stderr to out/<engine>.log.
Each scenario is traced through the code and deterministic:

- **glm**: the same 2048-token prompt three times, `SAGUARO_GLM_SLOT_ROUNDTRIP=1` (the engine's
  own test hook - on every restore the conversation is put and taken back through the slot table,
  with snap_in_slot forced false), `SAGUARO_GLM_CKPTS=0` (reuse comes from the snapshot, so the
  ROUNDTRIP branch runs), `SAGUARO_GLM_SLOTS=2`, `SAGUARO_GLM_SLOT_MIN=64`. Request 2's put
  writes the first slot file; request 3's put must find the equal slot in the list (slot_take
  never removes it): the skip line, the file untouched - without the check the supersede loop
  rewrites it.
- **ik2**: `SAGUARO_IK2_KEEP=1` (one kept conversation, the next switch trims). Conversation A =
  a 2048-token prompt plus the engine's own answer (read back from its T lines) is parked and
  trimmed to the folder; the whole conversation is sent back with `max_new=0` (the engine reads
  it - fork=false because the end snapshot's point covers the full length - and generates
  nothing: its whole history back in the cache); the next switch parks it again: the skip line,
  and conv-<fnv1a(A)>.ik2c - the driver computes the FNV-1a name - untouched.
- **ling**: 26 distinct 100-token prompts push 52 points into the rolling RAM cache (count-capped
  at max_snaps <= 24 - the budget is measured from the host's free RAM, not settable), so the
  first prompt's point is evicted from the cache while its file stands in the restore folder;
  sending that prompt again reaches the folder's own check: the skip line, every baseline file
  untouched (the exit save's new files - the answers' points - are expected, and skipped where
  the folder already holds them).

The verdict per engine: every request answered (a DONE each), the skip line present, nothing
already on disk rewritten (size + mtime identical; for glm/ik2 no file may appear or go). Exit
0 pass, 1 fail, 2 setup, 3 inapplicable (the feature off on this host - see below). bash -n
clean, the embedded driver py_compile clean. Never run off a card (this worktree has no GPU and
ran none).

## Files changed

- src/ik2/ik2_convs.hpp, src/ik2/ik2_main.cu, tests/ik2_convs_test.cpp (step 1)
- src/ling/ling_restore.hpp, src/ling/ling_main.cu, tests/ling_unit_test.cpp (step 2)
- src/program/generate.cpp (step 3)
- scratch/evict-skip-other/run.sh (step 4, force-added)

## Tests run and their results (all CPU-only, no GPU)

- `ik2_convs_test` (scratch/build-evict-skip, cmake -DMAYA_BUILD_TESTS=ON): built and run under
  `nice -n 19` -> "ik2_convs_test: ok" (re-run for this report after all four commits).
- `ling_unit_test` (scratch/build-evict-skip-cuda, CUDACXX=/usr/local/cuda/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75): built and run with TMPDIR under scratch -> "ALL ling_unit_test
  PASSED" (re-run for this report).
- Compile gates (object-only, `make -f CMakeFiles/<target>.dir/build.make <src>.o`):
  ik2_main.cu.o rc=0 (the 6 `#177-D` unused-symbol warnings at lines 229/2015/4016/4024/4095/7097
  are pre-existing); ling_main.cu.o rc=0, zero warnings; generate.cpp.o rc=0 (the three
  `-Wmissing-field-initializers` warnings at lines 1634/1804/1872 are the pre-existing Slot
  initializer lists - base 1634/1785/1853).
- run.sh: bash -n clean; the embedded drive.py py_compile clean.

## GPU tests left to the manager (none run here)

- `scratch/evict-skip-other/run.sh glm <EXE> <GLM_ARGS...>` - on a single-GPU config (the slots
  need model.fast(): a multi-GPU split turns them off and the script reports inapplicable, exit
  3; SAGUARO_GLM_NO_REUSE would too). GLM's args as its card config's "args", no slot env of the
  manager's own (the run sets it).
- `scratch/evict-skip-other/run.sh ik2 <EXE> <IK2_ARGS...>` - with conversation keeping on (the
  default; KV-streaming / KV-Q4 configs turn it off -> exit 3).
- `scratch/evict-skip-other/run.sh ling <EXE> <LING_ARGS...>` - on a host whose free RAM after
  model load measures a snapshot headroom (max_snaps > 0; else no point files -> exit 3).
- Beforehand: a CLAIM in /tmp/gpu-status, the production service stopped (start it again after).
- The engines' normal serving regression rides along: every scenario's requests must all answer
  (a DONE each) - a refused or unanswered request fails the run.

## Open questions / notes

- GLM, a different failure class (NOT fixed - needs a design call, noted for the manager): a slot
  can be dropped by slot_room's LRU (generate.cpp:1725-1750) while some context's snap_in_slot
  still refers to it (the flag names no slot); that context's later slot_put then skips a save the
  folder no longer holds. A missed save, not a redundant write - out of this plan's scope.
- IK2's file name is the tokens' hash only; the picture hashes ride in the head, which the check
  reads - so same tokens with different pictures never skip on a collision (the head's sig differs
  -> no skip -> the write stands). Ling's point name hashes the model key in too.
- Ling's RAM-cache dedup (push_snap's first lines) stays the first line of defence; the folder
  check is the second, for the point the cache evicted. The card scenario evicts via the count
  cap (52 pushes over a <= 24-deep deque) - the RAM budget is not settable, so the count cap is
  the only deterministic lever.
- The card script's scenarios are traced through the code (the ROUNDTRIP hook, max_new=0's
  read-then-done path, the fork=false whole unpark, the count-capped deque) but have never run
  off a card - the manager's run is the first live execution; an inapplicable host reports exit 3
  rather than failing.

## Commits (named paths, no attribution lines)

- d361b4613 evict-skip-other step 1 (IK2): the already-saved skip - a conversation the folder
  holds exactly is not recaptured nor rewritten
- 70da54e4f evict-skip-other step 2 (Ling): the restore folder's already-saved skip - a point the
  folder holds exactly is not written again, on the serve thread or the writer's
- 6de600156 evict-skip-other step 3 (GLM): slot_put's already-saved check completed - a slot
  holding exactly the conversation's state is kept, not superseded and rewritten
- 50a310ad2 evict-skip-other step 4: the card script for the manager -
  scratch/evict-skip-other/run.sh
- (this report, force-added past .git/info/exclude - the house precedent; the plan's "never commit
  REPORT/PLAN files" yields to the run brief's "write and commit REPORT-evict-skip-other.md")