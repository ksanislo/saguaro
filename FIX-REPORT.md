# FIX-REPORT - bl13-hy4-bg-saves (fixes for REVIEW-RESULT.md)

Branch `saguaro/q1-bl13-hy4-bg-saves`, on top of the reviewed HEAD `ac94bf584`. Every FIX-FIRST finding and
every cheap nit/observation is addressed below: 4 fixed (each its own commit), 2 not fixed with the reason.
No GPU was run: builds only (`nice -n 19`, the targets the REPORT built), CPU-only `ctest -R hy4` (minus the
three GPU modules) after each code fix - 8/8 green every time. GPU tests are listed for the manager at the
end. Temp files and build/test logs are under `scratch/` only.

Commits (newest last):

- `01898efe6` - finding 1 (the blocking one): `state_bytes`'s swa guard
- `2e2e7aa58` - finding 2 (the nit): FEATURES.md's background-saves paragraph
- `3aff6ed6e` - finding 4 (observation): `note()` serialised
- `b9a78ba3b` - finding 6 (observation): the stdin-EOF exit path bounded

## Finding -> what changed or why not

### 1. [blocking / correctness] `state_bytes` over-counts swa layers - FIXED (`01898efe6`)

`src/hy4/hy4_model.cu:12675-12681` (`Model::state_bytes`, :12662): `add_layer` now guards the pooled keys and
the value | gate ring on `!l.swa`, exactly mirroring `save_layer`'s early return (`src/hy4/hy4_model.cu:12635`:
`if (l.swa) return put_ring(l.kv, rb, x.ring);`) - a swa layer's file section is its ring rows alone,
`(n - lo) * rb`; the ring-row term was already right. The function's comment (:12665-12670) now says so. This
is the review's one-line fix, applied verbatim.

Re-derived the arithmetic against all four writers/readers the review cites before editing: `save_layer`'s
swa early return (:12635), `state_load`'s swa branch (kv ring only, :12901-12902), the MTP block's skip
arithmetic (a swa block is `(N - lo) * rb`, :12925-12926), and the cache-layout counters (a swa layer bills
`ring * kv_rb()` and nothing else, :2160-2162, :2172-2175, :2195-2198). Non-swa layers, the MTP block (when
not swa - today's packs never mark it, `src/hy4/hy4_conv.hpp:37`), and the head ring were already exact and
are untouched; the guard also makes the function correct if a pack ever marks the MTP block swa
(`kFlagMtpSwa` exists, :12549). The error was conservative (bytes too big -> in-line path, never over the RAM
cap, never a corrupt file), so no behaviour besides the bg-vs-inline decision and the over-budget note changes.

The regression check the review asks for - `state_bytes(n)` == the capture's `cap.size()` == the in-line file
size for a model with swa layers - needs a card (`state_save` is CUDA); it is added to the manager's list
below. The 8 CPU hy4 tests do not exercise `state_bytes` (finding 3), so they cannot catch a slip here; the
build of `maya-hy4` (sm_75) is the only host-side check available, and it is clean.

### 2. [nit] FEATURES.md's background-saves paragraph stale within this diff - FIXED (`2e2e7aa58`)

`docs/FEATURES.md:566-577`: the paragraph no longer says "Which engines use it today: **QFN** only" - it now
names **QFN** (its own `SessionDir` writer, the reference) and **Hy4** (bl13: `SAGUARO_HY4_SLOT_BG_GB`, 8 GB
default, 0 off; the read-back waits the write out; a larger conversation still written in line), and DS4, IK2
and Ling keep the bl11-bl14 slot. The closing line is now "each engine adds its own setting when it adopts"
(the old "no engine setting exists yet" contradicted `docs/SETTINGS.md:281`, which this branch adds and which
is accurate). The dev-state table above the paragraph (:551-564, "Saves written in the background") is left
as it is: its header pins it to a code reading of the `saguaro/dev` base (4d9f70d28, "every cell checked in
the code; no persistence or restore branch has been merged to dev since"), so Hy4's "no" there is correct
for that base; the review flagged only the paragraph.

### 3. [observation] No direct test coverage of the new paths - NOT FIXED (cannot be, host-only)

`state_bytes`'s arithmetic, `state_save`'s sink and SlotStore's bg capture/submit/poll/wait/claim/flush live
in `src/hy4/hy4_model.cu` and `src/hy4/hy4_main.cpp`, beside the CUDA includes (`hy4_kernels.cuh`,
`hy4_model.hpp`): neither can be built or run host-only, which is the plan's own escape hatch ("if it can be
built host-only; otherwise say so in REPORT") - invoked at REPORT:47-49 and 147-151. Adding coverage would
mean extracting `state_bytes` (or SlotStore) into a host-buildable unit, a refactor the plan's steps do not
describe and the review does not ask for. What is done instead: the review's two card-batch additions
(`state_bytes` == capture == file size; the background path actually fires) are listed for the manager below -
they are the first real exercise of the bg path and would catch exactly the class of slip finding 1 was.

### 4. [observation] `note()` carries no engine-level lock - FIXED (`3aff6ed6e`)

`src/hy4/hy4_main.cpp:811-821`: `note()` takes a function-local `std::mutex` around its `fprintf(stderr)` +
`printf(stdout)` + `fflush(stdout)`, so one note's two lines are one unit against another thread's note (the
review's point: glibc's per-call stream locks keep lines untorn, but the stderr/stdout pair and the relative
order of concurrent notes were unspecified). This makes bl10's explicit contract - `say` "must be
thread-safe" (bg_writer.hpp:42-44, 107-110) - met by the wiring, not only by stdio. Deadlock-free by
construction: `note()` never calls back into BgWriter and acquires no other lock, so the order is always
BgWriter's `mu_` -> this mutex, never the reverse (the write fn itself still runs with `mu_` released,
bg_writer.hpp:345-350); the serve thread's direct `note()` calls take the mutex alone. No output content
changes.

### 5. [observation] trim can evict a fresh 'writing' capture - NOT FIXED (correct per the plan; a policy call)

The review itself grades the current behaviour "Correct per the plan" (PLAN step 3: "trim of a 'writing' slot
claims first"; the claim-first code at `src/hy4/hy4_main.cpp:876-877, 882-883` is what the plan asked for) and
REPORT:188-190 records it as open question 4. Changing it is an eviction-policy decision, not a slip fix: a
repair (skip 'writing' slots as trim candidates, and/or stop counting their RAM captures toward the folder
cap `tot` at :890) alters what the cap means while writes are in flight - a 'writing' slot's bytes are RAM
until its rename, its `.tmp` parts are on disk meanwhile, and after a fix the folder can sit over cap until
the write lands. It only bites when the folder is over its cap with a write in flight. Left as the plan
specifies; the manager can decide the policy (the review's framing - "the opposite of what you want to
evict" - is the argument for skipping fresh captures, but that is a design change beyond this review's
FIX-FIRST + nit scope).

### 6. [observation] The stdin-EOF exit path is unbounded - FIXED (`b9a78ba3b`)

`src/hy4/hy4_main.cpp:1152-1153` + `:1564`: `flush_exit()` is now idempotent (`exit_flushed`, :801) and the
serve loop's end calls it on every exit path. A broken pipe ends the loop without QUIT; before, BgWriter's
destructor then flushed the queued writes with no time bound, while the plan bounds only QUIT. Now the EOF
path gets the same bound the QUIT path has (45 s of `flush_until`, then `drop_queued` + the note), and the
destructor is left with nothing to flush but a cancelled write stopping at its next block. QUIT's own call
(:1236) has run by then, so the loop's call is a no-op there - no double log lines. Feature off
(`bg == nullptr`) returns at once, as before; the feature-OFF path stays byte-identical. The exit-budget task
that "raises the limit later" now bounds both paths with one change (the review: "flush_exit() is one call
away").

## Tests run (CPU-only; no GPU)

- Build after each code fix, `nice -n 19`, the REPORT's target set:
  `cmake --build scratch/build --target maya-hy4 hy4_conv_test hy4_plan_test hy4_populate_test hy4_ring_test
  hy4_elastic_test hy4_pstream_test hy4_snap_test hy4_tp_summer_test -j 8` - clean every time (the only
  warning is the pre-existing `hy4_model.cu:8762` lambda return, REPORT:136-138). Logs:
  `scratch/fix1_build.log`, `scratch/fix4_build.log`, `scratch/fix6_build.log`.
- `ctest --test-dir scratch/build -R hy4 -E "hy4_experts_test|hy4_kernels_test|hy4_vision_test"
  --output-on-failure` after each code fix: **8/8 passed** every time (hy4_plan_test, hy4_populate_test,
  hy4_ring_test, hy4_elastic_test, hy4_pstream_test, hy4_snap_test, hy4_conv_test, hy4_tp_summer_test;
  ~1.2 s). Logs: `scratch/fix1_ctest_hy4.log`, `scratch/fix4_ctest_hy4.log`, `scratch/fix6_ctest_hy4.log`.
  The three GPU modules are excluded because no GPU may run here (they would run where a card is visible).
- None of the 8 tests exercise `state_bytes`/the sink/SlotStore's bg path (finding 3), so the green runs are
  a regression check on the rest of hy4, not coverage of the fixes.
- Not run, per "run ONLY the test modules the plan names": `bg_writer_test`, `tools/test_settings_doc.py`
  (the plan names neither; the review's reasoning at REVIEW-RESULT.md:181-184 stands - the C++-only knob
  cannot break the read->documented test, and `bg_writer_test` is unchanged from bl10 where it was green).

## GPU tests left to the manager (none run here - no GPU)

- The three GPU hy4 modules, registered by this build but not built/run in this tree: `hy4_experts_test`,
  `hy4_kernels_test`, `hy4_vision_test` (they self-skip where no card is visible; on mangonel a card is
  visible so they would run).
- The plan's LATER MANAGER CARD BATCH (mortar or mangonel when Hy4 card tests are allowed): two alternating
  60K conversations with `HY4_SLOT_DIR`; time from GEN to first PP of the second request vs
  `SAGUARO_HY4_SLOT_BG_GB=0`; read-back. **With the review's two additions (unchanged by these fixes, and
  now the regression guard for finding 1):**
  (a) assert `state_bytes(n)` == the capture's `cap.size()` == the in-line file size for a model with swa
  layers (Hy4-Flash) - the check that would have caught finding 1;
  (b) confirm the background path actually fires with the default 8 GB knob - the engine log carries
  "saving a conversation of N tokens (X GB) in the background" / "saved ... (in the background)", not a
  silent in-line fallback (REPORT:163-168 lists the log lines to watch, including the new exit lines).
- A file-byte-identity check of the background write against the in-line one (`SAGUARO_HY4_SLOT_BG_GB=0` vs
  `8`) - the card batch's read-back arm, the one check this tree could not run (`state_save` is CUDA-only).
- New with these fixes, worth folding into the same batch: with fix 6, a QUIT exit with a write in flight
  still logs "flushing N write(s) at exit" / "flush done after X ms" (or the timeout note) exactly once -
  the loop's end call must not repeat it; and fix 4's serialised notes are observable only under concurrent
  writer-thread `say` (a refusal or a flush note landing beside a serve-thread note), which the batch's
  held-cap pressure would produce naturally.