# REVIEW-RESULT - bl13-hy4-bg-saves (re-review, round 2)

**Verdict: MERGE** - round 1's one blocking finding (`state_bytes` over-counted sliding-window layers) is fixed
verbatim as the review prescribed and independently re-verified against all three independent describers of the
file format; the nit (FEATURES.md) and observations 4 and 6 are fixed with sound implementations (note()'s pair
is now one unit under a mutex whose only lock order is BgWriter's `mu_` -> note-mu; every serve() exit path gets
the bounded flush, QUIT's call a no-op at the loop's end); observations 3 and 5 are left open with reasons that
check out - the plan's own host-only escape hatch for the CUDA-only paths (compensated by two card-batch checks
now on the manager's list) and the plan's own "trim of a 'writing' slot claims first" (an eviction-policy call,
documented, biting only when the folder is over cap with a write in flight). The feature-OFF path is re-verified
byte-identical at the new HEAD, no new issue is found in the fix round (it touched only the four files it
declares), and the plan's CPU hy4 modules are 8/8 green at HEAD. No GPU was run.

Reviewed `git diff bdd2d2c8363b1d1246ca79e7b3d16f0bff3525fa..HEAD` (base saguaro/dev bdd2d2c83 -> HEAD
058ab0821: merge 0d9023f9a of bl10, 082bcf6a4 step 1, c5905cc08 steps 2-4, 038163826 step 5, ac94bf584 REPORT,
then the fix round 01898efe6 / 2e2e7aa58 / 3aff6ed6e / b9a78ba3b / 058ab0821 FIX-REPORT) against
PLAN-bl13-hy4-bg-saves.md, REPORT-bl13-hy4-bg-saves.md, FIX-REPORT.md and round 1's REVIEW-RESULT.md. Read-only:
no code edited; this file is the only write. The build in scratch/build is current with HEAD (`ninja -n` ->
"no work to do" for all nine targets; CMakeCache Release, MAYA_ENABLE_CUDA=ON, sm_75 - the REPORT's
configuration). CPU tests re-run green (below). No GPU was run.

## Round 1 findings -> this round's verification

### 1. [blocking, round 1] `state_bytes` over-counted swa layers - FIXED (01898efe6), verified

`add_layer`'s pooled-keys and value|gate-ring terms are now guarded on `!l.swa`
(src/hy4/hy4_model.cu:12677-12680), exactly mirroring `save_layer`'s early return
(src/hy4/hy4_model.cu:12635: `if (l.swa) return put_ring(l.kv, rb, x.ring);`) - a swa layer's file section is
its ring rows alone, `(n - lo) * rb` (the ring term at src/hy4/hy4_model.cu:12676 was already right and is
untouched). This is the round 1 review's one-line fix, applied verbatim. Re-derived independently against the
three describers round 1 cited, all at current line numbers:

- `state_load` reads a swa layer's kv ring only - src/hy4/hy4_model.cu:12904-12905.
- The MTP block's skip arithmetic bills a swa block `(N - lo) * rb` and a non-swa block
  `N*rb + (N/KP)*D*pb + (N-lo)*2*D*pb` - src/hy4/hy4_model.cu:12928-12929.
- The per-layer shape matches `save_layer` branch by branch: non-swa = `n*rb` (the gathered stream's valid +
  zero span, the MTP mark + zero span, or the plain rows - the mark cuts neither total, :12596-12639) +
  `pool_n` (:12582, :12640) + `(n - lo) * 2 * D * pb` (:12641); the head ring `(n - lo) * n_embd * 4`
  (:12659 vs :12685); the header `8 + sizeof(int64_t) * kHeaderWords` (:12551 vs :12674, kHeaderWords = 5,
  hy4_conv.hpp:32); the same `lo` (:12545 vs :12671) and the same `x.tp > 1 ? x.TL[0] : x.L` (:12643 vs
  :12682).

The MTP block rides the same `add_layer` (src/hy4/hy4_model.cu:12684), so the guard also makes the function
correct if a pack ever marks it swa (`kFlagMtpSwa` exists, :12549; today's packs do not, REPORT:44-46).
`state_bytes` is pure - `kv_rb()`/`pool_b()` are const (src/hy4/hy4_model.cu:1728 and beside it),
`conv::save_lo` an inline free function (hy4_conv.hpp:45) - and its one caller (src/hy4/hy4_main.cpp:979) uses
the result only for the bg-vs-inline decision and the over-budget note, so the fix changes nothing else. The
regression check that would have caught the slip - `state_bytes(n)` == the capture's size == the in-line file
size for a model with swa layers - is CUDA-only and is on the manager's card list below.

### 2. [nit, round 1] FEATURES.md's background-saves paragraph stale within this diff - FIXED (2e2e7aa58), verified

docs/FEATURES.md:572-577 now names **QFN** (its own `SessionDir` writer, the reference) and **Hy4** (bl13:
`SAGUARO_HY4_SLOT_BG_GB`, 8 GB default, 0 off, the read-back waits the write out, a larger one still in line)
as the adopters; DS4, IK2 and Ling keep the bl11-bl14 slot; the closing line is "each engine adds its own
setting when it adopts". The dev-state table above (docs/FEATURES.md:551-564) is left as it is and is correct
so: its header pins it to a code reading of the `saguaro/dev` base 4d9f70d28 (docs/FEATURES.md:546-549), where
Hy4's "Saves written in the background: no" cell (:554) stands. The round 1 finding flagged only the paragraph.

### 3. [observation, round 1] No direct test coverage of the new paths - NOT FIXED, reason verified

`state_bytes`'s arithmetic, `state_save`'s sink and SlotStore's bg capture/submit/poll/wait/claim/flush live in
src/hy4/hy4_model.cu and src/hy4/hy4_main.cpp beside the CUDA includes: neither can be built or run host-only -
the plan's own escape hatch ("a new byte-compare unit if the sink can be tested host-only; otherwise say so in
REPORT", PLAN step 1), invoked at REPORT:47-49 and 147-151. tests/hy4_conv_test.cpp is indeed not in the diff
and the conv2 arithmetic it covers (hy4_conv.hpp) is untouched. The compensating controls are the two card-batch
checks the round 1 review asked for, carried at FIX-REPORT:125-131 and below: (a) `state_bytes(n)` == capture ==
file size for a swa model, (b) the background path actually fires with the default knob. Acceptable per the
plan; the manager's card batch is the first real exercise of the bg path.

### 4. [observation, round 1] `note()` carried no engine-level lock - FIXED (3aff6ed6e), verified

`note()` takes a function-local `static std::mutex` around its `fprintf(stderr)` + `printf(stdout)` +
`fflush(stdout)` pair (src/hy4/hy4_main.cpp:811-821), so one note's two lines are one unit against another
thread's note - bl10's contract that `say` must be thread-safe (include/maya/program/bg_writer.hpp:42-44,
107-110) is now met by the wiring, not only by glibc's per-call stream locks. Deadlock-free by construction:
`say` fires only under BgWriter's `mu_` (submit's refusal bg_writer.hpp:139-142, flush_until's two lines
:255-258/:270-273, drop_queued :281-287, writer_loop's stopped/failed notes :357/:373/:376), `note()` never
calls back into BgWriter, and the write fn runs with `mu_` released (bg_writer.hpp:345) without calling `note()`
(`write_file`, src/hy4/hy4_main.cpp:917-969, is file I/O only) - so the only lock order anywhere is
`mu_` -> note-mu, never the reverse; the serve thread's direct `note()` calls (poll :1123/:1143, save
:1005/:1010/:1020/:1030/:1058, load :1090/:1106, flush_exit :1157) take note-mu alone. The mutex is a C++11
magic static (thread-safe init); the writer thread is joined in BgWriter's destructor (bg_writer.hpp:120-128)
before any static destruction, so no exit-order hazard. No output content changes.

### 5. [observation, round 1] trim can evict a fresh 'writing' capture - NOT FIXED, reason verified

The plan (step 3) says "drop()/trim of a 'writing' slot claims first" - implemented: `drop()` claims via
`bg->claim(fnv(toks))` before removing the files and the write's .tmp parts (src/hy4/hy4_main.cpp:882-891), and
`trim()` reaches a 'writing' slot through it (its missing file's `last_write_time` fails -> epoch -> oldest ->
evicted -> claimed, :893-908). That a fresh capture sorts oldest and is the one evicted when the folder is over
its cap with a write in flight is an eviction-policy consequence of the plan's own placement, documented at
REPORT:188-190 (open question 4) and FIX-REPORT:75-86; the repair the round 1 review sketched (skip 'writing'
slots as trim candidates and/or not count their RAM toward `tot`) would change what the cap means while writes
are in flight - a 'writing' slot's bytes are RAM until its rename. Round 1 graded the behaviour "Correct per
the plan"; the policy call is the manager's. Left as is.

### 6. [observation, round 1] The stdin-EOF exit path was unbounded - FIXED (b9a78ba3b), verified

`flush_exit()` is idempotent via `exit_flushed` (src/hy4/hy4_main.cpp:801, 1151-1153) and the serve loop's end
calls it on every exit path (src/hy4/hy4_main.cpp:1564, before serve()'s only `return` at :1565 - the returns
at :1329/:1423/:1425 are lambda bodies, checked). QUIT's own call (:1236, after the save at :1235 whose
condition `slots.on && held.empty()` is the base's) has run by then, so the loop's call is a no-op there - no
double log lines; the EOF path (a broken pipe ends the loop without QUIT) now gets the same bound: 45 s of
`flush_until`, then `drop_queued` + the note (:1154-1159). After a timeout drop, BgWriter's destructor is left
with nothing to flush but the cancelled write stopping at its next 32 MiB block (src/hy4/hy4_main.cpp:939-943,
bg_writer.hpp:345-350) - bounded. Feature off: `bg == nullptr` returns at once (:1152), as before - the
feature-OFF path stays byte-identical. The exit-budget task that "raises the limit later" now bounds both paths
with one change.

## Re-verified clean at the new HEAD (round 1's list, re-checked after the fix round)

- **Feature-OFF path is byte-identical.** With `SAGUARO_HY4_SLOT_BG_GB=0`/non-positive (`bg_gb = 0`,
  src/hy4/hy4_main.cpp:841-844): no BgWriter is constructed (:853-858); `save()`'s bg branch and the over-budget
  note are both guarded on `bg_gb != 0` (:983, :1013) - `state_bytes` (:979) is a pure read whose result is
  discarded - so the in-line path (:1022-1058) runs unchanged, its drop-older/trim/note tail byte-identical to
  the base (same format strings and the same 160-byte buffer; base bdd2d2c's save() note verified identical);
  no 'writing' slot is ever created, so `load()` never waits (:1077-1083) and its note takes the `else` branch
  with the base's exact format (:1103-1105); `poll()` returns on `bg == nullptr` (:1114); `flush_exit()` returns
  on `bg == nullptr` (:1152) - including the new loop-end call (:1564), so the OFF path's exit is unchanged;
  `note()`'s mutex changes no output (fix 4). Log/note output and file bytes match the base.
- **FILE* sink substitution is byte-identical by construction** (unchanged since round 1): the FILE* overload is
  a thin wrapper whose sink fwrites each block (src/hy4/hy4_model.cu:12499-12507); every former `fwrite` goes
  through the same `write(...)` in the same order - header (:12551), `put` (:12561), `put_host` (:12568),
  `put_zeros` (:12587), the spill run (:12622-12623, err wording unchanged); the vector overload appends the
  same blocks and clears `out` on `bad_alloc` (:12509-12521, `<new>` at :36). (Byte-identity itself cannot be
  verified host-only - `state_save` is CUDA - per REPORT:47-49; the card batch's BG_GB=0-vs-8 file compare is
  the check.)
- **Locks: no nested acquire of a non-reentrant lock.** BgWriter's single `mu_` is never re-entered: `say` and
  the job `done` never call back into it (Hy4's jobs carry no `done` - src/hy4/hy4_main.cpp:989-994 sets only
  `key`/`bytes`/`write`), `claim`/`wait`/`flush_until` use `cv_.wait*`, which releases `mu_` (bg_writer.hpp:188,
  234, 266), and the write fn runs unlocked (:345-350). The new note-mu: sole order `mu_` -> note-mu (fix 4).
  SlotStore holds no other mutex; the slot tables are serve-thread-only and `poll()` at the top of every command
  (src/hy4/hy4_main.cpp:1233) is the sole reader of `drain_done`.
- **Threads / lifetimes / cancel.** The job lambda captures `bin`, `meta`, `ident_c`, `state` by value and `cap`
  by move (src/hy4/hy4_main.cpp:992-994) - no dangling references; `write_file`'s const-ref parameters bind to
  those captures, which outlive the write. `cancel_tok_` is non-null whenever `writing_` is true (set at
  bg_writer.hpp:341-343, cleared at :358-360, both under `mu_`), so `claim`/`drop_queued` never deref null. A
  stopped or failed write leaves no part behind (the `Part` RAII guard, src/hy4/hy4_main.cpp:923-934, 967; its
  references outlive it - `part` is declared after `bin_tmp`/`meta_tmp`). `poll()` matches the slot by
  `fnv(toks)` and tracks index `i` across drops correctly (`if (q < i) --i`, :1131-1136), skips a slot gone in
  the meantime (:1121), and copies the completed slot's own toks/bin/bytes to locals before the drop loop
  (:1128-1130) so `trim(bin)` keeps it (:1138). A failed write's Result is consumed by `load()`'s drop-claim
  (bg_writer.hpp:190-194), so a read-back failure's note (:1089-1093) is never followed by a stale "background
  write failed" for the same slot. The prefix check covers 'writing' slots - a conversation being written is not
  saved again, a longer save of it still goes (src/hy4/hy4_main.cpp:973-974).
- **stdout line interleaving.** Each `note()`'s stderr+stdout pair is now one unit under note-mu (fix 4); glibc
  locks each stdio stream per call, so no line tears; `NOTE sessions:` is a distinct line kind the server's
  reader already handles from QFN's writer thread - the protocol lines (READY/DONE/ERR/INFO) are serve-thread
  only and untouched by the diff.
- **Generated file untouched.** `serve/` and `engines/` are absent from the whole diff (`git diff --stat
  bdd2d2c..HEAD -- serve/ engines/` is empty); `serve/qfn_engine.py` owes no re-extraction - this task does not
  touch QFN.
- **No paths outside the repo, no secrets.** A grep of the full diff for `/data`, `/tmp`, `/opt`, `/home`,
  `/Users` and credential-like strings returns nothing; configuration is env-var only
  (`SAGUARO_HY4_SLOT_BG_GB`, `HY4_SLOT_DIR`/`_MIN`/`_GB`/`_DAYS`). The folder scan removes leftover `.tmp`
  files at a start (src/hy4/hy4_main.cpp:859-864), so a stopped write's parts cannot poison a later run.
- **Plan steps 1-5 present and coherent** at current line numbers: step 1 (the sink + `state_bytes`,
  hy4_model.hpp:195-202, 259-261; hy4_model.cu:12499-12687), step 2 (capture to RAM on the serve thread,
  submit, 'writing' slot - src/hy4/hy4_main.cpp:980-1012; drop-older/trim moved to the drained `poll()` -
  :1109-1145; a refused submit falls through to in-line :1008, an over-budget one is said once :1013-1021,
  `bg_big_noted`), step 3 (`load()` waits a 'writing' slot and folds the wait into the read-back note
  :1075-1083, :1097-1102; `drop()`/`trim()` claim first :882-891; the prefix early return covers 'writing'
  :973-974), step 4 (QUIT: save then `flush_exit` - 45 s `flush_until`, `drop_queued` + note on timeout
  :1234-1238, 1151-1160; the EOF path bounded too :1564), step 5 (knob `SAGUARO_HY4_SLOT_BG_GB`, default 8,
  0 = off, src/hy4/hy4_main.cpp:798, 841-844; SETTINGS.md row docs/SETTINGS.md:281; nothing else renamed). The
  serve loop polls at the top of every command (:1233) so the slot tables stay serve-thread-only, as
  bg_writer.hpp:36-48 requires.
- **Fix-round hygiene.** The fix round touched only the four files it declares (FIX-REPORT.md, docs/FEATURES.md,
  src/hy4/hy4_main.cpp, src/hy4/hy4_model.cu - `git diff --stat ac94bf584..HEAD`); every hunk of the four fix
  commits was read against the code; no attribution lines (Co-Authored-By / Claude-Session / Assisted-by) in any
  commit of the range; the fix commits' messages match their diffs.

## Tests run (CPU-only; no GPU)

- Build confirmed current with HEAD: `ninja -n -C scratch/build` -> "no work to do" for maya-hy4 and all eight
  CPU hy4 test modules (CMakeCache: Release, MAYA_ENABLE_CUDA=ON, CMAKE_CUDA_ARCHITECTURES=75 - the REPORT's
  configuration).
- The plan's CPU hy4 modules, **one at a time** (`ctest --test-dir scratch/build -R "^<module>$"
  --output-on-failure`, run sequentially): hy4_plan_test, hy4_populate_test, hy4_ring_test, hy4_elastic_test,
  hy4_pstream_test, hy4_snap_test, hy4_conv_test, hy4_tp_summer_test - **8/8 passed**. Log:
  scratch/review2_ctest_hy4.log. None of these exercises `state_bytes`/the sink/SlotStore's bg path (carried
  observation 3), so the green runs are a regression check on the rest of hy4, not coverage of the fixes.
- Not run, per "run ONLY the test modules the plan names": `bg_writer_test` (bl10's CPU-only unit test,
  registered by the merge at CMakeLists.txt:388-396; unchanged from bl10 where it was green - a useful extra
  sanity check of the helper, available to the manager), `tools/test_settings_doc.py` (the plan does not name
  it; the new knob is read by C++ only, so the read->documented test cannot break - REPORT:152-154's reasoning
  stands).

## GPU tests left to the manager (none run here - no GPU)

- The three GPU hy4 modules, registered by this build but not built/run in this tree: `hy4_experts_test`,
  `hy4_kernels_test`, `hy4_vision_test` (`ctest -R hy4 -N` lists them; their executables are absent here; they
  self-skip where no card is visible, and on mangonel a card is visible so they would run).
- The plan's LATER MANAGER CARD BATCH (mortar or mangonel when Hy4 card tests are allowed): two alternating 60K
  conversations with `HY4_SLOT_DIR`; time from GEN to first PP of the second request vs
  `SAGUARO_HY4_SLOT_BG_GB=0`; read-back. With the fix round, keep/add:
  (a) assert `state_bytes(n)` == the capture's size == the in-line file size for a model with swa layers
  (Hy4-Flash) - the regression guard for round 1's finding 1, now fixed (01898efe6);
  (b) confirm the background path actually fires with the default 8 GB knob - the engine log carries "saving a
  conversation of N tokens (X GB) in the background" / "saved a conversation of N tokens (X GB) in Y s (in the
  background)" (REPORT:163-168 lists the lines to watch), not a silent in-line fallback;
  (c) a file-byte-identity check of the background write against the in-line one
  (`SAGUARO_HY4_SLOT_BG_GB=0` vs `8`) - the read-back arm, the one check this tree could not run
  (`state_save` is CUDA-only);
  (d) new with the fixes (FIX-REPORT:134-138): a QUIT exit with a write in flight still logs "flushing N
  write(s) at exit" / "flush done after X ms" (or the timeout note) exactly once - the loop's end call must not
  repeat it (fix 6); and fix 4's serialised notes are observable only under concurrent writer-thread `say` (a
  refusal or a flush note landing beside a serve-thread note), which the batch's held-cap pressure would produce
  naturally.