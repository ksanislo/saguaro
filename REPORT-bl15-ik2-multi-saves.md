# bl15 - Inkling 2 Mini --parallel: a slot's conversation is saved before its slot is overwritten, and at QUIT

Branch `saguaro/q1-bl15-ik2-multi-saves`, base 4cb345952 (787351163 or newer, as the plan requires).
Seven commits: step 0 (ref seed) .. step 5 (docs) + one build fix on step 3 (ffeedd21c). No GPU run, no
engine run, no server run - the cards serve other work; everything below is CPU-only on mangonel.

## What changed (file:line at HEAD)

### Step 0 - the map (the plan's "REPORT first" item), ref/REPORT-a2-parity-127.md copied in (03df0ebc2)

Where a slot's state lives under `--parallel` (src/ik2/ik2_main.cu at the base):

- `slots_init` (:8128-8172) / `slot_bytes` (:8112-8122): slot 0 is the visits' own buffers as loaded; each
  extra slot is ONE allocation (`dalloc`, zeroed). Sliding layers get a per-slot ring (a K and a V each,
  `kv_cap` rows); FULL layers get no allocation of their own - their rows are the same shared buffers at a
  per-slot offset: `x.kc = Vi.kc + off`, `off = s * ctx_s * KD` (:8155-8159; bytes for the fp8 `kc8`,
  elements for the f16 `kc`). So "the full layers' rows: same buffers at a per-slot offset" - found, that.
- `bind_slot` (:8100-8109): swaps `M.V[v]`'s `kc8/vc8/kc/vc/h_k/h_v/h_attn/h_mlp` to the slot's buffers,
  early-returns when already bound. It does NOT swap `kv_cap` (the same for every slot), `kc4/vc4` (the q4
  rows - excluded from saving anyway, see below) or `rec_old/rec_x`.
- `full_rows` (:14524) and `snap_copy` (:14238) both go through `bind_visit(M, l)` (:369), which reads the
  `M.V[l]` pointers - i.e. the BOUND slot's buffers. Both therefore read (and restore) the bound slot
  correctly: a full visit reads the slot's region `[0, n)` at the slot's offset of the one buffer, a sliding
  visit reads the slot's own ring. This is what makes `slot_to_conv` a read-only operation on the slot.
- Snaps under multi carry `sn.slot` (the `Snap` struct :14219-14228, `int slot = 0`), set by `prompt_done`
  and the keep-read cancel path; `admit`'s rollback invalidates only the chosen slot's snaps. The QUIT save
  keys everything off `sn.slot`.
- `slot_ident` (:14352-14359) = model filename + file size + fp8/f16 + `M.V.size()` + KD + C + window +
  "v1": it encodes neither `--parallel` nor ctx, so solo and multi read each other's `.ik2c` files (the
  step 2 check - nothing to explain beyond this).
- Elastic K/V never runs under `--parallel` (`ik2_plan.hpp`'s `elastic_start` refuses `parallel`, :40-46),
  so `full_rows`' VMM staging path is unreachable under multi - the plain DtoH copy path runs.

### Step 1 - the gate splits (7e6e7f3eb)

`src/ik2/ik2_main.cu:14338-14347`: `conv_ok` (solo host keeping) stays; new
`save_ok = !g_kv_streaming && !g_kv_q4` (any `g_par`) gates `slot_dir` / `slot_on`, so under `--parallel`
the folder is opened, scanned and trimmed (:14490-14521) too. Multi still keeps nothing in host memory
(`keep_n` 0, `conv_ok` still gates it).

### Step 2 - the rule ported, the Conv built (c277c89cd)

- `include/maya/program/slot_persist.hpp` (new): QFN's `slot_ids_continue()` / `slot_persist_wanted()`
  (engines/qfn/include/strata/program/slot_persist.hpp) copied into `maya::program`, templated - Inkling 2's
  histories are `vector<int>`, QFN's are `int32_t`; the logic is the rule verbatim.
- `tests/ik2_slot_persist_test.cpp` (new): the QFN test's pattern (engines/qfn/src/program/slot_persist_test.cpp)
  on `vector<int>`, plus an `int32_t` instantiation check.
- `CMakeLists.txt:432-436`: `ik2_slot_persist_test` registered beside `ik2_tier_test` (deviation from the
  plan's "~:186" - see Open questions 1).
- `src/ik2/ik2_main.cu:15143-15196`: `slot_to_conv(s, upto)` - `bind_slot(s)`, the ring's snapshots with
  `sn.slot == s` and `pos <= n` COPIED out (never moved: the request that follows may roll back to them),
  an end snapshot taken off the ring when none marks the end (`upto < 0`: a free slot's whole conversation;
  `upto >= 0`: only up to a position a snapshot must mark), `full_rows(cv, n, true)`, then `conv_write(cv)` -
  the same `.ik2c` format. The slot's device state is only read, never written, so a rollback to a snapshot
  of the slot still finds it whole.

### Step 3 - admit saves before the overwrite (3cf020958 + the fix commit)

`src/ik2/ik2_main.cu:15260-15280` (in `admit`, inside the branch that rolls back below the held end or
`slot_reset`s, before either touches the slot): when `slot_on`, `S.hist.size() >= slot_min` and
`maya::program::slot_persist_wanted(!S.hist.empty(), L == S.hist.size(), S.hist, r.ids, others)` holds -
`others` = the other slots' histories - `slot_to_conv(s, -1)` writes the folder and one `say()` line tells
which (a failed write says so and the overwrite goes on). `from_this_slot` = the request's prompt starting
with the whole held conversation (the same prompt re-sent with its last logits gone: its re-read rebuilds
the tail the rollback drops, so nothing is lost). STOP / PAUSE save nothing - only the overwrite and QUIT.
The include is at :45. The fix commit passes the `upto` argument (`slot_to_conv(s, -1)`): the step-3 commit
called the two-parameter lambda with one - the sm_75 build's only error.

### Step 4 - QUIT saves the slots (c7f3c0ccd)

`src/ik2/ik2_main.cu:15544-15590`, after the `--parallel` loop ends (QUIT or the end of its input) and
before `g_offs.lane.reset()` / `std::_Exit(0)`: every slot with `hist >= slot_min` goes through
`slot_to_conv` - the free ones whole (`upto = -1`), the busy ones (the requests QUIT ended mid-flight) up
to the last position a snapshot of `slot_min` tokens or more marks (`upto = snaps[best].pos`; past it the
slot holds rows no snapshot backs - a slot with no such snapshot is skipped and said so), then
`folder_trim()` and one `say()` line with the count and any skips. Saving stops past 40 s and says so (the
server gives the engine `SAGUARO_ENGINE_QUIT_S`, 50 s, to end - serve/server.py:2783-2784). The solo
path's end-of-engine save (:16238 area) is untouched.

### Step 5 - READY unchanged, the docs say it (653f2155e)

The multi READY line is unchanged: serve/server.py reads `ctx` / `stop` / `pause` / `multi=` / `keepread`
from it (:1738-1744) and nothing reads a "saves" word, so there is none to add. Docs: FEATURES.md:481's
"Saves to disk (session files)" Inkling cell; INKLING2-MINI.md's "Conversations kept" bullet (:169-173);
INKLING2.md's section-9 "ours on top" bullet (:610-612) - each now says the folder is not solo-only, with
the rule's corners. The plan cited a SETTINGS.md `SAGUARO_IK2_SLOT_DIR` text - this tree's SETTINGS.md
carries no such row (Open questions 2). No new setting name, so tools/test_settings_doc.py is unaffected.

## Tests run and their results (CPU-only; the plan's named modules)

- `g++ -std=c++20 -Wall -Wextra -Werror -Iinclude` standalone build of tests/ik2_slot_persist_test.cpp +
  run: `ik2_slot_persist_test: ok`, rc 0.
- CUDA build, scratch/build-bl15 (`-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
  -DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`, CUDA 13.1, `nice -n 19`):
  first `saguaro-ik2` build found the one step-3 error (the one-argument call, fixed in the fix commit);
  the rebuild linked clean (16 MB binary). The six ik2_main.cu warnings (#177-D, unused at :217/:1953/
  :3943/:3951/:4022/:6970) are all pre-existing, none from the changed regions (14338-14347, 15143-15196,
  15260-15280, 15544-15590).
- `ctest --test-dir scratch/build-bl15 -R ik2`: 5/5 passed - ik2_tier_test, ik2_slot_persist_test,
  ik2_metal_ref_test, ik2_gguf_ik2_test, ik2_metal_engine_test. (This tree's CUDA-section ik2 tests
  ik2_plan_test / ik2_cpu_test / ik2_off_test / ik2_kernels_test carry no `add_test` - they are built by
  hand for the card checks; ik2_off_test / ik2_kernels_test need a GPU, listed for the manager below.)
- `tools/check_hip_compat.py`: rc 0 - "every CUDA name and header the HIP build compiles has a mapping, no
  inline PTX, and no void* arithmetic". The changes are host-only C++ in ik2_main.cu, which HIP shares;
  the real hipcc compile stays with the manager (no ROCm here).
- `tools/check_pre75.py`: rc 0 (176 sources; the changes touch no device code).

## GPU / card tests - listed for the manager, NOT run here

The plan's LATER MANAGER CARD BATCH (one T4 or mortar, ~20 min):

1. `--parallel 3` + `SAGUARO_IK2_SLOT_DIR`, four 10K conversations round-robin (one slot overwritten each
   turn): the folder gains a file per overwrite (the `say()` line "a conversation of N tokens saved to the
   folder before its slot was overwritten"); QUIT writes the rest within the limit ("N conversation(s)
   saved"); the files read back by a solo (`--parallel 1`) start - tools/ik2/conv_check.py's resume path
   reads a solo's folder back, which is the interop proof of the `slot_ident` check.
2. QUIT with a request mid-flight: the busy slot saves up to its last snapshot, or the skip line "slot N
   was busy when the engine ended and no snapshot of 1024 tokens or more marks what it holds: not saved"
   appears; the total stays under `SAGUARO_ENGINE_QUIT_S` (50) - watch for "saving stopped past 40 s" with
   enough slots/conversations to reach it.
3. `ik2_off_test`, `ik2_kernels_test`, `strata_fmt_gpu_test` on the card (t4_check.sh's set) - unregistered
   in ctest on this tree, built by hand; the engine binary itself was never run here (no GPU).
4. The AMD side: the hipcc compile of saguaro-ik2 with the changed ik2_main.cu on a ROCm host
   (check_hip_compat is green; the compile is owed).

## Open questions

1. The plan's Tests line says "add_test beside ik2_off_test CMakeLists.txt ~:186" - :186-187 is inside the
   `MAYA_ENABLE_SYCL` block (icpx-only; never built on this machine, so `ctest -R ik2` could never run it
   there). The test is registered beside `ik2_tier_test` in the general `MAYA_BUILD_TESTS` section
   (:432-436), where the CPU-only ik2 tests live and `ctest -R ik2` runs them on every backend. One-line
   move if the manager wants the SYCL block too.
2. The plan's step 5 cites "SETTINGS.md SAGUARO_IK2_SLOT_DIR text (no longer solo-only)" - this tree's
   SETTINGS.md carries no such row (its IK2 rows are `SAGUARO_IK2_KV` and the Turbo note); the save knobs
   are documented in INKLING2-MINI.md / INKLING2.md, which is where the "solo-only" text lived and where
   the change landed. No new setting name exists, so test_settings_doc.py's checked list is untouched.
3. Busy-slot QUIT saves apply `SAGUARO_IK2_SLOT_MIN` to the snapshot position (the plan mentions slot_min
   only for the non-busy slots): a busy slot whose only snapshot is under slot_min is skipped with a say
   line. Chosen for consistency with the folder's "worth saving" semantics.
4. A busy WRITER's tokens generated after its last snapshot are not saved at QUIT - the plan's wording
   ("save what the slot holds up to its last committed position only if the snaps say where") limits busy
   saves to snapshot-marked positions. The writer's rows at `hist.size()` are quiescent (steps are
   synchronous), so an end snapshot there would be safe if the manager wants those tokens kept.
5. Under multi the start-up folder scan still loads every file's head into `parked` (the solo keeping
   vector), where nothing consumes it - harmless (heads are small: hist + sig + snapshot places) and the
   plan explicitly wants the scan/trim under multi, so it stayed. A later step could skip the head loads
   when `keep_n == 0`.
6. `--parallel` + `SAGUARO_IK2_KV=q4`: `save_ok` excludes q4, so q4 multi saves nothing. (Pre-existing:
   `bind_slot` does not swap the q4 `kc4/vc4` pointers, so multi's own snapshots under q4 have a gap that
   predates this plan - out of scope.)
7. bl16 (reading a saved file back INTO a slot) is the pair's step 2 and is not done here: multi-saved
   files are read back by a solo start today, as the plan's card batch specifies.

## House notes

- REPORT-bl15-ik2-multi-saves.md is committed with `git add -f` past the shared info/exclude that names it
  (the plan says "never commit REPORT/PLAN files", the run's instructions say to commit the report - the
  instructions win, and the repo's precedent commits the coder's report the same way, e.g. qe4's 13eec7fc7).
- No attribution lines anywhere; no `git add -A`; every commit names its files.
- serve/qfn_engine.py untouched (no serve/ change was needed - the READY line stands).
- scratch/: configure + build logs (configure-bl15.log, build-ik2-bl15.log, build-ik2-bl15b.log,
  build-ik2tests-bl15.log) and the two build trees' outputs stay under scratch/ as the run rules require.