# FIX-REPORT: chat-restore-direct-145 - the review's findings fixed

The review (REVIEW-RESULT.md, tip 35c892ae1e) is FIX-FIRST on Finding 1, reinforced by Finding 2, with three
nits. This run fixes the two findings and the one cheap nit, one commit per fix, and leaves the other two nits
unchanged with the reason. Every gate re-run here CPU-only - no GPU of any kind: no GPU test binary, no engine
start, no `nvidia-smi`/`rocm-smi` load. The switch stays off by default and off until a card run measures it.

Commits on top of the review: `052fc8df65` (Finding 1), `c3c03babf1` (Finding 2), `25271a5598` (nit N3), and
this report. Relative paths only; no `cd` out, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; test
modules one at a time; nothing pushed (the manager's job).

## Finding 1 (FIX-FIRST, correctness, data loss) - the windowed host tier: FIXED, in two lines

The review: `take_places` takes a windowed part's host tier but never sets `views[i].split = ns`, so
`fill_piece` routes every cell of a chat past its window to VRAM, the read fails, and the next ask drops the
record - file and all (D-013). The review's fix: "one line in `take_places` ... plus a windowed test".

**What changed** (`runtime/conv/src/store.cpp`):

1. `take_places` (`store.cpp:1458`): `r.views[i].split = ns;` after the `host_reserve` succeeds - the review's
   line, matching `fill_views` (`store.cpp:1324`) and every other `host_reserve` caller (`slide`,
   `move_record_window`).
2. `fill_piece` (`store.cpp:1423-1427`): the host tier's copy now ends at the split -
   `if (hs) n = std::min(n, v.split - c);` - where before it carried the whole rest of the image
   (`n = e - c`, uncapped) into the host region.

**Why the one line was not enough** - the review's own repro could not see the second half: with the split set,
the host branch copies cells [c, e) - including the cells past the split that belong to VRAM - into the host
tier, so the read *succeeds* with the card's window left empty. The repro checks `make_resident` alone, never the
state bytes, so it would have printed "OK" over a chat whose K/V window is garbage. The loop-level test caught
it: the first `host_loop_test` run after the one-line fix failed the windowed case on both seats - the read came
back ("read back from its file") but the model refused the state (it re-derives its hash from the cells and
refuses a state whose `acc` disagrees), the request ended in error with no tokens produced, and the record -
file and all - was gone. With the cap, `fill_piece` lays a windowed part out term for term as `fill_views` does:
host tier [0, min(split, used)), VRAM region the tail [split, used) at its [0, used - split). The non-windowed
paths are untouched (`win` false -> `hs` false -> the same copy as before - re-proven by the four green modules).

**The windowed test** (`app/model_host/tests/host_loop_test.cpp`, `windowed_direct_case`, both seats, registered
in `main`): the toy family's `cells` part is `Tier::both` - the only windowed shape the CPU tests have (the QFN
spec has no `Tier::both` part; glm/ik2 have none here). A 900-token chat under a 256-cell window, saved,
reopened with `restore_direct` on: it comes back whole and goes on - no error, `toy_greedy` tokens, `reused > 0`
(the windowed state came back: nothing read from 0), the record and its file kept. The control over the same
folder with the switch off proves the save reads windowed (the parked way). Without the fix the read failed, the
next ask deleted the file, and the chat was read from 0 - the test fails loudly on every one of those.

**The state check** (`scratch/fix_windowed_state.cpp`, the review's repro shape plus the verification it lacked):
a 200-token toy chat saved unwindowed, reopened windowed at 64 - with the switch on the windowed part lands cell
for cell as the switch-off path lays it (split 169; the host tier holds [0, 169) pattern-exact; the card's window
holds the chat's tail pattern-exact; the fixed parts whole; the file kept). Both switch positions green.

## Finding 2 - the `older`-saves check against the mechanism: FIXED

The review: the plan's step 4 keeps the `older` saves check and the report counts it done, but no test exercises
`read_log`'s older fallback - the second `read_commit` attempt filling the places straight from the older commit -
with the switch on. The code path looked right but unverified, and Finding 1 shows what unverified branches do.

**What changed** (`models/qfn/tests/qfn_store_test.cpp:661-706`, in the direct section, beside the checksum
case): a chat saved twice (300 tokens, then 330 - a second commit), a byte of the newest commit's first new chunk
flipped (its record, and the first commit, stand), and the restart with the switch on. The index still knows the
newest (330); the read falls back to the one before - "its last save is damaged - the one before, 300 tokens
instead of 330" - its smaller image fills the places sized for the newer; the chat comes back as that one's:
`older` set, `fed` 300, every part whole (G4), the file kept (it read; it was not refused). The older mechanism
itself was already correct (the review: "the code path looks right") - this closes the gap, no `store.cpp`
change.

One test-side discovery on the way: the record marked clean by `make_resident` makes `begin_save` treat its file
as current (`store.cpp:2341`), so a save after direct mutation is a silent no-op unless the record is marked
dirty - as the loop marks a fed turn (`host_loop.cpp:2479`). The test sets `rec.dirty = true` after the mutation
and asserts the file grew (`qfn_store_test.cpp:691`), so the second commit is real. (The first run of the case
caught this: the "second save" wrote nothing, the index saw 300, and the case failed - fixed, green.)

## Nit N3 - the failure text blames the file: FIXED

The review: a direct read that fails by routing says the file "is damaged or does not match the model's state
parts"; with Finding 1 the file is perfectly intact.

**What changed** (`runtime/conv/src/store.cpp`):

- `read_commit` (`store.cpp:2665-2688`): an `std::atomic<bool> refused` set when a job's `fill_piece` fails - a
  chunk that read whole and hashed but whose place refused the image - and the refusal says so: "conv: the places
  of this store refused <path> - the file's chunks read whole and hashed, but its state does not fit the regions
  taken for it". A chunk that did not read, or did not hash, keeps the file-is-damaged words.
- `read_file`'s direct branch (`store.cpp:2471`): the same distinction, naming the part.
- `read_file`'s catch-all (`store.cpp:2489`): sets the generic message only when no err stands - a refusal's own
  words survive to the caller (the `err.empty()` guard is the pattern already in the file, `store.cpp:1608`).

**Verified** (`scratch/`, uncommitted experiment, restored): with the Finding 1 fix temporarily reverted, the
windowed failure now reads "the places of this store refused <path> - the file's chunks read whole and hashed,
but its state does not fit the regions taken for it" - where before the fix it read "is damaged or does not
match the model's state parts" (the review's log, `scratch/repro_windowed_direct.log`). The checksum case (a
genuinely damaged file) keeps the generic words - its failure is a chunk hash, not a refusal, and the flag tells
the two apart. The off paths are untouched: every new statement sits behind the direct parameter or the flag, and
the generic messages stand for every failure that is not a refusal. (With the fix in, the refusal is a safety
net: the sizing formula plus the index's guards - `load_dir` keeps a chat longer than the context "not served",
`scratch/fix_refused_msg.cpp` shows - mean a well-formed indexed file's image fits its places.)

## Nit N4 - "one commit per step" (steps 2-4 merged): NOT changed

A disclosed process deviation, and the review says so itself: "the reason is sound and the content of all three
steps is there, so this is a disclosed process deviation, not a missing item" (`REPORT:36-41`: a half-direct
store whose `views` and `parked` disagree is a state no test covers). The merge (`2076758064`) is the branch's
disclosed history; rewriting it now would change nothing of content. This fix run keeps one commit per fix
(`052fc8df65`, `c3c03babf1`, `25271a5598`).

## Nit N5 - the identity case does not touch the mechanism: NOT changed

The identity check is upstream of the mechanism by construction: a file of another layout is not indexed
(`load_dir` drops it, D-013 - the case's own check), so the direct read never sees it; `cfg_.identity` is fixed
per store and the full read re-checks identity from the same header bytes the index read, so within one store the
check cannot fail where the index passed. There is no cheap change that makes the case touch the direct mechanism
without inventing a scenario that cannot happen. The review calls the case "fair as 'the check stands where it
stood'" - it stands, unchanged, and the new older case (Finding 2) runs the mechanism's own identity-adjacent
checks (`log_open`'s slot hashes, the record's table) with the switch on.

## Gates (all CPU-only; logs under scratch/)

- **The ctest set, one module at a time** (fresh compiles of the changed sources, `scratch/fix_test_build*.log`):
  `qfn_store_test` **OK** rc 0 - the report's figures reproduce exactly ("one copy 72831040 B, the chat holds
  78172288 B, the bound 97715360 B") and the new older case's line prints ("the older save came back - 300 tokens
  of the 330 the index knew"); `host_loop_test` **OK** rc 0, 0 failures - the new `windowed_direct_case` passes on
  both seats and the D-060 case holds; `store_test` **ok**; `store_stress_test` **ok** (4 seeds, 0 forks - the
  seed/fork count varies with timing, rc 0 as the report says). Logs: `scratch/fix_qfn_store_test5.log`,
  `scratch/fix_host_loop_test3.log`, `scratch/fix_store_test2.log`, `scratch/fix_store_stress_test2.log`. These
  re-prove the off path's regressions over the final `store.cpp` (Finding 1's two lines + N3's words).
- **HIP** (`-fsyntax-only`, gfx1201): through the one-time configure's own recorded commands -
  `scratch/hip-review/configure/compile_commands.json`, written by the review's run of
  `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
  --arch gfx1201`, stopped the moment the 758-entry database appeared (the 668-file sweep left to the integration,
  as the review left it). The database is a configure product, independent of source content, so this run reused
  it rather than re-configuring and racing the sweep - its flags verified against the cache
  (`MAYA_GGML_DIR` the pin, `CMAKE_HIP_ARCHITECTURES=gfx1201`, the syntax toolchain's clang). The three changed
  sources, four entries, all **rc 0** (`scratch/hip_fix_check.py`, log `scratch/fix_hip_check.log`):
  `runtime/conv/src/store.cpp` (two entries), `runtime/sched/src/host_loop.cpp`, `app/model_host/host_main.cpp`.
  The one warning is the pre-existing `points_fit` unused parameter - verified at the base by the review and the
  report; the line moved 1441 -> 1533 -> 1538 by the added lines. The two changed headers have no entry of their
  own and are reached through those TUs (`store.hpp` by all three, `session_io.hpp` by `store.hpp`); the changed
  test programs are absent from the database (`MAYA_BUILD_TESTS=OFF`) - they have no HIP part; `docs/SETTINGS.md`
  is a doc. This fix changed no file beyond `store.cpp` and the two tests.
- **CUDA** (`nvcc 13.1`, arch 75, `MAYA_GGML_DIR` the pin, tests off): the three changed sources' objects deleted
  first (fresh compile, not a relink), `nice -n 10 ninja -C scratch/build-cuda -j 6 saguaro-model` **rc 0**
  (`scratch/fix_cuda_build.log`) - all three recompiled into `libsaguaro_host.a`, which and `saguaro-model`
  linked. The one warning is the same pre-existing `points_fit`. Build only - no GPU binary run.
- **The RULES env-switch procedure**: this fix adds no env read (`host_main.cpp`, `serve/`, `docs/` untouched).
  `check_env_ban.py` **rc 1** on its one pre-existing site (`tools/gate/small_ram.py:677`, `SAGUARO_IK2_SLOT_DIR`
  - present at the base, the review's evidence; the file unchanged base..HEAD; the changed files - `runtime/`,
  `models/`, `app/` tests - are outside its `src/`/`engines/` scan); `gen_env_switch_table.py --check` **rc 0**;
  `gen_settings_doc.py --check` **rc 0** (`scratch/fix_check_env_ban.log`, `scratch/fix_switch_table.log`,
  `scratch/fix_settings_doc.log`). D-069 clean: no decision anywhere keys on a card's product name; the fix reads
  no facts.

## What a card run must still show (the manager's; none run here)

1. **P40**: the same 329,611-token chat after a restart with `SAGUARO_RESTORE_DIRECT=1` - it comes back where it
   ended with ERR-2 today, and the restore's peak RAM is the places, not places + the whole file. Note (the
   review's, still true): the QFN spec has no `Tier::both` part, so this run does NOT cover the windowed path.
2. **A windowed family's windowed restore** - what Finding 1 broke and this fix repairs: a `Tier::both` family
   (glm/ik2 under `--kv-window`, or `windowed_direct_case`'s shape on a card box) under pressure, where
   `resolve_window` sets a nonzero window automatically: the chat comes back whole and its save is not lost.
3. **mortar**: a 1M chat, time to first word not worse than the parked path.
4. **The full HIP sweep** (the 668-file `tools/hip_syntax_check.py` run) and the full CUDA builds - which
   integration runs once.
5. The switch stays off until those measure it (`host_main.cpp` turns it on only for `1`); the off-until-measured
   rule still stands.

## Disclosures

- `FIX-REPORT.md` is committed named-path `-f` past the shared git-dir exclude (the exclude names it - the
  standing pattern the review and the report followed). `scratch/` is gitignored: every log and probe below stays
  untracked, as the review's did.
- `scratch/` holds this run's logs and probes: `fix_test_build*.log`, `fix_host_loop_test*.log`,
  `fix_qfn_store_test*.log`, `fix_store_test*.log`, `fix_store_stress_test*.log`, `fix_windowed_state.cpp` (+ its
  build log and run log), `fix_refused_msg.cpp` (+ build and run logs), `hip_fix_check.py`, `fix_hip_check.log`,
  `fix_cuda_build.log`, `fix_check_env_ban.log`, `fix_switch_table.log`, `fix_settings_doc.log`,
  `n3_probe_build.log`, `n3_restore_build.log`. The N3 verification's temporary revert was uncommitted and
  restored (`git checkout --` the one file; the repro re-run green after; the worktree is clean).
- Relative paths only; the only absolute path typed by any command here is the venv python the brief names (the
  two `--check` tools). The toolchain paths live in the configure database's own recorded commands, which the
  compiler resolves - as in the review's run.
- Test modules run one at a time, as instructed: the plan names the two test files and "the ctest set"; the set's
  two regression modules (`store_test`, `store_stress_test`) were run rather than taken on trust, over the shared
  `read_commit`/`fill_views` paths this fix touches.
- No GPU of any kind was used at any point: the binaries run are the branch's own CPU test programs, the scratch
  probes, and the compile-only gates. No `git add -A`; no Co-Authored-By/Claude-Session/Assisted-by lines;
  nothing pushed.